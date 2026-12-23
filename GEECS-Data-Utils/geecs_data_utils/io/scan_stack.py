"""Reader for per-device image stacks (the areaDetector NDFileHDF5 layout).

The PVA gateway's file plugin (GeecsPvaGateway ``geecs_pva_gateway.file_plugin``,
#806) writes one frame-stack file per device per scan —
``scans/ScanNNN/<device>/<device>.h5`` — in the layout areaDetector's
NDFileHDF5 plugin uses and Tiled's stock HDF5 adapter reads: the ``(N, H, W)``
frames at :data:`FRAMES_DATASET`, chunked one frame per chunk, plus the
aligned per-frame attribute datasets under ``/entry/instrument/NDAttributes``,
of which :data:`TIMESTAMPS_DATASET` (Unix seconds; LabVIEW epoch minus
:data:`LABVIEW_EPOCH_OFFSET`) is the shot join key.

This module is the read side of that contract, deliberately small:

- :func:`find_stack_file` — locate + validate a device's stack in a scan
  device folder (dispatch on the datasets, never the extension).
- :func:`read_stack_timestamps` — the join key array, one read
  (:func:`frame_stamps` against an open file: the GEECS stamp, or a stock
  areaDetector stack's EPICS timestamp pair); :func:`stack_finalized` —
  whether the writer closed the file.
- :func:`read_stack_attributes` / :func:`parse_attribute_name` /
  :func:`stack_scalar_variables` — every per-frame attribute (the stamps
  and, since GeecsPvaGateway 0.9, the device's subscribed numeric
  scalars), keyed by dataset name, and the raw names behind them.
- :func:`read_shot` — one frame by index (a single chunk read;
  :func:`read_frame` is the same read against a handle the caller keeps
  open across a run), and :func:`frame_index_for_acq_timestamp` for a caller that wants to
  address a frame (by :class:`ShotRef`) rather than receive it.
- :func:`read_sensor_origin` — where a camera stack's frames sit on the
  sensor (areaDetector's recorded crop offset), for analysis in sensor
  coordinates.
- :func:`stack_content_kind` — whether the frames are pixels, an
  x-vs-y array (the gateway serves both through one file plugin) or a
  native scope's multi-channel captures, which is what a renderer and
  the 1-D reader dispatch on (:mod:`geecs_data_utils.io.scope_stack`
  reads the last per channel).
- :class:`ShotRef` — a :class:`pathlib.Path` subclass carrying a frame
  index, so per-shot analysis pipelines can pass "this shot inside that
  stack" anywhere a per-shot file path travels today (including through
  pickling into process pools).

Never writes: producing stacks is the file plugin's job alone, and a
stack is read only after its scan has closed (never during a write —
HDF5 across SMB).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Mapping, TypeVar

import h5py
import numpy as np

from geecs_data_utils.io.arrays import WAVEFORM_ATTRIBUTE_SUFFIXES

# The stack stores Unix seconds (the PVA timestamp); GEECS s-files and native
# filenames carry LabVIEW seconds: lv = unix + LABVIEW_EPOCH_OFFSET.
from geecs_data_utils.scan_info import LABVIEW_EPOCH_OFFSET


logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: The frame stack — areaDetector's NDFileHDF5 dataset path.  ``(N, H, W)``
#: for a camera; since GeecsPvaGateway 0.13 also ``(N, n)`` for a stack of
#: waveforms and ``(N, n, 2)`` for one of lineouts; ``(N, samples,
#: channels)`` for a native scope (:func:`stack_content_kind`).
FRAMES_DATASET = "/entry/data/data"
#: The per-frame attribute datasets' group (NDFileHDF5's ``NDAttributes``).
ATTRIBUTES_GROUP = "/entry/instrument/NDAttributes"
#: The suffix of the per-frame stamp attribute dataset, ``(N,)`` float64
#: Unix s.  The plugin names it ``<device>-hdf-<variable>-frame_acq_timestamp``
#: (GeecsPvaGateway >= 0.8, GEECS-Plugins#829: unique across the cameras of a
#: run and never an event column's name); stacks written before that carry
#: the bare ``acq_timestamp`` — :func:`timestamps_dataset` resolves either.
TIMESTAMP_SUFFIX = "frame_acq_timestamp"
#: The bare-name spelling (stacks written by GeecsPvaGateway < 0.8).
TIMESTAMPS_DATASET = f"{ATTRIBUTES_GROUP}/acq_timestamp"


#: areaDetector's own per-frame wall clock, written by every stock
#: NDFileHDF5 writer: seconds and nanoseconds past the EPICS epoch.  A
#: native EPICS camera's stack carries these and no GEECS stamp
#: (the native EPICS devices design); :func:`frame_stamps` reads either.
EPICS_TS_SEC = "NDArrayEpicsTSSec"
EPICS_TS_NSEC = "NDArrayEpicsTSnSec"
#: Unix seconds at the EPICS epoch, 1990-01-01T00:00:00Z.
EPICS_EPOCH_OFFSET = 631_152_000

#: Root attribute of a stack an analysis wrote: the device folder whose stack
#: its frames were made from, so whose stamps they carry.  The stack's own
#: folder is named after the recipe's output, which need not be a device.
SOURCE_DEVICE_ATTRIBUTE = "source_device"


def stack_source_device(f: "h5py.File") -> str:
    """The device folder the open stack's stamps are from: the one it records, else its own."""
    return str(f.attrs.get(SOURCE_DEVICE_ATTRIBUTE) or Path(f.filename).parent.name)


def timestamps_dataset(f: "h5py.File") -> str | None:
    """The path of the open stack's GEECS per-frame stamp dataset, or ``None``.

    ``…-frame_acq_timestamp`` (the current layout) or the bare
    ``acq_timestamp`` (the layout before GeecsPvaGateway 0.8); the first
    match in the attributes group.  A stock areaDetector stack has none —
    read stamps through :func:`frame_stamps`, which also takes the EPICS
    timestamp pair.
    """
    group = f.get(ATTRIBUTES_GROUP)
    if group is None:
        return None
    for key in group:
        if key == "acq_timestamp" or key.endswith(f"-{TIMESTAMP_SUFFIX}"):
            return f"{ATTRIBUTES_GROUP}/{key}"
    return None


def epics_timestamp_to_unix(
    sec: "np.ndarray | int", nsec: "np.ndarray | int"
) -> "np.ndarray":
    """Unix seconds (float64) from an EPICS timestamp's seconds and nanoseconds.

    THE conversion: a row stamp taken from an IOC's ``EpicsTSSec`` /
    ``EpicsTSNsec`` PVs and the stack's ``NDArrayEpicsTS*`` pair must go
    through the same arithmetic, or the millisecond-key join can split
    one instant across two keys.
    """
    return (
        np.asarray(sec, dtype=float)
        + EPICS_EPOCH_OFFSET
        + np.asarray(nsec, dtype=float) * 1e-9
    )


def epics_pair_stamps(
    attributes: "Mapping[str, object] | h5py.Group | None",
) -> "np.ndarray | None":
    """Per-frame Unix seconds from *attributes*' EPICS timestamp pair, or ``None``.

    *attributes* is the stack's attributes group or any mapping of its
    datasets by bare name (``read_stack_attributes``, a Tiled stream's
    parts): ``NDArrayEpicsTSSec`` and ``NDArrayEpicsTSnSec`` through
    :func:`epics_timestamp_to_unix`.  ``None`` unless both are present —
    the one reading of a native EPICS camera's frame stamps.
    """
    if attributes is None or EPICS_TS_SEC not in attributes:
        return None
    if EPICS_TS_NSEC not in attributes:
        return None
    sec, nsec = attributes[EPICS_TS_SEC], attributes[EPICS_TS_NSEC]
    if isinstance(sec, h5py.Dataset):
        sec = sec[()]
    if isinstance(nsec, h5py.Dataset):
        nsec = nsec[()]
    return epics_timestamp_to_unix(np.asarray(sec), np.asarray(nsec))


def _has_epics_pair(f: "h5py.File") -> bool:
    group = f.get(ATTRIBUTES_GROUP)
    return group is not None and EPICS_TS_SEC in group and EPICS_TS_NSEC in group


def frame_stamps(f: "h5py.File") -> "np.ndarray | None":
    """The open stack's per-frame stamps in Unix seconds, or ``None``.

    The GEECS stamp dataset when the stack has one (the PVA gateway's
    plugin, the ``.himg`` converter); else areaDetector's EPICS timestamp
    pair (a native EPICS camera's stock writer), converted by
    :func:`epics_timestamp_to_unix`.  The GEECS stamp wins when both exist.
    """
    dataset = timestamps_dataset(f)
    if dataset is not None:
        return np.asarray(f[dataset][:], dtype=float)
    return epics_pair_stamps(f.get(ATTRIBUTES_GROUP))


def stack_finalized(f: "h5py.File") -> bool:
    """Whether the stack's writer marked it closed.

    ``finalized`` on the root (the PVA gateway's plugin, the ``.himg``
    converter) or on ``/entry`` (a native EPICS camera's NDFileHDF5
    layout, written on file close — areaDetector cannot write a root
    attribute from a layout).  Never inferred from the file opening: a
    stock writer that flushes mid-capture leaves an openable, partial file.
    """
    if bool(f.attrs.get("finalized", False)):
        return True
    entry = f.get("entry")
    return entry is not None and bool(entry.attrs.get("finalized", False))


#: The plugin-child token in an attribute name: ``<device>-hdf-<variable>-<suffix>``.
ATTRIBUTE_PLUGIN_TOKEN = "-hdf-"


def parse_attribute_name(name: str) -> "tuple[str, str, str] | None":
    """Split ``<device>-hdf-<variable>-<suffix>`` into its three parts.

    The suffix is ``frame_acq_timestamp`` / ``frame_recv_timestamp`` for
    the stamps and the normalized variable name for a subscribed scalar
    (``uc_cam-hdf-image-maxcounts`` → ``("uc_cam", "image", "maxcounts")``).
    Every part went through ``normalize_component`` on the writing side,
    so neither the device nor the variable contains ``-``.  ``None`` for a
    name of another shape (the bare ``acq_timestamp`` of pre-0.8 stacks).
    """
    device, token, rest = name.partition(ATTRIBUTE_PLUGIN_TOKEN)
    if not token or not device:
        return None
    variable, dash, suffix = rest.partition("-")
    if not dash or not variable or not suffix:
        return None
    return device, variable, suffix


def read_stack_attributes(path: "str | Path") -> "dict[str, np.ndarray]":
    """Every numeric per-frame attribute dataset of the stack, keyed by name.

    The stamps and the device's subscribed scalars alike, each ``(N,)``
    float64 aligned with the frames (``NaN`` where the device did not
    send that variable with the frame).  Non-numeric members of the group
    (a string attribute from another writer) are skipped, never raised
    on.  One file open; use :func:`parse_attribute_name` to split a key
    and :func:`stack_scalar_variables` for the raw GEECS names.
    """
    with open_stack(path) as f:
        group = f.get(ATTRIBUTES_GROUP)
        if group is None:
            return {}
        return {
            key: np.asarray(group[key][:], dtype=float)
            for key in group
            if isinstance(group[key], h5py.Dataset)
            and np.issubdtype(group[key].dtype, np.number)
        }


def stack_scalar_variables(path: "str | Path") -> "dict[str, str]":
    """``{attribute dataset name: raw GEECS variable name}`` for the scalars.

    The manifest GeecsPvaGateway >= 0.9 writes as the root attributes
    ``scalar_attributes`` / ``scalar_variables`` (normalization is
    one-way, so the file carries the names back).  Empty for a stack
    without it (0.8 stacks: stamps only).
    """
    with open_stack(path) as f:
        names = [str(n) for n in f.attrs.get("scalar_attributes", [])]
        variables = [str(v) for v in f.attrs.get("scalar_variables", [])]
    if len(names) != len(variables):
        # Half a manifest (a third-party or damaged file): no names, like
        # read_stack_attributes skips rather than raises on foreign members.
        logger.warning("%s: scalar manifest attributes disagree in length", path)
        return {}
    return dict(zip(names, variables, strict=True))


def open_stack(path: "str | Path", mode: str = "r") -> "h5py.File":
    """Open a stack for reading with HDF5 file locking **off**.

    The stacks live on an SMB share written from Windows; the HDF5 lock is
    the known failure mode across it, so every reader in this module opens
    through here.  Read only after the scan closed
    (:func:`stack_finalized`).
    """
    return h5py.File(path, mode, locking=False)


_PathBase = type(Path())


class ShotRef(_PathBase):
    """A path to a frame stack plus the index of one frame inside it.

    Behaves as the stack file's path everywhere a ``Path`` is expected
    (logging, ``aux["file_path"]``, parent lookups), while carrying
    ``shot_index`` for the loader that resolves it to pixels. Pickles
    correctly (process-pool analysis workers receive real ``ShotRef``
    objects).

    Two deliberate limits: *derived* paths (``ref.parent``,
    ``ref.with_suffix(...)``) are plain paths semantically — they carry no
    ``shot_index`` and must not be fed to :func:`read_shot`; and equality/
    hash are the path's (two refs to different frames of one stack compare
    equal) — never key a cache by ``ShotRef`` alone.
    """

    __slots__ = ("shot_index",)

    def __new__(cls, path: "str | Path", shot_index: int) -> "ShotRef":
        """Create a ref to frame *shot_index* of the stack at *path*."""
        # 3.11 parses the path in __new__; 3.12+ accepts-and-ignores args
        # there (parsing moved to __init__, handled below).
        self = super().__new__(cls, path)
        self.shot_index = int(shot_index)
        return self

    def __init__(self, path: "str | Path", shot_index: int) -> None:
        """Forward only the path to pathlib (3.12+ parses in __init__)."""
        try:
            super().__init__(path)  # type: ignore[call-arg]
        except TypeError:
            super().__init__()  # 3.11: object.__init__ — parsing already done

    def with_segments(self, *segments):  # pragma: no cover - 3.12+ cloning
        """Derive plain Paths (3.12+ clone hook) — the index dies with the ref."""
        return _PathBase(*segments)

    def __reduce__(self):
        """Pickle as (path, shot_index) — Path's own reduce drops the index."""
        return (type(self), (str(self), self.shot_index))

    def __repr__(self) -> str:  # noqa: D105 - trivial
        return f"ShotRef({str(self)!r}, shot_index={self.shot_index})"


def _timestamps(f: "h5py.File") -> np.ndarray:
    stamps = frame_stamps(f)
    if stamps is None:
        raise KeyError(
            f"{f.filename}: no acq_timestamp dataset or EPICS timestamp pair "
            f"under {ATTRIBUTES_GROUP}"
        )
    return stamps


def is_stack_file(path: Path) -> bool:
    """Return whether *path* is a readable frame stack.

    Dispatches on the layout's datasets — the frames and a per-frame stamp
    (GEECS or the EPICS pair) — never on the extension; a
    partially-written (un-finalized) stack still qualifies — its frames
    tail is valid.
    """
    if not path.is_file():
        return False
    try:
        with open_stack(path) as f:
            return FRAMES_DATASET in f and (
                timestamps_dataset(f) is not None or _has_epics_pair(f)
            )
    except OSError:
        return False


def find_stack_file(device_dir: Path) -> Path | None:
    """Locate the capture stack for the device folder *device_dir*.

    The plugin names the file after the device folder
    (``<device>/<device>.h5``). Returns ``None`` when absent or not a valid
    stack — per the contract, an absent stack means "not captured", never
    an error.
    """
    candidate = device_dir / f"{device_dir.name}.h5"
    if is_stack_file(candidate):
        return candidate
    return None


def read_stack_timestamps(path: Path, *, labview_epoch: bool = False) -> np.ndarray:
    """Return the stack's per-frame ``acq_timestamp`` array.

    Parameters
    ----------
    path : Path
        The stack file.
    labview_epoch : bool
        When true, convert from the stored Unix seconds to LabVIEW-epoch
        seconds (the convention of s-file columns and native filenames).
    """
    with open_stack(path) as f:
        ts = _timestamps(f)
    return ts + LABVIEW_EPOCH_OFFSET if labview_epoch else ts


def read_shot(ref: "ShotRef | Path", shot_index: int | None = None) -> np.ndarray:
    """Read one frame from a stack — a single chunk read.

    Accepts a :class:`ShotRef` (index carried on the ref) or a plain path
    plus an explicit *shot_index*.
    """
    if shot_index is None:
        # getattr: a path *derived* from a ShotRef (ref.parent / name) keeps
        # the type on 3.11 but has no index — refuse it cleanly.
        shot_index = getattr(ref, "shot_index", None)
        if shot_index is None:
            raise TypeError("read_shot needs a ShotRef or an explicit shot_index")
    with open_stack(ref) as f:
        return read_frame(f, shot_index)


def read_frame(stack: "h5py.File", shot_index: int) -> np.ndarray:
    """Read frame *shot_index* from an already-open stack — one chunk read.

    The read behind :func:`read_shot`, for a caller that holds one handle
    across many shots (a scan run reading every frame of one stack: each
    open is several protocol round trips over SMB, and one handle per run
    or per worker is the whole point of that caller). Bounds are checked
    here so both paths refuse an out-of-range index the same way.
    """
    frames = stack[FRAMES_DATASET]
    if not 0 <= shot_index < frames.shape[0]:
        raise IndexError(
            f"shot_index {shot_index} outside stack of {frames.shape[0]} "
            f"frames: {stack.filename}"
        )
    return np.asarray(frames[shot_index])


#: areaDetector's NDFileHDF5 records the frames' geometry as attributes of
#: :data:`FRAMES_DATASET`, one value per dimension in x, y order: the first
#: sensor pixel (the driver's MinX, MinY), the binning and the reversal.
DIM_OFFSET_ATTRIBUTE = "NDArrayDimOffset"
DIM_BINNING_ATTRIBUTE = "NDArrayDimBinning"
DIM_REVERSE_ATTRIBUTE = "NDArrayDimReverse"


def read_sensor_origin(path: "str | Path") -> tuple[int, int]:
    """The sensor (row, column) of the stack's frame pixel (0, 0).

    A native camera's stack records where its frames sit on the sensor
    (:data:`DIM_OFFSET_ATTRIBUTE`, x then y): a camera cropped to rows
    200-415 writes ``[0, 200]`` and this returns ``(200, 0)``. The writer
    records it once per stack, from the frames it opened the file with.

    A stack without the attribute (a writer that does not record it) is at
    ``(0, 0)``. A stack whose frames are binned or reversed is refused: its
    pixels are not the sensor's, so no offset places them. So is one whose
    geometry is not two-dimensional (an array or a scope stack).
    """
    with open_stack(path) as f:
        attrs = f[FRAMES_DATASET].attrs
        if DIM_OFFSET_ATTRIBUTE not in attrs:
            return 0, 0
        geometry = {
            name: np.atleast_1d(np.asarray(attrs[name])).astype(int).tolist()
            for name in (
                DIM_OFFSET_ATTRIBUTE,
                DIM_BINNING_ATTRIBUTE,
                DIM_REVERSE_ATTRIBUTE,
            )
            if name in attrs
        }
    if any(len(values) != 2 for values in geometry.values()):
        raise ValueError(f"{path}: the frames' geometry is not 2-D: {geometry}")
    if geometry.get(DIM_BINNING_ATTRIBUTE, [1, 1]) != [1, 1]:
        raise ValueError(
            f"{path}: the frames are binned {geometry[DIM_BINNING_ATTRIBUTE]} (x, y): "
            "their pixels are not the sensor's"
        )
    if geometry.get(DIM_REVERSE_ATTRIBUTE, [0, 0]) != [0, 0]:
        raise ValueError(
            f"{path}: the frames are reversed {geometry[DIM_REVERSE_ATTRIBUTE]} (x, y): "
            "their pixels are not the sensor's"
        )
    x, y = geometry[DIM_OFFSET_ATTRIBUTE]
    if x < 0 or y < 0:
        raise ValueError(f"{path}: a negative sensor offset {x, y} (x, y)")
    return y, x


#: What one frame of a stack holds.  The gateway serves images and arrays
#: through the same file plugin, so the stack layout alone does not say
#: which — ``(N, H, W)`` pixels, ``(N, M, 2)`` lineout rows and a two-channel
#: scope's ``(N, samples, 2)`` captures are all rank 3.  What does say is the
#: writer's own declaration: the gateway's plugin writes the waveform axis
#: attributes (:data:`~geecs_data_utils.io.arrays.WAVEFORM_ATTRIBUTE_SUFFIXES`)
#: for an array variable and never for an image one, and a native scope's
#: NDFileHDF5 writes the scope contract's time-axis attributes
#: (:data:`SCOPE_AXIS_ATTRIBUTES`), which no camera has.
StackContent = Literal["image", "lineout", "waveform", "scope"]

#: The attribute whose presence marks a stack as an array stack (any of the
#: three would do; the plugin writes them together).
_ARRAY_MARKER_SUFFIX = WAVEFORM_ATTRIBUTE_SUFFIXES[1]  # "wave_dx"

#: The scope contract's time-axis NDAttributes
#: (``geecs-epics/docs/scope-contract.md``, "Data"): seconds between samples and the
#: samples recorded before the trigger, ``t_i = (i - PreTriggerSamples) *
#: SampleInterval``.  Both together mark a stack as a native scope's — on
#: the frames dataset (the family layout writes the first capture's there)
#: or as per-capture datasets in the attributes group (every NDAttribute
#: lands there).  Never the device name.
SCOPE_SAMPLE_INTERVAL = "SampleInterval"
SCOPE_PRE_TRIGGER_SAMPLES = "PreTriggerSamples"
SCOPE_AXIS_ATTRIBUTES = (SCOPE_SAMPLE_INTERVAL, SCOPE_PRE_TRIGGER_SAMPLES)


def declares_scope_axis(f: "h5py.File") -> bool:
    """Whether the open stack carries the scope contract's time-axis attributes.

    Both of :data:`SCOPE_AXIS_ATTRIBUTES`, either as attributes of the
    frames dataset or as datasets in the attributes group.
    """
    frames = f.get(FRAMES_DATASET)
    if frames is not None and all(a in frames.attrs for a in SCOPE_AXIS_ATTRIBUTES):
        return True
    group = f.get(ATTRIBUTES_GROUP)
    return group is not None and all(a in group for a in SCOPE_AXIS_ATTRIBUTES)


def _content_kind(f: "h5py.File") -> StackContent:
    """:func:`stack_content_kind` against an already-open stack."""
    group = f.get(ATTRIBUTES_GROUP)
    if group is None or not any(
        key.endswith(f"-{_ARRAY_MARKER_SUFFIX}") for key in group
    ):
        if not declares_scope_axis(f):
            return "image"
        shape = f[FRAMES_DATASET].shape
        if len(shape) in (2, 3):
            return "scope"
        raise ValueError(
            f"{f.filename}: scope stack of frame shape {shape[1:]} is neither "
            "(samples, channels) nor (samples,)"
        )
    shape = f[FRAMES_DATASET].shape
    if len(shape) == 2:
        return "waveform"
    if len(shape) == 3 and shape[2] == 2:
        return "lineout"
    raise ValueError(
        f"{f.filename}: array stack of frame shape {shape[1:]} is neither a "
        "waveform (n,) nor a lineout (n, 2)"
    )


def stack_content_kind(stack: "str | Path | h5py.File") -> StackContent:
    """What one frame of *stack* (a path, or an already-open stack) holds.

    ``"image"`` for a camera stack, ``"waveform"`` for a stack of 1-D
    arrays (a scope trace through the PVA gateway: values only, its axis
    in the per-frame ``wave_*`` attributes), ``"lineout"`` for a stack of
    ``(n, 2)`` rows (a spectrum: its axis in column 0) and ``"scope"``
    for a native EPICS scope's stack (``(samples, channels)`` volts per
    capture, its time axis in the scope contract's
    :data:`SCOPE_AXIS_ATTRIBUTES`; :mod:`geecs_data_utils.io.scope_stack`).

    The distinction is the renderer's and the reader's: an image is
    pixels, an array is x-vs-y, and an ``(n, 2)`` lineout or a
    two-channel capture drawn as pixels is a two-pixel-wide strip.  Use
    :func:`~geecs_data_utils.io.array1d.read_1d_data` with
    :attr:`~geecs_data_utils.io.array1d.Data1DType.PVA_STACK` to read one
    shot of an array or scope stack as x-vs-y (a scope's channel is
    ``trace_index``, A = 0).

    Raises
    ------
    ValueError
        The stack declares itself an array stack but its frames are
        neither ``(n,)`` nor ``(n, 2)``, or a scope stack whose frames
        are neither ``(samples, channels)`` nor ``(samples,)``.
    """
    if isinstance(stack, h5py.File):
        return _content_kind(stack)
    with open_stack(stack) as f:
        return _content_kind(f)


def stack_frame_index_map(
    stamps: np.ndarray,
) -> "dict[int, int]":
    """Millisecond-key → frame-index map over a stack's timestamp array.

    THE stack side of the canonical-millisecond join, shared by its
    consumers (ScanAnalysis's per-shot mapper, the data portal's gallery;
    the capture-diff audit's bulk reconciliation deliberately keeps its
    own equivalent map build for now): **keep-first on duplicate
    millisecond keys**
    — the deterministic contract (the file plugin dedupes identical timestamps
    upstream; two consumers resolving duplicates differently would serve
    different frames for the same shot).

    Parameters
    ----------
    stamps : numpy.ndarray
        The per-frame timestamp array from :func:`read_stack_timestamps`
        (in whichever epoch the row-side keys use — LabVIEW for event
        rows/s-files).

    Returns
    -------
    dict of int to int
        ``timestamp_key(ts) → frame index``, keep-first.
    """
    from geecs_data_utils.native_files import timestamp_key

    keys: dict[int, int] = {}
    for index, ts in enumerate(stamps):
        keys.setdefault(timestamp_key(float(ts)), index)
    return keys


def frame_index_for_timestamp(
    index_map: "Mapping[int, _T]", acq_timestamp: float
) -> "_T | None":
    """Resolve one row timestamp against a millisecond-key map — exact keys only.

    Generic over the map's value type so listing-based maps (key → file
    path) share the same probe as stack index maps (key → frame index).

    Probes :func:`~geecs_data_utils.native_files.timestamp_key_candidates`
    (``%.3f`` rounding canonicalisation, never a tolerance window) in
    order; ``None`` means the shot has no frame — the caller must refuse,
    never fall back to a neighbouring frame.

    Parameters
    ----------
    index_map : Mapping of int to T
        From :func:`stack_frame_index_map` (or any keep-first
        millisecond-key map over the same epoch).
    acq_timestamp : float
        The event row's device ``acq_timestamp`` (same epoch as the map).

    Returns
    -------
    T or None
        The mapped value, or ``None`` when no candidate key matches.
    """
    from geecs_data_utils.native_files import timestamp_key, timestamp_key_candidates

    for key in timestamp_key_candidates(timestamp_key(acq_timestamp)):
        index = index_map.get(key)
        if index is not None:
            return index
    return None


def read_shot_for_acq_timestamp(
    path: Path, acq_timestamp: float, *, labview_epoch: bool = True
) -> "tuple[int, np.ndarray] | None":
    """Join one row timestamp to its frame and read it — one file open.

    The single-shot composition of :func:`read_stack_timestamps` +
    :func:`stack_frame_index_map` + :func:`frame_index_for_timestamp` +
    :func:`read_shot`, folded into one ``h5py.File`` open (each open is
    several protocol round trips over SMB — the gallery's hot path).

    Parameters
    ----------
    path : Path
        The stack file.
    acq_timestamp : float
        The event row's device ``acq_timestamp`` double.
    labview_epoch : bool
        When true (the event-row/s-file convention), convert the stored
        Unix-epoch stack timestamps before keying.

    Returns
    -------
    tuple of (int, numpy.ndarray) or None
        ``(frame_index, frame)``, or ``None`` when the shot has no frame
        (the caller must refuse — never serve a neighbour).
    """
    with open_stack(path) as f:
        index = _joined_index(f, acq_timestamp, labview_epoch)
        if index is None:
            return None
        return index, np.asarray(f[FRAMES_DATASET][index])


def _joined_index(
    f: "h5py.File", acq_timestamp: float, labview_epoch: bool
) -> "int | None":
    """The join itself, against an open stack — ONE copy for both callers."""
    stamps = _timestamps(f)
    if labview_epoch:
        stamps = stamps + LABVIEW_EPOCH_OFFSET
    return frame_index_for_timestamp(stack_frame_index_map(stamps), acq_timestamp)


def frame_index_for_acq_timestamp(
    path: Path, acq_timestamp: float, *, labview_epoch: bool = True
) -> "int | None":
    """:func:`read_shot_for_acq_timestamp` without reading the frame.

    The same join (one open, the same arithmetic — both go through
    ``_joined_index``), for a caller that wants to address the frame
    rather than receive it: the array readers take a
    :class:`ShotRef`, so handing them an index costs nothing while
    reading the frame here would read it twice.

    Returns
    -------
    int or None
        The frame index, or ``None`` when the shot has no frame (the
        caller must refuse — never serve a neighbour).
    """
    with open_stack(path) as f:
        return _joined_index(f, acq_timestamp, labview_epoch)
