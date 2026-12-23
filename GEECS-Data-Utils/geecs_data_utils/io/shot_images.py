"""(scan folder, device, shot) → that shot's pixels, one shot at a time.

The join over the two image stores, as a ladder of tiers a device sits on:
a device's shot is read from the PVA gateway file plugin's HDF5 capture
stack when one exists (``stack``, :mod:`geecs_data_utils.io.scan_stack`,
joined by ``acq_timestamp``), else from its native per-shot file
(``native``, the GEECS filename convention via
:meth:`~geecs_data_utils.scan_paths.ScanPaths.build_asset_path` and
:mod:`geecs_data_utils.native_files` — never re-derived here), while
vendor-SDK formats (``vendor``, e.g. HASO ``.himg``) and non-image native
files (``unrenderable``, e.g. ``.tdms``) are reported as a path instead of
read. :func:`device_kind` is that ladder; every loader dispatches on it.

Not every stack is pixels: the same file plugin captures a device's ARRAY
variables (scope traces, spectra) through the same layout, so ``stack``
covers both. :func:`stack_content` says which a device's stack holds, and
:func:`load_shot_trace` reads one shot of an array stack as x-vs-y. A viewer
checks :func:`stack_content` before rendering pixels, or it draws a
``(16384, 2)`` lineout as a two-pixel-wide image.

The event row decides which file is the shot's: :func:`row_acq_timestamp`
reads the device's ``acq_timestamp`` (and its ``valid`` flag) from a scan's
table, :func:`row_file_shot` the shot number in its ``ScanNNN_<device>_SSS``
file names. A device that missed the shot is refused — **a missing shot
never shows a neighbour's image**. A derived folder's capture stack
(``<device>-<suffix>``) joins on the stamps of the device it is named after
(:func:`stack_parent_device`); a derived folder of per-shot files does not.
An analysis output's stack joins on its source camera's stamps, or not at all.

Lazy per shot: nothing here lists or reads a whole scan's images; a caller
holding a :class:`ShotPixelCache` can keep a completed scan's pixels.

Strictly read-only: nothing on the scans path is ever created (the repo's
scan-folder invariant). Every lookup validates the device name against the
scan folder's real subfolders, so a device name from a URL can never
traverse outside it.

Moved from the Data Portal's ``resources.py`` so every viewer resolves a
shot the same way.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Protocol, Sequence

import numpy as np

from geecs_data_utils import tiled_schema
from geecs_data_utils.io import analysis_outputs
from geecs_data_utils.io.display_png import to_display_png
from geecs_data_utils.io.array1d import (
    Data1DConfig,
    Data1DResult,
    Data1DType,
    read_1d_data,
)
from geecs_data_utils.io.images import (
    DISPLAYABLE_IMAGE_EXTS,
    average_frames,
    read_imaq_image,
)
from geecs_data_utils.io.scan_stack import (
    ShotRef,
    find_stack_file,
    frame_index_for_acq_timestamp,
    frame_index_for_timestamp,
    read_shot,
    read_shot_for_acq_timestamp,
    stack_content_kind,
)
from geecs_data_utils.native_files import (
    filename_timestamp_regex,
    probe_native_file,
)
from geecs_data_utils.scan_paths import (
    VENDOR_ONLY_EXTS,
    ScanPaths,
    infer_device_dir_ext,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

#: Subfolders of a scan folder that are never devices.
_NON_DEVICE_DIRS = {"analysis_status"}


@dataclass(frozen=True)
class ShotArray:
    """One resolved shot's raw pixels, or a tiered refusal.

    Consumers that combine shots (per-bin averaging) work on arrays and
    render once; :func:`load_shot_image` is the render-one-shot wrapper.
    """

    kind: str  # "stack" | "native" | "vendor" | "unrenderable" | "missing"
    array: Optional[np.ndarray] = None
    path: Optional[Path] = None
    reason: str = ""
    #: False when the resolution depended on a directory listing (the
    #: ordinal native fallback) — an SMB visibility blip can shift that
    #: join — or when the file is an analysis output, which a re-run of
    #: the analysis rewrites after the scan completed. Either way the
    #: result is never long-cached, by a browser or a data cache.
    cacheable: bool = True


@dataclass(frozen=True)
class ShotImage:
    """One resolved shot rendered to PNG bytes, or a tiered refusal."""

    kind: str  # "stack" | "native" | "vendor" | "unrenderable" | "missing"
    png: Optional[bytes] = None
    path: Optional[Path] = None
    reason: str = ""
    #: Same contract as :attr:`ShotArray.cacheable`.
    cacheable: bool = True


class DeviceKind(NamedTuple):
    """One device's tier, resolved by :func:`device_kind`."""

    kind: str  # "stack" | "native" | "vendor" | "unrenderable" | "missing"
    path: Optional[Path] = None
    ext: Optional[str] = None
    reason: str = ""


class ShotPixelCache(Protocol):
    """A per-``(scan, device)`` pixel cache :func:`load_shot_array` can ride.

    Pass one ONLY for completed scans — their data is immutable. The Data
    Portal's ``ShotDataCache`` is the one implementation.
    """

    def stack_entry(self, key: tuple[str, str]) -> Optional[tuple[dict, np.ndarray]]:
        """The cached ``(index_map, frames)`` for *key*, or ``None``."""

    def stack_frames(
        self, key: tuple[str, str], stack_path: Path
    ) -> Optional[tuple[dict, np.ndarray]]:
        """Load and keep the stack's ``(index_map, frames)``; ``None`` = not admitted."""

    def native_shot(self, key: tuple[str, str], shot: int) -> Optional[np.ndarray]:
        """A cached decoded native shot, or ``None``."""

    def store_native_shot(
        self, key: tuple[str, str], shot: int, array: np.ndarray
    ) -> bool:
        """Keep one decoded native shot."""


def image_devices(scan_folder: Path) -> list[str]:
    """Device subfolders of *scan_folder* (read-only listing, sorted).

    Parameters
    ----------
    scan_folder : Path
        An existing ``scans/ScanNNN`` folder.

    Returns
    -------
    list of str
        Subdirectory names that can hold per-shot device files; empty when
        the folder cannot be listed.
    """
    try:
        return sorted(
            entry.name
            for entry in scan_folder.iterdir()
            if entry.is_dir() and entry.name not in _NON_DEVICE_DIRS
        )
    except OSError as exc:
        logger.warning("cannot list %s: %s", scan_folder, exc)
        return []


def device_kind(
    scan_folder: Path, device: str, devices: Optional[list[str]] = None
) -> DeviceKind:
    """THE tier ladder — one probe, no pixel reads, shared by every caller.

    :func:`load_shot_array` dispatches on this same probe, so a viewer's
    device badge and its image can never disagree about a device's tier.
    Tier vocabulary comes from the shared taxonomy
    (``scan_paths.VENDOR_ONLY_EXTS`` / ``io.images.DISPLAYABLE_IMAGE_EXTS``).

    Parameters
    ----------
    scan_folder : Path
        The scan's existing folder.
    device : str
        A device subfolder name (validated against the folder — the
        path-traversal guard).
    devices : list of str, optional
        An already-computed :func:`image_devices` listing, to spare a
        second directory scan.

    Returns
    -------
    DeviceKind
        ``("stack", stack_path)`` when a capture stack exists,
        ``("vendor", device_dir, ext)`` for vendor-SDK formats,
        ``("unrenderable", device_dir, ext)`` for non-image native formats,
        ``("native", device_dir, ext)`` otherwise; ``("missing", …)`` for
        an unknown device.

    An analysis output's name (``analysis:<folder>[/<series>]``,
    :mod:`~geecs_data_utils.io.analysis_outputs`) is its series: ``stack``
    for a capture stack, else its per-shot files, ``native`` for images and
    ``unrenderable`` (with the extension) for anything else, such as text
    traces.
    """
    if analysis_outputs.is_output_name(device):
        return _output_kind(scan_folder, device)
    if device not in (devices if devices is not None else image_devices(scan_folder)):
        return DeviceKind("missing", reason="unknown device")
    device_dir = scan_folder / device
    stack = find_stack_file(device_dir)
    if stack is not None:
        return DeviceKind("stack", stack)
    # Module-level inference — no ScanPaths construction, so a vendor
    # device classifies correctly even inside a non-canonical dev/scratch
    # scan folder (layout validation belongs to the native path builder).
    ext = infer_device_dir_ext(device_dir)
    if ext in VENDOR_ONLY_EXTS:
        return DeviceKind("vendor", device_dir, ext)
    if ext not in DISPLAYABLE_IMAGE_EXTS:
        return DeviceKind("unrenderable", device_dir, ext)
    return DeviceKind("native", device_dir, ext)


#: Why a shot of an analysis output's stack is refused when nothing joins it.
NO_SOURCE_STAMP = (
    "the scan's table has no timestamp of this analysis stack's source camera "
    "for this shot"
)

#: Seconds an analysis output's resolved series is reused: one tile's shots
#: share one resolution, not two folder listings per shot on the share.
OUTPUT_SERIES_TTL_S = 2.0
_OUTPUT_SERIES_KEPT = 256
_output_series: dict[
    tuple[str, str], tuple[float, Optional[analysis_outputs.OutputSeries]]
] = {}
_output_series_lock = threading.Lock()


def _resolved_output(
    scan_folder: Path, name: str
) -> Optional[analysis_outputs.OutputSeries]:
    """:func:`analysis_outputs.resolve_output`, reused for :data:`OUTPUT_SERIES_TTL_S`.

    A tile reads every shot of a bin within moments, and each shot would
    otherwise list the scan's analysis folder and the output folder again
    (tens of seconds cold over SMB). Kept briefly only, so a series an
    analysis run is still writing shows its new shots on the next tile.
    """
    key = (str(scan_folder), name)
    now = time.monotonic()
    with _output_series_lock:
        held = _output_series.get(key)
        if held is not None and now - held[0] <= OUTPUT_SERIES_TTL_S:
            return held[1]
    series = analysis_outputs.resolve_output(scan_folder, name)
    with _output_series_lock:
        if len(_output_series) >= _OUTPUT_SERIES_KEPT:
            _output_series.clear()
        # Stamped when the resolution ends: a slow (cold SMB) one is reused too.
        _output_series[key] = (time.monotonic(), series)
    return series


def _output_kind(scan_folder: Path, name: str) -> DeviceKind:
    """:func:`device_kind` for an analysis output's series."""
    series = _resolved_output(scan_folder, name)
    if series is None:
        return DeviceKind("missing", reason="no such analysis output in this scan")
    if series.stack is not None:
        return DeviceKind("stack", series.stack)
    if series.ext in DISPLAYABLE_IMAGE_EXTS:
        return DeviceKind("native", series.folder, series.ext)
    return DeviceKind("unrenderable", series.folder, series.ext)


def stack_parent_device(
    scan_folder: Optional[Path], device: str, known: Callable[[str], bool]
) -> Optional[str]:
    """The device whose row stamps a derived capture stack joins on, or ``None``.

    A derived folder (``<device>-<suffix>``, e.g. a scope's
    ``-scopeTrace.Channel1`` or a camera's ``-interpSpec``) has no
    ``acq_timestamp`` column of its own, but its stack's frame stamps are
    its parent device's, so the parent's column joins it exactly
    (:func:`~geecs_data_utils.tiled_schema.derived_folder_parent`: the
    folder's own column always wins, the longest matching prefix next).

    Stacks only.  A derived folder of per-shot files (``-interp``,
    ``-Spatial``, ``-Temporal``) answers ``None`` and keeps the order
    fallback: its file names have not been checked against the parent's
    stamps, and a join there would refuse frames that display today.

    An analysis output's stack answers with its source camera
    (``OutputSeries.source``), or that folder's own parent by the same rule.

    Parameters
    ----------
    scan_folder : Path or None
        The scan's existing folder (read-only: one stack probe, and only
        for a folder whose prefix names a known device).
    device : str
        The device folder name.
    known : callable
        ``known(name) -> bool``: whether a name is a device with stamps to
        join on — ``tiled_schema.has_acq_timestamp(columns)`` for a scan
        table, a shot table's ``covers`` for its records.

    Returns
    -------
    str or None
        The parent's name; ``None`` without a folder, for a folder that is
        itself known, with no such parent, or with no capture stack.
    """
    if scan_folder is None:
        return None
    if analysis_outputs.is_output_name(device):
        series = _resolved_output(scan_folder, device)
        if series is None or series.stack is None:
            return None
        if known(series.source):
            return series.source
        return tiled_schema.derived_folder_parent(series.source, known)
    if Path(device).name != device:
        return None  # not a device folder of the scan
    parent = tiled_schema.derived_folder_parent(device, known)
    if parent is None or find_stack_file(scan_folder / device) is None:
        return None
    return parent


def row_acq_timestamp(
    frame: Optional[pd.DataFrame],
    device: str,
    shot: int,
    scan_folder: Optional[Path] = None,
) -> tuple[Optional[float], bool]:
    """The scan table's ``acq_timestamp`` for *device* at 1-based *shot*.

    Column matching goes through
    :func:`~geecs_data_utils.tiled_schema.device_acq_timestamp_column` and
    :func:`~geecs_data_utils.tiled_schema.device_valid_column`. A derived
    folder with a capture stack and no column of its own reads the column
    and the ``valid`` companion of the device it is named after
    (:func:`stack_parent_device`, which needs *scan_folder*); a derived
    folder of per-shot files has no column, as before.

    Parameters
    ----------
    frame : pandas.DataFrame or None
        The scan's per-shot table (event rows or s-file), one row per shot.
    device : str
        The device name.
    shot : int
        1-based shot number (the row).
    scan_folder : Path, optional
        The scan's existing folder. Without it a derived folder is never
        joined on its parent.

    Returns
    -------
    tuple of (float or None, bool)
        ``(value, column_present)``. No column (or no such row) →
        ``(None, False)``, and a loader may fall back to file order; so
        does a column that is 0.0 on every row
        (:func:`~geecs_data_utils.tiled_schema.carries_stamps`).
        Column present but the row invalid (NaN or non-positive: the
        device missed this shot; or its ``valid`` companion false: the
        frame belongs to a different physical shot) → ``(None, True)`` —
        the caller must refuse rather than show a neighbouring shot.
    """
    if frame is None or shot < 1 or shot > len(frame):
        return (None, False)
    columns = [str(c) for c in frame.columns]
    column = tiled_schema.device_acq_timestamp_column(columns, device)
    if column is None:
        parent = stack_parent_device(
            scan_folder, device, tiled_schema.has_acq_timestamp(columns)
        )
        if parent is None:
            return (None, False)
        device = parent
        column = tiled_schema.device_acq_timestamp_column(columns, device)
    valid = tiled_schema.device_valid_column(columns, device)
    if valid is not None:
        try:
            if not bool(frame[valid].iloc[shot - 1]):
                return (None, True)
        except (TypeError, ValueError):  # pd.NA: unknown, not false
            pass
    if column is None or not tiled_schema.carries_stamps(frame[column]):
        return (None, False)  # 0.0 on every row: the files map by number
    try:
        value = float(frame[column].iloc[shot - 1])
    except (TypeError, ValueError):
        return (None, True)
    if not tiled_schema.is_stamp(value):
        return (None, True)
    return (value, True)


def row_file_shot(frame: Optional[pd.DataFrame], shot: int) -> Optional[int]:
    """The number in the row's shot-numbered file names, when it is not *shot*.

    A scan-mode run's devices save ``ScanNNN_<device>_SSS`` under the shot
    the run announced (:func:`~geecs_data_utils.tiled_schema.announced_shots`),
    which is not always the row index.

    Parameters
    ----------
    frame : pandas.DataFrame or None
        The scan's per-shot table.
    shot : int
        1-based shot number (the row).

    Returns
    -------
    int or None
        ``None`` for every run that announces no shot numbers (then the
        file number is *shot*). A scan-mode row without a usable value
        gives ``0``, a number no file carries, so the native tier misses
        rather than serving the row index's file.
    """
    if frame is None or shot < 1 or shot > len(frame):
        return None
    numbers = tiled_schema.announced_shots(frame)
    if numbers is None:
        return None
    number = numbers.iloc[shot - 1]
    return 0 if number != number else int(number)


def _ordinal_native_file(device_dir: Path, ext: str, shot: int) -> Optional[Path]:
    """No-metadata fallback: the *shot*-th timestamp-named file in order.

    Only used when the scan table offers no ``acq_timestamp`` for the
    device — ordinal order can misalign on free-run orphan frames, which is
    why the timestamp join is always preferred.
    """
    pattern = filename_timestamp_regex(f".{ext}")
    stamped = []
    try:
        entries = list(device_dir.iterdir())
    except OSError:
        return None
    for entry in entries:
        match = pattern.search(entry.name)
        if match:
            stamped.append((float(match.group("ts")), entry))
    stamped.sort(key=lambda pair: pair[0])
    if len(stamped) >= shot:
        return stamped[shot - 1][1]
    return None


def _stack_shot_from_memory(
    index_map: dict, frames, shot: int, acq_timestamp: Optional[float], path=None
) -> ShotArray:
    """Resolve one shot's pixels from cached stack data (no filesystem access)."""
    if acq_timestamp is not None:
        index = frame_index_for_timestamp(index_map, acq_timestamp)
        if index is None:
            return ShotArray(
                kind="missing", path=path, reason="no stack frame for this shot"
            )
    else:
        index = shot - 1
        if not 0 <= index < len(frames):
            return ShotArray(
                kind="missing",
                path=path,
                reason=f"stack: shot {shot} outside {len(frames)} frames",
            )
    return ShotArray(kind="stack", array=frames[index], path=path)


def load_shot_array(  # noqa: C901, PLR0912
    scan_folder: Path,
    device: str,
    shot: int,
    acq_timestamp: Optional[float] = None,
    data_cache: Optional[ShotPixelCache] = None,
    cache_key: Optional[tuple[str, str]] = None,
    file_shot: Optional[int] = None,
) -> ShotArray:
    """Resolve one device shot's pixel array from an existing scan folder.

    Parameters
    ----------
    scan_folder : Path
        The scan's existing ``scans/ScanNNN`` folder.
    device : str
        Device subfolder name; must be one of :func:`image_devices`
        (path-traversal guard).
    shot : int
        1-based shot number (the GEECS filename convention; stack frame
        index is ``shot - 1`` without a timestamp).
    acq_timestamp : float, optional
        The row's device ``acq_timestamp`` (:func:`row_acq_timestamp`; the
        LabVIEW-epoch double native filenames render). Joins stacks and
        timestamp-named files exactly; without it those fall back to
        ordinal order (orphan between-step frames can shift that join),
        except an analysis output's stack, which is refused.
    data_cache : ShotPixelCache, optional
        A per-``(scan, device)`` pixel cache. Pass ONLY for completed scans.
        Never used for an analysis output, which a re-run replaces.
    cache_key : tuple of (str, str), optional
        The cache key; required with *data_cache*.
    file_shot : int, optional
        The number in the shot's ``ScanNNN_<device>_SSS`` file name when it
        is not *shot* (:func:`row_file_shot`). ``None`` means *shot*.

    Returns
    -------
    ShotArray
        The decoded pixels, or the tiered refusal (vendor path / missing
        reason).
    """
    output = analysis_outputs.is_output_name(device)
    caching = data_cache is not None and cache_key is not None and not output
    if caching and shot >= 1:
        # Fast paths: a cached entry was created after full validation,
        # so a hit serves with zero filesystem access.
        stack_hit = data_cache.stack_entry(cache_key)
        if stack_hit is not None:
            return _stack_shot_from_memory(*stack_hit, shot, acq_timestamp)
        cached = data_cache.native_shot(cache_key, shot)
        if cached is not None:
            return ShotArray(kind="native", array=cached)

    kind = device_kind(scan_folder, device)
    if kind.kind == "missing":
        return ShotArray(kind="missing", reason=kind.reason or "unknown device")
    if shot < 1:
        return ShotArray(kind="missing", reason="bad shot")

    if kind.kind == "stack":
        stack = kind.path
        if output and acq_timestamp is None:
            # It lacks the shots its analysis failed on: position says nothing.
            return ShotArray(kind="missing", path=stack, reason=NO_SOURCE_STAMP)
        try:
            if caching:
                # Eager within-scan load: the whole frames array in one
                # open; navigation never reopens. None = not admissible
                # (un-finalized tail-race window, or over the per-entry
                # cap) — serve per shot from disk.
                admitted = data_cache.stack_frames(cache_key, stack)
                if admitted is not None:
                    index_map, frames = admitted
                    return _stack_shot_from_memory(
                        index_map, frames, shot, acq_timestamp, path=stack
                    )
            if acq_timestamp is not None:
                # The canonical-millisecond join, ONE file open — the
                # shared keep-first contract lives in io.scan_stack: the
                # stack stores Unix epoch, the row the device's
                # LabVIEW-epoch double, converted inside the helper.
                joined = read_shot_for_acq_timestamp(stack, acq_timestamp)
                if joined is None:
                    return ShotArray(
                        kind="missing",
                        path=stack,
                        reason="no stack frame for this shot",
                    )
                _, frame = joined
            else:
                frame = read_shot(stack, shot - 1)
            return ShotArray(
                kind="stack", array=frame, path=stack, cacheable=not output
            )
        # KeyError/TypeError: a malformed-but-schema-valid stack (missing
        # or mistyped /acq_timestamp) — a refusal, never a crash.
        except (IndexError, KeyError, OSError, TypeError, ValueError) as exc:
            return ShotArray(kind="missing", path=stack, reason=f"stack: {exc}")

    if kind.kind == "vendor":
        return ShotArray(kind="vendor", path=kind.path, reason="vendor SDK format")
    if kind.kind == "unrenderable":
        return ShotArray(
            kind="unrenderable",
            path=kind.path,
            reason=f"no renderer for .{kind.ext}",
        )

    native, cacheable, reason = native_shot_file(
        scan_folder, device, kind.ext or "png", shot, acq_timestamp, file_shot
    )
    if reason:
        return ShotArray(kind="missing", path=native, reason=reason)
    try:
        array = read_imaq_image(native)
        if caching and cacheable:
            # Never cache an ordinal (listing-order) resolution.
            data_cache.store_native_shot(cache_key, shot, array)
        return ShotArray(
            kind="native",
            array=array,
            path=native,
            cacheable=cacheable,
        )
    except Exception as exc:  # noqa: BLE001 — a corrupt file is a refusal
        return ShotArray(kind="missing", path=native, reason=f"read failed: {exc}")


def native_shot_file(
    scan_folder: Path,
    device: str,
    ext: str,
    shot: int,
    acq_timestamp: Optional[float] = None,
    file_shot: Optional[int] = None,
) -> tuple[Optional[Path], bool, str]:
    """The native file holding one device shot: ``(path, cacheable, reason)``.

    The legacy ``ScanNNN_<device>_SSS.<ext>`` name first, then the exact
    timestamp probe (with *acq_timestamp*), else the listing-order file
    (never long-cached: ``cacheable`` is ``False``). A shot with no file
    has a *reason* (and, when known, the path looked for); a missing shot
    reads as missing, never as a neighbouring shot's file. Shared by the
    image and trace ladders (:func:`load_shot_array`,
    ``io.shot_traces.load_row_trace``).

    An analysis output's shot is its series' file of that number, exactly:
    no timestamp probe and no listing order.
    """
    if analysis_outputs.is_output_name(device):
        return _output_shot_file(scan_folder, device, shot, file_shot)
    device_dir = scan_folder / device
    try:
        native = ScanPaths(folder=scan_folder).build_asset_path(
            shot=shot if file_shot is None else file_shot, device=device, ext=ext
        )
    except ValueError as exc:
        # A folder that exists but fails the canonical-layout validation
        # (dev/scratch runs, or a share blip between probes) — degrade.
        return scan_folder, False, f"layout: {exc}"
    if native.is_file():
        return native, True, ""
    if acq_timestamp is not None:
        # Exact stat probe from the shared naming contract — direct
        # stats bypass stale SMB listing caches.
        chosen = probe_native_file(device_dir, device, f".{ext}", acq_timestamp)
        cacheable = True
    else:
        chosen = _ordinal_native_file(device_dir, ext, shot)
        cacheable = False  # listing-order join: never long-cache
    if chosen is None:
        return native, False, "file not found"
    return chosen, cacheable, ""


def output_shot_file(
    scan_folder: Path, name: str, shot: int, file_shot: Optional[int] = None
) -> Optional[Path]:
    """The file row *shot* of the analysis output *name* reads (it may not exist).

    Its series' file numbered *file_shot* (:func:`row_file_shot`; ``None``
    means *shot*). ``None`` when the scan has no such output. The series'
    resolution is reused for :data:`OUTPUT_SERIES_TTL_S`, so a caller
    asking for many rows lists the folders once.
    """
    series = _resolved_output(scan_folder, name)
    if series is None:
        return None
    return series.shot_file(shot if file_shot is None else file_shot)


def _output_shot_file(
    scan_folder: Path, name: str, shot: int, file_shot: Optional[int]
) -> tuple[Optional[Path], bool, str]:
    """:func:`native_shot_file` for an analysis output's series.

    Never ``cacheable``: a scan's own files are fixed once it completes,
    but an analysis output is rewritten in place whenever its analysis
    runs again.
    """
    path = output_shot_file(scan_folder, name, shot, file_shot)
    if path is None:
        return None, False, "no such analysis output in this scan"
    if path.is_file():
        return path, False, ""
    return path, False, "file not found"


def load_shot_image(
    scan_folder: Path,
    device: str,
    shot: int,
    acq_timestamp: Optional[float] = None,
    data_cache: Optional[ShotPixelCache] = None,
    cache_key: Optional[tuple[str, str]] = None,
    cmap: Optional[str] = None,
    plo: Optional[float] = None,
    phi: Optional[float] = None,
    file_shot: Optional[int] = None,
) -> ShotImage:
    """Resolve and render one device shot — :func:`load_shot_array` + PNG.

    Same parameters and tier ladder as :func:`load_shot_array`; this
    wrapper only adds the display rendering (``cmap``/``plo``/``phi`` per
    :func:`~geecs_data_utils.io.display_png.to_display_png`), so one-shot
    serving and per-bin averaging share one resolution path.
    """
    resolved = load_shot_array(
        scan_folder,
        device,
        shot,
        acq_timestamp=acq_timestamp,
        data_cache=data_cache,
        cache_key=cache_key,
        file_shot=file_shot,
    )
    png = None
    if resolved.array is not None:
        try:
            png = to_display_png(resolved.array, cmap=cmap, plo=plo, phi=phi)
        except Exception as exc:  # noqa: BLE001 — an odd shape is a refusal
            # A readable-but-unrenderable array (e.g. a stacked .npy or an
            # odd-shaped h5 in a dev/scratch folder) degrades to missing,
            # same as a corrupt file.
            return ShotImage(
                kind="missing",
                path=resolved.path,
                reason=f"render failed: {exc}",
                cacheable=resolved.cacheable,
            )
    return ShotImage(
        kind=resolved.kind,
        png=png,
        path=resolved.path,
        reason=resolved.reason,
        cacheable=resolved.cacheable,
    )


def load_row_array(
    scan_folder: Path,
    frame: Optional[pd.DataFrame],
    device: str,
    row: int,
    *,
    file_frame: Optional[pd.DataFrame] = None,
    data_cache: Optional[ShotPixelCache] = None,
    cache_key: Optional[tuple[str, str]] = None,
) -> ShotArray:
    """One row of the scan's table as *device*'s pixels, or the refusal.

    The row decides the file: its ``acq_timestamp`` (:func:`row_acq_timestamp`)
    and its announced shot (:func:`row_file_shot`). A row past the table
    is refused (an ordinal join there would serve an orphan frame), and so
    is a row that says the device missed the shot: **never a neighbour's
    image**.

    Parameters
    ----------
    scan_folder : Path
        The scan's existing ``scans/ScanNNN`` folder.
    frame : pandas.DataFrame or None
        The scan's WHOLE per-shot table (event rows, or the s-file), one
        row per shot in shot order: *row* is a position in it, and with no
        timestamp or announced shot it is also the shot number in the file
        name. Never a filtered frame, whose positions name other shots
        (filter with ``data.binning.bin_rows``'s ``mask``). ``None`` (no
        table) loads *row* by its number alone.
    device : str
        The device folder.
    row : int
        1-based row.
    file_frame : pandas.DataFrame, optional
        The table to read the announced shot from, when it is not *frame*
        (a run whose event table lacks it reads the s-file).
    data_cache, cache_key : optional
        As :func:`load_shot_array`.

    Returns
    -------
    ShotArray
    """
    if frame is not None and not 1 <= row <= len(frame):
        return ShotArray(kind="missing", reason=f"no shot {row} in this scan")
    stamp, present = row_acq_timestamp(frame, device, row, scan_folder)
    if present and stamp is None:
        return ShotArray(kind="missing", reason="the device missed this shot")
    return load_shot_array(
        scan_folder,
        device,
        row,
        acq_timestamp=stamp,
        data_cache=data_cache,
        cache_key=cache_key,
        file_shot=row_file_shot(frame if file_frame is None else file_frame, row),
    )


def average_rows(
    scan_folder: Path,
    frame: Optional[pd.DataFrame],
    device: str,
    rows: Sequence[int],
    prepare: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    **load: object,
) -> ShotArray:
    """*device*'s pixels over *rows*: one row's image, or their average.

    Rows with no image (the device missed the shot, the file is missing or
    unreadable) are left out of the average; ``average_frames`` takes the
    rest. A device-level refusal (a vendor format, a non-image file) is the
    same for every row and is returned at once.

    Parameters
    ----------
    scan_folder, frame, device
        As :func:`load_row_array`.
    rows : sequence of int
        1-based rows, e.g. a bin's (``data.binning.bin_rows``).
    prepare : callable, optional
        Applied to each row's image before the average (e.g.
        ``data.image_prep.ImagePrep.apply``: hits out, centred on the
        beam), so each shot is cleaned and centred on its own.
    **load
        Passed to :func:`load_row_array` (``file_frame``, ``data_cache``,
        ``cache_key``).

    Returns
    -------
    ShotArray
        The image (a float average for several rows), or the refusal, its
        reason the last row's. ``cacheable`` only when every row's was.
    """
    return average_scan_rows(
        [ScanRows(scan_folder, frame, tuple(rows))], device, prepare, **load
    )


class ScanRows(NamedTuple):
    """Some rows of one scan's table: what a pooled bin takes from that scan."""

    scan_folder: Path
    #: The scan's WHOLE per-shot table (``None``: rows by number alone).
    frame: Optional["pd.DataFrame"]
    #: 1-based rows of *frame*.
    rows: tuple[int, ...]


def average_scan_rows(
    parts: Sequence[ScanRows],
    device: str,
    prepare: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    **load: object,
) -> ShotArray:
    """*device*'s pixels over rows of one or several scans: one image, or their average.

    :func:`average_rows` across scans: a bin that pools the same setting
    from two scans (``data.scan_merge.merged_bin_numbers``) names each
    scan's rows, and every shot averages with equal weight. Each row is
    read from its own scan's folder by its own scan's table, so a shot is
    never another scan's; the refusals are :func:`average_rows`'.

    Parameters
    ----------
    parts : sequence of ScanRows
        Each scan's folder, table and rows.
    device, prepare, **load
        As :func:`average_rows` (``**load`` applies to every scan: pass a
        cache only with a single scan).

    Returns
    -------
    ShotArray
    """
    arrays = []
    last = ShotArray(kind="missing", reason="no shots")
    cacheable = True
    count = 0
    for part in parts:
        for row in part.rows:
            found = load_row_array(part.scan_folder, part.frame, device, row, **load)
            count += 1
            cacheable = cacheable and found.cacheable
            if found.array is None:
                if found.kind in ("vendor", "unrenderable"):
                    return found
                last = found
                continue
            if prepare is not None:
                found = replace(found, array=prepare(found.array))
            arrays.append(found)
    if not arrays:
        return ShotArray(kind="missing", path=last.path, reason=last.reason)
    if len(arrays) == 1:
        return arrays[0]
    averaged = average_frames(
        [a.array for a in arrays], label=f"{device} ({count} shots)"
    )
    if averaged is None:
        return ShotArray(kind="missing", reason="the shots' images differ in size")
    return ShotArray(kind=arrays[0].kind, array=averaged, cacheable=cacheable)


@dataclass(frozen=True)
class ShotTrace:
    """One resolved shot of an ARRAY stack — x-vs-y, or a refusal.

    The :class:`ShotImage` of the trace path.  ``result`` carries the
    values the way every other 1D consumer in the repo receives them
    (:class:`~geecs_data_utils.io.array1d.Data1DResult`: an Nx2 array
    plus whatever the file could say about its axes), already trimmed to
    the trace's true length.
    """

    kind: str  # "stack" | "missing"
    result: Optional[Data1DResult] = None
    #: ``"lineout"``, ``"waveform"`` or ``"scope"`` — see ``stack_content_kind``.
    content: str = ""
    path: Optional[Path] = None
    reason: str = ""
    #: What a reader of the trace should know about how it was made (a
    #: bin's mean over shots whose axes differ, ``io.shot_traces``).
    note: str = ""


#: The one reader config for array capture stacks: the stack
#: itself says whether a frame is a lineout or a waveform, and the axis
#: columns are the reader's defaults.
_TRACE_CONFIG = Data1DConfig(data_type=Data1DType.PVA_STACK)


def stack_content(probe: DeviceKind) -> str:
    """What a probed device's shots hold: ``"image"``, ``"lineout"``, ``"waveform"`` or ``"scope"``.

    Takes the :func:`device_kind` probe the caller already has, so a
    gallery costs one directory scan.  Anything that is not a
    readable array stack reads as ``"image"`` — the answer that keeps a
    caller on the path it has always taken, so a damaged or unfamiliar
    stack degrades to the image path rather than to nothing.
    """
    if probe.kind != "stack" or probe.path is None:
        return "image"
    try:
        return stack_content_kind(probe.path)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        logger.warning("cannot classify stack %s: %s", probe.path, exc)
        return "image"


def load_shot_trace(
    scan_folder: Path,
    device: str,
    shot: int,
    acq_timestamp: Optional[float] = None,
    devices: Optional[list[str]] = None,
    channel: int = 0,
) -> ShotTrace:
    """Resolve one device shot of an ARRAY capture stack as x-vs-y.

    The trace twin of :func:`load_shot_array`, and deliberately thinner:
    array stacks are small, so there is no frame cache and no native-file
    tier — a device whose shots are traces has no per-shot file fallback.

    The shot→frame join is the same one the image path uses — its
    index-only form
    (:func:`~geecs_data_utils.io.scan_stack.frame_index_for_acq_timestamp`,
    the same ``_joined_index`` arithmetic, never a second copy), because
    the reader addresses the frame by ``ShotRef`` and reading it here
    would read it twice.  Without a timestamp it falls back to
    ``shot - 1`` exactly as the image path does.

    Parameters
    ----------
    scan_folder : Path
        The run's existing ``scans/ScanNNN`` folder.
    device : str
        Device subfolder name; validated against the folder listing.
    shot : int
        1-based shot number.
    acq_timestamp : float, optional
        The event row's device ``acq_timestamp`` (LabVIEW-epoch double).
    devices : list of str, optional
        An already-computed :func:`image_devices` listing.
    channel : int
        A scope stack's channel column (A = 0; ``trace_index``); the
        gateway's single-channel stacks ignore it.

    Returns
    -------
    ShotTrace
        The trimmed trace, or the refusal and its reason.
    """
    probe = device_kind(scan_folder, device, devices=devices)
    content = stack_content(probe)
    if content == "image":
        return ShotTrace(
            kind="missing",
            path=probe.path,
            reason=probe.reason or "device has no array capture stack",
        )
    if shot < 1:
        return ShotTrace(kind="missing", path=probe.path, reason="bad shot")
    stack = probe.path
    try:
        if acq_timestamp is not None:
            index = frame_index_for_acq_timestamp(stack, acq_timestamp)
            if index is None:
                return ShotTrace(
                    kind="missing",
                    path=stack,
                    content=content,
                    reason="no stack frame for this shot",
                )
        else:
            index = shot - 1
        config = (
            _TRACE_CONFIG
            if channel == 0
            else Data1DConfig(data_type=Data1DType.PVA_STACK, trace_index=channel)
        )
        result = read_1d_data(ShotRef(stack, index), config)
    # Same enumeration the image path degrades on: a malformed stack must
    # 404, never 500.
    except (IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        return ShotTrace(
            kind="missing", path=stack, content=content, reason=f"stack: {exc}"
        )
    return ShotTrace(kind="stack", result=result, content=content, path=stack)
