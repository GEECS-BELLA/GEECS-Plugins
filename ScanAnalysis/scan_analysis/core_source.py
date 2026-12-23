"""Resolve a recipe's scan inputs to the shared readers, without legacy analyzers."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from geecs_data_utils.io.analysis_outputs import (
    is_output_name,
    output_dir,
    resolve_output,
)
from geecs_data_utils.io.array1d import Data1DConfig, read_1d_data
from geecs_data_utils.io.himg_stack import HIMG_SUFFIX
from geecs_data_utils.io.images import read_imaq_image
from geecs_data_utils.io.scan_stack import (
    ShotRef,
    find_stack_file,
    open_stack,
    read_frame,
    read_shot,
)
from geecs_data_utils.io.shot_images import NO_SOURCE_STAMP
from geecs_data_utils.shot_files import StackMappingUnavailable, map_shot_files
from geecs_data_utils.tiled_schema import announced_shots, has_acq_timestamp

from scan_analysis.core_recipe import AnalysisDocument, ScanRecipe, scan_recipe

logger = logging.getLogger(__name__)

#: How the message that refuses an unconverted HASO scan names the way out.
STACK_HINT = (
    "convert the scan first with the himg_to_stack analyzer "
    "(HasoLift_stack in the Data Portal's Analysis tab)"
)


class OutputUnavailable(LookupError):
    """An ``analysis:`` input names an output this scan cannot give shots of."""


def stack_required(device_dir: Path) -> Path:
    """The device folder's capture stack, or the refusal every ``.himg`` reader gives.

    ``.himg`` frames enter the analysis core only through the device's
    stack (``<device>/<device>.h5``, written by ``himg_to_stack``): the
    per-shot files are never read by a run — not by the source, not by a
    dark scan's background loader, not by the WaveKit service that takes
    its sensor header from the stack. The refusal is a
    ``StackMappingUnavailable`` (a ``LookupError``), which the scan host
    reports as missing data.
    """
    stack = find_stack_file(Path(device_dir))
    if stack is None:
        raise StackMappingUnavailable(
            f"no capture stack in {device_dir}: {HIMG_SUFFIX} frames are read "
            f"from the stack only — {STACK_HINT}"
        )
    return stack


@dataclass(frozen=True)
class RecipeShotSource:
    """Resolved shot references and a snapshotted native-reader configuration.

    Native arrays remain in their original dtype until the v2 evaluator has
    performed its required scaling. The source never caches per-shot arrays or
    creates folders. ``references`` retains ShotRef frame indices unchanged.

    The source is the run's loader: callable per shot, and a context manager
    that keeps **one handle per capture stack open for the whole run** — each
    ``open`` is several protocol round trips over SMB, and a camera scan reads
    every frame of one file. Outside the context every read opens and closes
    the stack itself, as before. Handles never travel: the source pickles
    without them (a pooled run enters it once in every worker), and they are
    closed when the context exits, however it exits. Trace stacks
    (``pva_stack``) still open per read inside the shared 1-D reader.

    ``siblings`` stitches a multi-device trace (the legacy ``LineStitcher``):
    one ``(folder, shot → reference)`` pair per sibling device (or analysis
    output, beside an ``analysis:`` input), read with
    the same trace reader; each loaded shot is the input's trace joined with
    every sibling's same-shot trace and sorted by x, exactly as the legacy
    stitcher joined them. A shot a sibling lacks is stitched without it,
    with a warning. ``stitch_at`` (the recipe's cuts, one per sibling) gives
    each segment, in authored order from low x to high, its own window
    (:func:`stitch_window`) before the join, so an overlap between two
    cameras is cut rather than interleaved; a missing segment leaves its
    window empty and the others' windows unchanged.

    ``channels`` are the recipe's auxiliary channels (``CompiledRecipe.channels``,
    named columns of the trace file's ``auxiliary_columns``): each loaded
    trace carries them as columns 2, 3, … in that order, row-aligned with
    x and y, so they reach the core with the trace and are averaged with it
    in a raw-bin unit.
    """

    data_dir: Path
    references: Mapping[int, Path]
    line_loading_json: str | None = None
    siblings: tuple[tuple[str, Mapping[int, Path]], ...] = ()
    channels: tuple[str, ...] = ()
    stitch_at: tuple[float, ...] = ()
    _stacks: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _entered: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Snapshot references so edits to a caller's map cannot rebind reads."""
        object.__setattr__(self, "references", MappingProxyType(dict(self.references)))
        object.__setattr__(
            self,
            "siblings",
            tuple(
                (folder, MappingProxyType(dict(refs))) for folder, refs in self.siblings
            ),
        )

    def __getstate__(self) -> dict:
        """Pickle the references as a plain dict and never an open handle."""
        return {
            "data_dir": self.data_dir,
            "references": dict(self.references),
            "line_loading_json": self.line_loading_json,
            "siblings": [(folder, dict(refs)) for folder, refs in self.siblings],
            "channels": self.channels,
            "stitch_at": self.stitch_at,
        }

    def __setstate__(self, state: dict) -> None:
        """Restore a closed source with its read-only reference view."""
        object.__setattr__(self, "data_dir", state["data_dir"])
        object.__setattr__(
            self, "references", MappingProxyType(dict(state["references"]))
        )
        object.__setattr__(self, "line_loading_json", state["line_loading_json"])
        object.__setattr__(
            self,
            "siblings",
            tuple(
                (folder, MappingProxyType(dict(refs)))
                for folder, refs in state["siblings"]
            ),
        )
        object.__setattr__(self, "channels", tuple(state["channels"]))
        object.__setattr__(self, "stitch_at", tuple(state.get("stitch_at", ())))
        object.__setattr__(self, "_stacks", {})
        object.__setattr__(self, "_entered", False)

    def __enter__(self) -> RecipeShotSource:
        """Start keeping stack handles open across reads."""
        object.__setattr__(self, "_entered", True)
        return self

    def __exit__(self, *exc: object) -> None:
        """Close every stack this run opened, on success, error or cancellation."""
        object.__setattr__(self, "_entered", False)
        stacks = dict(self._stacks)
        self._stacks.clear()
        for handle in stacks.values():
            handle.close()

    @property
    def open_stacks(self) -> tuple[Path, ...]:
        """The stacks currently held open by this run (for inspection and tests)."""
        return tuple(Path(name) for name in self._stacks)

    def __call__(self, shot: int) -> np.ndarray:
        """The loader protocol: :meth:`load`."""
        return self.load(shot)

    def _window(self, trace: np.ndarray, index: int) -> np.ndarray:
        """The samples of segment *index* inside its stitch window (all without cuts)."""
        if not self.stitch_at:
            return trace
        low, high = stitch_window(self.stitch_at, index)
        x = trace[:, 0]
        return trace[(x >= low) & (x < high)]

    def load(self, shot: int) -> np.ndarray:
        """Read one mapped shot; missing references and reader failures propagate."""
        path = self.references[shot]
        if self.line_loading_json is not None:
            loading = Data1DConfig.model_validate_json(self.line_loading_json)
            trace = read_1d_data(path, loading)
            if self.channels:
                aux = trace.auxiliary_column_data
                return np.column_stack([trace.data, *(aux[n] for n in self.channels)])
            data = trace.data
            if not self.siblings:
                return data
            segments = [self._window(data, 0)]
            for index, (folder, refs) in enumerate(self.siblings, start=1):
                if shot not in refs:
                    logger.warning(
                        "Shot %s: no %s trace; stitching the available segments "
                        "without it",
                        shot,
                        folder,
                    )
                    continue
                segments.append(
                    self._window(read_1d_data(refs[shot], loading).data, index)
                )
            combined = np.concatenate(segments, axis=0)
            # A stable sort: equal-x samples (two cameras sharing a grid
            # point) keep segment order on every platform, where numpy's
            # default quicksort broke ties differently between machines
            # (#1039 goldens: a 3 % difference after the median filter).
            return combined[combined[:, 0].argsort(kind="stable")]
        if isinstance(path, ShotRef):
            if not self._entered:
                return read_shot(path)
            name = str(path)
            stack = self._stacks.get(name)
            if stack is None:
                stack = self._stacks[name] = open_stack(path)
            return read_frame(stack, path.shot_index)
        return read_imaq_image(path)


def stitch_window(cuts: Sequence[float], index: int) -> tuple[float, float]:
    """Segment *index*'s half-open x window ``[low, high)`` between its cuts.

    Segments are the input's trace (0) and its siblings in authored order,
    from low x to high; with ``n`` cuts there are ``n + 1`` segments, the
    first open below and the last open above. A sample exactly at a cut
    belongs to the higher segment.
    """
    if not 0 <= index <= len(cuts):
        raise IndexError(f"segment {index} of {len(cuts) + 1}")
    low = -math.inf if index == 0 else float(cuts[index - 1])
    high = math.inf if index == len(cuts) else float(cuts[index])
    return low, high


def _resolved(recipe: ScanRecipe | AnalysisDocument) -> ScanRecipe:
    return recipe if isinstance(recipe, ScanRecipe) else scan_recipe(recipe)


def source_directory(recipe: ScanRecipe | AnalysisDocument, scan_folder: Path) -> Path:
    """Validate a preexisting scan and resolve its single device subfolder.

    An ``analysis:<folder>[/<series>]`` input resolves to
    ``analysis/ScanNNN/<folder>``, the earlier analysis's output folder
    (by path alone: the caller checks it is there).
    """
    folder = Path(scan_folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Scan folder does not exist: {folder}")
    file_device = _resolved(recipe).folder
    if is_output_name(file_device):
        directory = output_dir(folder, file_device)
        if directory is None:
            raise ValueError("Input must name one analysis output folder")
        return directory
    if file_device in {".", ".."} or "/" in file_device or "\\" in file_device:
        raise ValueError("Input device must name one scan subfolder")
    return folder / file_device


def prepare_source(
    recipe: ScanRecipe | AnalysisDocument, scan_folder: Path, rows: pd.DataFrame
) -> RecipeShotSource:
    """Resolve a completed scan using the existing v2 wrapper's source rules.

    Keep device identity separate from the optional folder/file-device override.
    Camera and line default suffixes remain .png and .csv, respectively. Stack
    preference is explicit; pva_stack traces require it and never fall back to
    per-shot files, and neither do ``.himg`` frames (a HASO device): the
    per-shot vendor files are read only through the stack ``himg_to_stack``
    writes, so an unconverted scan is refused (``StackMappingUnavailable``)
    with the way out named. File mapping reads only identities, not frame
    arrays. Hosts must wait for scan completion before resolving HDF5
    stacks over SMB.
    """
    spec = _resolved(recipe)
    device_dir = source_directory(spec, scan_folder)
    if is_output_name(spec.folder):
        return RecipeShotSource(
            device_dir,
            output_references(spec.folder, scan_folder, rows),
            spec.line_loading_json if spec.line else None,
            tuple(
                (name, _output_sibling_references(name, scan_folder, rows))
                for name in spec.siblings
            ),
            spec.recipe.channels,
            spec.stitch_at,
        )
    loading_json = None
    stacks_only = False
    default_tail = ".png"
    prefer_stack = spec.prefer_stack
    if spec.line:
        loading = Data1DConfig.model_validate_json(spec.line_loading_json)
        loading_json = loading.model_dump_json()
        stacks_only = loading.data_type == "pva_stack"
        default_tail = ".csv"
    file_tail = spec.file_tail if spec.file_tail is not None else default_tail
    if not spec.line and file_tail == HIMG_SUFFIX:
        stack_required(device_dir)
        prefer_stack = stacks_only = True
    references = map_shot_files(
        device_dir,
        rows,
        device=spec.device,
        file_tail=file_tail,
        prefer_stack=prefer_stack,
        stacks_only=stacks_only,
        file_device=device_dir.name,
    )
    siblings = tuple(
        (folder, _sibling_references(spec, folder, scan_folder, rows, stacks_only))
        for folder in spec.siblings
    )
    return RecipeShotSource(
        device_dir,
        references,
        loading_json,
        siblings,
        spec.recipe.channels,
        spec.stitch_at,
    )


def file_numbers(rows: pd.DataFrame) -> dict[int, int] | None:
    """Each shot's number in a shot-number file name, in a scan-mode run.

    A scan-mode run numbers its ``ScanNNN_<device>_SSS`` files by the
    announced shot, and data-utils' shot mapping reads such names back
    through that column (``announced_shots``), so a file the host names for
    a shot (a capture-stack frame's sidecar or sibling output) carries the
    same number. A row without a usable announced shot is left out: no
    shot-number name maps back to it. ``None`` outside scan mode, where the
    number is the shot.
    """
    numbers = announced_shots(rows)
    if numbers is None:
        return None
    shots = pd.to_numeric(rows["Shotnumber"], errors="coerce")
    return {
        int(shot): int(number)
        for shot, number in zip(shots, numbers)
        if pd.notna(shot) and pd.notna(number)
    }


def output_references(
    name: str,
    scan_folder: Path,
    rows: pd.DataFrame,
    *,
    missing_shots: str = "not analysed",
) -> dict[int, Path]:
    """Each shot's file in the analysis output *name* (``analysis:<folder>[/<series>]``).

    A shot's file is its series' file of that shot's number — the shot, or
    in a scan-mode run the shot it announced (:func:`file_numbers`), as the
    earlier analysis named it — and only when it exists: a shot that earlier
    run did not write is missing, never a neighbour's file, and the count of
    such shots is logged (a producer still writing, or one that skips shots:
    the run maps what is there, so rerun it once the producer is done). One
    listing of the analysis folder and two of the output folder (resolving
    the series, then its files); nothing is created. An output this scan
    has none of raises :class:`OutputUnavailable`.

    An output that is one capture stack maps each shot to the frame with its
    source camera's stamp (``OutputSeries.source_camera``), as a device's
    stack is mapped; without that camera's stamps in *rows* it is
    :class:`OutputUnavailable` too, never mapped by position.
    ``missing_shots`` says in the log what becomes of the shots it lacks.
    """
    series = resolve_output(Path(scan_folder), name)
    if series is None:
        raise OutputUnavailable(
            f"no per-shot files or stack of {name} in this scan's analysis folder"
        )
    references: dict[int, Path] = {}
    if series.stack is not None:
        columns = [str(column) for column in rows.columns]
        camera = series.source_camera(has_acq_timestamp(columns))
        if camera is None:
            raise OutputUnavailable(f"{name}: {NO_SOURCE_STAMP}")
        references = map_shot_files(
            series.folder,
            rows,
            device=camera,
            file_tail=".h5",
            prefer_stack=True,
            stacks_only=True,
        )
    else:
        numbers = file_numbers(rows)
        present = {path.name for path in series.files()}
        for value in pd.to_numeric(rows["Shotnumber"], errors="coerce"):
            if pd.isna(value):
                continue
            shot = int(value)
            number = shot if numbers is None else numbers.get(shot)
            if number is None:
                continue
            path = series.shot_file(number)
            if path.name in present:
                references[shot] = path
    missing = int(pd.to_numeric(rows["Shotnumber"], errors="coerce").notna().sum()) - len(references)  # fmt: skip
    if missing:
        logger.warning(
            "%s: %d shot(s) of this scan have no file or frame there; they are %s",
            name,
            missing,
            missing_shots,
        )
    return references


def _output_sibling_references(
    name: str, scan_folder: Path, rows: pd.DataFrame
) -> dict[int, Path]:
    """Map a sibling analysis output's shots as the input's are (:func:`output_references`).

    An output this scan cannot give shots of maps none (warned once), as a
    missing device sibling does: the input's shots are stitched without it,
    and the run is degraded (its producer may not have run yet).
    """
    try:
        return output_references(
            name, scan_folder, rows, missing_shots="stitched without it"
        )
    except (OutputUnavailable, StackMappingUnavailable) as exc:
        logger.warning("Sibling maps no shots (%s); stitching without it", exc)
        return {}


def _sibling_references(
    spec: ScanRecipe,
    folder: str,
    scan_folder: Path,
    rows: pd.DataFrame,
    stacks_only: bool,
) -> dict[int, Path]:
    """Map one sibling device's shots the way the input's are mapped.

    The sibling's device name is its folder with the input's folder suffix
    removed (``X-interpSpec`` for input device ``Y`` in folder
    ``Y-interpSpec`` is device ``X``), so its own timestamp column joins its
    own files. A missing sibling folder, or a stack-only sibling without a
    stack, maps no shots (warned once); the input's shots are then stitched
    without it.

    Derived per-shot files (a measure's sibling outputs, the magspec
    ``-interpSpec`` spectra) keep the raw file's stem, so on a
    timestamp-named scan they are ``<device>_<ts>.tsv`` inside the folder
    ``<device>-interpSpec``: the direct probe for ``<folder>_<ts>`` misses
    and the join rests on data-utils' listing fallback, which matches the
    timestamp whatever the stem (``map_shot_files``). Legacy-written and
    core-written folders join the same way.
    """
    if folder in {".", ".."} or "/" in folder or "\\" in folder:
        raise ValueError("A sibling must name one scan subfolder")
    suffix = (
        spec.folder[len(spec.device) :]
        if spec.folder != spec.device and spec.folder.startswith(spec.device)
        else ""
    )
    device = folder[: -len(suffix)] if suffix and folder.endswith(suffix) else folder
    directory = Path(scan_folder) / folder
    if not directory.is_dir():
        logger.warning(
            "Sibling folder %s does not exist; stitching without it", directory
        )
        return {}
    try:
        return map_shot_files(
            directory,
            rows,
            device=device,
            file_tail=spec.file_tail if spec.file_tail is not None else ".csv",
            prefer_stack=spec.prefer_stack,
            stacks_only=stacks_only,
            file_device=folder,
        )
    except StackMappingUnavailable as exc:
        # A stack-only sibling with no stack is a missing sibling, not a
        # missing input: the run stitches without it.
        logger.warning(
            "Sibling %s maps no shots (%s); stitching without it", folder, exc
        )
        return {}
