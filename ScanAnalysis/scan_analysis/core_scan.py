"""Prepare and stream a recipe's explicit scan analysis without writing scan products."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from numbers import Real
from pathlib import Path
from typing import Iterable, Iterator, Literal, Mapping

import numpy as np
import pandas as pd
from geecs_analysis.engine.stream import ShotGroup, UnitResult, run_units
from geecs_analysis.pipeline import shot_scalar_columns
from geecs_data_utils.data.sfile import sfile_column
from geecs_data_utils.frames import ShotMeta
from geecs_schemas.analysis import sfile_scalar_column

from scan_analysis.core_inputs import PreparedRecipe, prepare_recipe, sensor_placed
from scan_analysis.core_recipe import AnalysisDocument, ScanRecipe, scan_recipe
from scan_analysis.core_source import (
    RecipeShotSource,
    file_numbers,
    prepare_source,
    source_directory,
)

logger = logging.getLogger(__name__)


def _integer(value: object, label: str, *, positive: bool = False) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or int(value) != value
        or (positive and value < 1)
    ):
        raise ValueError(
            f"{label} must contain {'positive ' if positive else ''}integers"
        )
    return int(value)


def group_shots(
    rows: pd.DataFrame,
    mapped_shots: Iterable[int],
    mode: Literal["per_shot", "per_bin"],
) -> tuple[ShotGroup, ...]:
    """Snapshot execution groups in scalar-row order with legacy bin membership.

    Per-shot groups contain mapped shots only. Per-bin groups retain every row
    in each bin with at least one mapped input, including members whose data
    cannot be loaded. Without a bin column, one group contains mapped shots
    only. Missing bin values do not form a bin, matching the legacy wrapper.
    Duplicate/invalid shot identities and fractional bin ids are refused before
    loading data instead of silently truncating or analyzing a shot twice.
    """
    if mode not in ("per_shot", "per_bin"):
        raise ValueError("Scan mode must be per_shot or per_bin")
    if "Shotnumber" not in rows:
        raise ValueError("Shot rows require a Shotnumber column")
    shots = tuple(_integer(n, "Shotnumber", positive=True) for n in rows["Shotnumber"])
    if len(set(shots)) != len(shots):
        raise ValueError("Shot rows cannot repeat a Shotnumber")
    mapped = set(mapped_shots)
    available = tuple(n for n in shots if n in mapped)
    if mode == "per_shot":
        return tuple(ShotGroup(n, (n,)) for n in available)
    if "Bin #" not in rows:
        return (ShotGroup(0, available),) if available else ()
    bins: dict[int, list[int]] = {}
    for shot, value in zip(shots, rows["Bin #"], strict=True):
        if pd.isna(value):
            continue
        key = _integer(value, "Bin #")
        bins.setdefault(key, []).append(shot)
    return tuple(
        ShotGroup(key, tuple(members))
        for key, members in bins.items()
        if any(n in mapped for n in members)
    )


def shot_metadata(
    rows: pd.DataFrame, device: str, columns: Iterable[str]
) -> dict[int, ShotMeta]:
    """Each shot's recorded values of the columns a measure reads per shot.

    One ``ShotMeta`` per shot that has at least one finite value among
    ``columns``, carrying those values on ``scalars``; the identity is the
    one the runner gives every other shot (device, shot number). A column is
    found with or without its alias suffix (``sfile_column``) and keyed by the
    name asked for. A missing column or a NaN (or non-numeric) cell is left out, so the measure's own
    fallback applies to that shot.
    """
    header = list(rows.columns)
    found = {
        name: column
        for name in columns
        if (column := sfile_column(name, header)) is not None
    }
    if not found:
        return {}
    shots = [_integer(n, "Shotnumber", positive=True) for n in rows["Shotnumber"]]
    values = {
        name: pd.to_numeric(rows[column], errors="coerce").to_numpy(np.float64)
        for name, column in found.items()
    }
    metadata = {}
    for index, number in enumerate(shots):
        scalars = {
            name: float(cells[index])
            for name, cells in values.items()
            if np.isfinite(cells[index])
        }
        if scalars:
            metadata[number] = ShotMeta(device, number, scalars=scalars)
    return metadata


@dataclass(frozen=True)
class PreparedScan:
    """One run's recipe, input references, grouping and scalar naming snapshot."""

    prepared: PreparedRecipe
    source: RecipeShotSource
    groups: tuple[ShotGroup, ...]
    average_before_analysis: bool
    output_name: str
    metric_suffix: str
    #: The host-side view the run was prepared from (figure, summaries, save).
    spec: ScanRecipe | None = None
    #: Each shot's recorded values the measure reads per shot (``shot_metadata``).
    metadata: Mapping[int, ShotMeta] = field(default_factory=dict)
    #: Each shot's number in a shot-number file name; ``None`` outside scan mode (``file_numbers``).
    file_numbers: Mapping[int, int] | None = None

    def run(self, *, workers: int = 1) -> Iterator[UnitResult]:
        """Yield core measurements and explicit load/analysis failures lazily.

        The source is entered once for the run (one handle per capture
        stack). ``workers > 1`` analyzes the groups in the core's process
        pool — the source, recipe and bound inputs travel to each worker
        once — and still yields them in group order, so the numbers are the
        serial run's. The host decides the count (``core_workers``).
        """
        return run_units(
            self.prepared.recipe,
            self.groups,
            self.source,
            average_before_analysis=self.average_before_analysis,
            inputs=self.prepared.inputs,
            shot_metadata=self.metadata,
            workers=workers,
        )

    def scalar_records(self, result: UnitResult) -> list[dict[str, float | int]]:
        """Project bare scalars onto every member row without mutating results.

        Failed outcomes yield no updates. Undefined numerical values are kept
        as emitted and remain annotated in the measurement. In per-bin mode,
        members with missing inputs receive the successful bin's scalars, as
        the old scan wrapper does. This function performs no s-file writes.
        """
        if result.measurement is None:
            return []
        values = {
            self.scalar_column(key): value
            for key, value in result.measurement.scalars.items()
        }
        if not values:
            return []
        return [{"Shotnumber": number, **values} for number in result.group.shots]

    def scalar_column(self, key: str) -> str:
        """The s-file column of one bare scalar: output prefix, key, metric suffix."""
        return sfile_scalar_column(self.output_name, key, self.metric_suffix)

    def engine_files(self) -> tuple[Path, ...]:
        """The files outside any repository that the measure's engine reads.

        Asked of a service that has ``files_read``; one that cannot name its
        file (it is missing) gives none here and fails at its first shot.
        """
        measure = self.prepared.recipe.analysis.measure
        files: list[Path] = []
        for service in self.prepared.inputs.values():
            files_read = getattr(service, "files_read", None)
            if callable(files_read):
                try:
                    files.extend(files_read(measure))
                except (OSError, ValueError) as exc:
                    logger.warning("Engine files not named: %s", exc)
        return tuple(files)

    def declared_columns(self) -> tuple[str, ...]:
        """Every column the measure can emit (``emitted_scalars``), named as written.

        Known before any shot runs, so a run where every unit fails still
        names the columns it owns. A superset of what a run produces.
        """
        measure = self.prepared.recipe.analysis.measure
        return tuple(sorted(self.scalar_column(k) for k in measure.emitted_scalars()))

    def cleared_records(self, result: UnitResult) -> list[dict[str, int]]:
        """The rows a unit that failed after loading clears: its shots, no values.

        A unit that loaded at least one shot and then failed owns its
        declared columns on every member row (the rows a success would have
        stamped), and the host writes them missing. A unit that succeeded,
        or that loaded nothing, clears nothing: a shot that failed to load
        keeps its old cells.
        """
        if result.measurement is not None or not result.loaded_shots:
            return []
        return [{"Shotnumber": number} for number in result.group.shots]


def prepare_scan(
    document: AnalysisDocument, scan_folder: Path, rows: pd.DataFrame
) -> PreparedScan:
    """Snapshot a supported recipe and completed scan before reading shot arrays.

    Either document format is accepted. Compilation rejects unsupported
    processing before any input reads. File backgrounds are loaded once
    during preparation; native shot arrays are loaded only as ``run``
    advances. A scan background is computed from its scan's frames here and
    cached in that scan's analysis tree (``core_backgrounds``) — the one
    write preparation may make. Neither preparation nor execution changes
    the caller's document/rows or creates missing scan folders. The host
    owns completion checks, logging failures, and product sinks. A measure
    that reads recorded columns per shot (``shot_scalar_columns``: the
    magspec field) gets them from the rows here, on each shot's metadata.
    """
    snapshot = document.model_copy(deep=True)
    spec = scan_recipe(snapshot)
    row_snapshot = rows.copy(deep=True)
    directory = source_directory(spec, scan_folder)
    prepared = prepare_recipe(snapshot, data_dir=directory)
    source = prepare_source(spec, scan_folder, row_snapshot)
    # A sensor_offset recipe is placed by the frames the source selected
    # (the stack, or per-shot files when the stack joined no shot). A scan
    # that maps no frame has nothing to place: it stays unplaced, runs no
    # frame, and the host's empty-scan path reports it as for any recipe.
    if source.references:
        prepared = replace(
            prepared,
            recipe=sensor_placed(prepared.recipe, source.references.values()),
        )
    mode = "per_bin" if spec.average_frames_first else "per_shot"
    return PreparedScan(
        prepared,
        source,
        group_shots(row_snapshot, source.references, mode),
        spec.average_frames_first,
        spec.output_name,
        spec.scalar_suffix,
        spec,
        shot_metadata(
            row_snapshot,
            prepared.recipe.device,
            shot_scalar_columns(prepared.recipe.analysis.measure),
        ),
        file_numbers(row_snapshot),
    )
