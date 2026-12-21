"""Plan legacy scan summary products from core results, without rendering or I/O.

:class:`ProductCollector` folds the outcomes as a run streams them, so a
camera scan holds one running frame per product (the noscan average, or one
per bin) however many shots it has, and a line scan's averages hold one
trace each; :func:`plan_products` is the same
planning over a sequence of outcomes already in hand, built on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from geecs_analysis.engine.compiled import CompiledRecipe
from geecs_analysis.engine.average import RunningAverage
from geecs_analysis.engine.stream import UnitResult
from geecs_analysis.measurement import Measurement
from geecs_analysis.summaries.waterfall import MAX_COLUMNS, display_trace

from scan_analysis.core_scan import group_shots

#: The position label a noscan's per-shot panels carry (the waterfall's y axis
#: and title); a preview over a few shots uses the same name.
NOSCAN_POSITION_LABEL = "Shot Number"

#: How the planner's band notes name the figure: the sink's file marker.
BAND = "summary_band"

#: The legacy figure gate: more than this many successful execution units.
MIN_SUCCESSFUL_UNITS = 2


@dataclass(frozen=True)
class Product:
    """One averaged/single measurement with its legacy filename identifier."""

    identifier: int | str
    measurement: Measurement
    position: float | None = None


@dataclass(frozen=True)
class ProductPlan:
    """Single-file products and ordered summary panels, with explicit omissions.

    ``singles`` are the per-unit products (each bin, or the scan's average on
    a noscan); ``summary`` the ordered panels a scan-level summary kind draws
    (bin averages, or every shot on a noscan waterfall); ``shots`` every
    shot's trace at its bin's position (``None`` on an unbinned run), kept
    only when a kind consumes them (the ``band``). Which kinds draw them is
    the recipe's ``summaries`` list, resolved by the sink.
    """

    singles: tuple[Product, ...] = ()
    summary: tuple[Product, ...] = ()
    position_label: str = ""
    notes: tuple[str, ...] = ()
    shots: tuple[Product, ...] = ()


def _by_bin(
    shots: dict[int, Measurement], bin_of: dict[int, int]
) -> dict[int, list[int]]:
    """The kept shots' keys by bin, bins in key order; a shot with no bin is in none."""
    groups: dict[int, list[int]] = {}
    for key in sorted(shots):
        if key in bin_of:
            groups.setdefault(bin_of[key], []).append(key)
    return dict(sorted(groups.items()))


def bin_of_shot(rows: pd.DataFrame) -> dict[int, int]:
    """``{shot number: bin key}`` for every row with a bin, from the s-file rows.

    Which bin each shot's result folds into is known before any frame is
    loaded, so a scanned run accumulates per bin as it streams. The
    membership is :func:`core_scan.group_shots`'s, one definition: a row
    without a bin value forms no bin, an absent ``Bin #`` column means no
    bins at all, and a fractional bin id is refused, never truncated.
    """
    if "Bin #" not in rows:
        return {}
    return {
        shot: group.key
        for group in group_shots(rows, rows["Shotnumber"], "per_bin")
        for shot in group.shots
    }


def prepare_average(
    recipe: CompiledRecipe, average: Measurement | None
) -> Measurement | None:
    """Give a noscan average the overlays its measure's figure layout draws.

    The one preparation of a noscan average for its figure, shared by the
    run's product planning and the editor's summary preview
    (``core_preview.preview_summary``), so the two draw the same picture.
    A noscan average keeps no shot overlays (``engine.average``). When the
    measure names a per-shot figure layout (``Measurement.layout``) and
    needs nothing bound (no service, frame input, table or channel), the
    averaged frame is measured once more with the recipe's measure and
    its overlays — edges, profile — go on the average. Only the overlays:
    the average's scalars stay the means of the shots' (the core's rule,
    never re-analyse the averaged frame for mean scalars), so the figure's
    numbers are the scan's. A measure that fails on the averaged frame
    leaves the average as it was, with a note.
    """
    from geecs_analysis.pipeline import apply_measure
    from geecs_analysis.registry import measure_definition

    spec = recipe.analysis.measure
    declared = measure_definition(spec)
    if (
        average is None
        or average.layout is None
        or average.overlays
        or declared.service is not None
        or declared.input_field is not None
        or declared.tables
        or declared.channels
    ):
        return average
    try:
        remeasured = apply_measure(average.frame, spec)
    except (ValueError, ArithmeticError) as exc:  # the figure is optional
        return Measurement(
            average.scalars,
            average.frame,
            notes=(*average.notes, f"Average not re-measured for its figure: {exc}"),
            layout=average.layout,
        )
    return Measurement(
        average.scalars,
        average.frame,
        remeasured.overlays,
        notes=average.notes,
        layout=average.layout,
    )


#: The most frame bytes a camera run keeps for its ``shots`` summaries; past
#: it none are kept (a partial set would draw a wrong spread).
KEEP_SHOTS_BYTES = 256 * 1024 * 1024


class ProductCollector:
    """Fold successful outcomes into the scan's products as the run streams them.

    Built for a run before it starts: a noscan (or a line recipe with a
    waterfall sort request) keeps one running average over every unit, and
    a line recipe's units for the waterfall panels; a scanned per-shot run
    keeps one running average per bin (membership from the rows, known
    before any load); a scanned raw-bin run keeps each bin's own
    measurement. A camera frame is folded and dropped, so memory is the
    number of products, not the number of shots. An unbinned line run's
    waterfall needs a row per unit, so each unit's trace is kept as the
    waterfall draws it
    (:func:`~geecs_analysis.summaries.waterfall.display_trace`: block means
    once a trace is longer than the figure can show), never the whole
    recording. With ``keep_shots`` (a recipe with a kind consuming
    ``"shots"``) a line run also keeps every shot's trace the same way,
    with its bin; a camera run keeps every shot's measurement as the
    measure returned it (a measure that crops, as ``focal_spot`` does, keeps
    it small) up to :data:`KEEP_SHOTS_BYTES` of frames, past which it keeps
    none and says so; a run averaging frames before analysis keeps none. :meth:`plan` then chooses the products
    exactly as the old sequence planner did (see :func:`plan_products`).
    """

    def __init__(
        self,
        recipe: CompiledRecipe,
        rows: pd.DataFrame,
        *,
        average_before_analysis: bool,
        noscan: bool,
        sort_requested: bool = False,
        keep_shots: bool = False,
    ) -> None:
        self.recipe = recipe
        self.line = recipe.input_kind == "line"
        self.average_before_analysis = average_before_analysis
        self.noscan = noscan
        self.sort_requested = sort_requested
        self.successful = 0
        self._planned = False
        self._keys: set[int] = set()
        self._whole: RunningAverage | None = None
        self._units: dict[int, Measurement] = {}
        # Every unit trace's recorded length: kept rows may be block means,
        # and the waterfall's equal-length rule is about the recording.
        self._lengths: dict[int, int] = {}
        self._bin_of: dict[int, int] = {}
        self._bins: dict[int, RunningAverage] = {}
        self._raw_bins: dict[int, Measurement] = {}
        self.keep_shots = keep_shots and not average_before_analysis
        self._shots: dict[int, Measurement] = {}
        self._kept_bytes = 0
        self._shots_note: str | None = None
        if self.unbinned:
            self._whole = RunningAverage(recipe, mode="noscan")
        if (
            not average_before_analysis
            and not noscan
            and (not self.unbinned or self.keep_shots)
        ):
            # A sorted waterfall's run is unbinned, but its band is still per
            # bin; without a band that run never reads the bins.
            self._bin_of = bin_of_shot(rows)

    @property
    def unbinned(self) -> bool:
        """Whether the products are the whole scan's (noscan, or a sorted waterfall)."""
        return self.noscan or (self.line and self.sort_requested)

    def add(self, outcome: UnitResult) -> None:
        """Fold one outcome; a failed one contributes nothing."""
        measurement = outcome.measurement
        if measurement is None:
            return
        key = outcome.group.key
        if key in self._keys:
            raise ValueError("Product inputs cannot repeat an execution-unit key")
        self._keys.add(key)
        self.successful += 1
        if self.unbinned:
            self._whole.add(measurement)
            if self.line:
                self._units[key] = self._shown(key, measurement)
            if self.keep_shots:
                self._keep_shot(key, measurement)
        elif self.average_before_analysis:
            self._raw_bins[key] = measurement
        else:
            bin_key = self._bin_of.get(key)
            if bin_key is None:
                return
            if self.keep_shots:
                self._keep_shot(key, measurement)
            running = self._bins.get(bin_key)
            if running is None:
                running = self._bins[bin_key] = RunningAverage(self.recipe, mode="bin")
            running.add(measurement)

    def _keep_shot(self, key: int, measurement: Measurement) -> None:
        """Keep a shot for the ``shots`` summaries: a line's display trace, a camera's measurement."""
        if not self.line:
            self._keep(key, measurement)
        elif key in self._units:
            self._shots[key] = self._units[key]
        else:
            self._shots[key] = self._shown(key, measurement)

    def _keep(self, key: int, measurement: Measurement) -> None:
        """Keep a camera shot for the ``shots`` summaries, within the byte budget."""
        if self._shots_note is not None:
            return
        self._kept_bytes += measurement.frame.data.nbytes
        if self._kept_bytes > KEEP_SHOTS_BYTES:
            self._shots.clear()
            self._shots_note = (
                f"Per-shot summaries: the shots' frames exceed {KEEP_SHOTS_BYTES // 2**20} MiB; "
                "none kept (crop in the measure to keep them)"
            )
            return
        self._shots[key] = measurement

    def _shown(self, key: int, measurement: Measurement) -> Measurement:
        """A unit's trace as a summary draws it; its recorded length noted."""
        frame = measurement.frame
        self._lengths[key] = frame.data.shape[0]
        shown = display_trace(frame)
        # Kept rows feed only the line summaries, which read the frame.
        return measurement if shown is frame else Measurement({}, shown)

    def _shot_products(
        self, rows: pd.DataFrame, parameter_column: str | None
    ) -> tuple[tuple[Product, ...], list[str]]:
        """The kept shots at their bin's position (``None`` on a noscan).

        A bin whose recordings differ in length with any one reduced is
        left out with a note (block means of unequal recordings can share
        a length); the other bins stand. On a scan without a bin or
        parameter column the shots cannot be grouped, so none are kept.
        """
        if not self._shots:
            return (), [self._shots_note] if self._shots_note else []
        if self.noscan:
            groups = {None: sorted(self._shots)}
        elif (
            "Bin #" not in rows
            or parameter_column is None
            or parameter_column not in rows
        ):
            return (), [f"{BAND}: missing bin or parameter column; not drawn"]
        else:
            groups: dict[float | None, list[int]] = {}
            for bin_key, keys in _by_bin(self._shots, self._bin_of).items():
                values = rows.loc[rows["Bin #"] == bin_key, parameter_column]
                groups.setdefault(float(values.mean()), []).extend(keys)
        shots, notes = [], []
        for position, keys in groups.items():
            lengths = {self._lengths[key] for key in keys} if self.line else set()
            if len(lengths) > 1 and max(lengths) > MAX_COLUMNS:
                where = (
                    "the scan"
                    if position is None
                    else f"{parameter_column} = {position:.4g}"
                )
                notes.append(f"{BAND}: {where}: traces of different lengths; not drawn")
                continue
            shots.extend(Product(key, self._shots[key], position) for key in keys)
        shots.sort(key=lambda p: p.identifier)
        return tuple(shots), notes

    def plan(
        self,
        rows: pd.DataFrame,
        *,
        parameter_column: str | None = None,
        sort_column: str | None = None,
        sort_bounds: tuple[float, float] | None = None,
        sort_sigma: float | None = 3.0,
    ) -> ProductPlan:
        """Choose the products from everything folded so far.

        ``rows`` are the scalar rows as they stand now — a sort column that
        is one of this run's own outputs resolves against them, so they are
        read here rather than at construction. The legacy gate requires more
        than two successful execution units before producing figures. A
        scanned run's bin accumulators are consumed, so plan once.
        """
        if self._planned:
            raise RuntimeError("A product collector plans once")
        self._planned = True
        if self.successful <= MIN_SUCCESSFUL_UNITS:
            return ProductPlan(
                notes=("Legacy summaries require more than two successful units",)
            )
        if self.unbinned:
            return self._plan_unbinned(
                rows, sort_column, sort_bounds, sort_sigma, parameter_column
            )
        return self._plan_binned(rows, parameter_column)

    def _plan_unbinned(
        self,
        rows: pd.DataFrame,
        sort_column: str | None,
        sort_bounds: tuple[float, float] | None,
        sort_sigma: float | None,
        parameter_column: str | None,
    ) -> ProductPlan:
        average = prepare_average(self.recipe, self._whole.result())
        singles = (Product("average", average),) if average is not None else ()
        notes = (
            []
            if average is not None
            else ["Skipped average: incompatible result shapes"]
        )
        if not self.line:
            return ProductPlan(singles=singles, notes=tuple(notes))
        shots, skipped = self._shot_products(rows, parameter_column)
        notes.extend(skipped)
        panels = []
        for key in sorted(self._units):
            position = float(key)
            if sort_column is not None:
                values = rows.loc[rows["Shotnumber"] == key, sort_column]
                position = float(values.iloc[0]) if not values.empty else float("nan")
            panels.append(Product(key, self._units[key], position))
        if sort_column is not None:
            count = len(panels)
            panels = [p for p in panels if np.isfinite(p.position)]
            if panels:
                values = np.array([p.position for p in panels])
                bounds = sort_bounds
                if bounds is None and sort_sigma is not None:
                    mean, std = values.mean(), values.std()
                    bounds = (mean - sort_sigma * std, mean + sort_sigma * std)
                if bounds is not None:
                    panels = [p for p in panels if bounds[0] <= p.position <= bounds[1]]
                panels.sort(key=lambda p: p.position)
            if len(panels) != count:
                notes.append(f"Waterfall sort excluded {count - len(panels)} units")
        lengths = {self._lengths[p.identifier] for p in panels}
        if len(lengths) > 1 and max(lengths) > MAX_COLUMNS:
            # Block means of unequal recordings can share a length; the
            # waterfall would then stack rows it refuses as recorded. Only
            # the rows the sort kept count, as they did before reduction.
            notes.append("Skipped waterfall: traces of different lengths")
            return ProductPlan(
                singles,
                position_label=sort_column or NOSCAN_POSITION_LABEL,
                notes=tuple(notes),
                shots=shots,
            )
        return ProductPlan(
            singles,
            tuple(panels),
            sort_column or NOSCAN_POSITION_LABEL,
            tuple(notes),
            shots,
        )

    def _plan_binned(
        self, rows: pd.DataFrame, parameter_column: str | None
    ) -> ProductPlan:
        if (
            "Bin #" not in rows
            or parameter_column is None
            or parameter_column not in rows
        ):
            return ProductPlan(
                notes=("Skipped scanned products: missing bin or parameter column",)
            )
        if self.average_before_analysis:
            measurements = dict(self._raw_bins)
        else:
            # Each bin's accumulator is released as its average is made, so
            # the plan never holds every bin's sum beside every bin's mean.
            measurements = {
                key: self._bins.pop(key).result() for key in list(self._bins)
            }
        panels = []
        notes = []
        for key, measurement in sorted(measurements.items()):
            if measurement is None:
                notes.append(f"Skipped bin {key}: incompatible result shapes")
                continue
            position = float(rows.loc[rows["Bin #"] == key, parameter_column].mean())
            panels.append(Product(key, measurement, position))
        shots, skipped = self._shot_products(rows, parameter_column)
        notes.extend(skipped)
        return ProductPlan(
            tuple(panels),
            tuple(panels) if len(panels) > 1 else (),
            parameter_column,
            tuple(notes),
            shots,
        )


def plan_products(
    recipe: CompiledRecipe,
    outcomes: Sequence[UnitResult],
    rows: pd.DataFrame,
    *,
    average_before_analysis: bool,
    noscan: bool,
    parameter_column: str | None = None,
    sort_requested: bool = False,
    sort_column: str | None = None,
    sort_bounds: tuple[float, float] | None = None,
    sort_sigma: float | None = 3.0,
    keep_shots: bool = False,
) -> ProductPlan:
    """Choose v2 scan products while retaining the old grouping conventions.

    The legacy gate requires more than two successful execution units before
    producing figures; scalar updates are independent and must not use this
    gate. Noscan averages all successful units without weighting, and line
    summaries show individual units ordered by key or an optional sort column.
    A line sort request also bypasses scanned-bin rendering; ``sort_requested``
    is ``bool(waterfall_sort_key)`` and ``sort_column`` its resolved s-file
    column or ``None``, always passed together. Scanned summaries
    average per-shot results by bin, or reuse already-analyzed raw bin means;
    parameter positions use every scalar row in the bin, not only loaded shots.
    The fold is :class:`ProductCollector`'s, one definition for both; a
    scanned per-shot run's bins are folded in scalar-row order whatever
    order the outcomes are given in, the order the old planner reduced in
    (the analyzer already yields them that way). ``keep_shots`` keeps every
    shot's trace for a kind that consumes them (``ProductPlan.shots``).
    """
    collector = ProductCollector(
        recipe,
        rows,
        average_before_analysis=average_before_analysis,
        noscan=noscan,
        sort_requested=sort_requested,
        keep_shots=keep_shots,
    )
    if not collector.unbinned and not average_before_analysis and "Bin #" in rows:
        position = {int(n): i for i, n in enumerate(rows["Shotnumber"])}
        outcomes = sorted(
            outcomes, key=lambda o: position.get(o.group.key, len(position))
        )
    for outcome in outcomes:
        collector.add(outcome)
    return collector.plan(
        rows,
        parameter_column=parameter_column,
        sort_column=sort_column,
        sort_bounds=sort_bounds,
        sort_sigma=sort_sigma,
    )
