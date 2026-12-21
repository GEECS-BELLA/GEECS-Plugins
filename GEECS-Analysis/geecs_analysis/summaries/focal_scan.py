"""A focal scan in one figure: where the focus is, what the spot looks like, how wide it is.

The kind consumes every shot (``consumes="shots"``), each at its bin's
position, and reads a ``focal_spot`` measure's scalars (the keys are
options, so another measure's peak and widths draw too):

- **The peak against the position**, every shot a grey point, each bin's
  mean ± its sample standard deviation, and ``fit`` (a super-Gaussian by
  default, :func:`~geecs_analysis.algorithms.curve_fit.fit_curve` over
  every shot) with its centre and standard error: the focus.
- **Three spots**: the bin nearest the fitted centre and the bins nearest
  where the fitted curve falls to ``level`` of its maximum on either side —
  each the mean of that bin's shots' frames (the measure's centred crops),
  drawn with the recipe's ``figure.imshow`` and the two projections. A side
  the scan does not reach shows the scan's end, with a note.
- **The widths against the position**, x and y in one panel and the
  diagonals in the other, each beside the peak on its own axis, the fitted
  centre dashed.

A scan with one position (a noscan) has no focus to find and is declined
(``RenderError``: a skipped figure and a note). The numbers it finds are
returned as scan-level scalars (:data:`SCALARS`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from geecs_schemas.analysis.recipe import FocalScanSummary

from geecs_analysis.registry import SummaryOutput, summary
from geecs_analysis.render import RenderError

if TYPE_CHECKING:
    import numpy as np
    from geecs_data_utils.frames import Frame
    from matplotlib.axes import Axes

    from geecs_analysis.measurement import Measurement
    from geecs_analysis.render.specs import FigureSpec

#: The scan-level numbers, written as the summary's JSON sidecar.
SCALARS = (
    "focus_position",
    "focus_position_stderr",
    "focus_peak",
    "level_low_position",
    "level_high_position",
)

#: The width suffixes drawn in the two lower panels.
PAIRS = (("x", "y"), ("x45", "y45"))


def _bins(
    results: Sequence[Measurement], positions: Sequence[float | None], key: str
) -> tuple[np.ndarray, np.ndarray, list[float], dict[float, list[int]]]:
    """Every shot's (position, value) and the shots of each position, sorted."""
    import numpy as np

    x = np.array([np.nan if p is None else float(p) for p in positions])
    y = np.array([r.scalars.get(key, np.nan) for r in results], dtype=float)
    groups: dict[float, list[int]] = {}
    for index, position in enumerate(x):
        if np.isfinite(position):
            groups.setdefault(float(position), []).append(index)
    return x, y, sorted(groups), groups


def _stats(values: np.ndarray) -> tuple[float, float]:
    """Mean and sample standard deviation over the finite values (NaN when none)."""
    import numpy as np

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan, np.nan
    return float(finite.mean()), float(finite.std(ddof=1)) if finite.size > 1 else 0.0


def _series(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    order: list[float],
    groups: dict[float, list[int]],
    *,
    color: str,
    marker: str,
    label: str,
) -> None:
    """Every shot as a faint point; each bin's mean ± std joined by a line."""
    import numpy as np

    ax.plot(x, y, ".", color=color, alpha=0.35, markersize=4)
    means, errors = zip(*(_stats(y[groups[p]]) for p in order)) if order else ((), ())
    ax.errorbar(
        order,
        means,
        yerr=errors,
        color=color,
        marker=marker,
        markersize=5,
        capsize=3,
        label=label,
    )
    ax.set_xlim(*_padded(np.asarray(order, dtype=float)))


def _padded(values: np.ndarray) -> tuple[float, float]:
    span = float(values.max() - values.min()) or 1.0
    return float(values.min()) - 0.04 * span, float(values.max()) + 0.04 * span


def _crossing(
    xs: np.ndarray, ys: np.ndarray, start: int, step: int, level: float
) -> float | None:
    """The first x from ``start`` in direction ``step`` where ``ys`` falls to ``level``."""
    index = start
    while 0 <= index < xs.size:
        if ys[index] <= level:
            return float(xs[index])
        index += step
    return None


@dataclass(frozen=True)
class _Focus:
    """Where the focus is: the curve on a fine grid, its top, the images' positions."""

    grid: np.ndarray
    curve: np.ndarray | None
    centre: float
    centre_err: float
    targets: tuple[float, float, float]


def _checked_bins(
    results: Sequence[Measurement],
    positions: Sequence[float | None],
    options: FocalScanSummary,
    notes: list[str],
) -> tuple[np.ndarray, np.ndarray, list[float], dict[float, list[int]]]:
    """``_bins``, declining (``RenderError``) a scan the summary cannot draw."""
    import numpy as np

    if not results or len(results) != len(positions):
        raise RenderError("A focal scan requires one position per shot")
    x, peak, order, groups = _bins(results, positions, options.peak)
    if len(order) < 2:
        raise RenderError(
            "A focal scan needs at least two positions; this scan has fewer"
        )
    missing = sum(options.peak not in r.scalars for r in results)
    if missing:
        notes.append(f"{options.peak}: missing from {missing} of {len(results)} shots")
    if not np.isfinite(peak[np.isfinite(x)]).any():
        raise RenderError(
            f"A focal scan needs {options.peak!r}; no shot has a finite value"
        )
    return x, peak, order, groups


def _locate(
    x: np.ndarray,
    peak: np.ndarray,
    order: list[float],
    groups: dict[float, list[int]],
    options: FocalScanSummary,
    scalars: dict[str, float],
    notes: list[str],
) -> _Focus:
    """Fit the peak against the position; the focus and the ``level`` points either side."""
    import numpy as np

    from geecs_analysis.algorithms.curve_fit import fit_curve

    fit = fit_curve(x, peak, options.fit)
    grid = np.linspace(order[0], order[-1], 801)
    if fit.ok:
        curve = fit.evaluate(grid)
        centre = float(fit.value("center"))
        centre_err = float(next(p.stderr for p in fit.parameters if p.name == "center"))
        if order[0] <= centre <= order[-1]:
            top = int(np.argmin(np.abs(grid - centre)))
        else:
            notes.append(
                f"the fitted centre {centre:.4g} lies outside the scan; the "
                "brightest bin is taken as the focus for the images"
            )
            top = int(np.nanargmax(curve))
        scalars.update(focus_position=centre, focus_position_stderr=centre_err)
    else:
        notes.append(f"{options.fit} fit: {fit.error}; the brightest bin is the focus")
        means = np.array([_stats(peak[groups[p]])[0] for p in order])
        keep = np.isfinite(means)
        smooth = np.interp(grid, np.asarray(order)[keep], means[keep])
        top = int(np.nanargmax(smooth))
        centre, centre_err = float(grid[top]), float("nan")
        curve = None
    shape = curve if curve is not None else smooth
    scalars["focus_peak"] = float(shape[top])
    level = options.level * float(shape[top])
    sides = []
    for name, step, end in (("low", -1, order[0]), ("high", 1, order[-1])):
        found = _crossing(grid, shape, top, step, level)
        if found is None:
            notes.append(
                f"the scan does not reach {options.level:g} of the peak on the "
                f"{name} side; its end ({end:.4g}) is shown"
            )
            sides.append(end)
        else:
            scalars[f"level_{name}_position"] = found
            sides.append(found)
    return _Focus(
        grid, curve, centre, centre_err, (sides[0], float(grid[top]), sides[1])
    )


def _spot(
    results: Sequence[Measurement],
    order: list[float],
    groups: dict[float, list[int]],
    target: float,
    label: str,
    notes: list[str],
) -> tuple[float, Frame | None]:
    """The bin nearest ``target`` and the mean of its shots' frames."""
    import numpy as np

    nearest = min(order, key=lambda p: abs(p - target))
    frames = [results[i].frame for i in groups[nearest]]
    if len({f.data.shape for f in frames}) != 1:
        notes.append(f"{label} = {nearest:.4g}: the shots' frames differ in shape")
        return nearest, None
    return nearest, frames[0].replace(data=np.mean([f.data for f in frames], axis=0))


def _draw_spot(ax: Axes, frame: Frame | None, nearest: float, imshow: dict) -> None:
    """One averaged spot with its two projections and its position (blank without one)."""
    import numpy as np

    if frame is None:
        ax.set_axis_off()
        return

    ys, xs = (axis.values for axis in frame.axes)
    ax.imshow(
        frame.data, extent=(xs[0], xs[-1], ys[-1], ys[0]), origin="upper", **imshow
    )
    for axis_index, values, other in ((0, xs, ys), (1, ys, xs)):
        profile = frame.data.sum(axis=axis_index)
        top_value = float(np.nanmax(profile)) or 1.0
        scaled = profile / top_value * 0.35 * float(np.ptp(other))
        if axis_index == 0:
            ax.plot(values, other.max() - scaled, color="tab:red", linewidth=1)
        else:
            ax.plot(other.min() + scaled, values, color="tab:red", linewidth=1)
    ax.text(
        0.03,
        0.97,
        f"{nearest:.4g}",
        transform=ax.transAxes,
        va="top",
        color="white",
        bbox={"facecolor": "0.4", "edgecolor": "none", "pad": 2},
    )
    unit = frame.axes[1].unit
    ax.set(xlabel=f"x ({unit})", ylabel=f"y ({unit})")


def _draw_widths(
    ax: Axes,
    pair: tuple[str, str],
    results: Sequence[Measurement],
    positions: Sequence[float | None],
    shots: tuple[np.ndarray, np.ndarray, list[float], dict[float, list[int]]],
    options: FocalScanSummary,
    label: str,
    notes: list[str],
) -> None:
    """The peak and two widths against the position, the widths on a second axis."""
    x, peak, order, groups = shots
    _series(ax, x, peak, order, groups, color="black", marker="o", label=options.peak)
    ax.set(xlabel=label, ylabel=options.peak)
    twin = ax.twinx()
    for suffix, color in zip(pair, ("tab:blue", "tab:orange")):
        key = f"{options.widths}_{suffix}"
        if all(key not in r.scalars for r in results):
            notes.append(f"{key}: in no shot")
            continue
        _, width, _, _ = _bins(results, positions, key)
        _series(twin, x, width, order, groups, color=color, marker="s", label=key)
    twin.set_ylabel(f"{options.widths} ({options.width_unit})")
    handles, labels = ax.get_legend_handles_labels()
    twin_handles, twin_labels = twin.get_legend_handles_labels()
    ax.legend(
        handles + twin_handles, labels + twin_labels, fontsize="small", loc="upper left"
    )


@summary(FocalScanSummary, consumes="shots", filename="summary_focal_scan")
def focal_scan(
    results: Sequence[Measurement],
    positions: Sequence[float | None],
    label: str,
    options: FocalScanSummary,
    figure: FigureSpec,
) -> SummaryOutput:
    """Draw the focal scan (module docstring); the figure and the numbers it found."""
    import copy

    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    notes: list[str] = []
    shots = _checked_bins(results, positions, options, notes)
    x, peak, order, groups = shots
    scalars = {key: float("nan") for key in SCALARS}
    try:
        focus = _locate(x, peak, order, groups, options, scalars, notes)
    except Exception as exc:
        raise RenderError(f"focal scan: the focus could not be located: {exc}") from exc
    if np.isfinite(focus.centre_err):
        heading = f"peak = {focus.centre:.4g} ± {focus.centre_err:.2g}"
    else:
        heading = f"peak ≈ {focus.centre:.4g}"

    try:
        fig = Figure(
            **{
                "figsize": (18, 9),
                "dpi": 120,
                "constrained_layout": True,
                **{k: v for k, v in figure.fig.items() if k != "figsize"},
            }
        )
        cells = fig.add_gridspec(2, 4)
        ax_fit = fig.add_subplot(cells[0, 0])
        _series(
            ax_fit,
            x,
            peak,
            order,
            groups,
            color="black",
            marker="o",
            label=options.peak,
        )
        if focus.curve is not None:
            ax_fit.plot(focus.grid, focus.curve, color="tab:red", linewidth=1.5)
        ax_fit.set(xlabel=label, ylabel=options.peak, title=heading)
        imshow = {"cmap": "jet", **copy.deepcopy(dict(figure.imshow))}
        for column, target in enumerate(focus.targets, start=1):
            ax = fig.add_subplot(cells[0, column])
            nearest, frame = _spot(results, order, groups, target, label, notes)
            _draw_spot(ax, frame, nearest, imshow)
        lower = [
            fig.add_subplot(cells[1, 2 * c : 2 * c + 2]) for c in range(len(PAIRS))
        ]
        for ax, pair in zip(lower, PAIRS):
            _draw_widths(ax, pair, results, positions, shots, options, label, notes)
        for ax in (ax_fit, *lower):
            ax.axvline(focus.centre, color="tab:red", linestyle="--", linewidth=1)
        fig.suptitle(f"{label} focal scan — {heading}", fontsize=13)
        FigureCanvasAgg(fig).draw()
    except Exception as exc:
        raise RenderError(f"{type(exc).__name__}: {exc}") from exc
    return SummaryOutput(figure=fig, scalars=scalars, notes=tuple(notes))
