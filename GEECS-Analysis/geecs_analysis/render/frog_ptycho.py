"""The ``frog_ptycho`` per-shot figure: measured and retrieved traces, the pulse, the numbers.

Four panels from what the ``frog_ptycho`` measure returns:

- the measured trace on the FROG grid (delay down, SH angular frequency
  across), in the recipe's ``figure.imshow`` colour map;
- the retrieved trace, the spectrogram of the retrieved field rebuilt from
  the temporal lineouts, on the same scale;
- the temporal intensity and phase, and the spectral intensity and phase
  against wavelength: each phase solid where its intensity is at least
  :data:`TRUST_FLOOR` of the peak, dotted down to :data:`PHASE_FLOOR`,
  and the axis shaded where the intensity is below :data:`TRUST_FLOOR`,
  so the range over which a phase means something is on the figure;
- a text box with the scalars.

When the recipe corrects the pulse (a window, a transfer table), the
corrected pulse is drawn over the retrieved one in the lineout panels,
dashed in blue, and its numbers join the text box; the retrieved trace
stays the retrieval's own, so it still checks against the measured one.

A bin average keeps no extras (``engine.average``), so it is drawn as the
measured trace and the numbers alone. Both traces are zoomed onto the
lit part of the grid.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from geecs_analysis.measures.frog_ptycho import CORRECTED_SUFFIX, DIRECTION_FLOOR

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from geecs_analysis.measurement import Measurement
    from geecs_analysis.render.specs import FigureSpec

#: The traces' colour map unless the recipe's ``figure.imshow`` names one.
DEFAULT_CMAP = "viridis"
#: A phase is drawn (dotted) where its intensity is at least this fraction of the peak.
PHASE_FLOOR = 1e-3
#: A phase is drawn solid, and the axis unshaded, where its intensity is at
#: least this fraction: the band the measure judges the time direction over.
TRUST_FLOOR = DIRECTION_FLOOR
#: The zoom keeps rows and columns whose marginal reaches this fraction of its peak.
ZOOM_FLOOR = 1e-3
#: The corrected pulse's colour (the retrieved one is black, its phase red).
CORRECTED_COLOUR = "tab:blue"
#: The extras the retrieval panels need.
LINEOUTS = (
    "temporal_intensity",
    "temporal_phase",
    "spectral_intensity",
    "spectral_phase",
)


def _numbers(result: Measurement) -> str:
    s = result.scalars

    def show(key: str, unit: str, digits: int) -> str:
        value = s.get(key, float("nan"))
        return "n/a" if value != value else f"{value:.{digits}f}{unit}"

    lines = []
    if f"temporal_fwhm{CORRECTED_SUFFIX}" in s:
        c = CORRECTED_SUFFIX
        lines = [
            f"corrected: FWHM {show('temporal_fwhm' + c, ' fs', 1)}   "
            f"{show('tw_per_joule' + c, ' TW/J', 2)}",
        ]
    return "\n".join(
        lines
        + [
            f"FWHM {show('temporal_fwhm', ' fs', 1)}   {show('tw_per_joule', ' TW/J', 2)}",
            f"G {show('frog_error', '', 4)}   asym {show('delay_asymmetry', '', 4)}",
            f"centre {show('center_wavelength', ' nm', 1)}   "
            f"spectral FWHM {show('spectral_fwhm', ' nm', 1)}",
            f"edge {show('edge_fraction', '', 3)}   "
            f"direction {show('direction_overlap', '', 2)}",
        ]
    )


def _zoom(data: object, axis: int) -> tuple[int, int]:
    """The index range along ``axis`` whose marginal reaches :data:`ZOOM_FLOOR` of its peak."""
    import numpy as np

    marginal = np.nansum(np.asarray(data, dtype=float), axis=1 - axis)
    lit = np.flatnonzero(marginal >= ZOOM_FLOOR * max(float(marginal.max()), 1e-300))
    if not lit.size:
        return 0, marginal.size - 1
    pad = max(2, (lit[-1] - lit[0]) // 8)
    return max(int(lit[0]) - pad, 0), min(int(lit[-1]) + pad, marginal.size - 1)


def _draw_trace(ax: Axes, data: object, result: Measurement, style: FigureSpec, title: str) -> None:  # fmt: skip
    import numpy as np

    from geecs_analysis.render import RenderError

    if "extent" in style.imshow:
        raise RenderError("Image extent is derived from Frame coordinates")
    delay, omega = result.frame.axes
    dy = float(delay.values[1] - delay.values[0])
    dx = float(omega.values[1] - omega.values[0])
    extent = (
        omega.values[0] - dx / 2,
        omega.values[-1] + dx / 2,
        delay.values[-1] + dy / 2,
        delay.values[0] - dy / 2,
    )
    imshow = {"cmap": DEFAULT_CMAP, "aspect": "auto", "vmin": 0.0}
    imshow.update(deepcopy(style.imshow))
    imshow.pop("origin", None)
    ax.imshow(np.asarray(data), extent=extent, origin="upper", **imshow)
    rows = _zoom(result.frame.data, 0)
    cols = _zoom(result.frame.data, 1)
    ax.set_ylim(delay.values[rows[1]], delay.values[rows[0]])
    ax.set_xlim(omega.values[cols[0]], omega.values[cols[1]])
    ax.set_xlabel(f"{omega.label} ({omega.unit})")
    ax.set_ylabel(f"{delay.label} ({delay.unit})")
    ax.set_title(title, fontsize="small")


def _draw_lineout(ax: Axes, intensity, phase, xlabel: str, corrected=None) -> None:
    """One pulse's intensity and phase; ``corrected`` an (intensity, phase) pair drawn over it."""
    import numpy as np

    x = intensity.axes[0].values
    y = np.asarray(intensity.data)
    ax.plot(x, y, color="black", linewidth=1)
    ax.set_ylabel("intensity (norm.)")
    ax.set_xlabel(xlabel)
    peak = max(float(y.max()), 1e-300)
    lit = np.flatnonzero(y >= 0.01 * peak)
    if lit.size:
        span = x[lit[-1]] - x[lit[0]]
        ax.set_xlim(x[lit[0]] - 0.25 * span, x[lit[-1]] + 0.25 * span)
    trusted = y >= TRUST_FLOOR * peak
    # Shade where the intensity is too low for its phase to mean anything.
    ax.fill_between(
        x, 0, 1, where=~trusted, transform=ax.get_xaxis_transform(),
        color="0.85", linewidth=0, zorder=0,
    )  # fmt: skip
    twin = ax.twinx()
    values = np.asarray(phase.data, dtype=float)
    faint = np.where((y >= PHASE_FLOOR * peak) & ~trusted, values, np.nan)
    solid = np.where(trusted, values, np.nan)
    twin.plot(x, faint, color="tab:red", linewidth=0.8, linestyle=":", alpha=0.7)
    twin.plot(x, solid, color="tab:red", linewidth=1.2)
    if corrected is not None:
        c_y = np.asarray(corrected[0].data, dtype=float)
        c_peak = max(float(c_y.max()), 1e-300)
        ax.plot(x, c_y, color=CORRECTED_COLOUR, linewidth=1, linestyle="--")
        c_solid = np.where(
            c_y >= TRUST_FLOOR * c_peak,
            np.asarray(corrected[1].data, dtype=float),
            np.nan,
        )
        twin.plot(x, c_solid, color=CORRECTED_COLOUR, linewidth=1.2, linestyle="--")
        solid = np.concatenate([solid, c_solid])
        ax.legend(
            handles=[
                ax.lines[0],
                ax.lines[-1],
            ],
            labels=["as retrieved", "corrected"],
            fontsize="x-small",
            loc="upper right",
        )
    finite = solid[np.isfinite(solid)]
    if finite.size:
        low, high = float(finite.min()), float(finite.max())
        pad = max(0.5 * (high - low), 1.0)
        twin.set_ylim(low - pad, high + pad)
    twin.set_ylabel("phase (rad)", color="tab:red")


def _retrieved_trace(result: Measurement):
    """The retrieval's own trace, peak-normalised: the measure's extra, else rebuilt.

    The extra is the trace of the field as retrieved, before a window or a
    transfer table changed it; a measurement without it (written before
    the extra existed) is rebuilt from the temporal lineouts.
    """
    import numpy as np

    if "retrieved_trace" in result.extras:
        return np.asarray(result.extras["retrieved_trace"].data)

    from geecs_analysis.algorithms import frog_ptycho

    field = np.sqrt(
        np.clip(result.extras["temporal_intensity"].data, 0.0, None)
    ) * np.exp(1j * np.asarray(result.extras["temporal_phase"].data))
    trace = frog_ptycho.shg_trace(field)
    return trace / max(float(trace.max()), 1e-300)


def figure(result: Measurement, style: FigureSpec) -> Figure:
    """Draw one ``frog_ptycho`` measurement (a shot, or a bin average without its lineouts)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from geecs_analysis.render import RenderError

    if result.frame.data.ndim != 2:
        raise RenderError("The frog_ptycho figure draws a trace on the FROG grid")
    full = all(key in result.extras for key in LINEOUTS)
    fig = Figure(
        **{
            "figsize": (9.0, 7.0) if full else (4.8, 4.4),
            "dpi": 110,
            "constrained_layout": True,
            **deepcopy(style.fig),
        }
    )
    if not full:
        ax = fig.subplots()
        _draw_trace(ax, result.frame.data, result, style, "measured")
        text_ax = ax
    else:
        (measured_ax, retrieved_ax), (time_ax, spectrum_ax) = fig.subplots(2, 2)
        _draw_trace(measured_ax, result.frame.data, result, style, "measured")
        _draw_trace(retrieved_ax, _retrieved_trace(result), result, style, "retrieved")
        for ax, kind, xlabel in (
            (time_ax, "temporal", "time (fs)"),
            (spectrum_ax, "spectral", "wavelength (nm)"),
        ):
            keys = (f"{kind}_intensity", f"{kind}_phase")
            corrected = tuple(
                result.extras.get(f"{key}{CORRECTED_SUFFIX}") for key in keys
            )
            _draw_lineout(
                ax,
                result.extras[keys[0]],
                result.extras[keys[1]],
                xlabel,
                corrected if all(c is not None for c in corrected) else None,
            )
        text_ax = retrieved_ax
    text_ax.text(
        0.02,
        0.02,
        _numbers(result),
        transform=text_ax.transAxes,
        fontsize="x-small",
        family="monospace",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    (fig.axes[0]).set(**deepcopy(style.axes))
    FigureCanvasAgg(fig).draw()
    return fig
