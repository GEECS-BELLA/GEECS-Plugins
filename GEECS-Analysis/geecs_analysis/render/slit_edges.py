"""The ``slit_edges`` per-shot figure: the slit image, its jaw profile, the numbers.

Two panels sharing the column axis, drawn from what the ``slit_edges``
measure returns:

- the processed image in its stored orientation (row 0 at the top), in
  the recipe's ``figure.imshow`` colour map (``viridis`` by default),
  zoomed on the gap; the high-energy edge as a magenta line, the
  low-energy edge as an orange one (both visible on viridis), the averaged
  row band as two dotted lines;
- the jaw profile as a fraction of the gap's signal, a dotted line at each
  crossing level, the crossings as points and the two edges as lines, in
  the same colours;
- a text box with both edges, the gap and the centre in mm. Under laser
  light (layout ``slit_edges.bright_gap``) the high-energy edge is marked
  ±0.15 mm (the measure's ``scalar_docs`` say why).

The recipe's ``figure`` block applies as in the standard draw: ``fig``
(figure keywords), ``imshow`` (the image), ``axes`` (the image panel: a bin
product's title arrives here) and ``overlays`` keyed by the measure's
overlay ids (``hidden`` hides one). A noscan average carries the overlays
its scan host measured on the averaged frame (ScanAnalysis' product
planning); without them it is drawn with the numbers alone.
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from geecs_analysis.measurement import Measurement
    from geecs_analysis.render.specs import FigureSpec

#: The edges' colours, high energy then low energy (the study's figures).
EDGE_COLOURS = {"high_energy_edge": "magenta", "low_energy_edge": "orange"}
#: The image's colour map unless the recipe's ``figure.imshow`` names one.
DEFAULT_CMAP = "viridis"
#: Half the width of the zoom around the edges, in column-axis units.
ZOOM_HALF_WIDTH = 90.0
#: The profile panel's vertical range, in fractions of the gap's signal.
PROFILE_LIMITS = (-0.2, 1.3)
#: What the high-energy edge is good to under laser light, mm.
LASER_HIGH_ENERGY_UNCERTAINTY_MM = 0.15

_CROSSING = re.compile(r"crossing_(left|right)_(.+)")


def _overlays(result: Measurement, style: FigureSpec) -> dict:
    """Map the measurement's overlay ids to overlays, the hidden ones left out."""
    return {
        o.id: o
        for o in result.overlays
        if not style.overlays.get(o.id, {}).get("hidden", False)
    }


def _kwargs(style: FigureSpec, overlay_id: str, defaults: dict) -> dict:
    kwargs = deepcopy(style.overlays.get(overlay_id, {}))
    kwargs.pop("hidden", None)
    kwargs.pop("scale", None)
    return {**defaults, **kwargs}


def _numbers(result: Measurement, laser: bool) -> str:
    """Write the text box: edges, gap and centre in mm."""
    s = result.scalars

    def mm(key: str) -> str:
        value = s.get(key, float("nan"))
        return "n/a" if value != value else f"{value:.3f} mm"

    caveat = f" (±{LASER_HIGH_ENERGY_UNCERTAINTY_MM:g} mm under laser)" if laser else ""
    lines = [
        f"high-energy edge {mm('high_energy_edge_mm')}{caveat}",
        f"low-energy edge  {mm('low_energy_edge_mm')}",
        f"gap {mm('gap_mm')}   centre {mm('centre_mm')}",
    ]
    return "\n".join(lines)


def _draw_image(ax, result: Measurement, style: FigureSpec) -> tuple:
    """Draw the image in its stored orientation (row 0 at the top); return its extent."""
    import numpy as np

    from geecs_analysis.render import RenderError

    frame = result.frame
    ys, xs = (axis.values for axis in frame.axes)
    if "extent" in style.imshow:
        raise RenderError("Image extent is derived from Frame coordinates")
    if style.imshow.get("origin", "upper") != "upper":
        raise RenderError(
            "The slit_edges figure draws the stored orientation (origin upper)"
        )
    for values in (ys, xs):
        steps = np.diff(values)
        if steps.size > 1 and not np.allclose(steps, steps[0], rtol=1e-10, atol=0):
            raise RenderError("The slit_edges figure draws evenly spaced axes only")
    dx = float(xs[1] - xs[0]) if xs.size > 1 else 1.0
    dy = float(ys[1] - ys[0]) if ys.size > 1 else 1.0
    extent = (xs[0] - dx / 2, xs[-1] + dx / 2, ys[-1] + dy / 2, ys[0] - dy / 2)
    finite = frame.data[np.isfinite(frame.data)]
    lo, hi = np.percentile(finite, (1, 99.5)) if finite.size else (0.0, 1.0)
    imshow = {"cmap": DEFAULT_CMAP, "vmin": lo, "vmax": hi, "aspect": "auto"}
    imshow.update(deepcopy(style.imshow))
    imshow.pop("origin", None)
    ax.imshow(frame.data, extent=extent, origin="upper", **imshow)
    ax.set_ylabel(f"{frame.axes[0].label or 'row'} ({frame.axes[0].unit or 'px'})")
    return extent


def _draw_lines(image_ax, profile_ax, overlays: dict, style: FigureSpec) -> dict:
    """Draw the edges on both panels and the row band on the image; return the edges' columns."""
    from geecs_analysis.measurement import Segment

    edges = {}
    for name, colour in EDGE_COLOURS.items():
        segment = overlays.get(name)
        if isinstance(segment, Segment):
            edges[name] = segment.x0
            line = _kwargs(style, name, {"color": colour, "linewidth": 1.2})
            image_ax.plot([segment.x0, segment.x1], [segment.y0, segment.y1], **line)
            profile_ax.axvline(segment.x0, **line)
    band = {"color": "yellow", "linewidth": 0.8, "linestyle": ":"}
    for name in ("band_top", "band_bottom"):
        segment = overlays.get(name)
        if isinstance(segment, Segment):
            image_ax.plot(
                [segment.x0, segment.x1],
                [segment.y0, segment.y1],
                **_kwargs(style, name, band),
            )
    return edges


def _draw_profile(ax, overlays: dict, style: FigureSpec, laser: bool) -> None:
    """Draw the jaw profile, its crossing levels and the crossings."""
    from geecs_analysis.measurement import Marker, Projection

    profile = overlays.get("jaw_profile")
    if not isinstance(profile, Projection):
        # A noscan average keeps no shot overlays (engine.average).
        ax.set_title(
            "no jaw profile: an average keeps no shot overlays", fontsize="small"
        )
        return
    ax.plot(
        profile.frame.axes[0].values,
        profile.frame.data,
        **_kwargs(style, "jaw_profile", {"color": "black", "linewidth": 1}),
    )
    levels: set[float] = set()
    point = {"marker": "o", "markersize": 4, "linestyle": "none"}
    for overlay in overlays.values():
        match = _CROSSING.fullmatch(overlay.id)
        if match and isinstance(overlay, Marker):
            level = float(match.group(2))
            levels.add(level)
            edge = "high_energy_edge" if match.group(1) == "left" else "low_energy_edge"
            defaults = {**point, "color": EDGE_COLOURS[edge]}
            ax.plot([overlay.x], [level], **_kwargs(style, overlay.id, defaults))
    for level in sorted(levels):
        ax.axhline(level, color="0.4", linewidth=0.8, linestyle=":")
    # The fraction means something between the background windows only;
    # outside them it can run far off, so the panel shows the fraction's range.
    ax.set_ylim(*PROFILE_LIMITS)
    ax.set_ylabel("fraction of gap signal")
    light = "laser (bright gap)" if laser else "flashlight (dark gap)"
    ax.set_title(f"jaw profile, {light}", fontsize="small")


def figure(result: Measurement, style: FigureSpec) -> Figure:
    """Draw one ``slit_edges`` measurement (a shot or an average)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from geecs_analysis.render import RenderError

    frame = result.frame
    if frame.data.ndim != 2:
        raise RenderError("The slit_edges figure draws an image measurement")
    overlays = _overlays(result, style)
    laser = result.layout == "slit_edges.bright_gap"
    fig = Figure(
        **{
            "figsize": (4.6, 7.2),
            "dpi": 110,
            "constrained_layout": True,
            **deepcopy(style.fig),
        }
    )
    image_ax, profile_ax = fig.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": (3, 1.6)}
    )
    extent = _draw_image(image_ax, result, style)
    edges = _draw_lines(image_ax, profile_ax, overlays, style)
    _draw_profile(profile_ax, overlays, style, laser)
    profile_ax.set_xlabel(
        f"{frame.axes[1].label or 'column'} ({frame.axes[1].unit or 'px'})"
    )
    if edges:
        middle = 0.5 * (min(edges.values()) + max(edges.values()))
        spread = max(edges.values()) - min(edges.values())
        half = max(ZOOM_HALF_WIDTH, 0.5 * spread + 40)
        image_ax.set_xlim(max(middle - half, extent[0]), min(middle + half, extent[1]))
    image_ax.text(
        0.02,
        0.02,
        _numbers(result, laser),
        transform=image_ax.transAxes,
        fontsize="x-small",
        family="monospace",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    image_ax.set(**deepcopy(style.axes))
    # Matplotlib defers many checks to drawing; draw here so a bad keyword
    # surfaces inside RenderError (``single`` wraps this call).
    FigureCanvasAgg(fig).draw()
    return fig
