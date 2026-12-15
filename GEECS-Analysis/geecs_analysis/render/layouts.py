"""Per-shot figures a measurement names by ``Measurement.layout``.

The standard per-shot draw is :func:`geecs_analysis.render.single`: the
frame and its overlays. A measure whose picture needs more (a second panel,
a text box) names a layout here, and :func:`single` hands the measurement
to it, so every consumer of ``single`` (the scan sink's shot and bin
products, the editor's preview, the portal) draws it without a change of
its own. A layout draws only what the measurement carries (its frame,
overlays and scalars), returns a matplotlib ``Figure`` (object API, no
pyplot, no file writes) and takes the recipe's ``FigureSpec`` for the
keyword groups it shares with the standard draw.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from geecs_analysis.measurement import Measurement
    from geecs_analysis.render.specs import FigureSpec

#: Layout name → ``module:function``, imported when first drawn.
LAYOUTS: dict[str, str] = {
    # One name per light: the name survives every average, the overlays not.
    "slit_edges.bright_gap": "geecs_analysis.render.slit_edges:figure",
    "slit_edges.dark_gap": "geecs_analysis.render.slit_edges:figure",
    "frog_ptycho": "geecs_analysis.render.frog_ptycho:figure",
}


def draw_layout(result: Measurement, style: FigureSpec) -> Figure:
    """Draw ``result`` with the layout it names; an unknown name is a ``KeyError``."""
    module, _, function = LAYOUTS[result.layout].partition(":")
    return getattr(import_module(module), function)(result, style)
