"""Previews drawn with the run's own calls: one frame, or one summary over a few frames.

The editor's frame preview must be the product image a scan run would
write, so this module makes the run's calls and nothing else:
:func:`prepare_document` is the run's ``prepare_recipe`` (frame inputs
resolved from the document's device folder under the scan, as
``core_scan.prepare_scan`` resolves them), :func:`measure_frame` its
per-frame analysis, :func:`preview_frame` the sink's per-frame draw
(``core_sink.draw_product``), and :func:`preview_summary` the sink's
summary draw (``core_sink.draw_summary``: the registered kind's layout
over the given measurements, the ``average`` kind over their noscan
average). Nothing here reads a scan's rows, groups shots or writes a
file; the host chooses the frames and what each panel's position and
label mean. A summary preview over "the first N shots" is therefore the
kind's *layout* over those shots — a run's grid panels are per-bin
averages, and a camera run on a noscan writes no grid at all — not a
file a run writes; the frame preview is.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
from geecs_analysis.engine.compiled import analyze_compiled
from geecs_analysis.engine.average import average_results

from scan_analysis.core_products import prepare_average
from geecs_analysis.recipe import AnalysisDocument, figure_of, summaries_of
from geecs_analysis.registry import summary_definition
from geecs_analysis.render import RenderError

from scan_analysis.core_inputs import PreparedRecipe, prepare_recipe, sensor_placed
from scan_analysis.core_sink import draw_product, draw_summary
from scan_analysis.core_source import source_directory

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from geecs_analysis.measurement import Measurement

__all__ = [
    "measure_frame",
    "prepare_document",
    "preview_frame",
    "preview_summary",
]


def prepare_document(
    document: AnalysisDocument,
    *,
    scan_folder: Optional[Path] = None,
    services: bool = False,
    sources: Sequence[Path] = (),
) -> PreparedRecipe:
    """Compile the document and load its frame inputs the way a run does.

    With *scan_folder* the recipe's ``{scan_dir}`` is the document's own
    device folder under that scan (``source_directory``); without one the
    placeholder stays literal, as ``prepare_recipe`` documents. Raises
    ``UnsupportedRecipe`` for a v2 kind the core does not serve — the
    caller keeps its own route for those. A measure that runs an external
    program per frame (``frog``) is refused the same way unless the caller
    asks for ``services``: a per-request view must never start one; the
    explicit previews below do.

    A ``sensor_offset`` recipe is placed by *sources*, where the caller read
    its frames (``ShotRef`` into a capture stack, or a per-shot file), by the
    run's rule (``core_inputs.sensor_placed``); without them it is refused
    (``SensorOriginUnknown``, an ``UnsupportedRecipe``).
    """
    data_dir = (
        source_directory(document, scan_folder) if scan_folder is not None else None
    )
    # A preview never reads a whole scan or writes a cache: a scan background
    # is used only once a run has computed it (``ScanContextRequired``).
    prepared = prepare_recipe(
        document,
        data_dir=data_dir,
        services=services,
        compute_scan_backgrounds=False,
    )
    return replace(prepared, recipe=sensor_placed(prepared.recipe, sources))


def measure_frame(prepared: PreparedRecipe, array: np.ndarray) -> Measurement:
    """The run's per-frame analysis of one loaded array."""
    return analyze_compiled(array, prepared.recipe, inputs=prepared.inputs)


def preview_frame(
    document: AnalysisDocument,
    array: np.ndarray,
    *,
    scan_folder: Optional[Path] = None,
    sources: Sequence[Path] = (),
) -> Figure:
    """One frame drawn as the sink draws every shot product (``draw_product``).

    An explicit preview: a measure's service (the FROG DLL) runs, as in a run.
    """
    prepared = prepare_document(
        document, scan_folder=scan_folder, services=True, sources=sources
    )
    return draw_product(measure_frame(prepared, array), figure_of(document))


def preview_summary(
    document: AnalysisDocument,
    arrays: Sequence[np.ndarray],
    positions: Sequence[Optional[float]],
    label: str,
    index: int,
    *,
    scan_folder: Optional[Path] = None,
    sources: Sequence[Path] = (),
) -> Figure:
    """The document's ``index``-th summary laid out over *arrays* by the sink's draw.

    A kind that consumes the ordered panels draws one panel per array at
    its position; the ``average`` kind draws the arrays' noscan average
    (``average_results``, the run's convention); a kind that consumes the
    shots draws them as one group (every position ``None``), a noscan's. ``label`` names the
    positions (a noscan's ``core_products.NOSCAN_POSITION_LABEL``). Raises
    ``LookupError`` when the document has no summary at *index*,
    ``RenderError`` when the frames cannot be summarised (mixed shapes; a
    kind's own refusal). Only the figure is returned: a kind's scan-level
    scalars are the sink's JSON sidecar, not part of the preview.
    """
    summaries = summaries_of(document)
    if not 0 <= index < len(summaries):
        raise LookupError(
            f"the document has {len(summaries)} summar"
            f"{'y' if len(summaries) == 1 else 'ies'}, no index {index}"
        )
    if not arrays or len(arrays) != len(positions):
        raise ValueError("a summary preview needs one position per frame")
    options = summaries[index]
    prepared = prepare_document(
        document, scan_folder=scan_folder, services=True, sources=sources
    )
    results = [measure_frame(prepared, array) for array in arrays]
    figure = figure_of(document)
    if summary_definition(options).consumes == "average":
        averaged = prepare_average(
            prepared.recipe,
            average_results(results, prepared.recipe, mode="noscan"),
        )
        if averaged is None:
            raise RenderError("the frames do not average: their shapes differ")
        return draw_summary(
            options, [averaged], [None], label, figure, prepared.tables
        ).figure
    if summary_definition(options).consumes == "shots":
        positions = [None] * len(results)
    return draw_summary(
        options, results, positions, label, figure, prepared.tables
    ).figure
