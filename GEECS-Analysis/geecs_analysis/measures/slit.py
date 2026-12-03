"""Chicane slit jaws: the two gap edges from a camera image of the jaws.

The recipe's steps make the image static and straight: a wide ``roi``
covering the jaws' whole travel (never following the slit) and a
``rotate`` that lines the jaw edges up with the columns. This measure
averages a band of rows along the jaw into one column profile and reads
the gap's edges from it (``algorithms.slit_edges``). The left edge in the
image (the lower sample index) is the high-energy jaw's, the right one the
low-energy jaw's, whichever way the column coordinates run; ``gap_mm`` is
their distance, positive on a descending axis too.

How far each edge can be trusted depends on the light. Under the
flashlight (``dark_gap``) both edges are good to ~0.02 mm. Under laser
light through the gap (``bright_gap``) the low-energy edge is good to
0.02–0.03 mm, but the high-energy side of the stripe is a ramp with a
shoulder: its edge moves ±0.1–0.15 mm with the other jaw at gaps below
about 1 mm, and its jaw steps read about 15 % short of the flashlight's.
Read it as approximate, ±0.15 mm. No correction is applied for this.

Under any light the two edges blur together at narrow gaps, below about
0.8 mm: each edge then follows the other jaw. The measure reports
``gap_mm`` and flags nothing; a user applies the cut that suits the
question.

The per-shot figure is the ``slit_edges`` layout
(``geecs_analysis.render.slit_edges``): the image with the edges and the
row band, the jaw profile with its crossing levels, and the numbers.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, ClassVar, Literal, Mapping, Optional, Self

from pydantic import Field, field_validator, model_validator

from geecs_analysis.registry import MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_analysis.measurement import Measurement

SCALARS: Mapping[str, str] = {
    "high_energy_edge_mm": (
        "The gap's left edge in the image (the high-energy jaw), mm from "
        "reference_px (or from pixel 0 when unset); approximate under laser "
        "light (bright_gap), about ±0.15 mm, and its steps read ~15 % short"
    ),
    "low_energy_edge_mm": (
        "The gap's right edge in the image (the low-energy jaw), mm from "
        "reference_px (or from pixel 0 when unset); good to ~0.03 mm under "
        "either light"
    ),
    "gap_mm": (
        "Distance between the two edges, mm; below ~0.8 mm the edges blur "
        "together and follow each other (apply your own cut)"
    ),
    "centre_mm": "Midpoint of the two edges, mm from reference_px (or from pixel 0)",
    "contrast": (
        "The gap's signal (stripe height, or the dark band's depth) over the "
        "background line's level at the gap"
    ),
}


class SlitEdgesSpec(MeasureSpec):
    """Both edges of a slit's gap, averaged along the jaw.

    Positions are read on the frame's column coordinates (sensor pixels
    after a ``roi`` step) and reported in mm with ``mm_per_px``. Light
    through the gap (a laser) is ``bright_gap``, the jaw faces lit from the
    front (a flashlight) ``dark_gap``. The background is a straight line
    through two windows ``background_offset_mm`` outside the gap found,
    wherever it sits.
    """

    kind: Literal["slit_edges"] = "slit_edges"
    scalar_docs: ClassVar[Mapping[str, str]] = SCALARS
    polarity: Literal["bright_gap", "dark_gap"] = Field(
        "bright_gap",
        description=(
            "bright_gap: light through the gap, a bright stripe (laser); "
            "dark_gap: lit jaw faces, the gap a dark band (flashlight)."
        ),
    )
    levels: tuple[float, ...] = Field(
        (0.5,),
        min_length=1,
        description=(
            "Fractions of the gap's signal each edge is read at; with more "
            "than one, each edge is the median of the levels' crossings."
        ),
    )
    rows: tuple[float, float] = Field(
        ...,
        description=(
            "The band of rows along the jaw averaged into the profile, "
            "(first, last) in the frame's row coordinates, inclusive."
        ),
    )
    mm_per_px: float = Field(
        ..., gt=0, description="Scale along the jaw travel at the jaws, mm per pixel."
    )
    background_offset_mm: float = Field(
        2.5,
        ge=0,
        description="Gap between the gap's rough extent and each background window, mm.",
    )
    background_width_mm: float = Field(
        2.7, gt=0, description="Width of each background window, mm."
    )
    reference_px: Optional[float] = Field(
        None,
        description=(
            "Column the edge and centre positions are measured from (the "
            "beam axis); unset measures from pixel 0."
        ),
    )

    @field_validator("levels")
    @classmethod
    def _fractions(cls, levels: tuple[float, ...]) -> tuple[float, ...]:
        if any(not 0 < f < 1 for f in levels):
            raise ValueError("every level is a fraction strictly between 0 and 1")
        if len(set(levels)) != len(levels):
            raise ValueError("levels repeat a fraction; list each once")
        return levels

    @model_validator(mode="after")
    def _ordered_rows(self) -> Self:
        if self.rows[0] > self.rows[1]:
            raise ValueError("rows: the first row must not come after the last")
        return self

    def emitted_scalars(self) -> frozenset[str]:
        """Every frame emits the five scalars (NaN when no edge is found)."""
        return frozenset(SCALARS)


def _samples(mm: float, spec: SlitEdgesSpec, step: float) -> int:
    """Convert a length in mm to a whole number of samples of the column axis."""
    return max(int(round(mm / spec.mm_per_px / step)), 0)


def _at(xs, i: float) -> float:
    """Return the column coordinate at sample index ``i`` (NaN stays NaN)."""
    import numpy as np

    return (
        float(np.interp(i, np.arange(xs.size), xs)) if np.isfinite(i) else float("nan")
    )


def _overlays(
    frame: Frame, spec: SlitEdgesSpec, band, edges, left: float, right: float
) -> list:
    """Build the overlays the ``slit_edges`` layout draws (see the measure's docstring)."""
    import numpy as np
    from geecs_data_utils.frames import Axis, Frame

    from geecs_analysis.measurement import Marker, Projection, Segment

    ys, xs = (axis.values for axis in frame.axes)
    at = partial(_at, xs)
    y0, y1 = float(ys[band[0]]), float(ys[band[1] - 1])
    middle = 0.5 * (y0 + y1)
    overlays: list[Projection | Segment | Marker] = [
        Segment("band_top", float(xs[0]), y0, float(xs[-1]), y0),
        Segment("band_bottom", float(xs[0]), y1, float(xs[-1]), y1),
    ]
    if edges is not None:
        overlays.append(
            Projection(
                "jaw_profile",
                1,
                Frame.from_array(
                    np.nan_to_num(edges.normalised, nan=0.0),
                    axes=(
                        Axis(xs, unit=frame.axes[1].unit, label=frame.axes[1].label),
                    ),
                    shot=frame.shot,
                    unit="fraction",
                    label=f"Jaw profile ({spec.polarity})",
                ),
            )
        )
        for f, crossing in zip(edges.levels, edges.crossings, strict=True):
            for side, i in (("left", crossing.left), ("right", crossing.right)):
                x = at(i)
                if np.isfinite(x):
                    overlays.append(Marker(f"crossing_{side}_{f!r}", x, middle))
    overlays += [
        Segment(name, x, y0, x, y1)
        for name, x in (("high_energy_edge", left), ("low_energy_edge", right))
        if np.isfinite(x)
    ]
    return overlays


#: The name of this measure's per-shot figure (``render.layouts``), one per
#: polarity: the name survives a noscan average, which drops the overlays.
LAYOUT = "slit_edges.{polarity}"


@measure(SlitEdgesSpec, ndim={2})
def slit_edges(frame: Frame, spec: SlitEdgesSpec) -> Measurement:
    """Read the gap's two edges from the band-averaged column profile.

    The frame is returned unchanged, drawn by the ``slit_edges.<polarity>`` layout.
    Overlays, each omitted when undefined:

    - ``jaw_profile``: the profile along x as a fraction of the gap's
      signal (each level is crossed at its own fraction; the label names
      the polarity);
    - ``high_energy_edge`` / ``low_energy_edge``: each edge as a segment
      across the row band;
    - ``band_top`` / ``band_bottom``: the averaged row band's limits;
    - ``crossing_left_<f>`` / ``crossing_right_<f>``: each level's crossing
      (``<f>`` the level's exact ``repr``; levels never repeat),
      at the band's middle row.

    A profile whose background windows fall off the frame yields NaN
    positions and a note; so does a level no crossing was found at. A
    profile that falls back below a level between the edges (two horns at
    a very wide gap) keeps its positions, with a note.
    """
    import numpy as np
    from geecs_analysis.algorithms.slit_edges import jaw_profile
    from geecs_analysis.algorithms.slit_edges import slit_edges as read_edges
    from geecs_analysis.measurement import Measurement

    if frame.data.ndim != 2:
        raise ValueError("slit_edges requires a 2D frame")
    ys, xs = (axis.values for axis in frame.axes)
    in_band = np.flatnonzero((ys >= spec.rows[0]) & (ys <= spec.rows[1]))
    if in_band.size == 0:
        raise ValueError(
            f"slit_edges: no frame row lies in rows {spec.rows} "
            f"(the frame spans {ys[0]}–{ys[-1]})"
        )
    band = (int(in_band[0]), int(in_band[-1]) + 1)
    profile = jaw_profile(frame.data, band)
    step = float(np.median(np.abs(np.diff(xs)))) if xs.size > 1 else 1.0
    nan = float("nan")
    at = partial(_at, xs)
    notes: list[str] = []
    edges = None
    try:
        edges = read_edges(
            profile,
            spec.polarity,
            spec.levels,
            _samples(spec.background_offset_mm, spec, step),
            max(_samples(spec.background_width_mm, spec, step), 2),
        )
        left, right = at(edges.left), at(edges.right)
        contrast, split = edges.contrast, edges.split
    except ValueError as exc:
        left = right = contrast = nan
        split = False
        notes.append(f"No edges: {exc}")

    origin = spec.reference_px if spec.reference_px is not None else 0.0
    # A distance: on a descending column axis the left (high-energy, by
    # sample order) edge has the larger coordinate.
    gap = abs(right - left) * spec.mm_per_px
    if not np.isfinite(gap) and not notes:
        notes.append("An edge was not crossed at every level")
    if split:
        notes.append(
            "The profile falls back below a level between the edges (two horns)"
        )
    scalars = {
        "high_energy_edge_mm": (left - origin) * spec.mm_per_px,
        "low_energy_edge_mm": (right - origin) * spec.mm_per_px,
        "gap_mm": gap,
        "centre_mm": (0.5 * (left + right) - origin) * spec.mm_per_px,
        "contrast": contrast,
    }
    overlays = _overlays(frame, spec, band, edges, left, right)
    return Measurement(
        scalars=scalars,
        frame=frame,
        overlays=tuple(overlays),
        notes=tuple(notes),
        layout=LAYOUT.format(polarity=spec.polarity),
    )
