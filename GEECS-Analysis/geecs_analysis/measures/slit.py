"""Chicane slit jaws: the two gap edges from a camera image of the jaws.

The recipe's steps make the image static and straight: a wide ``roi``
covering the jaws' whole travel (never following the slit) and a
``rotate`` that lines the jaw edges up with the columns. This measure
averages a band of rows along the jaw into one column profile and reads
the gap's edges from it (``algorithms.slit_edges``). The left edge in the
image is the high-energy jaw's, the right one the low-energy jaw's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Mapping, Optional, Self

from pydantic import Field, field_validator, model_validator

from geecs_analysis.registry import MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_analysis.measurement import Measurement

SCALARS: Mapping[str, str] = {
    "high_energy_edge_mm": (
        "The gap's left edge in the image (the high-energy jaw), mm from "
        "reference_px (or from pixel 0 when unset)"
    ),
    "low_energy_edge_mm": (
        "The gap's right edge in the image (the low-energy jaw), mm from "
        "reference_px (or from pixel 0 when unset)"
    ),
    "gap_mm": "Distance between the two edges, mm",
    "centre_mm": "Midpoint of the two edges, mm from reference_px (or from pixel 0)",
    "contrast": (
        "The gap's signal (stripe height, or the dark band's depth) over the "
        "background line's level at the gap"
    ),
    "valid": (
        "1 when the edges can be trusted; 0 when the gap is narrower than "
        "min_gap_mm (both edges blur into one), the profile is split between "
        "the edges (two horns at a very wide gap), or no edge was found"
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
    min_gap_mm: float = Field(
        0.8,
        ge=0,
        description="Narrower gaps are flagged invalid: both edges blur into one, mm.",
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
        return levels

    @model_validator(mode="after")
    def _ordered_rows(self) -> Self:
        if self.rows[0] > self.rows[1]:
            raise ValueError("rows: the first row must not come after the last")
        return self

    def emitted_scalars(self) -> frozenset[str]:
        """Every frame emits the six scalars (NaN and valid 0 when no edge is found)."""
        return frozenset(SCALARS)


def _samples(mm: float, spec: SlitEdgesSpec, step: float) -> int:
    """Convert a length in mm to a whole number of samples of the column axis."""
    return max(int(round(mm / spec.mm_per_px / step)), 0)


@measure(SlitEdgesSpec, ndim={2})
def slit_edges(frame: Frame, spec: SlitEdgesSpec) -> Measurement:
    """Read the gap's two edges from the band-averaged column profile.

    The frame is returned unchanged. Overlays: the profile as the
    ``jaw_profile`` projection along x, and each edge as a segment across
    the band, omitted when undefined. A profile whose background windows
    fall off the frame yields NaN positions, ``valid`` 0 and a note.
    """
    import numpy as np
    from geecs_data_utils.frames import Frame

    from geecs_analysis.algorithms.slit_edges import jaw_profile
    from geecs_analysis.algorithms.slit_edges import slit_edges as read_edges
    from geecs_analysis.measurement import Measurement, Projection, Segment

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
    notes: list[str] = []
    try:
        edges = read_edges(
            profile,
            spec.polarity,
            spec.levels,
            _samples(spec.background_offset_mm, spec, step),
            max(_samples(spec.background_width_mm, spec, step), 2),
        )
        left, right = (
            float(np.interp(i, np.arange(xs.size), xs)) if np.isfinite(i) else nan
            for i in (edges.left, edges.right)
        )
        contrast, split = edges.contrast, edges.split
    except ValueError as exc:
        left = right = contrast = nan
        split = False
        notes.append(f"No edges: {exc}")

    origin = spec.reference_px if spec.reference_px is not None else 0.0
    gap = (right - left) * spec.mm_per_px
    valid = bool(np.isfinite(gap))
    if not valid and not notes:
        notes.append("An edge was not crossed at every level")
    if valid and gap < spec.min_gap_mm:
        valid = False
        notes.append(f"Gap {gap:.2f} mm is under min_gap_mm {spec.min_gap_mm} mm")
    if split:
        valid = False
        notes.append(
            "The profile falls back below a level between the edges (two horns)"
        )
    scalars = {
        "high_energy_edge_mm": (left - origin) * spec.mm_per_px,
        "low_energy_edge_mm": (right - origin) * spec.mm_per_px,
        "gap_mm": gap,
        "centre_mm": (0.5 * (left + right) - origin) * spec.mm_per_px,
        "contrast": contrast,
        "valid": float(valid),
    }
    y0, y1 = float(ys[band[0]]), float(ys[band[1] - 1])
    overlays: list[Projection | Segment] = [
        Projection(
            "jaw_profile",
            1,
            Frame.from_array(
                profile,
                axes=(frame.axes[1],),
                shot=frame.shot,
                unit=frame.unit,
                label="Jaw profile",
            ),
        )
    ]
    overlays += [
        Segment(name, x, y0, x, y1)
        for name, x in (("high_energy_edge", left), ("low_energy_edge", right))
        if np.isfinite(x)
    ]
    return Measurement(
        scalars=scalars, frame=frame, overlays=tuple(overlays), notes=tuple(notes)
    )
