"""Legacy beam statistics with global coordinates and declarative overlays."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Mapping, Self

from pydantic import Field, model_validator

from geecs_analysis.registry import MeasureSpec, SpecModel, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_analysis.measurement import Measurement


_PROJECTION = {
    "CoM": "Intensity-weighted centroid of the {p}, in {u}",
    "rms": "RMS width of the {p} about its centroid, in {u}; sensitive to halos and leftover background",
    "fwhm": "Full width at half maximum of the {p}, in {u}; insensitive to faint halos",
    "peak_location": "Position of the maximum of the {p}, in {u}",
}
_AXES = {
    "x": (
        "x projection (the image summed over rows)",
        "x-axis units (pixels unless calibrated)",
    ),
    "y": (
        "y projection (the image summed over columns)",
        "y-axis units (pixels unless calibrated)",
    ),
    "x_45": ("NW-SE diagonal projection", "local pixel index"),
    "y_45": ("NE-SW diagonal projection", "local pixel index"),
}
BEAM_SCALAR_DOCS: dict[str, str] = {
    "image_total": "Sum of every pixel of the processed image, in counts",
    "image_peak_value": "Brightest single pixel of the processed image, in counts",
    **{
        f"{axis}_{stat}": text.format(p=projection, u=units)
        for axis, (projection, units) in _AXES.items()
        for stat, text in _PROJECTION.items()
    },
    "image_com_slope_x": "Tilt: change of each column's vertical centroid per column, px per px",
    "image_com_slope_y": "Shear: change of each row's horizontal centroid per row, px per px",
    "image_peak_slope_x": "As image_com_slope_x, using each column's peak instead of its centroid",
    "image_peak_slope_y": "As image_com_slope_y, using each row's peak instead of its centroid",
}
#: The scalars an ``expect`` block adds, in emission order.
EXPECT_SCALAR_DOCS: dict[str, str] = {
    "object_count": "Objects counted in the processed image: connected pixels at or above expect.threshold, of at least expect.min_area pixels",
    "object_edge": "1 when a counted object touches the processed image's edge, else 0",
    "beam_ok": "1 when the processed image holds the expected beam (object count, image total and edge rule of expect), else 0",
}


class BeamExpectation(SpecModel):
    """What the processed image must hold to be the expected beam.

    Objects are counted in the processed image: groups of pixels at or
    above ``threshold`` that touch by a side or a corner, of at least
    ``min_area`` pixels.
    """

    threshold: float = Field(
        gt=0,
        description="Counts a pixel of the processed image must reach to belong to an object.",
    )
    min_area: int = Field(
        5,
        ge=1,
        strict=True,
        description="Objects of fewer pixels are not counted (hot pixels).",
    )
    count: int = Field(1, ge=1, strict=True, description="Objects expected.")
    total: tuple[float | None, float | None] = Field(
        (None, None),
        description=(
            "Accepted image_total (low, high) of the processed image, in counts; "
            "null leaves that side open."
        ),
    )
    allow_edge: bool = Field(
        False, description="Accept an object that touches the image's edge."
    )

    @model_validator(mode="after")
    def ordered_total(self) -> Self:
        """Reject a total range whose low side is above its high side."""
        low, high = self.total
        if low is not None and high is not None and low > high:
            raise ValueError("Total lower bound must not exceed upper bound")
        return self


class BeamSpec(MeasureSpec):
    """Beam projections, optional scalar selection, local-index slopes and a verdict."""

    kind: Literal["beam"] = "beam"
    scalar_docs: ClassVar[Mapping[str, str]] = {
        **BEAM_SCALAR_DOCS,
        **EXPECT_SCALAR_DOCS,
    }
    enabled_stats: tuple[str, ...] | None = Field(
        None, description="Scalar names to keep (unset keeps every statistic)."
    )
    compute_slopes: bool = Field(
        False,
        description="Also fit local slopes of the centroid and peak (image_*_slope_*).",
    )
    expect: BeamExpectation | None = Field(
        None,
        description=(
            "The expected beam: adds object_count, object_edge and beam_ok (1 when "
            "the processed image holds it), whatever enabled_stats keeps. The other "
            "scalars are not changed by it. Its fields: threshold (required), "
            "min_area, count, total, allow_edge."
        ),
    )

    def emitted_scalars(self) -> frozenset[str]:
        """Preserve the existing optimizer key-discovery and selection contract."""
        keys = {"image_total", "image_peak_value"} | {
            f"{axis}_{stat}"
            for axis in ("x", "y", "x_45", "y_45")
            for stat in ("CoM", "rms", "fwhm", "peak_location")
        }
        if self.enabled_stats is not None:
            keys.intersection_update(self.enabled_stats)
        if self.compute_slopes:
            keys.update(
                f"image_{stat}_slope_{axis}"
                for stat in ("com", "peak")
                for axis in ("x", "y")
            )
        if self.expect is not None:
            keys.update(EXPECT_SCALAR_DOCS)
        return frozenset(keys)


def _verdict(image: object, total: float, expect: BeamExpectation) -> dict[str, float]:
    """The three ``expect`` scalars of a processed image; each is always finite.

    The beam is the expected one when the objects counted equal
    ``expect.count``, *total* is within every side of ``expect.total`` that
    is set (a NaN total is within no set side), and no counted object
    touches the edge unless ``expect.allow_edge``.
    """
    from geecs_analysis.algorithms.objects import find_objects

    objects = find_objects(image, expect.threshold, expect.min_area).objects
    edge = any(item.on_edge for item in objects)
    low, high = expect.total
    ok = (
        len(objects) == expect.count
        and (low is None or total >= low)
        and (high is None or total <= high)
        and (expect.allow_edge or not edge)
    )
    return {
        "object_count": float(len(objects)),
        "object_edge": float(edge),
        "beam_ok": float(ok),
    }


@measure(BeamSpec, ndim={2}, default=True)
def beam(frame: Frame, spec: BeamSpec) -> Measurement:
    """Measure a beam; x/y use frame coordinates, diagonals/slopes local indices.

    With ``spec.expect`` the measure also reports whether the frame holds the
    expected beam. It reports only: no other scalar, overlay or sample is
    changed, blanked or flagged by the verdict.
    """
    from math import isfinite

    from geecs_data_utils.frames import Frame
    from geecs_analysis.algorithms.basic_beam_stats import (
        beam_profile_stats,
        flatten_beam_stats,
    )
    from geecs_analysis.algorithms.beam_slopes import compute_beam_slopes
    from geecs_analysis.measurement import Marker, Measurement, Projection

    if frame.data.ndim != 2:
        raise ValueError("Beam measurement requires a 2D frame")
    stats = beam_profile_stats(frame.data, tuple(axis.values for axis in frame.axes))
    scalars = flatten_beam_stats(
        stats,
        include=set(spec.enabled_stats) if spec.enabled_stats is not None else None,
    )
    if spec.compute_slopes:
        scalars.update(compute_beam_slopes(frame.data))
    if spec.expect is not None:
        scalars.update(_verdict(frame.data, stats.image.total, spec.expect))
    overlays = [
        Projection(
            "projection_x",
            1,
            Frame.from_array(
                frame.data.sum(axis=0),
                axes=(frame.axes[1],),
                shot=frame.shot,
                unit=frame.unit,
            ),
        ),
        Projection(
            "projection_y",
            0,
            Frame.from_array(
                frame.data.sum(axis=1),
                axes=(frame.axes[0],),
                shot=frame.shot,
                unit=frame.unit,
            ),
        ),
    ]
    if isfinite(stats.x.CoM) and isfinite(stats.y.CoM):
        overlays.append(Marker("com", stats.x.CoM, stats.y.CoM))
    return Measurement(scalars=scalars, frame=frame, overlays=tuple(overlays))
