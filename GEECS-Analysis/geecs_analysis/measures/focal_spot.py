"""A laser focal spot on a camera: core and halo-inclusive widths, encircled energy.

The method is :mod:`geecs_analysis.algorithms.focal_spot`: the residual
pedestal and the noise from far pixels, the noise-floor radius from the
azimuthal profile, encircled energy within it, the core's second moments
above a noise-scaled threshold and the full second moments within the
floor radius. The frame should already be dark-subtracted (a
``background_frame`` step over a background scan's mean); the measure
removes only what is left.

The processed frame becomes a ``2·crop + 1`` pixel square centred on the
spot (zero outside the camera), its axes the offset from the centre in µm
when ``pixel_size_um`` is set, else in pixels: every shot's frame has one
shape, so a bin's frames average with the spots on top of each other, and a
figure shows the spot, not the camera.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Mapping, Optional

from pydantic import Field

from geecs_analysis.registry import MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_analysis.measurement import Measurement

_LENGTH = "in µm (pixels when pixel_size_um is unset)"
_AXES = {
    "x": "x",
    "y": "y",
    "x45": "the diagonal (1, 1)/√2 in (column, row): 45° counterclockwise from x with y up",
    "y45": "the other diagonal, (1, −1)/√2 in (column, row)",
    "major": "the major principal axis",
    "minor": "the minor principal axis",
}
SCALAR_DOCS: dict[str, str] = {
    "peak_counts": "Peak of the frame smoothed by `smoothing` px, above the residual pedestal, in counts",
    "x0": "Core centroid, column, in the frame's own coordinates (the camera's pixels unless calibrated; an roi step keeps them)",
    "y0": "Core centroid, row, in the frame's own coordinates (the camera's pixels unless calibrated; an roi step keeps them)",
    "pedestal": "Residual pedestal subtracted (the mean of the pixels beyond pedestal_radius), in counts",
    "noise": "Pixel noise, 1.4826 × the MAD of the pixels beyond pedestal_radius, in counts",
    "floor_radius": f"Noise-floor radius R*: where the azimuthal mean meets floor_sigmas standard errors, {_LENGTH}",
    "floor_reached": "1 when the profile meets the noise floor inside the frame, else 0",
    "ee_r50": f"Radius holding 50% of the energy within R*, {_LENGTH}",
    "ee_r865": f"Radius holding 86.5% of the energy within R* (the 1/e² radius of a Gaussian), {_LENGTH}",
    "ee_beyond": "EE(ee_check·R*)/EE(R*) − 1: near 0 when the background is right, growing when a pedestal is left",
    "core_fraction": "The core's share (pixels above core_sigmas × noise) of the energy within R*",
    **{
        f"core_2sigma_{axis}": f"Twice the rms width of the core along {text}, {_LENGTH}"
        for axis, text in _AXES.items()
    },
    "core_angle": "Angle of the core's major axis, counterclockwise from x as displayed, in degrees",
    **{
        f"full_2sigma_{axis}": f"Twice the rms width of every pixel within R* (halo included) along {text}, {_LENGTH}"
        for axis, text in _AXES.items()
    },
    "full_angle": "Angle of the halo-inclusive major axis, counterclockwise from x as displayed, in degrees",
}

#: The scalars that are lengths (scaled by ``pixel_size_um``).
LENGTHS = frozenset(
    {"floor_radius", "ee_r50", "ee_r865"}
    | {f"{kind}_2sigma_{axis}" for kind in ("core", "full") for axis in _AXES}
)


class FocalSpotSpec(MeasureSpec):
    """Measure a focal spot where it stands above the noise (algorithms.focal_spot)."""

    kind: Literal["focal_spot"] = "focal_spot"
    scalar_docs: ClassVar[Mapping[str, str]] = SCALAR_DOCS
    pixel_size_um: Optional[float] = Field(
        None,
        gt=0,
        description="Camera pixel size at the object, in µm; unset reports lengths in pixels.",
    )
    smoothing: float = Field(
        2.0,
        gt=0,
        description="Gaussian smoothing (px) for finding the peak; the widths use the unsmoothed frame.",
    )
    pedestal_radius: float = Field(
        400.0,
        gt=0,
        description="Pixels farther than this (px) from the peak give the residual pedestal and the noise.",
    )
    floor_sigmas: float = Field(
        3.0,
        gt=0,
        description="The noise floor: the azimuthal mean below this many standard errors ends R*.",
    )
    profile_window: int = Field(
        8,
        ge=1,
        description="Radial window (px) the azimuthal mean is averaged over before the floor test.",
    )
    median: int = Field(
        5,
        ge=1,
        description="Median filter size (px) applied before the core threshold.",
    )
    core_sigmas: float = Field(
        4.0,
        gt=0,
        description="Core pixels are above this many noise standard deviations (after the median filter).",
    )
    ee_check: float = Field(
        1.5,
        gt=1,
        description="ee_beyond compares the encircled energy at this multiple of R* with that at R*.",
    )
    crop: int = Field(
        150,
        ge=8,
        description="Half-width (px) of the square around the spot kept as the processed frame.",
    )

    def emitted_scalars(self) -> frozenset[str]:
        """Every scalar the measure writes."""
        return frozenset(SCALAR_DOCS)


@measure(FocalSpotSpec, ndim={2})
def focal_spot(frame: Frame, spec: FocalSpotSpec) -> Measurement:
    """Measure the spot; the frame becomes the centred crop with projections."""
    import math

    import numpy as np
    from geecs_data_utils.frames import Axis, Frame

    from geecs_analysis.algorithms.axis_coordinates import coordinate_at
    from geecs_analysis.algorithms.focal_spot import (
        FocalSpotSettings,
        centred_crop,
        measure_focal_spot,
    )
    from geecs_analysis.measurement import Marker, Measurement, Projection

    if frame.data.ndim != 2:
        raise ValueError("The focal_spot measure requires a 2D frame")
    spot = measure_focal_spot(
        frame.data,
        FocalSpotSettings(
            smoothing=spec.smoothing,
            pedestal_radius=spec.pedestal_radius,
            profile_window=spec.profile_window,
            floor_sigmas=spec.floor_sigmas,
            median=spec.median,
            core_sigmas=spec.core_sigmas,
            ee_check=spec.ee_check,
        ),
    )
    nan = math.nan
    yaxis, xaxis = frame.axes
    scalars: dict[str, float] = {
        "peak_counts": spot.peak,
        "x0": coordinate_at(xaxis.values, spot.x0),
        "y0": coordinate_at(yaxis.values, spot.y0),
        "pedestal": spot.pedestal,
        "noise": spot.noise,
        "floor_radius": spot.floor_radius,
        "floor_reached": 1.0 if spot.floor_reached else 0.0,
        "ee_r50": spot.ee_r50,
        "ee_r865": spot.ee_r865,
        "ee_beyond": spot.ee_beyond,
        "core_fraction": spot.core_fraction,
    }
    for kind, moments in (("core", spot.core), ("full", spot.full)):
        widths = moments.widths() if moments is not None else {}
        for axis in _AXES:
            scalars[f"{kind}_2sigma_{axis}"] = widths.get(axis, nan)
        scalars[f"{kind}_angle"] = widths.get("angle", nan)
    scale = spec.pixel_size_um or 1.0
    for key in LENGTHS:
        scalars[key] *= scale

    unit = "µm" if spec.pixel_size_um else "px"
    crop = centred_crop(spot.corrected, spot.x0, spot.y0, spec.crop)
    offsets = np.arange(-spec.crop, spec.crop + 1, dtype=np.float64) * scale
    axes = (Axis(offsets, unit=unit, label="y"), Axis(offsets, unit=unit, label="x"))
    out = Frame.from_array(crop, axes=axes, shot=frame.shot, unit=frame.unit)
    overlays = (
        Projection(
            "projection_x",
            1,
            Frame.from_array(crop.sum(axis=0), axes=(axes[1],), unit=frame.unit),
        ),
        Projection(
            "projection_y",
            0,
            Frame.from_array(crop.sum(axis=1), axes=(axes[0],), unit=frame.unit),
        ),
        # The crop is centred on the nearest pixel; the marker is the sub-pixel centroid.
        Marker(
            "com",
            (spot.x0 - round(spot.x0)) * scale,
            (spot.y0 - round(spot.y0)) * scale,
        ),
    )
    return Measurement(scalars=scalars, frame=out, overlays=overlays, notes=spot.notes)
