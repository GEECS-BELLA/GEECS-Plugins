"""A beam on a screen behind a circular aperture: the fitted beam and the image without the aperture.

The fit and the reconstruction are :mod:`geecs_analysis.algorithms.aperture_beam`:
a Gaussian beam through an elliptical hole with an erf edge, the part that
hits the aperture transmitted and blurred by scattering. The measured frame
becomes the reconstruction — the frame's own pixels inside the hole, the
fitted unscattered beam outside, joined continuously at the edge — written
per shot under the analysis folder (``-recon``) in the raw data's format.
The hole and the scattering are hardware constants in the spec, in pixel
indices of the processed frame (a ``roi`` step before this measure moves the
hole's centre with it).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Mapping

from pydantic import Field

from geecs_analysis.registry import AnalysisImage, MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_analysis.measurement import Measurement

SCALAR_DOCS: dict[str, str] = {
    "beam_amplitude": "Peak of the fitted unscattered Gaussian beam above the background, in counts",
    "beam_x0": "Fitted beam centre, column, in frame coordinates (pixels unless calibrated)",
    "beam_y0": "Fitted beam centre, row, in frame coordinates (pixels unless calibrated)",
    "beam_sigma_x": "Fitted beam rms width along x, in pixels",
    "beam_sigma_y": "Fitted beam rms width along y, in pixels",
    "background": "Fitted constant background, in counts",
    "fit_r2": "r² of the screen model on the binned image within the fit radius",
    "inside_fraction": "Fraction of the reconstructed beam (above the background) that lies inside the hole",
    "x_CoM": "Centroid of the reconstructed beam above the background, column, in frame coordinates",
    "y_CoM": "Centroid of the reconstructed beam above the background, row, in frame coordinates",
    "recon_total": "Sum of the reconstructed image above the background, in counts",
    "edge_step_rms": "Rms over directions of the measured edge less the scaled beam there, in counts",
}

#: The reconstruction, per shot, under ``analysis/ScanNNN/<output name>-recon/``.
ANALYSIS_IMAGES = (AnalysisImage("-recon", "frame"),)


class ApertureBeamSpec(MeasureSpec):
    """Fit a Gaussian beam seen through a scattering aperture; reconstruct the image without it."""

    kind: Literal["aperture_beam"] = "aperture_beam"
    scalar_docs: ClassVar[Mapping[str, str]] = SCALAR_DOCS
    hole_x: float = Field(
        ..., description="Hole centre, column index of the processed frame."
    )
    hole_y: float = Field(
        ..., description="Hole centre, row index of the processed frame."
    )
    hole_rx: float = Field(..., gt=0, description="Hole semi-axis along x, in pixels.")
    hole_ry: float = Field(..., gt=0, description="Hole semi-axis along y, in pixels.")
    edge_width: float = Field(
        ..., gt=0, description="Rms width of the hole's edge (an erf), in pixels."
    )
    transmission: float = Field(
        ...,
        ge=0,
        description="Signal per unit beam of the part that hits the aperture, relative to the direct beam.",
    )
    scatter_sigma: float = Field(
        ..., gt=0, description="Rms of the scattering blur on the screen, in pixels."
    )
    binning: int = Field(
        5,
        ge=1,
        le=20,
        description="Side of the square blocks the fit averages over, in pixels.",
    )
    fit_radius: float = Field(
        1.9,
        gt=1,
        description="Fit only blocks within this radius, in units of the hole's.",
    )
    median: int = Field(
        5,
        ge=1,
        description="Median filter side for the fit's copy of the frame (1: off); the output is unfiltered.",
    )
    angle_bins: int = Field(
        12,
        ge=4,
        le=72,
        description="Directions around the hole over which the beam's shape is matched at the edge.",
    )
    min_amplitude: float = Field(
        0.0,
        ge=0,
        description="Below this fitted amplitude (counts) the frame is returned unchanged and the fit scalars are NaN.",
    )

    def emitted_scalars(self) -> frozenset[str]:
        """Every scalar is emitted on every shot (NaN when the beam is too weak)."""
        return frozenset(SCALAR_DOCS)


def _coordinate(axis, index: float) -> float:
    """A fractional sample index mapped onto an axis' coordinates (extrapolated linearly)."""
    import numpy as np

    values = np.asarray(axis.values, dtype=float)
    n = len(values)
    if n < 2:
        return float(values[0]) if n else float("nan")
    if 0 <= index <= n - 1:
        return float(np.interp(index, np.arange(n), values))
    end = 0 if index < 0 else n - 1
    step = values[1] - values[0] if index < 0 else values[-1] - values[-2]
    return float(values[end] + (index - end) * step)


@measure(ApertureBeamSpec, ndim={2}, analysis_images=ANALYSIS_IMAGES)
def aperture_beam(frame: Frame, spec: ApertureBeamSpec) -> Measurement:
    """Fit the beam, reconstruct the frame outside the hole, and measure the reconstruction.

    The frame inside the hole is returned bit for bit (as float64); the
    hole's outline is drawn as segments and the fitted centre as a marker.
    """
    import numpy as np

    from geecs_data_utils.frames import Frame
    from geecs_analysis.algorithms.aperture_beam import Aperture, ApertureModel
    from geecs_analysis.measurement import Marker, Measurement, Segment

    if frame.data.ndim != 2:
        raise ValueError("aperture_beam requires a 2D frame")
    image = np.asarray(frame.data, dtype=float)
    model = ApertureModel(
        image.shape,
        Aperture(spec.hole_x, spec.hole_y, spec.hole_rx, spec.hole_ry, spec.edge_width),
        spec.transmission,
        spec.scatter_sigma,
        binning=spec.binning,
        fit_radius=spec.fit_radius,
        median=spec.median,
    )
    yaxis, xaxis = frame.axes
    theta = np.linspace(0, 2 * np.pi, 37)
    hx = spec.hole_x + spec.hole_rx * np.cos(theta)
    hy = spec.hole_y + spec.hole_ry * np.sin(theta)
    points = [(_coordinate(xaxis, x), _coordinate(yaxis, y)) for x, y in zip(hx, hy)]
    overlays = [Segment(f"hole_{k:02d}", *points[k], *points[k + 1]) for k in range(36)]
    nan = float("nan")
    scalars = dict.fromkeys(SCALAR_DOCS, nan)
    notes: list[str] = []
    filtered = model.filtered(image)
    fit = model.fit(image, filtered)
    if not np.isfinite(fit.amplitude) or fit.amplitude < spec.min_amplitude:
        notes.append(
            f"Fitted amplitude {fit.amplitude:.3g} below {spec.min_amplitude:g}: "
            "frame returned unchanged"
        )
        out = Frame(image, frame.axes, frame.shot, frame.unit, frame.label)
        return Measurement(scalars, out, tuple(overlays), tuple(notes))
    reconstruction, info = model.reconstruct(
        image, fit, angle_bins=spec.angle_bins, filtered=filtered
    )
    signal = np.clip(reconstruction - fit.background, 0, None)
    total = float(signal.sum())
    yy, xx = np.indices(image.shape)
    x0 = _coordinate(xaxis, fit.x0)
    y0 = _coordinate(yaxis, fit.y0)
    scalars.update(
        beam_amplitude=fit.amplitude,
        beam_x0=x0,
        beam_y0=y0,
        beam_sigma_x=fit.sigma_x,
        beam_sigma_y=fit.sigma_y,
        background=fit.background,
        fit_r2=fit.r2,
        recon_total=total,
        edge_step_rms=info["edge_step_rms"],
    )
    if total > 0:
        scalars.update(
            inside_fraction=float(signal[model.inside].sum() / total),
            x_CoM=_coordinate(xaxis, float((xx * signal).sum() / total)),
            y_CoM=_coordinate(yaxis, float((yy * signal).sum() / total)),
        )
    if np.isfinite(x0) and np.isfinite(y0):
        overlays.append(Marker("beam", x0, y0))
    out = Frame(reconstruction, frame.axes, frame.shot, frame.unit, frame.label)
    return Measurement(scalars, out, tuple(overlays), tuple(notes))
