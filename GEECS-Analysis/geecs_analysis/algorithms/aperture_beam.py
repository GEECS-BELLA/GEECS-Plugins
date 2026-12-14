"""A beam imaged on a screen behind a circular aperture: fit, then reconstruct what the hole cut off.

The screen sees the beam through an elliptical hole. Inside the hole the
beam lands as it is; the part that hits the aperture's material is
transmitted with a gain ``t`` and blurred by scattering (a Gaussian kernel of
rms ``sigma``), so outside the hole the screen shows a broad, weaker halo.
The model of the screen, for a Gaussian beam ``G`` of amplitude ``A``::

    screen = A * [G * M + t * ((G * (1 - M)) conv K_sigma)] + b

``M`` is the hole's transmission, 1 inside and 0 outside, with an erf edge of
rms width ``w`` pixels; ``b`` a constant background. The hole, ``t``,
``sigma`` and ``w`` are hardware constants; ``A``, the beam's centre and
widths and ``b`` are fitted per shot on a binned copy of the image.

The reconstruction is the screen with no aperture:

- inside the hole (normalised radius below 1) the measured pixels, untouched;
- outside, ``b + c(theta) * A * G``: the fitted unscattered beam, scaled per
  direction by ``c(theta)``, the data over the model on a ring just inside
  the edge (so a beam that is not quite Gaussian keeps its measured shape
  where the hole shows it);
- plus ``d(theta) * exp(-s / (2 w))``, ``s`` the distance past the edge and
  ``d`` the measured edge value less the scaled beam there, so the image is
  continuous across the edge and the correction dies away within a few ``w``.

Coordinates are pixel indices of the image as given (column ``x``, row ``y``).
Pure numerics: no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    median_filter,
)
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.special import erfc

#: The per-shot fit's parameters, in the solver's order.
FIT_PARAMETERS = ("amplitude", "x0", "y0", "sigma_x", "sigma_y", "background")


@dataclass(frozen=True)
class Aperture:
    """The hole: centre and semi-axes in pixels, and its edge's rms width."""

    x: float
    y: float
    rx: float
    ry: float
    edge_width: float


@dataclass(frozen=True)
class BeamFit:
    """One shot's fitted beam (pixels, counts) and the fit's r² on the binned image."""

    amplitude: float
    x0: float
    y0: float
    sigma_x: float
    sigma_y: float
    background: float
    r2: float


def _gauss(x, y, x0, y0, sx, sy):
    return np.exp(-0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2))


class ApertureModel:
    """The screen model for one image shape; fit and reconstruct shots of that shape.

    ``binning`` is the side of the square blocks the fit averages over (the
    image is cropped to a multiple of it); ``fit_radius`` the normalised
    radius, in units of the hole, beyond which binned pixels are ignored by
    the fit. ``median`` is the side of the median filter applied to the
    fit's copy of the image only (hot pixels; 1 turns it off).
    """

    def __init__(
        self,
        shape: tuple[int, int],
        aperture: Aperture,
        transmission: float,
        scatter_sigma: float,
        *,
        binning: int = 5,
        fit_radius: float = 1.9,
        median: int = 5,
    ) -> None:
        if len(shape) != 2 or min(shape) < 2 * binning:
            raise ValueError(f"Image {shape} is too small for {binning}-pixel binning")
        if min(aperture.rx, aperture.ry, aperture.edge_width) <= 0:
            raise ValueError("The aperture's semi-axes and edge width must be positive")
        if scatter_sigma <= 0 or transmission < 0:
            raise ValueError(
                "The scatter sigma must be positive, the transmission >= 0"
            )
        self.shape = (int(shape[0]), int(shape[1]))
        self.aperture = aperture
        self.transmission = float(transmission)
        self.binning = int(binning)
        self.median = int(median)
        ny, nx = self.shape[0] // binning, self.shape[1] // binning
        offset = (binning - 1) / 2
        self._yb, self._xb = np.mgrid[:ny, :nx].astype(float) * binning + offset
        rho_b = self.rho(self._xb, self._yb)
        self._mb = self.transmission_at(rho_b)
        self._fit_mask = rho_b < fit_radius
        self._inside_b = rho_b < 1
        half = int(np.ceil(4 * scatter_sigma / binning))
        k = np.arange(-half, half + 1) * float(binning)
        self._kernel = np.exp(
            -0.5 * (k[:, None] ** 2 + k[None, :] ** 2) / scatter_sigma**2
        )
        self._kernel /= self._kernel.sum()
        yy, xx = np.mgrid[: self.shape[0], : self.shape[1]].astype(float)
        self._x, self._y = xx, yy
        self._rho = self.rho(xx, yy)
        self._dist = (self._rho - 1) * np.sqrt(aperture.rx * aperture.ry)
        self._theta = np.arctan2(yy - aperture.y, xx - aperture.x)

    # -- geometry ---------------------------------------------------------

    def rho(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Normalised radius in the hole's ellipse: 1 on its edge."""
        a = self.aperture
        return np.hypot((x - a.x) / a.rx, (y - a.y) / a.ry)

    def transmission_at(self, rho: np.ndarray) -> np.ndarray:
        """The hole's transmission ``M``: 1 well inside, 1/2 on the edge, 0 well outside."""
        a = self.aperture
        distance = (rho - 1) * np.sqrt(a.rx * a.ry)
        return 0.5 * erfc(distance / (np.sqrt(2) * a.edge_width))

    @property
    def inside(self) -> np.ndarray:
        """The full-resolution pixels inside the hole (normalised radius below 1)."""
        return self._rho < 1

    # -- model ------------------------------------------------------------

    def _scattered(self, g: np.ndarray) -> np.ndarray:
        return fftconvolve(g * (1 - self._mb), self._kernel, mode="same")

    def screen_binned(self, params) -> np.ndarray:
        """The model screen on the binned grid for ``FIT_PARAMETERS`` values."""
        amplitude, x0, y0, sx, sy, background = params
        g = _gauss(self._xb, self._yb, x0, y0, sx, sy)
        direct = g * self._mb + self.transmission * self._scattered(g)
        return amplitude * direct + background

    def _bin(self, image: np.ndarray) -> np.ndarray:
        b = self.binning
        ny, nx = self._xb.shape
        return image[: ny * b, : nx * b].reshape(ny, b, nx, b).mean((1, 3))

    def _filtered(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image, dtype=float)
        return median_filter(image, self.median) if self.median > 1 else image

    def filtered(self, image: np.ndarray) -> np.ndarray:
        """The median-filtered copy the fit and the shape match read (compute once, pass to both)."""
        image = np.asarray(image, dtype=float)
        if image.shape != self.shape:
            raise ValueError(
                f"Image {image.shape} differs from the model's {self.shape}"
            )
        return self._filtered(image)

    def fit(self, image: np.ndarray, filtered: np.ndarray | None = None) -> BeamFit:
        """Fit the beam to one image: least squares on the binned, median-filtered copy."""
        if filtered is None:
            filtered = self.filtered(image)
        binned = self._bin(filtered)
        inside = np.where(self._inside_b, binned, -np.inf)
        iy, ix = np.unravel_index(int(np.argmax(inside)), binned.shape)
        floor = (
            float(np.median(binned[~self._inside_b]))
            if (~self._inside_b).any()
            else 0.0
        )
        h, w = self.shape
        start = [
            max(binned[iy, ix] - floor, 1.0),
            self._xb[iy, ix],
            self._yb[iy, ix],
            self.aperture.rx / 2,
            self.aperture.ry / 2,
            floor,
        ]
        lower = [0, -w, -h, 2, 2, -np.inf]
        upper = [np.inf, 2 * w, 2 * h, 2 * w, 2 * h, np.inf]
        target = binned[self._fit_mask]
        result = least_squares(
            lambda q: self.screen_binned(q)[self._fit_mask] - target,
            start,
            bounds=(lower, upper),
            x_scale="jac",
        )
        spread = ((target - target.mean()) ** 2).sum()
        r2 = 1 - (result.fun**2).sum() / spread if spread > 0 else float("nan")
        return BeamFit(*(float(v) for v in result.x), r2=float(r2))

    def beam(self, fit: BeamFit) -> np.ndarray:
        """The fitted unscattered beam ``A * G`` at full resolution, without background."""
        return fit.amplitude * _gauss(
            self._x, self._y, fit.x0, fit.y0, fit.sigma_x, fit.sigma_y
        )

    def screen(self, fit: BeamFit) -> np.ndarray:
        """The model screen at full resolution (the scattered part upsampled from the bins)."""
        b = self.binning
        g = _gauss(self._xb, self._yb, fit.x0, fit.y0, fit.sigma_x, fit.sigma_y)
        scattered = np.kron(self._scattered(g), np.ones((b, b)))
        pad = (
            (0, self.shape[0] - scattered.shape[0]),
            (0, self.shape[1] - scattered.shape[1]),
        )
        scattered = np.pad(scattered, pad, mode="edge")
        direct = self.beam(fit) * self.transmission_at(self._rho)
        return direct + fit.amplitude * self.transmission * scattered + fit.background

    # -- positions --------------------------------------------------------

    def core_centroid(
        self, filtered: np.ndarray, background: float, fraction: float = 0.5
    ) -> tuple[float, float]:
        """Centroid of the beam's core inside the hole, from the median-filtered frame.

        The frame is smoothed (2-pixel Gaussian), the background removed, and
        only what lies above ``fraction`` of its in-hole peak (the 99.5th
        percentile, so a stray pixel cannot set it) is weighted, inside the
        hole. Model-free, and blind to the halo outside the hole; a beam near
        the edge is pulled toward the hole's centre. NaN, NaN when nothing
        rises above the cut or no pixel lies in the hole.
        """
        inside = self.inside
        if not inside.any():
            return float("nan"), float("nan")
        signal = gaussian_filter(filtered, 2.0) - background
        peak = float(np.percentile(signal[inside], 99.5))
        weight = np.where(inside, np.clip(signal - fraction * peak, 0, None), 0.0)
        total = float(weight.sum())
        if peak <= 0 or total <= 0:
            return float("nan"), float("nan")
        return (
            float((self._x * weight).sum() / total),
            float((self._y * weight).sum() / total),
        )

    # -- reconstruction ---------------------------------------------------

    def reconstruct(
        self,
        image: np.ndarray,
        fit: BeamFit,
        *,
        angle_bins: int = 12,
        filtered: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """The image with no aperture: measured inside the hole, the fitted beam outside.

        Returns the reconstruction (float, the image's own pixels inside the
        hole bit for bit) and ``shape_min`` / ``shape_max`` (the range of the
        per-direction scale ``c``) and ``edge_step_rms`` (the rms over
        directions of the measured edge less the scaled beam there, in
        counts: how much the continuity term had to bridge).
        """
        image = np.asarray(image, dtype=float)
        if image.shape != self.shape:
            raise ValueError(
                f"Image {image.shape} differs from the model's {self.shape}"
            )
        width = self.aperture.edge_width
        if filtered is None:
            filtered = self._filtered(image)
        filtered = filtered - fit.background
        beam = self.beam(fit)
        model = self.screen(fit) - fit.background
        edges = np.linspace(-np.pi, np.pi, angle_bins + 1)
        sector = np.clip(np.digitize(self._theta, edges) - 1, 0, angle_bins - 1)
        ring = (self._dist > -3 * width) & (self._dist < -1.5 * width)
        rim = (self._dist > -2) & (self._dist <= 0)
        scale = np.ones(angle_bins)
        measured_edge = np.zeros(angle_bins)
        beam_edge = np.zeros(angle_bins)
        for k in range(angle_bins):
            here = sector == k
            data, expected = filtered[ring & here].sum(), model[ring & here].sum()
            if data > 0 and expected > 0:
                scale[k] = np.clip(data / expected, 0.3, 3.0)
            if (rim & here).any():
                measured_edge[k] = np.median(filtered[rim & here])
                beam_edge[k] = np.median(beam[rim & here])
        scale = np.exp(gaussian_filter1d(np.log(scale), 1.0, mode="wrap"))
        step = gaussian_filter1d(measured_edge - scale * beam_edge, 1.0, mode="wrap")
        centres = (edges[:-1] + edges[1:]) / 2
        wrapped = np.r_[centres - 2 * np.pi, centres, centres + 2 * np.pi]

        def around(values: np.ndarray) -> np.ndarray:
            return np.interp(self._theta, wrapped, np.tile(values, 3))

        decay = np.exp(-np.clip(self._dist, 0, None) / (2 * width))
        outside = fit.background + around(scale) * beam + around(step) * decay
        reconstruction = np.where(self.inside, image, outside)
        info = {
            "shape_min": float(scale.min()),
            "shape_max": float(scale.max()),
            "edge_step_rms": float(np.sqrt(np.mean(step**2))),
        }
        return reconstruction, info
