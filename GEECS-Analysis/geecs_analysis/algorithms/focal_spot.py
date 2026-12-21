"""A small laser focal spot on a large, noisy camera: its widths without the noise.

A focal spot covers a few hundred pixels of a frame of millions, so the
energy in it is small against what the noise and a residual pedestal add
up to over the whole frame: a pedestal of 0.05 counts a pixel over two
million pixels is a fifth of a typical spot's energy, and its share of a
second moment grows with the fourth power of the integration radius. A
second moment of the whole frame measures the background, not the spot.
The spot's own halo (light scattered out of the core, a few counts a
pixel for hundreds of µm) is real light, but it carries a few percent of
the energy and most of the second moment: a width that includes it does
not show the focus. So the rule here is to measure the spot where it is
above the noise, and to say how much lies outside that:

1. **Pedestal and noise.** The frame is expected already dark-subtracted
   (a background scan's mean). What is left far from the spot — the mean
   of every pixel farther than ``pedestal_radius`` from the peak — is the
   residual pedestal, subtracted; the noise is 1.4826 × the median absolute
   deviation of those pixels (robust to a stray hot pixel).
2. **Centre.** The peak of the frame smoothed by ``smoothing`` pixels.
3. **The noise-floor radius R*.** The first radius at which the
   azimuthal mean of the frame, averaged over ``profile_window`` pixels of
   radius, falls below ``floor_sigmas`` standard errors of that mean
   (noise / √pixels). R* is where the spot, halo included, meets the
   noise; it grows with defocus by itself, so no ROI is chosen by hand.
4. **Encircled energy.** Summed from the centre out; ``ee_r50`` and
   ``ee_r865`` are the radii holding 50 % and 86.5 % of the energy within
   R*. ``ee_beyond`` = EE(``ee_check`` × R*) / EE(R*) − 1 says whether
   the curve has flattened: a few percent at most when the background is
   right, more when a pedestal is left (it grows with the area).
5. **Core second moments** (``core_2sigma_*``): the frame median-filtered
   over ``median`` pixels, each pixel above ``core_sigmas`` × noise kept,
   within R*. The threshold scales with the noise, not a count, so it
   carries over between gains and exposures. This is the focus-sensitive
   width (the halo is cut), and the one a GEECS camera's own ``2ndmom``
   values and earlier analyses report.
6. **Full second moments** (``full_2sigma_*``): every pixel within R*,
   unfiltered — the halo-inclusive width (ISO 11146's definition, with the
   integration area set by the noise floor rather than by iterating on the
   width, which does not converge when a halo is present).
   ``core_fraction`` is the core's share of the energy within R*.

Widths are 2σ (twice the rms) along x, y and the two diagonals, plus the
principal axes and the major axis's angle. ``x45`` is the diagonal along
which column and row grow together, (1, 1)/√2 in (column, row): 45°
counterclockwise from x with y upward, clockwise as the image is displayed
(rows downward). ``y45`` is the other diagonal; for a round spot they
equal x and y. These are the x and y widths of the image rotated 45°
counterclockwise as displayed (``scipy.ndimage.rotate(image, 45)``,
``PIL.Image.rotate(45)``), computed from the moments without
interpolating the image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from geecs_analysis.algorithms.hot_pixels import NOISE_FLOOR

#: 1.4826 × MAD is the standard deviation of normally distributed noise.
MAD_TO_SIGMA = 1.4826

#: The fewest pixels the pedestal and the noise are taken from; with fewer
#: beyond ``pedestal_radius``, the farthest quarter of the frame is used.
MIN_PEDESTAL_PIXELS = 1000


@dataclass(frozen=True)
class FocalSpotSettings:
    """The algorithm's knobs, in pixels (see the module docstring for each)."""

    smoothing: float = 2.0
    pedestal_radius: float = 400.0
    profile_window: int = 8
    floor_sigmas: float = 3.0
    median: int = 5
    core_sigmas: float = 4.0
    ee_check: float = 1.5


@dataclass(frozen=True)
class SecondMoments:
    """Centroid and covariance of a weighted pixel set, in pixels."""

    x0: float
    y0: float
    vxx: float
    vyy: float
    vxy: float

    def widths(self) -> dict[str, float]:
        """2σ along x, y, the diagonals and the principal axes; the major axis's angle.

        ``x45`` is (1, 1)/√2 in (column, row): its variance is
        (vxx + vyy)/2 + vxy (the module docstring has the convention). The
        angle is counterclockwise from x as the image is displayed.
        """
        mean = (self.vxx + self.vyy) / 2
        half = math.hypot((self.vxx - self.vyy) / 2, self.vxy)
        major, minor = mean + half, mean - half
        # The displayed angle: counterclockwise from x with rows downward.
        angle = -0.5 * math.degrees(math.atan2(2 * self.vxy, self.vxx - self.vyy))
        return {
            "x": _two_sigma(self.vxx),
            "y": _two_sigma(self.vyy),
            "x45": _two_sigma(mean + self.vxy),
            "y45": _two_sigma(mean - self.vxy),
            "major": _two_sigma(major),
            "minor": _two_sigma(minor),
            "angle": angle,
        }


@dataclass(frozen=True)
class FocalSpot:
    """One frame's spot, in pixels and counts (the measure scales lengths)."""

    peak: float
    x0: float
    y0: float
    pedestal: float
    noise: float
    floor_radius: float
    floor_reached: bool
    ee_r50: float
    ee_r865: float
    ee_beyond: float
    core: SecondMoments | None
    full: SecondMoments | None
    core_fraction: float
    corrected: np.ndarray
    notes: tuple[str, ...] = ()


def _two_sigma(variance: float) -> float:
    return 2.0 * math.sqrt(variance) if variance > 0 else math.nan


def second_moments(
    image: np.ndarray, rows: np.ndarray, cols: np.ndarray
) -> SecondMoments | None:
    """Centroid and covariance of ``image`` over its pixels (``None`` when it sums to ≤ 0)."""
    total = float(image.sum())
    if not total > 0:
        return None
    x0 = float((image * cols).sum() / total)
    y0 = float((image * rows).sum() / total)
    dx, dy = cols - x0, rows - y0
    return SecondMoments(
        x0,
        y0,
        float((image * dx * dx).sum() / total),
        float((image * dy * dy).sum() / total),
        float((image * dx * dy).sum() / total),
    )


def _pedestal(
    data: np.ndarray,
    finite: np.ndarray,
    radius: np.ndarray,
    settings: FocalSpotSettings,
    notes: list[str],
) -> tuple[float, float]:
    """The residual pedestal (mean) and the noise (1.4826 × MAD) far from the peak."""
    far = finite & (radius > settings.pedestal_radius)
    if far.sum() < MIN_PEDESTAL_PIXELS:
        far = finite & (radius >= np.quantile(radius[finite], 0.75))
        notes.append(
            f"fewer than {MIN_PEDESTAL_PIXELS} pixels beyond "
            f"{settings.pedestal_radius:g} px of the peak; the pedestal is "
            "taken from the farthest quarter of the frame"
        )
    values = data[far]
    noise = MAD_TO_SIGMA * np.median(np.abs(values - np.median(values)))
    if not noise >= NOISE_FLOOR:
        # Never below one count, as hot_pixels: a zero MAD (more than half the
        # far pixels on one value, an integer frame with no dark subtracted)
        # would put R* at the frame's edge.
        notes.append(
            f"the noise beyond the spot is below {NOISE_FLOOR:g} count "
            f"(MAD {noise:.3g}); {NOISE_FLOOR:g} is used"
        )
        noise = NOISE_FLOOR
    return float(values.mean()), float(noise)


def _floor(
    corrected: np.ndarray,
    finite: np.ndarray,
    radius: np.ndarray,
    noise: float,
    settings: FocalSpotSettings,
) -> tuple[np.ndarray, float, bool]:
    """Per-ring sums, the noise-floor radius R*, and whether the profile reached it."""
    ring = radius.astype(np.int64)
    counts = np.bincount(ring[finite], minlength=int(ring.max()) + 1)
    sums = np.bincount(ring.ravel(), corrected.ravel(), minlength=counts.size)
    window = max(int(settings.profile_window), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.nan_to_num(sums / counts)
        smoothed = np.convolve(profile, np.ones(window) / window, mode="same")
        stderr = noise / np.sqrt(np.convolve(counts, np.ones(window), mode="same"))
    below = np.flatnonzero(
        (smoothed < settings.floor_sigmas * stderr) & (np.arange(counts.size) > window)
    )
    if below.size:
        return sums, float(below[0]), True
    return sums, float(counts.size - 1), False


def measure_focal_spot(
    frame: np.ndarray, settings: FocalSpotSettings = FocalSpotSettings()
) -> FocalSpot:
    """Measure one dark-subtracted frame (the module docstring is the method).

    Returns the spot in pixel units with the pedestal-corrected frame. A
    frame with no spot above the noise still returns, its widths NaN and a
    note saying why; the floor radius is the largest radius in the frame
    when the profile never meets the floor (``floor_reached`` false).
    """
    from scipy import ndimage

    data = np.asarray(frame, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("A focal spot is measured on a 2D frame")
    finite = np.isfinite(data)
    data = np.where(finite, data, 0.0)
    notes: list[str] = []
    smooth = ndimage.gaussian_filter(data, settings.smoothing)
    py, px = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    rows, cols = np.indices(data.shape, dtype=np.float64)
    radius = np.hypot(cols - px, rows - py)

    pedestal, noise = _pedestal(data, finite, radius, settings, notes)
    corrected = np.where(finite, data - pedestal, 0.0)
    peak = float(smooth[py, px] - pedestal)
    sums, floor_radius, floor_reached = _floor(
        corrected, finite, radius, noise, settings
    )
    if not floor_reached:
        notes.append("the profile never falls to the noise floor inside the frame")

    encircled = np.cumsum(sums)
    within = encircled[int(floor_radius)]
    check = int(min(round(settings.ee_check * floor_radius), encircled.size - 1))
    if within > 0:
        ee_r50 = float(np.searchsorted(encircled, 0.5 * within))
        ee_r865 = float(np.searchsorted(encircled, 0.865 * within))
        ee_beyond = float(encircled[check] / within - 1.0)
    else:
        ee_r50 = ee_r865 = ee_beyond = math.nan
        notes.append("no energy above the pedestal within the noise floor")

    inside = finite & (radius <= floor_radius)
    full = second_moments(corrected[inside], rows[inside], cols[inside])
    filtered = ndimage.median_filter(corrected, size=max(int(settings.median), 1))
    core_mask = inside & (filtered > settings.core_sigmas * noise)
    core = second_moments(filtered[core_mask], rows[core_mask], cols[core_mask])
    if core is None:
        notes.append(
            f"no pixel above {settings.core_sigmas:g} × the noise ({noise:.3g}); "
            "no core widths"
        )
    core_fraction = (
        float(filtered[core_mask].sum() / within) if within > 0 and core else math.nan
    )
    centre = core or full
    return FocalSpot(
        peak=peak,
        x0=centre.x0 if centre else float(px),
        y0=centre.y0 if centre else float(py),
        pedestal=pedestal,
        noise=noise,
        floor_radius=floor_radius,
        floor_reached=floor_reached,
        ee_r50=ee_r50,
        ee_r865=ee_r865,
        ee_beyond=ee_beyond,
        core=core,
        full=full,
        core_fraction=core_fraction,
        corrected=corrected,
        notes=tuple(notes),
    )


def centred_crop(image: np.ndarray, x0: float, y0: float, half: int) -> np.ndarray:
    """A ``2·half + 1`` square of ``image`` centred on the nearest pixel, zero outside."""
    out = np.zeros((2 * half + 1, 2 * half + 1), dtype=np.float64)
    cy, cx = int(round(y0)), int(round(x0))
    top, left = cy - half, cx - half
    r0, c0 = max(top, 0), max(left, 0)
    r1 = min(cy + half + 1, image.shape[0])
    c1 = min(cx + half + 1, image.shape[1])
    if r1 > r0 and c1 > c0:
        out[r0 - top : r1 - top, c0 - left : c1 - left] = image[r0:r1, c0:c1]
    return out
