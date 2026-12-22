"""A quick SHG FROG retrieval in numpy, for a live view of a GRENOUILLE trace.

Principal-component generalised projections (Kane, IEEE JQE 35, 421 (1999)):
the trace fixes the magnitude of the signal field, the outer product of one
pulse with itself its form, and the two are imposed in turn. From a few seeded
starts the lowest error is kept, so a frame always gives the same answer
(unless a time limit cuts it short).

What the method cannot tell, whatever the program: the direction of time
(``E(t)`` and ``conj(E(-t))`` have one trace; :func:`orient` draws the longer
side late), and, between well separated pulses, their relative phase and height.

Phases are those of the physical pulse ``∫ S(w) exp(i phi(w)) exp(-i w t) dw``:
glass is positive GDD, a grating pair negative, and positive TOD puts the
satellites after the main peak.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from geecs_analysis.algorithms.hot_pixels import remove_hot_pixels

#: The speed of light, nm/fs.
C = 299.792458

#: Below this fraction of the peak a pulse or a spectrum has no phase to show,
#: and adds nothing to the rms width.
FLOOR = 0.02

#: A trace brighter than this fraction of its peak along this many pixels of the frame's edge is cut off there.
CUT, CUT_PIXELS = 0.1, 20
#: More than this fraction of the light outside the grid, and the pulse is too long for it.
SPILT = 0.015


class NoTrace(ValueError):
    """The frame holds no trace to retrieve from."""


@dataclass(frozen=True)
class Trace:
    """A trace on the retrieval's grid: `values` is ``[frequency, delay]``, peak 1, both axes centred."""

    values: np.ndarray
    delay: np.ndarray  # fs
    frequency: np.ndarray  # 1/fs, about `centre`
    centre: float  # the second harmonic's, 1/fs
    doubts: tuple[
        str, ...
    ] = ()  # why a pulse retrieved from it is wrong, however well it fits


@dataclass(frozen=True)
class Pulse:
    """A retrieved pulse: the field on ``delay``'s grid, its trace and the rms error between the two."""

    field: np.ndarray
    trace: np.ndarray
    error: float


def trace_light(
    image: np.ndarray, min_peak: float = 0.0
) -> tuple[np.ndarray, list[str]]:
    """The trace's own light, zero everywhere else, and what is doubtful about it.

    Raises
    ------
    NoTrace
        Nothing above the background, or no spot of a few pixels `min_peak` above it.
    """
    a = np.asarray(image, dtype=float)
    if a.ndim == 2 and np.isfinite(a).all():
        a = remove_hot_pixels(
            a
        )  # a lone bright pixel, however bright, is no light of the trace's
    if a.ndim != 2 or min(a.shape) < 41:
        raise ValueError("a FROG trace is an image of at least 41 pixels a side")
    border = np.concatenate(
        [a[:20].ravel(), a[-20:].ravel(), a[:, :20].ravel(), a[:, -20:].ravel()]
    )
    level = border.mean()
    # A 3 x 3 mean: what is left of the noise is not a trace.
    padded = np.pad(a, 1, mode="edge")
    smooth = (
        sum(
            padded[i : i + a.shape[0], j : j + a.shape[1]]
            for i in range(3)
            for j in range(3)
        )
        / 9
    )
    if not np.isfinite(smooth).all():
        raise NoTrace("no trace: the frame has values that are no numbers")
    # Light on most of some 3 x 3 pixels: a defect of a few, side by side, is not a trace.
    height = median_filter(a, size=3).max() - level
    # noise alone reaches about twice its own deviation over a whole frame of such medians
    if height < max(min_peak, 3 * border.std(), 1e-12):
        raise NoTrace(
            f"no trace: its brightest spot is {height:.3g} above the background"
        )
    a = np.where(
        smooth - level > border.std(), a - level, 0.0
    )  # three of the mean's own deviations
    if not a.sum() > 0:
        raise NoTrace("no trace: nothing above the background")
    rim = np.concatenate([smooth[[0, -1]].ravel(), smooth[:, [0, -1]].ravel()]) - level
    doubts = []
    if (rim > CUT * (smooth.max() - level)).sum() >= CUT_PIXELS:
        doubts.append("the trace is cut off at the frame's edge")
    return a, doubts


def grid_trace(
    image: np.ndarray,
    delay_per_pixel: float,
    wavelength_per_pixel: float,
    centre_wavelength: float,
    size: int,
    step: float,
    min_peak: float = 0.0,
) -> Trace:
    """Bin a frame ``[delay rows, wavelength columns]`` onto a ``size`` x ``size`` grid of `step` fs.

    Lone bright pixels go first. The background is the mean of the frame's border. A pixel counts where its
    3 x 3 mean stands above the border's noise, and then with all its light:
    taking the noise off each pixel too would trim the trace's wings, and a
    chirped pulse would read 8 % short. Delay zero is the trace's own centre, and the two halves are
    averaged, since an SHG trace is symmetric in delay. Light is summed into
    the bins, so going from wavelength to frequency keeps the energy.

    A trace cut off at the frame's edge, or longer than the grid, still fits
    itself well and reads too short: ``doubts`` says so.

    Raises
    ------
    NoTrace
        Nothing above the background, or no spot of a few pixels `min_peak` above it.
    """
    a, doubts = trace_light(image, min_peak)
    rows, columns = a.shape
    centre_row = a.sum(1) @ np.arange(rows) / a.sum()
    delay = (np.arange(size) - size // 2) * step
    spacing = 1 / (size * step)
    frequency = (np.arange(size) - size // 2) * spacing
    centre = C / centre_wavelength

    def summed(values: np.ndarray, edges: np.ndarray, at: np.ndarray) -> np.ndarray:
        # The light between consecutive `at`, from the running sum down axis 0.
        total = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, 0)])
        k = np.clip(np.searchsorted(edges, at, side="right") - 1, 0, len(edges) - 2)
        w = np.clip((at - edges[k]) / (edges[k + 1] - edges[k]), 0, 1)[:, None]
        return np.diff(total[k] * (1 - w) + total[k + 1] * w, axis=0)

    row_edges = np.arange(rows + 1) - 0.5
    at = (
        centre_row + np.append(delay - step / 2, delay[-1] + step / 2) / delay_per_pixel
    )
    binned = summed(a, row_edges, at).T  # [wavelength column, delay]
    pixel = abs(wavelength_per_pixel)
    wavelength = (
        centre_wavelength
        + (np.arange(columns) - (columns - 1) / 2) * wavelength_per_pixel
    )
    if wavelength_per_pixel < 0:
        wavelength, binned = wavelength[::-1], binned[::-1]
    nu = centre + np.append(frequency - spacing / 2, frequency[-1] + spacing / 2)
    if nu[0] <= 0:
        raise ValueError(
            f"a delay step of {step} fs is too fine for {centre_wavelength} nm"
        )
    edges = np.append(wavelength - pixel / 2, wavelength[-1] + pixel / 2)
    values = summed(binned, edges, C / nu[::-1])[::-1]
    if values.sum() < (1 - SPILT) * a.sum():
        doubts.append("the trace is larger than the retrieval's grid")
    mirror = (size // 2 * 2 - np.arange(size)) % size
    values = np.clip(
        (values + values[:, mirror]) / 2, 0, None
    )  # a lone pixel may be below the level
    if not values.max() > 0:
        raise NoTrace("no trace inside the retrieval's grid")
    return Trace(values / values.max(), delay, frequency, centre, tuple(doubts))


def retrieve(
    trace: np.ndarray,
    iterations: int = 60,
    starts: int = 4,
    seed: int = 0,
    target_error: float = 0.0,
    max_time: float = 0.0,
) -> Pulse:
    """The pulse whose trace is nearest `trace` (``[frequency, delay]``, centred, peak 1).

    It stops at the first error of `target_error` or less, and once `max_time`
    seconds have passed (0: no limit), with the best so far: never before one
    iteration. Only a time limit makes the same trace give different answers.
    """
    began = time.perf_counter()
    size = len(trace)
    target = np.fft.ifftshift(trace)
    magnitude = np.sqrt(target)
    index = np.arange(size)
    column = (index[:, None] - index[None, :]) % size
    random = np.random.default_rng(seed)
    x = index - size // 2
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for start in range(starts):
        width = size * (0.06 + 0.04 * start)
        field = np.exp(-((x / width) ** 2)) * np.exp(1j * random.normal(0, 0.3, size))
        for _ in range(iterations):
            signal = field[:, None] * field[column]  # E(t) E(t - delay)
            spectrum = np.fft.fft(signal, axis=0)
            size_now = np.abs(spectrum)
            made = size_now**2
            made *= (target * made).sum() / (made**2).sum()
            error = float(np.sqrt(((target - made) ** 2).mean()))
            if best is None or error < best[0]:
                best = (error, field, made)
            if best[0] <= target_error or (
                max_time and time.perf_counter() - began >= max_time
            ):
                return _pulse(best)
            signal = np.fft.ifft(
                magnitude * spectrum / np.maximum(size_now, 1e-12), axis=0
            )
            product = signal[index[:, None], column]  # back to E(t) E(t')
            product = (product + product.T) / 2
            vector = field.conj()
            for _ in range(2):  # the power method, to the principal component
                vector = product.conj().T @ (product @ vector)
                vector /= np.linalg.norm(vector)
            field = product @ vector
            field = field / np.abs(field).max()
    assert best is not None
    return _pulse(best)


def _pulse(best: tuple[float, np.ndarray, np.ndarray]) -> Pulse:
    return Pulse(orient(best[1]), np.fft.fftshift(best[2]), best[0])


def orient(field: np.ndarray) -> np.ndarray:
    """The field with its peak at the middle and, of the two directions of time, its longer side late."""
    size = len(field)
    field = np.roll(field, size // 2 - int(np.argmax(np.abs(field))))
    power = np.abs(field) ** 2
    if power @ (np.arange(size) - size // 2) < 0:
        field = np.roll(field[::-1].conj(), 1 - size % 2)
    return field


def _phase(field: np.ndarray, power: np.ndarray, straighten: bool) -> np.ndarray:
    """The phase where there is light, NaN elsewhere; 0 at the peak, less its slope when `straighten`."""
    # The retrieval's transform makes `field` the physical pulse's conjugate.
    phase = np.unwrap(-np.angle(field))
    lit = power >= FLOOR * power.max()
    if straighten and lit.sum() > 2:
        x = np.arange(len(phase), dtype=float)
        phase = phase - np.polyval(
            np.polyfit(x[lit], phase[lit], 1, w=np.sqrt(power[lit])), x
        )
    phase = phase - phase[int(np.argmax(power))]

    return np.where(lit, phase, np.nan)


def temporal(pulse: Pulse) -> tuple[np.ndarray, np.ndarray]:
    """Intensity (peak 1) and phase (rad) on the delay grid."""
    power = np.abs(pulse.field) ** 2
    return power / power.max(), _phase(pulse.field, power, straighten=False)


def spectral(pulse: Pulse, trace: Trace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wavelength (nm, ascending), intensity per nm (peak 1) and phase (rad, its slope removed)."""
    field = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(pulse.field)))
    frequency = trace.centre / 2 + trace.frequency
    keep = frequency > 0
    field, frequency = field[keep][::-1], frequency[keep][::-1]
    power = np.abs(field) ** 2
    phase = _phase(field, power, straighten=True)
    density = power * frequency**2
    return C / frequency, density / density.max(), phase


def peak_fwhm(x: np.ndarray, y: np.ndarray) -> float:
    """Full width at half maximum of the peak `y`'s maximum belongs to, interpolated; NaN if it meets an end."""
    half = y.max() / 2
    top = left = right = int(np.argmax(y))
    while left > 0 and y[left] > half:
        left -= 1
    while right < len(y) - 1 and y[right] > half:
        right += 1
    if y[left] > half or y[right] > half or left == top or right == top:
        return float("nan")
    a = x[left] + (half - y[left]) / (y[left + 1] - y[left]) * (x[left + 1] - x[left])
    b = x[right] - (half - y[right]) / (y[right - 1] - y[right]) * (
        x[right] - x[right - 1]
    )
    return float(abs(b - a))


def rms_width(x: np.ndarray, y: np.ndarray) -> float:
    """The rms width as the FWHM of a Gaussian of that rms: every sub-pulse counts by its energy."""
    y = np.where(y >= FLOOR * y.max(), y, 0.0)
    mean = (x @ y) / y.sum()
    return float(2 * np.sqrt(2 * np.log(2)) * np.sqrt(((x - mean) ** 2) @ y / y.sum()))
