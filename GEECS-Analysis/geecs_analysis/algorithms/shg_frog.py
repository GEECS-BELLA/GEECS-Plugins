"""SHG-FROG: the trace model, a ptychographic retrieval, and the FROG grid.

Instrument-agnostic and pure numpy. Everything works on the standard FROG
grid: ``n`` points with time step ``dt``, delays on that same grid, and the
frequency axis its Fourier conjugate (``d_omega = 2 pi / (n dt)``).
:func:`camera_to_grid` maps a camera frame onto it.

The retrieval is ptychographic (Sidorenko et al., *Optica* **3**, 1320
(2016)), not generalized projections: each delay is visited on its own,
which tolerates traces whose wings are quantised to zero.

SHG-FROG leaves two exact ambiguities that no iteration touches. The
direction of time: ``E(t)`` and ``conj(E(-t))`` give the same trace, so
every order of the spectral phase flips sign together, the second
included, and one trace cannot say whether a pulse is under- or
over-compressed. A compressor scan settles it
(:mod:`geecs_analysis.algorithms.grating_compressor`). And the absolute
phase and arrival time, which are not physics. :func:`retrieve` returns one
branch and says nothing about which; every number reported per shot by the
``frog_ptycho`` measure is the same on either branch.

Ported from the BELLA compressor study (``cpa_compressor.frog`` and
``BELLA_frog_retrieval``), numerics unchanged, so a retrieval here with the
same trace, grid and seed is that study's retrieval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

#: Speed of light, m/s.
C_LIGHT = 299_792_458.0


def frequency_grid(n: int, dt_fs: float) -> NDArray[np.float64]:
    """Angular-frequency offsets conjugate to a FROG time grid, rad/fs, fftshift order."""
    return 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, d=dt_fs))


def time_grid(n: int, dt_fs: float) -> NDArray[np.float64]:
    """Times of a FROG grid, fs: ``(i - n // 2) * dt``, zero at index ``n // 2``."""
    return (np.arange(n) - n // 2) * dt_fs


def angular_frequency(wavelength_nm: object) -> NDArray[np.float64]:
    """Angular frequency in rad/fs of vacuum wavelengths in nm."""
    return (
        2.0 * np.pi * C_LIGHT / (np.asarray(wavelength_nm, dtype=float) * 1e-9) * 1e-15
    )


def to_frequency(field: object) -> NDArray[np.complex128]:
    """Centred forward transform, time to frequency."""
    return np.fft.fftshift(
        np.fft.fft(np.fft.ifftshift(field, axes=-1), axis=-1), axes=-1
    )


def physical_time(field: object) -> NDArray[np.complex128]:
    """The field in physical time: sample ``t`` takes the field's ``-t``.

    The spectral phase here is in the grating model's convention,
    ``+omega * path / c`` (glass positive GDD, a grating pair negative),
    while :func:`to_time` synthesises with ``exp(+i omega t)``. With one
    spectrum, the physical pulse ``∫ S(w) exp(-i w t) dw`` is that field at
    ``-t``: positive TOD puts its satellites after the main peak, and a positive-GDD pulse
    sweeps red to blue. Only the temporal outputs need it; every scalar and
    the spectrum are the same either way.
    """
    field = np.asarray(field)
    n = field.shape[-1]
    return field[..., (2 * (n // 2) - np.arange(n)) % n]


def to_time(spectral: object) -> NDArray[np.complex128]:
    """Centred inverse transform, frequency to time."""
    return np.fft.fftshift(
        np.fft.ifft(np.fft.ifftshift(spectral, axes=-1), axis=-1), axes=-1
    )


def shg_trace(field: object) -> NDArray[np.float64]:
    """The SHG-FROG spectrogram of a field: ``|FT[E(t) E(t - tau)]|^2``.

    The gate is the field rolled by whole grid steps, so delay is the time
    grid. Shape ``(n, n)``: delay down the rows in time-grid order,
    frequency across in :func:`frequency_grid` order.
    """
    field = np.asarray(field, dtype=complex)
    n = field.size
    shifts = np.arange(-(n // 2), n - n // 2)
    gates = field[
        (np.arange(n)[None, :] - shifts[:, None]) % n
    ]  # row r: roll by shift r
    return np.abs(to_frequency(field[None, :] * gates)) ** 2


def frog_error(measured: object, modelled: object) -> float:
    """The G error: rms of ``measured - alpha * modelled`` over the measured peak.

    ``alpha`` is the least-squares scale, since FROG fixes a trace only up
    to a positive factor. Zero for a perfect match.
    """
    measured = np.asarray(measured, dtype=float)
    modelled = np.asarray(modelled, dtype=float)
    denominator = float(np.sum(modelled * modelled))
    alpha = float(np.sum(measured * modelled)) / denominator if denominator > 0 else 0.0
    return float(
        np.sqrt(np.mean((measured - alpha * modelled) ** 2))
        / max(measured.max(), 1e-300)
    )


def delay_asymmetry(measured: object) -> tuple[float, int]:
    """The part of a trace no pulse could make: its smallest antisymmetric rms.

    Every SHG-FROG trace is even in delay, whatever the field, so the
    antisymmetric part came from the instrument (structure across the beam,
    a tilted slit, a nonlinear delay axis). Normalised like
    :func:`frog_error`, it is a floor on the FROG error no retrieval can
    beat — a lower bound only, since a gain even in delay is invisible here.
    The delay centre is searched over every row, because the wrong centre
    manufactures asymmetry. Delay runs down the rows.

    Returns
    -------
    asymmetry : float
        The smallest normalised antisymmetric rms over all centres.
    centre : int
        The row roll that achieves it.
    """
    measured = np.asarray(measured, dtype=float)
    peak = max(float(measured.max()), 1e-300)
    best, at = np.inf, 0
    for shift in range(measured.shape[0]):
        rolled = np.roll(measured, -shift, axis=0)
        # ``[::-1]`` reflects about a half-sample; the extra roll makes it
        # the circular reflection j -> -j, without which a symmetric trace
        # scores nonzero.
        flipped = np.roll(rolled[::-1], 1, axis=0)
        anti = 0.5 * (rolled - flipped)
        value = float(np.sqrt(np.mean(anti**2))) / peak
        if value < best:
            best, at = value, shift
    return best, at


def temporal_fwhm(field: object, dt_fs: float) -> float:
    """FWHM of ``|field|^2`` in fs, interpolated; NaN if it never falls to half."""
    y = np.abs(np.asarray(field)) ** 2
    if y.max() <= 0:
        return float("nan")
    return fwhm(time_grid(y.size, dt_fs), y)


def fwhm(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Half-maximum crossings either side of the peak, linearly interpolated.

    The crossings nearest the peak, with no baseline removed: the study's
    definition, kept for parity. Not ``basic_line_stats.compute_fwhm``, which
    subtracts the minimum and takes the outermost crossings (on a pulse with
    a satellite the two differ).
    """
    half, peak = y.max() / 2.0, int(np.argmax(y))
    i = peak
    while i > 0 and y[i] >= half:
        i -= 1
    j = peak
    while j < y.size - 1 and y[j] >= half:
        j += 1
    if y[i] >= half or y[j] >= half:
        return float("nan")
    left = np.interp(half, [y[i], y[i + 1]], [x[i], x[i + 1]])
    right = np.interp(half, [y[j], y[j - 1]], [x[j], x[j - 1]])
    return float(right - left)


def peak_power_per_joule(field: object, dt_fs: float) -> float:
    """Peak power per joule of pulse energy, TW/J: ``1e3 max|E|^2 / sum|E|^2 dt``.

    Defined for any pulse shape and scale-free; ``939.4 / FWHM_fs`` for a
    Gaussian. NaN for a field with no energy.
    """
    power = np.abs(np.asarray(field)) ** 2
    energy = float(power.sum()) * dt_fs
    if energy <= 0:
        return float("nan")
    return 1e3 * float(power.max()) / energy


def edge_fraction(field: object) -> float:
    """Share of the pulse energy in the outer tenth of the window, both ends.

    A FROG grid is circular: a pulse longer than the window wraps onto
    itself and the FROG error does not notice. A fraction above about one
    percent says the retrieval (or the window) cannot be trusted.
    """
    power = np.abs(np.asarray(field)) ** 2
    total = float(power.sum())
    if total <= 0:
        return float("nan")
    edge = power.size // 10
    return float(power[:edge].sum() + power[-edge:].sum()) / total


def _seed(measured: NDArray[np.float64], rng: np.random.Generator) -> NDArray:
    """The starting field: the root of the delay marginal, with a small random phase."""
    auto = measured.sum(axis=1)
    envelope = np.sqrt(np.clip(auto, 0.0, None))
    envelope = envelope / max(envelope.max(), 1e-300)
    return envelope * np.exp(1j * 0.3 * rng.standard_normal(envelope.size))


@dataclass(frozen=True)
class Retrieval:
    """A retrieval's answer.

    ``field`` is the best-scoring iterate of the second half of the sweeps,
    ``error`` its G error, ``iteration`` the (1-based) sweep it came from,
    ``history`` the error after every sweep and ``trace`` its spectrogram.
    """

    field: NDArray[np.complex128]
    error: float
    iteration: int
    history: NDArray[np.float64]
    trace: NDArray[np.float64]


def retrieve(
    measured: object,
    iterations: int = 300,
    *,
    spectrum: object | None = None,
    beta: float = 0.25,
    seed: int = 0,
    field0: object | None = None,
    noise_floor: float = 0.0,
) -> Retrieval:
    """Recover the complex field from an SHG-FROG spectrogram, ptychographically.

    Each sweep visits every delay in random order, projects the signal at
    that delay onto the measured magnitude, and updates the field through
    both of its roles (pulse and gate). Given ``spectrum`` (the measured
    fundamental intensity on the same frequency grid) the field's spectral
    amplitude is projected onto it once per sweep, which stops the
    retrieval drifting off a calibrated spectrum.

    The iteration does not settle to a fixed point on real data: the error
    reaches its floor within tens of sweeps and then wanders while the
    answer keeps moving, so the best-scoring iterate **of the second half**
    is returned, never the last and never an early one.

    ``noise_floor`` (peak-normalised intensity) treats pixels at or below it
    as censored — the model is capped there rather than pushed onto the
    reading. Zero, the default, projects everywhere, which is right for a
    camera whose dark field is exactly zero.

    Parameters
    ----------
    measured : array_like
        Spectrogram, square, delay down the rows, frequency across, on the
        grid :func:`shg_trace` assumes; non-negative.
    iterations : int
        Sweeps through the delay axis.
    spectrum : array_like, optional
        Fundamental spectral intensity on the :func:`frequency_grid`.
    beta : float
        Update step.
    seed : int
        Seeds the starting phase and the delay ordering.
    field0 : array_like, optional
        Starting field instead of the default seed.
    noise_floor : float
        Censoring level, see above.

    Returns
    -------
    Retrieval
        The answer; see :class:`Retrieval`.

    Raises
    ------
    ValueError
        If the trace is not square.
    """
    measured = np.asarray(measured, dtype=float)
    if measured.ndim != 2 or measured.shape[0] != measured.shape[1]:
        raise ValueError(f"trace must be square, got {measured.shape}")
    n = measured.shape[0]
    rng = np.random.default_rng(seed)
    field = (
        _seed(measured, rng)
        if field0 is None
        else np.asarray(field0, dtype=complex).copy()
    )

    # The loop works in the FFT's own sample order: ``ifftshift`` and the
    # gate's roll are permutations, and every other step is element-wise,
    # so each number equals the centred formulation's bit for bit while the
    # loop skips two reorderings per transform. ``native`` reorders a
    # centred array into that order; ``centred`` reorders back.
    native = np.fft.ifftshift(np.arange(n))
    centred = np.fft.fftshift(np.arange(n))
    amplitude = np.sqrt(np.clip(measured, 0.0, None))[:, native]
    floor_amp = float(np.sqrt(max(noise_floor, 0.0)))
    shifts = np.arange(-(n // 2), n - n // 2)
    columns = np.arange(n)
    gate_index = (columns[None, :] - shifts[:, None]) % n  # roll by +shift
    back_index = (columns[None, :] + shifts[:, None]) % n  # roll by -shift
    target = (
        None
        if spectrum is None
        else np.sqrt(np.clip(np.asarray(spectrum, dtype=float), 0.0, None))[native]
    )
    history: list[float] = []
    best_score, best_field, best_at = float("inf"), None, 0
    field = field[native]

    for _ in range(iterations):
        for row in rng.permutation(n):
            gate = field[gate_index[row]]
            signal = field * gate
            spectral = np.fft.fft(signal)
            magnitude = np.abs(spectral)
            # Where the model has no light the phase is undefined: keep it.
            safe = np.where(magnitude > 0, magnitude, 1.0)
            if floor_amp > 0.0:
                onto = np.where(
                    amplitude[row] > floor_amp,
                    amplitude[row],
                    np.minimum(magnitude, floor_amp),
                )
            else:
                onto = amplitude[row]
            projected = np.where(magnitude > 0, onto * spectral / safe, 0.0)
            delta = np.fft.ifft(projected) - signal

            # The field appears twice in E(t)E(t-tau), so both roles update.
            # The gate is the field rolled, so one peak serves both weights.
            weight = max(float(np.max(np.abs(field) ** 2)), 1e-300)
            update = beta * np.conj(gate) * delta / weight
            gate_update = beta * (np.conj(field) * delta)[back_index[row]] / weight
            field = field + 0.5 * (update + gate_update)

        if target is not None:
            spectral = np.fft.fft(field)
            phase = np.where(
                np.abs(spectral) > 0,
                spectral / np.where(np.abs(spectral) > 0, np.abs(spectral), 1.0),
                1.0,
            )
            field = np.fft.ifft(target * phase)

        score = frog_error(measured, shg_trace(field[centred]))
        history.append(score)
        if len(history) > iterations // 2 and score < best_score:
            best_score, best_field, best_at = score, field.copy(), len(history)

    field = (field if best_field is None else best_field)[centred]
    return Retrieval(
        field=field,
        error=float(best_score) if history else float("nan"),
        iteration=best_at,
        history=np.array(history),
        trace=shg_trace(field),
    )


def camera_to_grid(
    image: object,
    *,
    delay_fs_per_pixel: float,
    sh_nm_per_pixel: float,
    sh_nm_at_pixel0: float,
    lambda0_nm: float,
    n: int,
    bin_delay: int,
    subtract_median: bool = True,
    row_px: object | None = None,
    col_px: object | None = None,
) -> tuple[NDArray[np.float64], float]:
    """Resample a camera trace onto the square FROG grid, peak-normalised.

    Delay runs down the rows of ``image``, the spectrometer across. The
    background is the frame's median (the frame is mostly empty), clipped
    at zero; the delay axis is centred on the trace's own centroid, since
    where it sits on the camera drifts with the compressor; the
    second-harmonic wavelength of camera column ``k`` is
    ``sh_nm_at_pixel0 + k * sh_nm_per_pixel``, converted to an offset from
    twice the fundamental carrier ``lambda0_nm``. Both axes are linearly
    interpolated, zero outside the camera's reach. ``row_px`` / ``col_px``
    are the camera pixel coordinates of the rows and columns (a cropped
    frame keeps its sensor coordinates); unset, ``0, 1, 2, ...``.

    Returns
    -------
    trace : ndarray
        Shape ``(n, n)``: delay (:func:`time_grid`) down, SH angular
        frequency offset (:func:`frequency_grid`) across.
    dt_fs : float
        The grid's time step, ``bin_delay * delay_fs_per_pixel``.
    """
    image = np.asarray(image, dtype=float)
    dt_fs = bin_delay * delay_fs_per_pixel
    rows, cols = image.shape
    row_px = np.arange(rows) if row_px is None else np.asarray(row_px, dtype=float)
    col_px = np.arange(cols) if col_px is None else np.asarray(col_px, dtype=float)

    clean = image - np.median(image) if subtract_median else image
    clean = np.clip(clean, 0.0, None)

    weight = clean.sum(axis=1)
    centre = float(np.sum(row_px * weight) / max(weight.sum(), 1e-12))
    delay_in = (row_px - centre) * delay_fs_per_pixel
    delay_out = time_grid(n, dt_fs)

    omega0 = float(angular_frequency(lambda0_nm))
    lam = sh_nm_per_pixel * col_px + sh_nm_at_pixel0
    offset_in = angular_frequency(lam) - 2.0 * omega0
    offset_out = frequency_grid(n, dt_fs)

    order = np.argsort(offset_in)
    stage = np.array(
        [
            np.interp(offset_out, offset_in[order], row[order], left=0.0, right=0.0)
            for row in clean
        ]
    )
    trace = np.array(
        [
            np.interp(delay_out, delay_in, stage[:, k], left=0.0, right=0.0)
            for k in range(n)
        ]
    ).T
    trace = np.clip(trace, 0.0, None)
    return trace / max(trace.max(), 1e-300), dt_fs


def spectrum_on_grid(
    wavelength_nm: object, intensity: object, n: int, dt_fs: float, carrier: float
) -> NDArray[np.float64]:
    """A measured fundamental spectrum on the FROG frequency grid about ``carrier`` (rad/fs).

    Linear interpolation in angular frequency, zero outside the measured
    band, negatives clipped. The intensity is taken as given (per unit
    wavelength, as a spectrometer reports it), without a Jacobian, as the
    BELLA study did.
    """
    offset = angular_frequency(wavelength_nm) - carrier
    values = np.asarray(intensity, dtype=float)
    order = np.argsort(offset)
    grid = frequency_grid(n, dt_fs)
    out = np.interp(grid, offset[order], values[order], left=0.0, right=0.0)
    return np.clip(out, 0.0, None)


def centre_wavelength_nm(field: object, dt_fs: float, carrier: float) -> float:
    """Intensity-weighted mean wavelength of a field's spectrum about ``carrier`` (rad/fs), nm."""
    spectrum = np.abs(to_frequency(np.asarray(field))) ** 2
    omega = frequency_grid(spectrum.size, dt_fs) + carrier
    lam = 2.0 * np.pi * C_LIGHT * 1e-15 * 1e9 / omega
    return float(np.sum(spectrum * lam) / np.sum(spectrum))


def time_reversed(field: object) -> NDArray[np.complex128]:
    """``conj(E(-t))`` on the centred grid: the other branch of the SHG-FROG ambiguity.

    Its trace is the same sample for sample; its spectral phase is the
    negative, every order. Sample ``n/2 + k`` takes ``n/2 - k``; the first
    sample, whose mirror is off the grid, maps to itself (the grid is
    periodic).
    """
    field = np.asarray(field)
    n = field.shape[-1]
    return np.conj(field[..., (n - np.arange(n)) % n])


def phase_overlap(
    field: object,
    dt_fs: float,
    reference: object,
    *,
    floor: float,
) -> float:
    """How well a field's spectral phase agrees with a reference, from -1 to 1.

    ``reference`` holds Taylor coefficients about the grid's carrier, from
    the second order up (fs^2, fs^3, ...). Over the contiguous run of
    samples at or above ``floor`` of the spectral peak that holds the most
    energy (a lobe beyond a dip is left out: no unwrap can join it), both
    phases lose their
    intensity-weighted constant and linear parts (the absolute phase and
    the arrival time, not physics; the field's peak is moved to the
    window's centre before its phase is unwrapped), and the result is their weighted
    correlation: the sign says which branch of the time ambiguity the field
    is on (:func:`time_reversed` flips it), the size how decisively. NaN
    when fewer than four samples are lit or either phase is flat there.
    """
    field = np.asarray(field)
    # Centre the peak first: an arrival time far from the window's centre is
    # a steep linear phase, sampled too coarsely to unwrap.
    field = np.roll(field, field.size // 2 - int(np.argmax(np.abs(field))))
    spectral = to_frequency(field)
    weight = np.abs(spectral) ** 2
    # The contiguous lit run holding the most energy: a dip below the floor
    # would join two lobes across an unknown number of 2 pi in the unwrap,
    # and a narrow spike, however tall, is not the pulse.
    above = (weight >= floor * float(weight.max())).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], above, [0]))))
    runs = list(zip(edges[::2], edges[1::2]))
    low, high = max(runs, key=lambda run: float(weight[run[0] : run[1]].sum()))
    lit = np.zeros(weight.size, dtype=bool)
    lit[low:high] = True
    if lit.sum() < 4:
        return float("nan")
    x = frequency_grid(weight.size, dt_fs)[lit]
    w = weight[lit]
    measured = np.unwrap(np.angle(spectral[lit]))
    modelled = sum(
        c * x ** (order + 2) / math.factorial(order + 2)
        for order, c in enumerate(np.asarray(reference, dtype=float))
    )
    root = np.sqrt(w)

    def detrended(values: NDArray[np.float64]) -> NDArray[np.float64]:
        coeffs = np.polyfit(x, values, 1, w=root)
        return values - np.polyval(coeffs, x)

    a = detrended(measured)
    b = detrended(np.asarray(modelled, dtype=float) + 0.0 * x)
    norm = float(np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)))
    if norm == 0.0:
        return float("nan")
    return float(np.sum(w * a * b) / norm)


__all__ = [
    "C_LIGHT",
    "Retrieval",
    "angular_frequency",
    "camera_to_grid",
    "centre_wavelength_nm",
    "delay_asymmetry",
    "edge_fraction",
    "frequency_grid",
    "frog_error",
    "fwhm",
    "peak_power_per_joule",
    "phase_overlap",
    "retrieve",
    "shg_trace",
    "spectrum_on_grid",
    "temporal_fwhm",
    "time_grid",
    "time_reversed",
    "to_frequency",
    "to_time",
]
