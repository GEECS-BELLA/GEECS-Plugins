"""A grating-pair compressor's spectral phase, and its fit to a compressor scan.

The compressor's phase is the exact closed form for a pair of identical
gratings (Treacy), all orders, with the terms linear in frequency dropped
(a constant phase and group delay). A compressor scan moves one grating by
a known amount per millimetre of stage, ``dL/dstage``, which is a property
of the machine (the cosine of the angle between the stage travel and the
grating normal) and is held, never fitted.

:func:`fit_scan` fits every measured spectrogram of a scan at once with one
model: the measured fundamental spectrum carrying a shared input phase (its
Taylor orders from the third up) plus the compressor's own phase at each
stage reading, relative to the reading ``stage0`` where it is nulled,

    E(omega; x) = sqrt(S(omega)) exp[i(phi_in(omega)
                                       + Phi(omega; L(x)) - Phi(omega; L0))].

Free are ``stage0`` and the input orders. Because the compressor's second
order changes sign through ``stage0`` in a known direction, the fit also
breaks SHG-FROG's time-direction ambiguity, which no single trace can.

Ported from the BELLA compressor study (``BELLA_compressor_trace_fit``,
``BELLA_compressor_phase_ideal``, ``BELLA_compressor_calibrated_refit``),
numerics unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from geecs_analysis.algorithms.frog_ptycho import (
    C_LIGHT,
    frequency_grid,
    frog_error,
    shg_trace,
    to_time,
)

#: Rough size of each input-phase order in fs^n, so the minimiser sees numbers near one.
SCALE = {order: 10.0 ** (2 * order - 2) for order in range(3, 9)}

#: Bound on each scaled input-phase coefficient.
COEFFICIENT_BOUND = 50.0


@dataclass(frozen=True)
class GratingPair:
    """The compressor as built: a pair of identical gratings, passed ``passes`` times.

    ``alpha_deg`` is the incidence angle on the first grating from its
    normal; ``separation_m`` the perpendicular grating separation at
    ``stage0``; ``design_wavelength_nm`` the wavelength whose diffraction
    angle the slant path is referenced to; ``order`` the diffraction order.
    """

    groove_density_per_mm: float
    alpha_deg: float
    separation_m: float
    design_wavelength_nm: float
    passes: int = 2
    order: int = 1

    @property
    def period_m(self) -> float:
        """Groove spacing, m."""
        return 1.0e-3 / self.groove_density_per_mm

    def diffraction_angle(self, wavelength_m: object) -> NDArray[np.float64]:
        """``beta`` from ``sin(alpha) + sin(beta) = m lambda / d``, radians.

        Raises
        ------
        ValueError
            If the order is evanescent at any of the wavelengths.
        """
        sin_beta = self.order * np.asarray(
            wavelength_m, dtype=float
        ) / self.period_m - np.sin(np.deg2rad(self.alpha_deg))
        if np.any(np.abs(sin_beta) > 1.0):
            raise ValueError(
                "the diffracted order is evanescent somewhere in this band: "
                f"max|sin(beta)| = {np.max(np.abs(sin_beta)):.4f}"
            )
        return np.arcsin(sin_beta)

    def spectral_phase(self, omega: object, separation_m: float) -> NDArray[np.float64]:
        """The pair's exact spectral phase at angular frequencies ``omega`` (rad/s), radians."""
        omega = np.asarray(omega, dtype=float)
        lam = 2.0 * np.pi * C_LIGHT / omega
        beta0 = float(self.diffraction_angle(self.design_wavelength_nm * 1e-9))
        beta = self.diffraction_angle(lam)
        slant = separation_m / np.cos(beta0)
        return self.passes * (omega / C_LIGHT) * slant * np.cos(beta - beta0)

    def gdd_s2(self, separation_m: float) -> float:
        """Group-delay dispersion at the design wavelength, s^2, closed form (negative)."""
        lam = self.design_wavelength_nm * 1e-9
        beta0 = float(self.diffraction_angle(lam))
        single = -(separation_m * lam**3) / (
            2.0 * np.pi * C_LIGHT**2 * self.period_m**2 * np.cos(beta0) ** 3
        )
        return self.passes * single


def stage_travel(alpha_deg: float, beta_offset_deg: float) -> float:
    """Grating separation per unit stage travel: ``cos(alpha - beta_offset)``.

    The cosine of the angle between the stage travel and the grating
    normal; it cannot exceed one for a rigidly translating grating.
    """
    return float(np.cos(np.radians(alpha_deg - beta_offset_deg)))


@dataclass(frozen=True)
class ScanModel:
    """Everything fixed in a compressor-scan fit.

    ``grid`` holds the FROG grid's angular-frequency offsets (rad/fs) about
    ``carrier_nm``; ``amplitude`` the square root of the measured
    fundamental spectrum on it; ``dl_per_mm`` the separation per mm of
    stage; ``shortens`` whether a larger stage reading shortens the
    separation.
    """

    pair: GratingPair
    grid: NDArray[np.float64]
    amplitude: NDArray[np.float64]
    carrier_nm: float
    dl_per_mm: float
    shortens: bool = True

    def phase(
        self, stage_mm: float, stage0_mm: float, coeffs: Sequence[float]
    ) -> NDArray[np.float64]:
        """The model's spectral phase at one stage reading, radians, zero off the spectrum.

        Evaluated only where the spectrum is lit: far out on the grid the
        grating equation has no real solution, and the phase means nothing
        where the amplitude is zero.
        """
        travel = (stage_mm - stage0_mm) * 1e-3
        sign = -1.0 if self.shortens else 1.0
        separation = self.pair.separation_m + sign * self.dl_per_mm * travel
        omega0 = 2.0 * np.pi * C_LIGHT / (self.carrier_nm * 1e-9)
        omega = omega0 + self.grid * 1e15
        lit = self.amplitude > 0.0
        phase = np.zeros_like(self.grid)
        phase[lit] = self.pair.spectral_phase(
            omega[lit], separation
        ) - self.pair.spectral_phase(omega[lit], self.pair.separation_m)
        phase[lit] += sum(
            c * self.grid[lit] ** k / factorial(k)
            for k, c in enumerate(coeffs, start=3)
        )
        return phase

    def stage_rates(self) -> tuple[float, float]:
        """The compressor's GDD and TOD per mm of stage reading, fs^2/mm and fs^3/mm.

        Taylor coefficients about the carrier of the pair's phase change for
        one mm of reading either side of the nominal separation (a central
        difference; the pair is linear in separation to well under a percent
        over a scan), fitted where the amplitude is at least 1 % of its
        peak (faint wings may reach where the grating has no real order). A
        reference for the ``frog_ptycho`` measure's time direction drifts at
        these rates.
        """
        band = self.amplitude >= 0.01 * float(self.amplitude.max())
        x = self.grid[band]
        omega = 2.0 * np.pi * C_LIGHT / (self.carrier_nm * 1e-9) + x * 1e15
        step = (-1.0 if self.shortens else 1.0) * self.dl_per_mm * 0.5e-3
        change = self.pair.spectral_phase(
            omega, self.pair.separation_m + step
        ) - self.pair.spectral_phase(omega, self.pair.separation_m - step)
        coeffs = np.polyfit(x, change, 4)
        return float(2.0 * coeffs[-3]), float(6.0 * coeffs[-4])

    def field(
        self, stage_mm: float, stage0_mm: float, coeffs: Sequence[float]
    ) -> NDArray[np.complex128]:
        """The complex envelope on the time grid this compressor delivers at ``stage_mm``."""
        return to_time(
            self.amplitude * np.exp(1j * self.phase(stage_mm, stage0_mm, coeffs))
        )


def _coefficients(params: Sequence[float], max_order: int) -> NDArray[np.float64]:
    """Input-phase coefficients in fs^n from the minimiser's scaled parameters."""
    return np.array(
        [
            params[k + 1] * SCALE[order]
            for k, order in enumerate(range(3, max_order + 1))
        ]
    )


def _residuals(
    params: Sequence[float],
    model: ScanModel,
    stage: NDArray[np.float64],
    traces: NDArray[np.float64],
    max_order: int,
) -> NDArray[np.float64]:
    """Per-frame FROG error between the model and the measurement."""
    coeffs = _coefficients(params, max_order)
    out = np.empty(stage.size)
    for i, x in enumerate(stage):
        out[i] = frog_error(traces[i], shg_trace(model.field(x, params[0], coeffs)))
    return out


@dataclass(frozen=True)
class ScanFit:
    """One shared input phase fitted to a whole compressor scan.

    ``cost`` is the rms FROG error over the frames; ``stage0`` the stage
    reading (mm) where the compressor's phase is nulled; ``coeffs`` the
    input phase from the third order up, fs^n; ``per_frame`` the error at
    each frame; ``gdd_fs2`` the compressor's second order at each frame
    relative to ``stage0``, fs^2 — its sign is the time direction.
    """

    cost: float
    stage0: float
    coeffs: NDArray[np.float64]
    per_frame: NDArray[np.float64]
    gdd_fs2: NDArray[np.float64]
    dl_per_mm: float


def fit_scan(
    model: ScanModel,
    stage: object,
    traces: object,
    *,
    max_order: int = 4,
    starts: Sequence[Sequence[float]] | None = None,
) -> ScanFit:
    """Fit ``stage0`` and the input phase (orders 3..``max_order``) to every frame at once.

    ``scipy.optimize.least_squares`` over the per-frame FROG errors, from
    three starts (input phase zero, and its third order at ±1 in scaled
    units) unless ``starts`` are given, ``stage0`` bounded to the scanned
    range and each scaled coefficient to ±:data:`COEFFICIENT_BOUND`; the
    lowest cost wins.

    Parameters
    ----------
    model : ScanModel
        The fixed parts.
    stage : array_like
        Stage reading of each frame, mm.
    traces : array_like
        Measured spectrograms on the model's grid, shape ``(frames, n, n)``.
    max_order : int
        Highest input-phase order left free, at least 3.
    starts : sequence, optional
        Starting coefficient guesses in scaled units.

    Returns
    -------
    ScanFit
        The fit.
    """
    from scipy.optimize import least_squares

    if max_order < 3 or max_order not in SCALE:
        raise ValueError(f"max_order must be 3..{max(SCALE)}, got {max_order}")
    stage = np.asarray(stage, dtype=float)
    traces = np.asarray(traces, dtype=float)
    n_coeff = max_order - 2
    lo = [float(stage.min())] + [-COEFFICIENT_BOUND] * n_coeff
    hi = [float(stage.max())] + [COEFFICIENT_BOUND] * n_coeff
    anchor = float(np.mean(stage))
    guesses = starts or [
        [0.0] * n_coeff,
        [1.0] + [0.0] * (n_coeff - 1),
        [-1.0] + [0.0] * (n_coeff - 1),
    ]
    best = None
    for guess in guesses:
        x0 = np.clip([anchor] + list(guess)[:n_coeff], lo, hi)
        out = least_squares(
            _residuals,
            x0=x0,
            bounds=(lo, hi),
            args=(model, stage, traces, max_order),
            diff_step=1e-3,
        )
        if best is None or out.cost < best.cost:
            best = out
    per_frame = _residuals(best.x, model, stage, traces, max_order)
    stage0 = float(best.x[0])
    sign = -1.0 if model.shortens else 1.0
    gdd = np.array(
        [
            (
                model.pair.gdd_s2(
                    model.pair.separation_m
                    + sign * model.dl_per_mm * (x - stage0) * 1e-3
                )
                - model.pair.gdd_s2(model.pair.separation_m)
            )
            * 1e30
            for x in stage
        ]
    )
    return ScanFit(
        cost=float(np.sqrt(np.mean(per_frame**2))),
        stage0=stage0,
        coeffs=_coefficients(best.x, max_order),
        per_frame=per_frame,
        gdd_fs2=gdd,
        dl_per_mm=model.dl_per_mm,
    )


def scan_model(
    pair: GratingPair,
    *,
    n: int,
    dt_fs: float,
    spectrum: object,
    carrier_nm: float,
    dl_per_mm: float,
    shortens: bool = True,
) -> ScanModel:
    """The fixed parts of a fit on an ``n``-point grid of step ``dt_fs``.

    ``spectrum`` is the fundamental intensity already on that grid
    (:func:`geecs_analysis.algorithms.frog_ptycho.spectrum_on_grid`).
    """
    amplitude = np.sqrt(np.clip(np.asarray(spectrum, dtype=float), 0.0, None))
    if amplitude.shape != (n,):
        raise ValueError(f"spectrum needs {n} samples, got {amplitude.shape}")
    return ScanModel(
        pair=pair,
        grid=frequency_grid(n, dt_fs),
        amplitude=amplitude,
        carrier_nm=carrier_nm,
        dl_per_mm=dl_per_mm,
        shortens=shortens,
    )


__all__ = [
    "COEFFICIENT_BOUND",
    "GratingPair",
    "SCALE",
    "ScanFit",
    "ScanModel",
    "fit_scan",
    "scan_model",
    "stage_travel",
]
