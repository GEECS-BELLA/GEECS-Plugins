"""The static difference between two FROGs' pulses: a transfer table.

Two FROGs that see the same shots (a leakage pick-off and an in-vacuum
diagnostic) see one pulse through different optics. Their spectral phases
differ by a static part (the optics) plus noise; the shot-to-shot changes
are common. :func:`transfer` averages ``wanted − measured`` over the shots
both recorded, each shot's constant and linear parts removed (arrival time
and absolute phase are not physics), and returns the table the
``frog_ptycho`` measure's ``transfer`` input adds to every shot of the
measured FROG.

The time-direction ambiguity: each FROG's retrieval is on one branch or
the other, and the wrong branch negates the spectral phase. The wanted
FROG's branch is taken as right (its recipe's reference, a compressor
scan's numbers, or the convention); per shot the measured FROG's phase is
taken with the sign whose difference agrees best with the shots' median
difference, and the count of shots that needed the other sign is
reported. Whether the wanted FROG's own branch is physical is not this
function's to say: with no reference it is a convention, and the table
inherits it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: The default band: where both mean spectra are at least this fraction of
#: their peaks (the measure's trusted band).
FLOOR = 0.05


@dataclass(frozen=True)
class Spectrum:
    """One shot's retrieved spectrum: wavelength (nm), intensity, phase (rad)."""

    wavelength_nm: NDArray[np.float64]
    intensity: NDArray[np.float64]
    phase: NDArray[np.float64]


@dataclass(frozen=True)
class Transfer:
    """The table and how well the shots agreed on it."""

    wavelength_nm: NDArray[np.float64]
    phase_rad: NDArray[np.float64]
    amplitude_ratio: NDArray[np.float64]
    spread_rad: NDArray[np.float64]
    shots: int
    flipped: int
    rms_rad: float

    def rows(self) -> list[tuple[float, float, float]]:
        """The table's rows: wavelength_nm, phase_rad, amplitude_ratio."""
        return [
            (float(a), float(b), float(c))
            for a, b, c in zip(self.wavelength_nm, self.phase_rad, self.amplitude_ratio)
        ]


def _detrended(
    phase: NDArray[np.float64], omega: NDArray[np.float64], weight: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The phase less its weighted constant and linear parts."""
    a = np.vstack([np.ones_like(omega), omega]).T
    sw = np.sqrt(weight)
    coef, *_ = np.linalg.lstsq(a * sw[:, None], phase * sw, rcond=None)
    return phase - a @ coef


def _branch_signs(
    phases_a: list[tuple[NDArray[np.float64], NDArray[np.bool_]]],
    phases_b: list[NDArray[np.float64]],
    omega: NDArray[np.float64],
    weight: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per shot the measured phase's sign agreeing best with the median difference.

    Returns the signs and the detrended differences taken with them, NaN
    where either shot's phase is undefined (so every statistic over shots
    skips those samples, never counts them as zero).
    """

    def difference(
        sign: float, i: int, consensus: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # Constant and linear parts taken off against the consensus over the
        # shot's own samples, so a shot defined on part of the band lines up
        # with the others instead of carrying its own linear fit's offset.
        pa, ok = phases_a[i]
        raw = pa - sign * phases_b[i]
        offset = (raw - consensus) - _detrended(raw - consensus, omega, weight * ok)
        return np.where(ok, raw - offset, np.nan)

    signs = np.ones(len(phases_a))
    consensus = np.zeros_like(omega)
    for _ in range(4):
        diffs = [difference(s, i, consensus) for i, s in enumerate(signs)]
        consensus = np.nan_to_num(np.nanmedian(diffs, axis=0))
        for i in range(len(signs)):
            misfit = [
                np.nansum(weight * (difference(s, i, consensus) - consensus) ** 2)
                for s in (1.0, -1.0)
            ]
            signs[i] = 1.0 if misfit[0] <= misfit[1] else -1.0
    return signs, np.array([difference(s, i, consensus) for i, s in enumerate(signs)])


def transfer(
    wanted: Sequence[Spectrum],
    measured: Sequence[Spectrum],
    *,
    floor: float = FLOOR,
    points: int = 301,
) -> Transfer:
    """``wanted − measured`` spectral phase, averaged over paired shots.

    ``wanted[i]`` and ``measured[i]`` are the same shot. The table spans
    the band where both shot-averaged spectra are at least ``floor`` of
    their peaks, on ``points`` wavelengths; ``amplitude_ratio`` is the
    median over shots of ``sqrt(I_wanted / I_measured)``, each spectrum
    normalised to unit area over the band, so a table applied with
    ``transfer_spectrum`` gives the measured FROG the wanted spectrum's
    shape without changing its energy scale.
    """
    if len(wanted) != len(measured) or not wanted:
        raise ValueError(
            "transfer needs the same, nonzero number of shots of each FROG"
        )
    low = max(
        max(s.wavelength_nm.min() for s in wanted),
        max(s.wavelength_nm.min() for s in measured),
    )
    high = min(
        min(s.wavelength_nm.max() for s in wanted),
        min(s.wavelength_nm.max() for s in measured),
    )
    if high <= low:
        raise ValueError("the two FROGs' wavelength ranges do not overlap")
    grid = np.linspace(low, high, 4 * points)

    def onto(s: Spectrum) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        order = np.argsort(s.wavelength_nm)
        lam = s.wavelength_nm[order]
        intensity = np.interp(grid, lam, np.nan_to_num(s.intensity[order]))
        phase = np.interp(grid, lam, s.phase[order])  # NaN stays NaN
        return intensity, phase

    pairs = [(onto(a), onto(b)) for a, b in zip(wanted, measured)]
    mean_a = np.mean([p[0][0] for p in pairs], axis=0)
    mean_b = np.mean([p[1][0] for p in pairs], axis=0)
    band = (mean_a >= floor * mean_a.max()) & (mean_b >= floor * mean_b.max())
    if band.sum() < 8:
        raise ValueError("the two FROGs' spectra hardly overlap: no band to compare")
    lit = np.flatnonzero(band)
    lam = np.linspace(grid[lit[0]], grid[lit[-1]], points)
    omega = 2.0 * np.pi * 299.792458 / lam  # rad/fs

    def resampled(values: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.interp(lam, grid, values)

    weight = np.sqrt(resampled(mean_a) * resampled(mean_b))
    phases_a, phases_b, ratios = [], [], []
    for (ia, pa), (ib, pb) in pairs:
        pa, pb = resampled(pa), resampled(pb)
        ok = np.isfinite(pa) & np.isfinite(pb)
        if ok.sum() < 8:
            continue
        pa = np.where(ok, pa, 0.0)
        pb = np.where(ok, pb, 0.0)
        phases_a.append((pa, ok))
        phases_b.append(pb)
        ra, rb = resampled(ia), resampled(ib)
        ra, rb = ra / max(ra.sum(), 1e-300), rb / max(rb.sum(), 1e-300)
        ratios.append(
            np.sqrt(np.clip(ra, 0.0, None) / np.maximum(rb, 1e-12 * rb.max()))
        )
    if not phases_a:
        raise ValueError("no shot has a phase over the band from both FROGs")

    signs, diffs = _branch_signs(phases_a, phases_b, omega, weight)
    counted = np.isfinite(diffs).sum(axis=0)
    if np.any(counted == 0):
        raise ValueError(
            "a wavelength of the band has no shot with both phases defined"
        )
    phase = _detrended(np.nanmean(diffs, axis=0), omega, weight)
    spread = np.nanstd(diffs, axis=0)
    rms = float(np.sqrt(np.sum(weight * spread**2) / np.sum(weight)))
    order = np.argsort(lam)
    return Transfer(
        wavelength_nm=lam[order],
        phase_rad=phase[order],
        amplitude_ratio=np.median(ratios, axis=0)[order],
        spread_rad=spread[order],
        shots=len(phases_a),
        flipped=int(np.sum(signs < 0)),
        rms_rad=rms,
    )
