"""Material dispersion: Sellmeier indices and a window's spectral phase.

The phase a window adds is ``phi(omega) = n(omega) * omega * L / c``, the
convention the grating model (:mod:`geecs_analysis.algorithms.grating_compressor`)
and the FROG retrieval's spectral phase share: normal glass has positive
GDD, a grating pair negative. :func:`window_phase` returns it about a
carrier with its constant and linear parts removed (a transparent window's
group delay is tens of picoseconds: a pure delay, and far more than any
FROG window holds), so only the second and higher orders remain.

The coefficients are the published three-term Sellmeier fits, wavelength
in µm, ``C`` in µm²::

    n² − 1 = Σ B_i λ² / (λ² − C_i)

MgF₂ is uniaxial: ``MgF2_o`` is the ordinary index, the one a c-cut window
(optic axis along the beam, the usual window) shows every polarisation;
``MgF2_e`` the extraordinary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: Speed of light, µm/fs.
C_UM_PER_FS = 0.299792458

#: Sellmeier coefficients ``((B1, B2, B3), (C1, C2, C3))``, λ in µm, C in µm².
SELLMEIER: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    # Dodge, Appl. Opt. 23, 1980 (1984).
    "MgF2_o": (
        (0.48755108, 0.39875031, 2.3120353),
        (0.04338408**2, 0.09461442**2, 23.793604**2),
    ),
    "MgF2_e": (
        (0.41344023, 0.50497499, 2.4904862),
        (0.03684262**2, 0.09076162**2, 23.771995**2),
    ),
    # Malitson, J. Opt. Soc. Am. 55, 1205 (1965).
    "fused_silica": (
        (0.6961663, 0.4079426, 0.8974794),
        (0.0684043**2, 0.1162414**2, 9.896161**2),
    ),
    # Malitson, J. Opt. Soc. Am. 52, 1377 (1962): ordinary ray.
    "sapphire_o": (
        (1.4313493, 0.65054713, 5.3414021),
        (0.0726631**2, 0.1193242**2, 18.028251**2),
    ),
    # Schott N-BK7 datasheet.
    "BK7": (
        (1.03961212, 0.231792344, 1.01046945),
        (0.00600069867, 0.0200179144, 103.560653),
    ),
}


def refractive_index(material: str, wavelength_um: object) -> NDArray[np.float64]:
    """The material's index at wavelengths in µm (Sellmeier)."""
    if material not in SELLMEIER:
        raise ValueError(f"unknown material {material!r}; known: {sorted(SELLMEIER)}")
    b, c = SELLMEIER[material]
    lam2 = np.asarray(wavelength_um, dtype=float) ** 2
    return np.sqrt(1.0 + sum(bi * lam2 / (lam2 - ci) for bi, ci in zip(b, c)))


def material_phase(
    material: str, thickness_mm: float, omega_rad_per_fs: object
) -> NDArray[np.float64]:
    """``n(omega) * omega * L / c`` at angular frequencies in rad/fs, radians."""
    omega = np.asarray(omega_rad_per_fs, dtype=float)
    wavelength_um = 2.0 * np.pi * C_UM_PER_FS / omega
    length_um = thickness_mm * 1e3
    return refractive_index(material, wavelength_um) * omega * length_um / C_UM_PER_FS


def window_phase(
    material: str, thickness_mm: float, omega_rad_per_fs: object, omega0: float
) -> NDArray[np.float64]:
    """The window's phase about ``omega0`` with its constant and linear parts removed.

    The group delay at the carrier is a central difference of
    :func:`material_phase` (the phase is smooth there, so the step's error
    is far below a femtosecond). A FROG's frequency grid reaches far past
    the spectrum, into the mid-infrared where a Sellmeier fit has its pole
    and no real index: there the phase is 0, since no light is there to
    carry it, and one NaN would spoil the whole field.
    """
    omega = np.asarray(omega_rad_per_fs, dtype=float)
    h = 1e-4 * omega0
    at = material_phase(
        material, thickness_mm, np.array([omega0 - h, omega0, omega0 + h])
    )
    delay = (at[2] - at[0]) / (2.0 * h)
    with np.errstate(invalid="ignore"):
        phase = (
            material_phase(material, thickness_mm, omega)
            - at[1]
            - delay * (omega - omega0)
        )
    return np.where(np.isfinite(phase), phase, 0.0)


def gdd_fs2(material: str, thickness_mm: float, wavelength_nm: float) -> float:
    """The window's GDD at one wavelength, fs² (second difference of the phase)."""
    omega0 = 2.0 * np.pi * C_UM_PER_FS * 1e3 / wavelength_nm
    h = 1e-3 * omega0
    phase = material_phase(
        material, thickness_mm, np.array([omega0 - h, omega0, omega0 + h])
    )
    return float((phase[2] - 2.0 * phase[1] + phase[0]) / h**2)
