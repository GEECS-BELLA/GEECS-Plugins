"""Synthetic SHG-FROG data with a known answer: pulses, camera frames, compressor scans."""

from __future__ import annotations

import numpy as np
from geecs_data_utils.tables import Table

from geecs_analysis.algorithms import grating_compressor as gc
from geecs_analysis.algorithms import frog_ptycho

#: A BELLA-like compressor (illustrative numbers, not a facility record).
PAIR = gc.GratingPair(
    groove_density_per_mm=1480.0,
    alpha_deg=46.843,
    separation_m=0.835,
    design_wavelength_nm=810.0,
)
BETA_OFFSET_DEG = 17.233
CARRIER_NM = 807.5


def pulse(n, dt_fs, fwhm_fs, phi2=0.0, phi3=0.0, split=0.0):
    """A Gaussian of known spectral phase, built in frequency; returns (field, spectrum)."""
    omega = frog_ptycho.frequency_grid(n, dt_fs)
    sigma = fwhm_fs / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    amplitude = np.exp(-0.5 * ((omega - split) * sigma) ** 2)
    if split:
        amplitude = amplitude + 0.85 * np.exp(-0.5 * ((omega + split) * sigma) ** 2)
    phase = 0.5 * phi2 * omega**2 + phi3 * omega**3 / 6.0
    return frog_ptycho.to_time(amplitude * np.exp(1j * phase)), amplitude**2


def spectrum_table(width_nm=36.0, centre_nm=CARRIER_NM, points=400) -> Table:
    """A Gaussian fundamental spectrum as the table a recipe binds."""
    lam = np.linspace(centre_nm - 3 * width_nm, centre_nm + 3 * width_nm, points)
    intensity = np.exp(-4 * np.log(2) * ((lam - centre_nm) / width_nm) ** 2)
    return Table(
        ("wavelength_nm", "intensity"),
        tuple((f"{a:.6f}", f"{b:.9e}") for a, b in zip(lam, intensity)),
    )


def table_of(spectrum, n, dt_fs, centre_nm=CARRIER_NM) -> Table:
    """A pulse's own fundamental spectrum (``pulse``'s second value) as a table."""
    omega = frog_ptycho.frequency_grid(n, dt_fs) + float(
        frog_ptycho.angular_frequency(centre_nm)
    )
    keep = omega > 0
    lam = 2e-6 * np.pi * frog_ptycho.C_LIGHT / omega[keep]
    order = np.argsort(lam)
    rows = zip(lam[order], np.asarray(spectrum)[keep][order])
    return Table(
        ("wavelength_nm", "intensity"), tuple((f"{a:.6f}", f"{b:.9e}") for a, b in rows)
    )


def camera_frame(
    field,
    dt_fs,
    *,
    delay_fs_per_pixel,
    sh_nm_per_pixel,
    sh_nm_at_pixel0,
    lambda0_nm,
    shape=(300, 800),
    centre_row=140.3,
    pedestal=3.0,
):
    """The camera frame a field's trace would make on a GRENOUILLE of this calibration.

    The model trace is evaluated at each pixel's delay and SH wavelength by
    interpolation from a fine model grid, then a flat pedestal is added (the
    median the step removes).
    """
    n = np.asarray(field).size
    trace = frog_ptycho.shg_trace(field)
    delay = frog_ptycho.time_grid(n, dt_fs)
    offset = frog_ptycho.frequency_grid(n, dt_fs)
    rows, cols = shape
    pixel_delay = (np.arange(rows) - centre_row) * delay_fs_per_pixel
    lam = sh_nm_per_pixel * np.arange(cols) + sh_nm_at_pixel0
    pixel_offset = frog_ptycho.angular_frequency(lam) - 2 * float(
        frog_ptycho.angular_frequency(lambda0_nm)
    )
    across = np.array(
        [np.interp(pixel_offset, offset, row, left=0.0, right=0.0) for row in trace]
    )
    image = np.array(
        [
            np.interp(pixel_delay, delay, across[:, k], left=0.0, right=0.0)
            for k in range(cols)
        ]
    ).T
    return 200.0 * image / image.max() + pedestal


def compressor_scan(stage, *, stage0, coeffs, n=64, dt_fs=8.0, table=None):
    """Traces of a compressor scan from the model itself: (traces, model)."""
    carrier = float(frog_ptycho.angular_frequency(CARRIER_NM))
    table = table or spectrum_table()
    spectrum = frog_ptycho.spectrum_on_grid(
        table.floats("wavelength_nm"), table.floats("intensity"), n, dt_fs, carrier
    )
    model = gc.scan_model(
        PAIR,
        n=n,
        dt_fs=dt_fs,
        spectrum=spectrum / spectrum.max(),
        carrier_nm=CARRIER_NM,
        dl_per_mm=gc.stage_travel(PAIR.alpha_deg, BETA_OFFSET_DEG),
    )
    traces = []
    for x in stage:
        trace = frog_ptycho.shg_trace(model.field(x, stage0, coeffs))
        traces.append(trace / trace.max())
    return np.array(traces), model
