"""SHG-FROG retrieval in Python: a ptychographic retrieval, no DLL, no service.

The input is a trace already on the FROG grid (the ``frog_grid`` step:
delay in fs down, second-harmonic angular frequency in rad/fs across, the
Fourier-conjugate square grid). Each shot is retrieved on its own
(:func:`geecs_analysis.algorithms.shg_frog.retrieve`), optionally holding
the field's spectrum to a measured fundamental spectrum (a table input),
and packaged like the ``frog`` measure: the same five scalar names, plus
three of its own, and the same four lineouts as extras, so the
``retrieved_lineouts`` sidecar and the ``frog_spectral_phase`` recipes read
it unchanged; the fifth extra, power in TW/J, comes after them, a seventh
sidecar column.

The frame is the **measured** trace on the grid, not the retrieved one, so
a bin average averages measurements (what a compressor-scan fit needs);
the per-shot figure (layout ``frog_ptycho``) draws it beside the retrieved
trace and the pulse. SHG-FROG cannot tell the direction of time from one
trace, so the lineouts carry one of two equally good branches; every
scalar here is the same on either.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Mapping, Optional

from pydantic import Field

from geecs_analysis.registry import AnalysisTable, MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_data_utils.tables import Table
    from geecs_analysis.measurement import Measurement

#: The per-shot figure's layout name (``render.layouts.LAYOUTS``).
LAYOUT = "frog_ptycho"

#: A phase is undefined where there is no light: the tables write it NaN
#: below this fraction of its intensity's peak (the figure shows less).
PHASE_DEFINED = 1e-3

#: The per-shot tables under ``analysis/ScanNNN/<output><suffix>/``: the
#: spectrum against wavelength and the pulse against time, each with its
#: phase, for the Data Portal's rows and a line recipe's waterfall or band.
ANALYSIS_TABLES = (
    AnalysisTable(
        "-spectrum",
        ("spectral_intensity", "spectral_phase"),
        undefined_below=(("spectral_phase", "spectral_intensity", PHASE_DEFINED),),
    ),
    AnalysisTable(
        "-temporal",
        ("power_tw_per_j", "temporal_phase"),
        undefined_below=(("temporal_phase", "temporal_intensity", PHASE_DEFINED),),
    ),
)

#: The scalar keys: the ``frog`` measure's five, then this measure's own.
SCALARS = (
    "temporal_fwhm",
    "spectral_fwhm",
    "frog_error",
    "frog_iterations",
    "tw_per_joule",
    "centre_wavelength",
    "delay_asymmetry",
    "edge_fraction",
)


class FrogPtychoSpec(MeasureSpec):
    """Retrieve each shot's pulse from its trace on the FROG grid (the ``frog_grid`` step)."""

    kind: Literal["frog_ptycho"] = "frog_ptycho"
    scalar_docs: ClassVar[Mapping[str, str]] = {
        "temporal_fwhm": "FWHM of the retrieved temporal intensity, in fs",
        "spectral_fwhm": "FWHM of the retrieved spectrum against wavelength, in nm",
        "frog_error": (
            "RMS mismatch between the measured and retrieved traces over the "
            "measured peak (the G error); lower is better"
        ),
        "frog_iterations": "The sweep (1-based) whose iterate was kept: the best of the second half",
        "tw_per_joule": (
            "Peak power per joule of pulse energy, in TW/J; multiply by the pulse "
            "energy for the peak power"
        ),
        "centre_wavelength": "Intensity-weighted mean wavelength of the retrieved spectrum, in nm",
        "delay_asymmetry": (
            "The measured trace's antisymmetric part in delay, normalised like the "
            "FROG error: a floor no single pulse can fit below (instrument, beam structure)"
        ),
        "edge_fraction": (
            "Share of the retrieved pulse energy in the outer tenth of the time "
            "window; above about 0.01 the pulse wraps and the retrieval is suspect"
        ),
    }
    iterations: int = Field(
        300,
        ge=2,
        description=(
            "Sweeps through the delay axis. The best iterate of the second half is "
            "kept; the error settles in tens of sweeps, the answer later."
        ),
    )
    beta: float = Field(0.25, gt=0, le=1, description="Update step of each projection.")
    seed: int = Field(
        1,
        ge=0,
        description="Seeds the starting phase and the order delays are visited in.",
    )
    noise_floor: float = Field(
        0.0,
        ge=0,
        lt=1,
        description=(
            "Peak-normalised intensity at or below which a pixel is censored "
            "rather than fitted; 0 fits every pixel (right for a camera whose "
            "dark field is exactly zero)."
        ),
    )
    spectrum: Optional[str] = Field(
        None,
        description=(
            "Input key of a measured fundamental spectrum (a table with columns "
            "wavelength_nm and intensity); set, every sweep holds the retrieved "
            "spectrum to it."
        ),
    )

    def emitted_scalars(self) -> frozenset[str]:
        """Every retrieval emits the same eight scalars."""
        return frozenset(SCALARS)


@measure(
    FrogPtychoSpec,
    ndim={2},
    tables=("spectrum",),
    sidecar="retrieved_lineouts",
    analysis_tables=ANALYSIS_TABLES,
)
def frog_ptycho(
    frame: Frame, spec: FrogPtychoSpec, *, spectrum: Optional[Table] = None
) -> Measurement:
    """Retrieve the pulse; return the measured trace with the retrieval's scalars and lineouts."""
    import numpy as np

    from geecs_data_utils.frames import Axis, Frame
    from geecs_analysis.algorithms import shg_frog
    from geecs_analysis.measurement import Measurement, Projection
    from geecs_analysis.steps.frog_grid import frog_grid_of, spectrum_from_table

    dt, carrier = frog_grid_of(frame)
    n = frame.data.shape[0]
    measured = np.clip(np.asarray(frame.data, dtype=float), 0.0, None)
    peak = float(measured.max())
    if peak <= 0:
        raise ValueError("the trace is empty: nothing to retrieve")
    measured = measured / peak
    target = None if spectrum is None else spectrum_from_table(spectrum, n, dt, carrier)
    result = shg_frog.retrieve(
        measured,
        spec.iterations,
        spectrum=target,
        beta=spec.beta,
        seed=spec.seed,
        noise_floor=spec.noise_floor,
    )

    # Put the pulse's peak at the window's centre and its phase to zero
    # there: arrival time and absolute phase are not physics.
    field = np.roll(result.field, n // 2 - int(np.argmax(np.abs(result.field))))
    field = field * np.exp(-1j * np.angle(field[n // 2]))
    time = shg_frog.time_grid(n, dt)
    temporal_intensity = np.abs(field) ** 2
    temporal_intensity = temporal_intensity / temporal_intensity.max()
    temporal_phase = np.unwrap(np.angle(field))
    power = np.abs(field) ** 2
    # Power per joule of pulse energy, TW/J: 1e3 |E|^2 / sum|E|^2 dt (fs).
    power_tw_per_j = 1e3 * power / max(float(power.sum()) * dt, 1e-300)

    spectral = shg_frog.to_frequency(field)
    omega = carrier + shg_frog.frequency_grid(n, dt)
    wavelength = 2.0 * np.pi * shg_frog.C_LIGHT * 1e-6 / omega
    order = np.argsort(wavelength)
    spectral_intensity = (np.abs(spectral) ** 2)[order]
    spectral_intensity = spectral_intensity / spectral_intensity.max()
    spectral_phase = np.unwrap(np.angle(spectral))[order]
    spectral_phase = spectral_phase - spectral_phase[int(np.argmax(spectral_intensity))]
    wavelength = wavelength[order]

    scalars = {
        "temporal_fwhm": shg_frog.temporal_fwhm(field, dt),
        "spectral_fwhm": shg_frog.fwhm(wavelength, spectral_intensity),
        "frog_error": result.error,
        "frog_iterations": float(result.iteration),
        "tw_per_joule": shg_frog.peak_power_per_joule(field, dt),
        "centre_wavelength": shg_frog.centre_wavelength_nm(field, dt, carrier),
        "delay_asymmetry": shg_frog.delay_asymmetry(measured)[0],
        "edge_fraction": shg_frog.edge_fraction(field),
    }
    notes = tuple(
        f"{key} is undefined for this retrieval"
        for key, value in scalars.items()
        if not np.isfinite(value)
    )
    trace = frame.replace(data=measured)
    overlays = (
        Projection(
            "projection_x",
            1,
            Frame.from_array(
                measured.sum(axis=0), axes=(trace.axes[1],), shot=frame.shot
            ),
        ),
        Projection(
            "projection_y",
            0,
            Frame.from_array(
                measured.sum(axis=1), axes=(trace.axes[0],), shot=frame.shot
            ),
        ),
    )
    time_axis = Axis(time, label="time", unit="fs")
    wave_axis = Axis(wavelength, label="wavelength", unit="nm")

    def lineout(values: object, axis: Axis, unit: str = "") -> Frame:
        return Frame.from_array(
            np.asarray(values, dtype=np.float64),
            axes=(axis,),
            shot=frame.shot,
            unit=unit,
        )

    extras = {
        "temporal_intensity": lineout(temporal_intensity, time_axis, "norm."),
        "temporal_phase": lineout(temporal_phase, time_axis, "rad"),
        "spectral_intensity": lineout(spectral_intensity, wave_axis, "norm."),
        "spectral_phase": lineout(spectral_phase, wave_axis, "rad"),
        # Last, so the sidecar's first six columns keep the legacy layout
        # the frog_spectral_phase recipes read by position.
        "power_tw_per_j": lineout(power_tw_per_j, time_axis, "TW/J"),
    }
    return Measurement(
        scalars=scalars,
        frame=trace,
        overlays=overlays,
        extras=extras,
        notes=notes,
        layout=LAYOUT,
    )
