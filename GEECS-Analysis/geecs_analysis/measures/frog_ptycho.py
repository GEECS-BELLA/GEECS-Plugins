"""SHG-FROG retrieval in Python: a ptychographic retrieval, no DLL, no service.

The input is a trace already on the FROG grid (the ``frog_grid`` step:
delay in fs down, second-harmonic angular frequency in rad/fs across, the
Fourier-conjugate square grid). Each shot is retrieved on its own
(:func:`geecs_analysis.algorithms.shg_frog.retrieve`), optionally holding
the field's spectrum to a measured fundamental spectrum (a table input),
and packaged like the ``frog`` measure: the same five scalar names, plus
three of its own, and the same four lineouts as extras, so the
``retrieved_lineouts`` sidecar and the ``frog_spectral_phase`` recipes read
it unchanged.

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

from geecs_analysis.registry import MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_data_utils.tables import Table
    from geecs_analysis.measurement import Measurement

#: The per-shot figure's layout name (``render.layouts.LAYOUTS``).
LAYOUT = "frog_ptycho"

#: The spectrum table's columns.
SPECTRUM_COLUMNS = ("wavelength_nm", "intensity")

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

#: Relative tolerance on the grid's Fourier conjugacy, ``d_omega * n * dt = 2 pi``.
CONJUGACY_RTOL = 1e-9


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


def frog_grid_of(frame: Frame) -> tuple[float, float]:
    """The grid's time step (fs) and fundamental carrier (rad/fs), checked.

    The frame must be what the ``frog_grid`` step makes: square, a uniform
    delay axis in fs centred on index ``n // 2``, and an angular-frequency
    axis in rad/fs Fourier-conjugate to it, twice the carrier at ``n // 2``.

    Raises
    ------
    ValueError
        If it is not.
    """
    import numpy as np

    from geecs_analysis.steps.frog_grid import DELAY_LABEL, FREQUENCY_LABEL

    if frame.data.ndim != 2 or frame.data.shape[0] != frame.data.shape[1]:
        raise ValueError(f"a FROG grid is square, got {frame.data.shape}")
    delay, omega = frame.axes
    if (delay.unit, delay.label, omega.unit, omega.label) != (
        "fs",
        DELAY_LABEL,
        "rad/fs",
        FREQUENCY_LABEL,
    ):
        raise ValueError(
            "the trace is not on a FROG grid: run the frog_grid step before this measure"
        )
    n = frame.data.shape[0]
    steps = np.diff(delay.values)
    dt = float(steps.mean())
    if dt <= 0 or not np.allclose(steps, dt, rtol=CONJUGACY_RTOL, atol=0.0):
        raise ValueError("the FROG grid's delay axis is not uniform and ascending")
    d_omega = float(np.diff(omega.values).mean())
    if not np.isclose(d_omega * n * dt, 2.0 * np.pi, rtol=CONJUGACY_RTOL, atol=0.0):
        raise ValueError("the FROG grid's frequency axis is not conjugate to its delay")
    return dt, float(omega.values[n // 2]) / 2.0


def spectrum_from_table(table: Table, n: int, dt: float, carrier: float) -> object:
    """A spectrum table on the grid's fundamental frequencies (peak-normalised)."""
    import numpy as np

    from geecs_analysis.algorithms import shg_frog

    wavelength = table.floats(SPECTRUM_COLUMNS[0])
    intensity = table.floats(SPECTRUM_COLUMNS[1])
    out = shg_frog.spectrum_on_grid(wavelength, intensity, n, dt, carrier)
    if not np.any(out > 0):
        raise ValueError(
            "the spectrum table does not reach the FROG grid's frequencies"
        )
    return out / out.max()


@measure(FrogPtychoSpec, ndim={2}, tables=("spectrum",), sidecar="retrieved_lineouts")
def frog_ptycho(
    frame: Frame, spec: FrogPtychoSpec, *, spectrum: Optional[Table] = None
) -> Measurement:
    """Retrieve the pulse; return the measured trace with the retrieval's scalars and lineouts."""
    import numpy as np

    from geecs_data_utils.frames import Axis, Frame
    from geecs_analysis.algorithms import shg_frog
    from geecs_analysis.measurement import Measurement, Projection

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

    def lineout(values: object, axis: Axis) -> Frame:
        return Frame.from_array(
            np.asarray(values, dtype=np.float64), axes=(axis,), shot=frame.shot
        )

    extras = {
        "temporal_intensity": lineout(temporal_intensity, time_axis),
        "temporal_phase": lineout(temporal_phase, time_axis),
        "spectral_intensity": lineout(spectral_intensity, wave_axis),
        "spectral_phase": lineout(spectral_phase, wave_axis),
    }
    return Measurement(
        scalars=scalars,
        frame=trace,
        overlays=overlays,
        extras=extras,
        notes=notes,
        layout=LAYOUT,
    )
