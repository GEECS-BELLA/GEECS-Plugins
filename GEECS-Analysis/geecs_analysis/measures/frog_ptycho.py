"""SHG-FROG retrieval in Python: a ptychographic retrieval, no DLL, no service.

The input is a trace already on the FROG grid (the ``frog_grid`` step:
delay in fs down, second-harmonic angular frequency in rad/fs across, the
Fourier-conjugate square grid). Each shot is retrieved on its own
(:func:`geecs_analysis.algorithms.frog_ptycho.retrieve`), optionally holding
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
trace, so each shot is put on the branch whose spectral phase agrees
with a **reference** (the ``reference_*`` fields: the phase a compressor
scan's ``frog_compressor`` summary reports, drifting with a recorded stage
reading at the compressor's own rates), or with no reference on the
branch of positive GDD — a convention that keeps shots consistent with
each other, not a measurement. ``direction_overlap`` says how decisive the
choice was; near zero (a nearly compressed pulse against a GDD-only
reference) the branch is a guess. Every other scalar is the same on
either branch.

A window between the pulse and the FROG, or a transfer table to another
FROG's pulse, gives a second pulse, the **corrected** one. Both are kept:
the plain scalars, extras and tables are the pulse as retrieved, always;
the corrected pulse adds its own beside them (:data:`CORRECTED`, the
``_corrected`` keys and the ``-corrected`` tables), so a column never
changes meaning when a correction is switched on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Mapping, Optional

from pydantic import Field, model_validator

from geecs_analysis.registry import AnalysisTable, MeasureSpec, measure

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from geecs_data_utils.frames import Frame
    from geecs_data_utils.tables import Table
    from geecs_analysis.measurement import Measurement

#: The per-shot figure's layout name (``render.layouts.LAYOUTS``).
LAYOUT = "frog_ptycho"

#: A phase is undefined where there is no light: the tables write it NaN
#: below this fraction of its intensity's peak (the figure shows less).
PHASE_DEFINED = 1e-3

#: The suffix of the corrected pulse's scalars and extras (and so of its
#: tables' column labels).
CORRECTED_SUFFIX = "_corrected"
#: The suffix of the corrected pulse's table folders.
CORRECTED_FOLDER = "-corrected"


def _tables(suffix: str, folder: str) -> tuple[AnalysisTable, ...]:
    def key(name: str) -> str:
        return f"{name}{suffix}"

    return (
        AnalysisTable(
            f"-spectrum{folder}",
            (key("spectral_intensity"), key("spectral_phase")),
            undefined_below=(
                (key("spectral_phase"), key("spectral_intensity"), PHASE_DEFINED),
            ),
            optional=True,
        ),
        AnalysisTable(
            f"-temporal{folder}",
            (key("power_tw_per_j"), key("temporal_phase")),
            undefined_below=(
                (key("temporal_phase"), key("temporal_intensity"), PHASE_DEFINED),
            ),
            optional=True,
        ),
    )


#: The per-shot tables under ``analysis/ScanNNN/<output><suffix>/``: the
#: spectrum against wavelength and the pulse against time, each with its
#: phase, for the Data Portal's rows and a line recipe's waterfall or band.
#: The as-retrieved pulse's two tables, then the corrected pulse's (written
#: only when the recipe corrects: a window or a transfer table). All are
#: optional: a shot without a trace has no lineouts and writes none.
ANALYSIS_TABLES = _tables("", "") + _tables(CORRECTED_SUFFIX, CORRECTED_FOLDER)

#: The branch is judged over the spectrum at or above this fraction of its
#: peak: where the phase is trusted (the per-shot figure shades below it).
DIRECTION_FLOOR = 0.05

#: The spec field naming the recorded stage column read per shot.
STAGE_COLUMN = "stage_column"

#: The scalar keys: the ``frog`` measure's five, then this measure's own.
SCALARS = (
    "temporal_fwhm",
    "spectral_fwhm",
    "frog_error",
    "frog_iterations",
    "tw_per_joule",
    "center_wavelength",
    "delay_asymmetry",
    "edge_fraction",
    "direction_overlap",
    "direction_referenced",
)

#: The scalars that describe the pulse itself, and so have a corrected
#: twin (``<key>_corrected``) when the recipe corrects; the rest describe
#: the retrieval and the trace, which no correction touches.
CORRECTED = (
    "temporal_fwhm",
    "spectral_fwhm",
    "tw_per_joule",
    "center_wavelength",
    "edge_fraction",
)

#: Window materials the measure can remove (``algorithms.dispersion``).
WindowMaterial = Literal["MgF2_o", "MgF2_e", "fused_silica", "sapphire_o", "BK7"]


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
        "center_wavelength": "Intensity-weighted mean wavelength of the retrieved spectrum, in nm",
        "delay_asymmetry": (
            "The measured trace's antisymmetric part in delay, normalised like the "
            "FROG error: a floor no single pulse can fit below (instrument, beam structure)"
        ),
        "edge_fraction": (
            "Share of the retrieved pulse energy in the outer tenth of the time "
            "window; above about 0.01 the pulse wraps and the retrieval is suspect"
        ),
        "direction_overlap": (
            "How decisively the reference picked the branch of the time "
            "ambiguity, 0 to 1: the correlation of the retrieved spectral phase "
            "with the reference over the trusted band; near 0 the direction is a guess"
        ),
        "direction_referenced": (
            "1 when the branch was picked against a reference phase (a compressor "
            "scan's numbers in the recipe), 0 when by the positive-GDD convention: "
            "then the sign of every phase order is a convention, not a measurement"
        ),
        **{
            f"{key}{CORRECTED_SUFFIX}": "The same of the corrected pulse (window removed, transfer table applied); only when the recipe corrects"
            for key in CORRECTED
        },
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
    reference_gdd_fs2: float = Field(
        0.0,
        description=(
            "Reference spectral phase, second order about the grid's carrier, fs^2: "
            "each shot takes the branch of the time ambiguity whose phase agrees "
            "with the reference. With every reference field 0 the convention is "
            "positive GDD (consistent shot to shot, not a measurement)."
        ),
    )
    reference_tod_fs3: float = Field(
        0.0,
        description=(
            "Reference third order, fs^3: a compressor scan's phi_3 (the "
            "frog_compressor summary's JSON)."
        ),
    )
    reference_fod_fs4: float = Field(
        0.0,
        description="Reference fourth order, fs^4: a compressor scan's phi_4.",
    )
    stage_column: Optional[str] = Field(
        None,
        description=(
            "Recorded column of the compressor stage reading, mm; set, the "
            "reference drifts from its values at stage0_mm at the per-mm rates "
            "below, read per shot (a scan of the compressor stays on one branch)."
        ),
    )
    stage0_mm: float = Field(
        0.0,
        description="Stage reading where the reference holds as written (the scan's stage0_mm).",
    )
    gdd_fs2_per_mm: float = Field(
        0.0,
        description=(
            "Compressor GDD per mm of stage reading, fs^2/mm (the frog_compressor "
            "summary's gdd_fs2_per_mm)."
        ),
    )
    tod_fs3_per_mm: float = Field(
        0.0,
        description="Compressor TOD per mm of stage reading, fs^3/mm (tod_fs3_per_mm).",
    )

    window_material: Optional[WindowMaterial] = Field(
        None,
        description=(
            "Material of a window between the pulse and the FROG, removed from "
            "the retrieved pulse after the branch is chosen: the corrected "
            "pulse's scalars, lineouts and -corrected tables describe the pulse "
            "before the window, beside the pulse as retrieved. MgF2_o is a "
            "c-cut MgF2 window."
        ),
    )
    window_thickness_mm: float = Field(
        0.0, ge=0, description="Thickness of that window, mm."
    )
    transfer: Optional[str] = Field(
        None,
        description=(
            "Input key of a transfer table (columns wavelength_nm, phase_rad and, "
            "optionally, amplitude_ratio): the static difference between this "
            "FROG's pulse and the one wanted (the in-vacuum pulse), added after "
            "the branch to make the corrected pulse. It holds this FROG's own "
            "optics, so it takes no window. The frog_transfer tool makes it from "
            "a scan both FROGs recorded."
        ),
    )
    transfer_spectrum: bool = Field(
        False,
        description=(
            "Also multiply the spectral amplitude by the table's amplitude_ratio, "
            "so the pulse takes the wanted spectrum's shape, not this FROG's."
        ),
    )

    @model_validator(mode="after")
    def _window_has_both(self) -> "FrogPtychoSpec":
        """A window needs both its material and a thickness."""
        if (self.window_material is None) != (self.window_thickness_mm == 0.0):
            raise ValueError(
                "window_material and window_thickness_mm go together: set both, or neither"
            )
        if self.transfer_spectrum and self.transfer is None:
            raise ValueError("transfer_spectrum needs a transfer table")
        if self.window_material is not None and self.transfer is not None:
            # The frog_transfer tool makes a table from this FROG's pulse as
            # retrieved, so the table already holds the window: removing it
            # as well would take it off twice.
            raise ValueError(
                "a window and a transfer table do not go together: the table, "
                "made from this FROG's pulse as retrieved, already holds the window"
            )
        return self

    @model_validator(mode="after")
    def _drift_needs_a_rate(self) -> "FrogPtychoSpec":
        """A stage column with no rate would drift nothing; refuse it."""
        if self.stage_column is not None and self.gdd_fs2_per_mm == 0.0:
            raise ValueError(
                "stage_column needs gdd_fs2_per_mm, the compressor's GDD per mm "
                "of stage (the frog_compressor summary reports it)"
            )
        return self

    @property
    def corrects(self) -> bool:
        """Whether the recipe corrects the pulse (a window or a transfer table)."""
        return self.window_material is not None or self.transfer is not None

    @property
    def referenced(self) -> bool:
        """Whether a reference phase is set (else the positive-GDD convention)."""
        return (
            any(
                (self.reference_gdd_fs2, self.reference_tod_fs3, self.reference_fod_fs4)
            )
            or self.stage_column is not None
        )

    def reference(self, stage_mm: Optional[float]) -> tuple[float, float, float]:
        """The reference phase's orders 2..4 at a stage reading (fs^2, fs^3, fs^4).

        With no stage column, or no reading for the shot, the values as
        written; with every one 0, the positive-GDD convention ``(1, 0, 0)``.
        """
        travel = 0.0 if stage_mm is None else stage_mm - self.stage0_mm
        orders = (
            self.reference_gdd_fs2 + self.gdd_fs2_per_mm * travel,
            self.reference_tod_fs3 + self.tod_fs3_per_mm * travel,
            self.reference_fod_fs4,
        )
        return orders if any(orders) else (1.0, 0.0, 0.0)

    def emitted_scalars(self) -> frozenset[str]:
        """The ten scalars, and the corrected pulse's five when the recipe corrects."""
        if not self.corrects:
            return frozenset(SCALARS)
        return frozenset(SCALARS) | {f"{key}{CORRECTED_SUFFIX}" for key in CORRECTED}


def _on_reference_branch(
    field: NDArray[np.complex128], dt: float, frame: Frame, spec: FrogPtychoSpec
) -> tuple[NDArray[np.complex128], float, list[str]]:
    """The field on the branch of the time ambiguity its reference agrees with.

    Returns the field (time-reversed when the overlap is negative), the
    overlap before that choice, and the notes (a stage column the shot
    lacks: the reference is then taken at ``stage0_mm``).
    """
    from geecs_analysis.algorithms import frog_ptycho

    stage = None
    notes: list[str] = []
    if spec.stage_column is not None:
        recorded = frame.shot.scalars if frame.shot is not None else {}
        if spec.stage_column in recorded:
            stage = float(recorded[spec.stage_column])
        else:
            notes.append(
                f"no {spec.stage_column} reading for this shot: the reference "
                "is taken at stage0"
            )
    overlap = frog_ptycho.phase_overlap(
        field, dt, spec.reference(stage), floor=DIRECTION_FLOOR
    )
    if overlap < 0:
        field = frog_ptycho.time_reversed(field)
    return field, overlap, notes


def _corrected(
    field: NDArray[np.complex128],
    dt: float,
    carrier: float,
    spec: FrogPtychoSpec,
    transfer: Optional[Table],
) -> NDArray[np.complex128]:
    """The field with the window removed or the transfer table applied (never both).

    Both act on the spectrum in the spectral phase's convention: the window
    added ``+n omega L / c`` (constant and linear parts aside), so it is
    taken off; the table holds wanted minus measured, so it is added. Off
    the table's wavelengths its first and last rows hold.
    """
    import numpy as np

    from geecs_analysis.algorithms import dispersion, frog_ptycho

    if spec.window_material is None and transfer is None:
        return field
    omega = carrier + frog_ptycho.frequency_grid(len(field), dt)
    spectral = frog_ptycho.to_frequency(field)
    if spec.window_material is not None:
        spectral = spectral * np.exp(
            -1j
            * dispersion.window_phase(
                spec.window_material, spec.window_thickness_mm, omega, carrier
            )
        )
    if transfer is not None:
        wavelength = 2.0 * np.pi * frog_ptycho.C_LIGHT * 1e-6 / omega
        rows = transfer.floats("wavelength_nm")
        order = np.argsort(rows)
        rows = rows[order]
        phase = np.interp(wavelength, rows, transfer.floats("phase_rad")[order])
        spectral = spectral * np.exp(1j * phase)
        if spec.transfer_spectrum:
            if "amplitude_ratio" not in transfer.columns:
                raise ValueError(
                    "transfer_spectrum: the transfer table has no amplitude_ratio column"
                )
            spectral = spectral * np.interp(
                wavelength, rows, transfer.floats("amplitude_ratio")[order]
            )
    return frog_ptycho.to_time(spectral)


def _pulse(
    field: NDArray[np.complex128], dt: float, carrier: float
) -> tuple[dict[str, tuple[NDArray[np.float64], str, str]], dict[str, float]]:
    """One pulse's lineouts and the scalars that describe it (:data:`CORRECTED`).

    The lineouts are ``key -> (values, axis, unit)``, the axis ``"time"``
    or ``"wavelength"``; with the wavelengths and times. The peak goes to
    the window's centre and the phase there to zero (arrival time and
    absolute phase are not physics); the temporal outputs are in physical
    time, the field run backwards.
    """
    import numpy as np

    from geecs_analysis.algorithms import frog_ptycho

    n = len(field)
    field = np.roll(field, n // 2 - int(np.argmax(np.abs(field))))
    field = field * np.exp(-1j * np.angle(field[n // 2]))
    physical = frog_ptycho.physical_time(field)
    power = np.abs(physical) ** 2
    temporal_intensity = power / power.max()
    temporal_phase = np.unwrap(np.angle(physical))
    # Power per joule of pulse energy, TW/J: 1e3 |E|^2 / sum|E|^2 dt (fs).
    power_tw_per_j = 1e3 * power / max(float(power.sum()) * dt, 1e-300)

    spectral = frog_ptycho.to_frequency(field)
    omega = carrier + frog_ptycho.frequency_grid(n, dt)
    wavelength = 2.0 * np.pi * frog_ptycho.C_LIGHT * 1e-6 / omega
    order = np.argsort(wavelength)
    spectral_intensity = (np.abs(spectral) ** 2)[order]
    spectral_intensity = spectral_intensity / spectral_intensity.max()
    spectral_phase = np.unwrap(np.angle(spectral))[order]
    spectral_phase = spectral_phase - spectral_phase[int(np.argmax(spectral_intensity))]
    lineouts = {
        "temporal_intensity": (temporal_intensity, "time", "norm."),
        "temporal_phase": (temporal_phase, "time", "rad"),
        "spectral_intensity": (spectral_intensity, "wavelength", "norm."),
        "spectral_phase": (spectral_phase, "wavelength", "rad"),
        # Last, so the sidecar's first six columns keep the legacy layout
        # the frog_spectral_phase recipes read by position.
        "power_tw_per_j": (power_tw_per_j, "time", "TW/J"),
    }
    scalars = {
        "temporal_fwhm": frog_ptycho.temporal_fwhm(field, dt),
        "spectral_fwhm": frog_ptycho.fwhm(wavelength[order], spectral_intensity),
        "tw_per_joule": frog_ptycho.peak_power_per_joule(field, dt),
        "center_wavelength": frog_ptycho.centre_wavelength_nm(field, dt, carrier),
        "edge_fraction": frog_ptycho.edge_fraction(field),
    }
    return lineouts, scalars


@measure(
    FrogPtychoSpec,
    ndim={2},
    tables=("spectrum", "transfer"),
    sidecar="retrieved_lineouts",
    analysis_tables=ANALYSIS_TABLES,
    shot_scalars=(STAGE_COLUMN,),
)
def frog_ptycho(
    frame: Frame,
    spec: FrogPtychoSpec,
    *,
    spectrum: Optional[Table] = None,
    transfer: Optional[Table] = None,
) -> Measurement:
    """Retrieve the pulse; return the measured trace with the retrieval's scalars and lineouts.

    An empty trace (the ``frog_grid`` step found none on the camera frame)
    gives every scalar NaN, a note and no lineouts.
    """
    import numpy as np

    from geecs_data_utils.frames import Axis, Frame
    from geecs_analysis.algorithms import frog_ptycho
    from geecs_analysis.measurement import Measurement, Projection
    from geecs_analysis.steps.frog_grid import frog_grid_of, spectrum_from_table

    dt, carrier = frog_grid_of(frame)
    n = frame.data.shape[0]
    measured = np.clip(np.asarray(frame.data, dtype=float), 0.0, None)
    peak = float(measured.max())
    if peak <= 0:
        twins = [f"{key}{CORRECTED_SUFFIX}" for key in CORRECTED if spec.corrects]
        return Measurement(
            scalars=dict.fromkeys([*SCALARS, *twins], float("nan")),
            frame=frame.replace(data=measured),
            notes=(
                "no trace: nothing on the camera frame stands above its background "
                "(frog_grid's min_peak; a crop that cuts into the trace reads the "
                "same), or its light is outside the FROG grid",
            ),
            layout=LAYOUT,
        )
    measured = measured / peak
    target = None if spectrum is None else spectrum_from_table(spectrum, n, dt, carrier)
    result = frog_ptycho.retrieve(
        measured,
        spec.iterations,
        spectrum=target,
        beta=spec.beta,
        seed=spec.seed,
        noise_floor=spec.noise_floor,
    )

    field, overlap, notes_direction = _on_reference_branch(
        result.field, dt, frame, spec
    )
    # The retrieved trace the figure sets beside the measured one: of the
    # field as retrieved (a window's GDD would make the two disagree for no
    # fault of the retrieval). Either branch gives it.
    retrieved_trace = frog_ptycho.shg_trace(field)
    retrieved_trace = retrieved_trace / max(float(retrieved_trace.max()), 1e-300)
    lineouts, pulse_scalars = _pulse(field, dt, carrier)
    pulses = [("", lineouts, pulse_scalars)]
    if spec.corrects:
        corrected_lineouts, corrected_scalars = _pulse(
            _corrected(field, dt, carrier, spec, transfer), dt, carrier
        )
        pulses.append((CORRECTED_SUFFIX, corrected_lineouts, corrected_scalars))

    time = frog_ptycho.time_grid(n, dt)
    omega = carrier + frog_ptycho.frequency_grid(n, dt)
    wavelength = np.sort(2.0 * np.pi * frog_ptycho.C_LIGHT * 1e-6 / omega)
    scalars = {
        "temporal_fwhm": pulse_scalars["temporal_fwhm"],
        "spectral_fwhm": pulse_scalars["spectral_fwhm"],
        "frog_error": result.error,
        "frog_iterations": float(result.iteration),
        "tw_per_joule": pulse_scalars["tw_per_joule"],
        "center_wavelength": pulse_scalars["center_wavelength"],
        "delay_asymmetry": frog_ptycho.delay_asymmetry(measured)[0],
        "edge_fraction": pulse_scalars["edge_fraction"],
        "direction_overlap": abs(overlap),
        "direction_referenced": float(spec.referenced),
    }
    for suffix, _, values in pulses[1:]:
        scalars.update({f"{key}{suffix}": values[key] for key in CORRECTED})
    notes = tuple(notes_direction) + tuple(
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

    axes = {"time": time_axis, "wavelength": wave_axis}
    extras = {
        f"{key}{suffix}": lineout(values, axes[axis], unit)
        for suffix, pulse, _ in pulses
        for key, (values, axis, unit) in pulse.items()
    }
    # 2D, so the sidecar and the tables (1D columns) never carry it.
    extras["retrieved_trace"] = trace.replace(data=retrieved_trace)
    return Measurement(
        scalars=scalars,
        frame=trace,
        overlays=overlays,
        extras=extras,
        notes=notes,
        layout=LAYOUT,
    )
