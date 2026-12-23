"""A quick pulse from a GRENOUILLE trace, for a live view: no vendor library, no service.

The record is the ``frog`` measure (Kane's FROG.dll, on the scan's frames). This
one is :mod:`geecs_analysis.algorithms.shg_frog`, a fraction of a second a frame
on one core, so a live host can run it on every shot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Mapping

from pydantic import Field, field_validator

from geecs_analysis.registry import Curve, MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_analysis.measurement import Measurement

SCALARS = (
    "pulse_width_rms",
    "main_peak_fwhm",
    "tw_per_joule",
    "spectral_fwhm",
    "center_wavelength",
    "frog_error",
)

#: A retrieval whose error is above this does not look like its trace.
POOR_FIT = 0.05

#: The delay step a grid size takes by itself, fs.
STEPS = {64: 7.0, 128: 4.0}


class FrogQuickSpec(MeasureSpec):
    """The trace's calibration and how hard to look.

    A frame always gives the same answer, unless ``max_time`` cuts its retrieval short.

    The frame's background is taken to be flat. A recipe on a camera whose is not (a
    gradient of stray light) subtracts it in a step: left in, it widens the pulse.
    The trace's centre is within about 15 nm of ``lam0``.

    Phases are those of the physical pulse ``∫ S(w) exp(i phi(w)) exp(-i w t) dw``:
    glass is positive GDD, a grating pair negative, and positive TOD puts the
    satellites after the main peak. The trace does not give the direction of time:
    the pulse is drawn with its longer side late and the phase is that picture's.
    So a symmetric pulse's chirp sign is not measured, and ``frog_ptycho``, which
    takes its reference's branch or else positive GDD, can draw the mirror image
    with every phase order opposite.
    """

    kind: Literal["frog_quick"] = "frog_quick"
    scalar_docs: ClassVar[Mapping[str, str]] = {
        "pulse_width_rms": (
            "Pulse width from the rms of the retrieved intensity, in fs, scaled so "
            "that a Gaussian's is its FWHM (about 3 % less, its faint wings left out): "
            "every sub-pulse counts by its energy"
        ),
        "main_peak_fwhm": "FWHM of the retrieved pulse's highest peak alone, in fs",
        "tw_per_joule": (
            "Peak power per joule of pulse energy, in TW/J; multiply by the pulse "
            "energy for the peak power"
        ),
        "spectral_fwhm": "FWHM of the retrieved spectrum's highest peak, in nm",
        "center_wavelength": "Mean wavelength of the retrieved spectrum, in nm",
        "frog_error": "RMS mismatch between the measured and retrieved traces, peak 1",
    }
    delt: float = Field(0.85, gt=0, description="Time-delay step per pixel (rows), fs.")
    dellam: float = Field(
        -0.085,
        description="Wavelength step per pixel (columns), nm (negative per the instrument convention).",
    )
    lam0: float = Field(
        400.0, gt=0, description="Wavelength at the frame's centre column, nm."
    )
    N: Literal[64, 128] = Field(
        64,
        description="Retrieval grid size: 64, or 128 for finer steps at about four times the time.",
    )
    delay_step: float | None = Field(
        None, gt=0, description="Delay step of the grid, fs (unset: 7 at 64, 4 at 128)."
    )
    iterations: int = Field(
        60, ge=1, le=1000, description="Iterations from each start."
    )
    starts: int = Field(
        4, ge=1, le=20, description="Starting guesses; the lowest error is kept."
    )
    target_error: float = Field(
        0.0,
        ge=0,
        lt=1,
        description="Stop looking at the first FROG error this low (0: every iteration of every start).",
    )
    max_time: float = Field(
        0.0,
        ge=0,
        le=60,
        description=(
            "Longest the retrieval of one frame looks, in s, then its best so far "
            "(0: no limit). A frame cut short may give another answer when run again."
        ),
    )
    min_peak: float = Field(
        3.5,
        ge=0,
        description=(
            "Least height of the trace above the frame's border, in pixel units, over "
            "most of some 3 x 3 pixels, so no bright pixel passes for one; more on a "
            "noisy frame. Below it every value is NaN: a retrieval from noise looks "
            "like a pulse. On an 8-bit camera saved traces of 4 counts gave FROG.dll's "
            "widths, and empty frames stood at 2."
        ),
    )

    @field_validator("dellam")
    @classmethod
    def _some_dispersion(cls, dellam: float) -> float:
        if dellam == 0:
            raise ValueError("a wavelength step of 0 is no calibration")
        return dellam

    def emitted_scalars(self) -> frozenset[str]:
        """Every frame emits the same scalars."""
        return frozenset(SCALARS)

    def emitted_curves(self) -> dict[str, Curve]:
        """The pulse and its spectrum, then the two traces the retrieval is judged by."""
        line, square = (self.N,), (self.N, self.N)
        time, wave = (("time", "fs"),), (("wavelength", "nm"),)
        trace = (("frequency", "1/fs"), ("delay", "fs"))
        return {
            "temporal_intensity": Curve(line, "", time),
            "temporal_phase": Curve(line, "rad", time),
            "spectral_intensity": Curve(line, "", wave),
            "spectral_phase": Curve(line, "rad", wave),
            "measured_trace": Curve(square, "", trace),
            "retrieved_trace": Curve(square, "", trace),
        }


@measure(FrogQuickSpec, ndim={2})
def frog_quick(frame: Frame, spec: FrogQuickSpec) -> Measurement:
    """Retrieve the pulse; a frame without a trace gives NaN and a note."""
    import numpy as np

    from geecs_analysis.algorithms import shg_frog as shg
    from geecs_analysis.measurement import Measurement
    from geecs_data_utils.frames import Axis, Frame

    try:
        trace = shg.grid_trace(
            frame.data,
            spec.delt,
            spec.dellam,
            spec.lam0,
            spec.N,
            spec.delay_step or STEPS[spec.N],
            spec.min_peak,
        )
    except shg.NoTrace as reason:
        return Measurement(
            scalars=dict.fromkeys(SCALARS, float("nan")),
            frame=frame,
            notes=(str(reason),),
        )
    pulse = shg.retrieve(
        trace.values,
        spec.iterations,
        spec.starts,
        target_error=spec.target_error,
        max_time=spec.max_time,
    )
    intensity, phase = shg.temporal(pulse)
    wavelength, spectrum, spectral_phase = shg.spectral(pulse, trace)
    step = trace.delay[1] - trace.delay[0]
    weight = spectrum * np.abs(np.gradient(wavelength))
    scalars = {
        "pulse_width_rms": shg.rms_width(trace.delay, intensity),
        "main_peak_fwhm": shg.peak_fwhm(trace.delay, intensity),
        "tw_per_joule": float(1000.0 / (intensity.sum() * step)),
        "spectral_fwhm": shg.peak_fwhm(wavelength, spectrum),
        "center_wavelength": float(wavelength @ weight / weight.sum()),
        "frog_error": pulse.error,
    }
    doubts = list(trace.doubts)
    if pulse.error > POOR_FIT:
        doubts.append(
            f"the retrieval does not fit its trace (FROG error {pulse.error:.2g})"
        )
    time = Axis(trace.delay, label="time", unit="fs")
    wave = Axis(wavelength, label="wavelength", unit="nm")
    axes = (
        Axis(trace.centre + trace.frequency, label="frequency", unit="1/fs"),
        Axis(trace.delay, label="delay", unit="fs"),
    )

    def lineout(values: np.ndarray, axis: Axis) -> Frame:
        return Frame.from_array(values, axes=(axis,), shot=frame.shot)

    retrieved = Frame.from_array(pulse.trace, axes=axes, shot=frame.shot)
    return Measurement(
        scalars=scalars,
        frame=retrieved,
        notes=("do not trust this pulse: " + "; ".join(doubts),) if doubts else (),
        extras={
            "temporal_intensity": lineout(intensity, time),
            "temporal_phase": lineout(phase, time),
            "spectral_intensity": lineout(spectrum, wave),
            "spectral_phase": lineout(spectral_phase, wave),
            "measured_trace": Frame.from_array(
                trace.values, axes=axes, shot=frame.shot
            ),
            "retrieved_trace": retrieved,
        },
    )
