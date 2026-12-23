"""GRENOUILLE/FROG pulse retrieval through a host-supplied retriever.

The retrieval itself is Kane's FROG.dll, a 32-bit Windows program that the
core may not start (no processes, paths or config here). The scan host binds
a retriever under the service name ``frog`` — in practice ImageAnalysis's
``FrogDllRetrieval``, which runs the DLL in a 32-bit Python, natively or
under Wine — and this measure calls it with the processed trace and the
spec's parameters, then packages the result as the legacy
``GrenouilleAnalyzer`` did: five bare scalars, the retrieved trace as the
frame with its two projections, and the temporal/spectral lineouts as
extras (written per shot as the ``-spectrum`` and ``-temporal`` tables).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Mapping

from pydantic import Field

from geecs_analysis.registry import AnalysisTable, MeasureSpec, measure

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame
    from geecs_analysis.measurement import Measurement

#: The binding key of the host's retriever.
SERVICE = "frog"

#: The scalar keys, in the legacy analyzer's order.
SCALARS = (
    "temporal_fwhm",
    "spectral_fwhm",
    "frog_error",
    "frog_iterations",
    "tw_per_joule",
)

#: The per-shot tables, in ``frog_ptycho``'s layout: the spectrum against
#: wavelength and the pulse against time, each with its phase (never masked).
ANALYSIS_TABLES = (
    AnalysisTable("-spectrum", ("spectral_intensity", "spectral_phase")),
    AnalysisTable("-temporal", ("temporal_intensity", "temporal_phase")),
)


class FrogSpec(MeasureSpec):
    """Retrieval parameters, passed unchanged to the host's retriever.

    Fields, defaults and bounds are the v2 ``frog_retrieval`` analyzer's
    (``test_frog_spec_mirrors_the_v2_spec`` pins it), so every v2 config the
    legacy route ran compiles, and a converted diagnostic writes only what
    it set.
    """

    kind: Literal["frog"] = "frog"
    scalar_docs: ClassVar[Mapping[str, str]] = {
        "temporal_fwhm": "FWHM of the retrieved temporal intensity, in fs",
        "spectral_fwhm": "FWHM of the retrieved spectrum, in nm",
        "frog_error": (
            "RMS mismatch between the measured and retrieved traces; lower is "
            "better, below 0.01 is typically good"
        ),
        "frog_iterations": "Iterations the retrieval ran before it stopped",
        "tw_per_joule": (
            "Peak power per joule of pulse energy, in TW/J; multiply by the pulse "
            "energy for the peak power"
        ),
    }
    delt: float = Field(0.85, description="Time-delay step per raw pixel, fs.")
    dellam: float = Field(
        -0.085,
        description="Wavelength step per pixel, nm (negative per the instrument convention).",
    )
    lam0: float = Field(400.0, description="Centre wavelength of the trace, nm.")
    N: Literal[64, 128, 256, 512] = Field(
        512, description="Retrieval grid size: 512, 256, 128 or 64."
    )
    target_error: float = Field(
        0.005,
        description="Stop once the FROG error falls below this (0: never stop early).",
    )
    max_time_seconds: float = Field(
        5.0,
        description=(
            "Stop the retrieval loop after this many seconds. A time cap makes "
            "the result depend on the host's speed and load; prefer max_iterations."
        ),
    )
    max_iterations: int = Field(
        1_000_000_000,
        description="Stop the retrieval loop after this many iterations.",
    )
    noise_subtype: int = Field(
        4, description="Vendor NoiseSubtraction SUBTYPE parameter."
    )
    noise_rad: float = Field(1.0, description="Vendor NoiseSubtraction RAD parameter.")

    def emitted_scalars(self) -> frozenset[str]:
        """Every retrieval emits the same five scalars."""
        return frozenset(SCALARS)


@measure(FrogSpec, ndim={2}, service=SERVICE, analysis_tables=ANALYSIS_TABLES)
def frog(frame: Frame, spec: FrogSpec, retriever: object) -> Measurement:
    """Retrieve the pulse from the processed trace with the host's retriever.

    ``retriever.retrieve_pulse(trace, **parameters)`` returns an object with
    the DLL's outputs (``FrogRetrievalResult``): the five scalars, the
    ``retrieved_trace`` and the ``time``/``wavelength`` lineouts.
    """
    import numpy as np

    from geecs_data_utils.frames import Axis, Frame
    from geecs_analysis.measurement import Measurement, Projection

    if frame.data.ndim != 2:
        raise ValueError("FROG retrieval requires a 2D trace")
    result = retriever.retrieve_pulse(
        np.asarray(frame.data, dtype=np.float64),
        delt=spec.delt,
        dellam=spec.dellam,
        lam0=spec.lam0,
        N=spec.N,
        target_error=spec.target_error,
        max_time_seconds=spec.max_time_seconds,
        max_iterations=spec.max_iterations,
        noise_subtype=spec.noise_subtype,
        noise_rad=spec.noise_rad,
    )
    scalars = {
        "temporal_fwhm": result.temporal_fwhm,
        "spectral_fwhm": result.spectral_fwhm,
        "frog_error": result.frog_error,
        "frog_iterations": result.num_iterations,
        "tw_per_joule": result.tw_per_joule,
    }
    retrieved = Frame.from_array(
        np.asarray(result.retrieved_trace, dtype=np.float64), shot=frame.shot
    )
    overlays = (
        Projection(
            "projection_x",
            1,
            Frame.from_array(
                retrieved.data.sum(axis=0), axes=(retrieved.axes[1],), shot=frame.shot
            ),
        ),
        Projection(
            "projection_y",
            0,
            Frame.from_array(
                retrieved.data.sum(axis=1), axes=(retrieved.axes[0],), shot=frame.shot
            ),
        ),
    )
    time = Axis(np.asarray(result.time, dtype=np.float64), label="time", unit="fs")
    wave = Axis(
        np.asarray(result.wavelength, dtype=np.float64), label="wavelength", unit="nm"
    )

    def lineout(values: object, axis: Axis, unit: str) -> Frame:
        return Frame.from_array(
            np.asarray(values, dtype=np.float64),
            axes=(axis,),
            shot=frame.shot,
            unit=unit,
        )

    extras = {
        "temporal_intensity": lineout(result.temporal_intensity, time, "norm."),
        "temporal_phase": lineout(result.temporal_phase, time, "rad"),
        "spectral_intensity": lineout(result.spectral_intensity, wave, "norm."),
        "spectral_phase": lineout(result.spectral_phase, wave, "rad"),
    }
    return Measurement(
        scalars=scalars, frame=retrieved, overlays=overlays, extras=extras
    )
