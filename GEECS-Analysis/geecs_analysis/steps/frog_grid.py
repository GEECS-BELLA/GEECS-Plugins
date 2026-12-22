"""A GRENOUILLE/FROG camera frame resampled onto the square SHG-FROG grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field, model_validator

from geecs_analysis.registry import StepSpec, step

if TYPE_CHECKING:
    import numpy as np
    from geecs_data_utils.frames import Frame
    from geecs_data_utils.tables import Table


#: Axis labels a FROG-grid consumer recognises the grid by (:func:`frog_grid_of`).
DELAY_LABEL = "delay"
FREQUENCY_LABEL = "SH angular frequency"

#: Columns of a fundamental-spectrum table (:func:`spectrum_from_table`).
SPECTRUM_COLUMNS = ("wavelength_nm", "intensity")

#: Relative tolerance on the grid's Fourier conjugacy, ``d_omega * n * dt = 2 pi``.
CONJUGACY_RTOL = 1e-9

#: Speed of light in nm/fs, for the spec's numpy-free band check.
_C_NM_PER_FS = 299.792458


class FrogGridSpec(StepSpec):
    """Put a FROG camera frame on the grid an SHG-FROG retrieval needs.

    ``n`` points of delay step ``bin_delay * delay_fs_per_pixel`` down the
    rows, and across the second-harmonic angular frequency on the Fourier-
    conjugate grid about twice the fundamental carrier ``lambda0_nm``. The
    median comes off as the background, the trace is centred in delay on its
    own centroid, both axes are interpolated (zero outside the camera), and
    the result is peak-normalised. A frame with no trace on it (``min_peak``)
    gives an all-zero grid. Run it after any crop or hit removal and before
    the ``frog_ptycho`` measure; a crop leaves a dark border around the trace,
    which the ``min_peak`` test takes its background and noise from.
    """

    step: Literal["frog_grid"] = "frog_grid"
    delay_fs_per_pixel: float = Field(
        gt=0, description="Delay step of one camera pixel along the delay axis, fs."
    )
    sh_nm_per_pixel: float = Field(
        description=(
            "Second-harmonic wavelength step per camera pixel along the "
            "spectrometer axis, nm (negative when wavelength falls across the sensor)."
        )
    )
    sh_nm_at_pixel0: float = Field(
        gt=0,
        description="Second-harmonic wavelength at sensor pixel 0 of the spectrometer axis, nm.",
    )
    lambda0_nm: float = Field(
        gt=0,
        description=(
            "Fundamental carrier wavelength, nm: the grid's frequency axis is "
            "centred on twice its angular frequency."
        ),
    )
    delay_axis: Literal["rows", "columns"] = Field(
        "rows",
        description="Which image axis carries delay: 'rows' (down the image) or 'columns'.",
    )
    n: Literal[64, 128, 256, 512, 1024] = Field(
        512, description="Grid points on each axis (the retrieval's grid size)."
    )
    bin_delay: int = Field(
        2,
        ge=1,
        description=(
            "Camera pixels per grid step in delay; n x bin_delay x "
            "delay_fs_per_pixel is the time window, which must hold the longest pulse."
        ),
    )
    subtract_median: bool = Field(
        True,
        description="Subtract the frame's median as the background before gridding.",
    )
    min_peak: float = Field(
        3.5,
        ge=0,
        description=(
            "Least height of the trace above the frame's border, in pixel units, over "
            "most of some 3 x 3 pixels, so no bright pixel passes for one; more on a "
            "noisy frame. Below it the grid is all zero and the frog_ptycho measure "
            "gives NaN: a retrieval from noise looks like a pulse. The same test as "
            "frog_quick's; a frame under 41 pixels a side has no border and is not tested. "
            "The background and noise are the frame's outer 20 pixels, so a crop that cuts "
            "into the trace reads as no trace: crop wider, or 0 turns the test off."
        ),
    )

    @model_validator(mode="after")
    def _a_real_band(self) -> FrogGridSpec:
        """Refuse a zero spectral step, and a grid whose band reaches zero frequency."""
        if self.sh_nm_per_pixel == 0:
            raise ValueError("sh_nm_per_pixel must not be zero")
        carrier = 2.0 * 3.141592653589793 * _C_NM_PER_FS / self.lambda0_nm
        half_band = 3.141592653589793 / (self.bin_delay * self.delay_fs_per_pixel)
        if half_band >= carrier:
            raise ValueError(
                "the grid's fundamental band reaches zero frequency: raise bin_delay "
                f"(delay step {self.bin_delay * self.delay_fs_per_pixel:.4g} fs, "
                f"at least {3.141592653589793 / carrier:.4g} fs needed)"
            )
        return self


def _holds_a_trace(data: np.ndarray, min_peak: float) -> bool:
    """Whether the camera frame passes ``frog_quick``'s test for a trace, in raw counts."""
    from geecs_analysis.algorithms import shg_frog

    if min_peak <= 0:
        return True  # not tested: every frame is gridded as it is
    try:
        shg_frog.trace_light(data, min_peak)
    except shg_frog.NoTrace:
        return False
    except ValueError:
        # Too small a frame to have a border to test against: grid it as it is.
        return True
    return True


@step(FrogGridSpec, ndim={2})
def frog_grid(frame: Frame, spec: FrogGridSpec) -> Frame:
    """Resample the trace and replace both axes with the grid's (fs and rad/fs).

    A frame that holds no trace comes out as an all-zero grid frame: the
    peak normalisation would otherwise raise its noise to a full-scale trace.
    """
    import numpy as np
    from geecs_data_utils.frames import Axis

    from geecs_analysis.algorithms import frog_ptycho

    data = np.asarray(frame.data, dtype=float)
    delay_axis, spectral_axis = frame.axes
    if spec.delay_axis == "columns":
        data = data.T
        delay_axis, spectral_axis = spectral_axis, delay_axis
    for axis in (delay_axis, spectral_axis):
        if axis.unit != "px":
            raise ValueError(
                f"frog_grid needs the camera's pixel axes, got an axis in {axis.unit!r}"
            )
    if not _holds_a_trace(data, spec.min_peak):
        data = np.zeros_like(data)
    trace, dt_fs = frog_ptycho.camera_to_grid(
        data,
        delay_fs_per_pixel=spec.delay_fs_per_pixel,
        sh_nm_per_pixel=spec.sh_nm_per_pixel,
        sh_nm_at_pixel0=spec.sh_nm_at_pixel0,
        lambda0_nm=spec.lambda0_nm,
        n=spec.n,
        bin_delay=spec.bin_delay,
        subtract_median=spec.subtract_median,
        row_px=delay_axis.values,
        col_px=spectral_axis.values,
    )
    carrier = 2.0 * float(frog_ptycho.angular_frequency(spec.lambda0_nm))
    return frame.replace(
        data=trace,
        axes=(
            Axis(frog_ptycho.time_grid(spec.n, dt_fs), unit="fs", label=DELAY_LABEL),
            Axis(
                carrier + frog_ptycho.frequency_grid(spec.n, dt_fs),
                unit="rad/fs",
                label=FREQUENCY_LABEL,
            ),
        ),
    )


def frog_grid_of(frame: Frame) -> tuple[float, float]:
    """The grid's time step (fs) and fundamental carrier (rad/fs), checked.

    The frame must be what the ``frog_grid`` step makes: square, a uniform
    delay axis in fs centred on index ``n // 2``, and an angular-frequency
    axis in rad/fs Fourier-conjugate to it, twice the carrier at ``n // 2``,
    whose fundamental band (carrier ± π/dt) stays above zero frequency.

    Raises
    ------
    ValueError
        If it is not.
    """
    import numpy as np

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
    carrier = float(omega.values[n // 2]) / 2.0
    if carrier - np.pi / dt <= 0:
        raise ValueError(
            "the FROG grid's fundamental band reaches zero frequency: its delay step "
            f"{dt:.4g} fs is too fine for the carrier; raise bin_delay"
        )
    return dt, carrier


def spectrum_from_table(table: Table, n: int, dt: float, carrier: float) -> object:
    """A spectrum table on the grid's fundamental frequencies, peak-normalised.

    The table's columns are :data:`SPECTRUM_COLUMNS`; one that does not
    reach the grid is an error, never a flat zero constraint.
    """
    import numpy as np

    from geecs_analysis.algorithms import frog_ptycho

    wavelength = table.floats(SPECTRUM_COLUMNS[0])
    intensity = table.floats(SPECTRUM_COLUMNS[1])
    out = frog_ptycho.spectrum_on_grid(wavelength, intensity, n, dt, carrier)
    if not np.any(out > 0):
        raise ValueError(
            "the spectrum table does not reach the FROG grid's frequencies"
        )
    return out / out.max()
