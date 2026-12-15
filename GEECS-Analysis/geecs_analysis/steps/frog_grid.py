"""A GRENOUILLE/FROG camera frame resampled onto the square SHG-FROG grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field

from geecs_analysis.registry import StepSpec, step

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame


#: Axis labels the ``frog_ptycho`` measure recognises its grid by.
DELAY_LABEL = "delay"
FREQUENCY_LABEL = "SH angular frequency"


class FrogGridSpec(StepSpec):
    """Put a FROG camera frame on the grid an SHG-FROG retrieval needs.

    ``n`` points of delay step ``bin_delay * delay_fs_per_pixel`` down the
    rows, and across the second-harmonic angular frequency on the Fourier-
    conjugate grid about twice the fundamental carrier ``lambda0_nm``. The
    median comes off as the background, the trace is centred in delay on its
    own centroid, both axes are interpolated (zero outside the camera), and
    the result is peak-normalised. Run it after any crop or hit removal and
    before the ``frog_ptycho`` measure.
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


@step(FrogGridSpec, ndim={2})
def frog_grid(frame: Frame, spec: FrogGridSpec) -> Frame:
    """Resample the trace and replace both axes with the grid's (fs and rad/fs)."""
    import numpy as np
    from geecs_data_utils.frames import Axis

    from geecs_analysis.algorithms import shg_frog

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
    trace, dt_fs = shg_frog.camera_to_grid(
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
    carrier = 2.0 * float(shg_frog.angular_frequency(spec.lambda0_nm))
    return frame.replace(
        data=trace,
        axes=(
            Axis(shg_frog.time_grid(spec.n, dt_fs), unit="fs", label=DELAY_LABEL),
            Axis(
                carrier + shg_frog.frequency_grid(spec.n, dt_fs),
                unit="rad/fs",
                label=FREQUENCY_LABEL,
            ),
        ),
    )
