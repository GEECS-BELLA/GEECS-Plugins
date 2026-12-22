"""The quick FROG retrieval on camera frames drawn from known pulses."""

from __future__ import annotations

import numpy as np
import pytest

from geecs_analysis.algorithms import shg_frog as shg
from geecs_analysis.measures.frog_quick import SCALARS, FrogQuickSpec
from geecs_analysis.run import analyze
from geecs_analysis.specs import Analysis
from geecs_data_utils.frames import Frame

DELT, DELLAM = 0.9, -0.08


def gaussian(fwhm: float, chirp: float = 0.0, at: float = 0.0):
    """E(t) of an intensity `fwhm` (fs), `chirp` in rad/fs^2."""
    return lambda t: np.exp(
        -2 * np.log(2) * ((t - at) / fwhm) ** 2 + 1j * chirp * (t - at) ** 2
    )


def frame_of(
    field,
    delt=DELT,
    dellam=DELLAM,
    lam0=400.0,
    peak=180.0,
    noise=0.5,
    offset=3.0,
    shape=(576, 768),
) -> Frame:
    """The camera frame a field makes: its SHG trace by direct transform at every pixel, with noise."""
    t = np.arange(-400, 400, 2.0)
    delays = (
        np.arange(shape[0]) - shape[0] / 2 + 7.3
    ) * delt  # delay zero off the middle row
    wavelength = lam0 + (np.arange(shape[1]) - (shape[1] - 1) / 2) * dellam
    nu = shg.C / wavelength - shg.C / 400.0  # the pulses' second harmonic is at 400 nm
    gate = np.array([field(t - d) for d in delays])
    trace = (
        np.abs((field(t) * gate) @ np.exp(-2j * np.pi * np.outer(t, nu))) ** 2
        / wavelength**2
    )
    image = (
        trace / trace.max() * peak
        + offset
        + np.random.default_rng(3).normal(0, noise, shape)
    )
    return Frame.from_array(np.clip(np.round(image), 0, 255))


def run(frame: Frame, **spec):
    values = {"delt": DELT, "dellam": DELLAM, **spec}
    return analyze(frame, Analysis(steps=[], measure=FrogQuickSpec(**values)))


@pytest.mark.parametrize("size", [64, 128])
@pytest.mark.parametrize(
    "fwhm,chirp", [(35.0, 0.0), (60.0, 0.0), (60.0, 6e-4), (110.0, 1.5e-4)]
)
def test_a_known_pulse_comes_back(size, fwhm, chirp):
    result = run(frame_of(gaussian(fwhm, chirp)), N=size)
    assert set(result.scalars) == set(SCALARS) and not result.notes
    assert result.scalars["pulse_width_rms"] == pytest.approx(fwhm, rel=0.08)
    assert result.scalars["main_peak_fwhm"] == pytest.approx(fwhm, rel=0.08)
    # a Gaussian: peak power = 0.94 E / FWHM
    assert result.scalars["tw_per_joule"] == pytest.approx(939.4 / fwhm, rel=0.08)
    bandwidth = (
        0.4413
        / fwhm
        * np.sqrt(1 + (chirp * fwhm**2 / (2 * np.log(2))) ** 2)
        * 800**2
        / shg.C
    )
    assert result.scalars["spectral_fwhm"] == pytest.approx(bandwidth, rel=0.12)
    assert result.scalars["center_wavelength"] == pytest.approx(800, abs=1.0)
    assert result.scalars["frog_error"] < 0.01


def test_the_calibration_scales_the_answer():
    frame = frame_of(gaussian(50.0))
    wide = run(frame, delt=2 * DELT).scalars["pulse_width_rms"]
    # the delay axis alone is doubled, so the trace is no transform-limited pulse's: wider, not twice
    assert wide > 1.4 * run(frame).scalars["pulse_width_rms"]


def test_the_wavelength_axis_and_its_direction():
    right = frame_of(gaussian(50.0), lam0=402.0)  # the trace off the middle column
    assert run(right, lam0=402.0).scalars["center_wavelength"] == pytest.approx(
        800, abs=1.0
    )
    assert run(right, lam0=402.0, dellam=-DELLAM).scalars[
        "center_wavelength"
    ] == pytest.approx(808, abs=1.0)


def test_the_second_pulse_is_drawn_late_and_counts_in_the_rms_only():
    main, second = (
        gaussian(40.0),
        gaussian(40.0, at=-90.0),
    )  # before it, where no SHG trace can tell
    result = run(frame_of(lambda t: main(t) + 0.45 * second(t)), N=128)
    intensity = result.extras["temporal_intensity"]
    time = intensity.axes[0].values
    assert time[np.argmax(intensity.data)] == 0
    assert intensity.data[time > 50].sum() > 5 * intensity.data[time < -50].sum()
    assert result.scalars["pulse_width_rms"] > 1.2 * result.scalars["main_peak_fwhm"]


@pytest.mark.parametrize("peak,noise", [(0.0, 0.3), (0.0, 1.0), (0.0, 4.0), (1.0, 1.0)])
def test_no_trace_is_nan_never_a_pulse(peak, noise):
    result = run(frame_of(gaussian(35.0), peak=peak, noise=noise, offset=12.0))
    assert all(np.isnan(v) for v in result.scalars.values()) and set(
        result.scalars
    ) == set(SCALARS)
    assert "no trace" in result.notes[0]


def test_a_trace_cut_off_or_too_long_is_said_however_well_it_fits():
    whole = frame_of(gaussian(80.0))
    assert not run(whole).notes
    cut = run(Frame.from_array(np.vstack([whole.data[250:], np.full((250, 768), 3.0)])))
    # it fits itself, and reads short
    assert cut.scalars["pulse_width_rms"] < 70 and cut.scalars["frog_error"] < 0.05
    assert cut.notes == (
        "do not trust this pulse: the trace is cut off at the frame's edge",
    )
    long = run(frame_of(gaussian(175.0)))
    assert long.scalars["pulse_width_rms"] < 160
    assert "larger than the retrieval's grid" in long.notes[0]


def test_a_spot_at_the_edge_is_no_cut_off_trace():
    data = frame_of(gaussian(80.0)).data.copy()
    data[:3, 300:303] = 150
    assert not run(Frame.from_array(data)).notes


def test_a_background_that_slopes_is_no_trace():
    slope = np.round(np.indices((576, 768))[1] * 40 / 768)
    assert "no trace" in run(Frame.from_array(slope)).notes[0]


def test_a_retrieval_unlike_its_trace_is_said():
    far = run(frame_of(gaussian(50.0), lam0=378.0), lam0=378.0)  # 22 nm off the middle
    assert far.scalars["frog_error"] > 0.05 and "does not fit" in far.notes[0]


@pytest.mark.parametrize("bright", [80, 150, 254, 4095])
@pytest.mark.parametrize("noise", [0.0, 1.0])
def test_a_hot_pixel_is_no_trace(bright, noise):
    data = np.abs(np.random.default_rng(5).normal(0, noise, (576, 768))).round()
    for at in ((300, 400), (120, 90), (301, 640)):
        data[at] = bright
    result = run(Frame.from_array(data))
    assert "no trace" in result.notes[0]
    assert all(np.isnan(v) for v in result.scalars.values())


def test_a_few_bad_pixels_side_by_side_are_no_trace():
    data = np.zeros((576, 768))
    data[300, 400:402] = data[301, 400:402] = 254
    assert "no trace" in run(Frame.from_array(data)).notes[0]


def test_hot_pixels_do_not_move_a_real_pulse():
    clean = frame_of(gaussian(60.0))
    data = clean.data.copy()
    for at in ((40, 60), (288, 500), (500, 700)):
        data[at] = 254
    assert run(Frame.from_array(data)).scalars["pulse_width_rms"] == pytest.approx(
        run(clean).scalars["pulse_width_rms"], rel=0.01
    )


@pytest.mark.parametrize("fwhm,peak", [(15.0, 180.0), (25.0, 30.0), (60.0, 5.0)])
def test_a_short_or_a_faint_trace_is_still_a_pulse(fwhm, peak):
    """What removes a lone pixel keeps the narrowest and the weakest real light."""
    result = run(frame_of(gaussian(fwhm), peak=peak), N=128)
    assert result.scalars["pulse_width_rms"] == pytest.approx(fwhm, rel=0.15)


def test_one_frame_one_answer():
    frame = frame_of(gaussian(45.0, 4e-4))
    assert run(frame).scalars == run(frame).scalars


def test_phase_is_shown_only_where_there_is_light():
    extras = run(frame_of(gaussian(60.0, 6e-4)), N=128).extras
    for part in ("temporal", "spectral"):
        lit = extras[f"{part}_intensity"].data >= 0.05
        assert np.isfinite(extras[f"{part}_phase"].data[lit]).all()
        assert np.isnan(extras[f"{part}_phase"].data).any()
    t = extras["temporal_phase"].axes[0].values
    lit = np.abs(t) <= 50
    curve = np.polyfit(t[lit], extras["temporal_phase"].data[lit], 2)[0]
    assert abs(curve) == pytest.approx(6e-4, rel=0.15)  # its sign goes with time's


def test_too_fine_a_step_is_refused():
    with pytest.raises(ValueError, match="too fine"):
        run(frame_of(gaussian(50.0)), delay_step=0.5)


def test_a_target_error_stops_the_search_at_the_first_fit_this_good():
    frame = frame_of(gaussian(90))
    best = run(frame, iterations=200).scalars["frog_error"]
    enough = run(frame, iterations=200, target_error=0.02).scalars
    assert best < enough["frog_error"] <= 0.02
    assert enough["pulse_width_rms"] == pytest.approx(87, rel=0.15)


def test_a_time_limit_keeps_the_best_so_far():
    import time

    frame = frame_of(gaussian(90))
    began = time.perf_counter()
    cut = run(frame, iterations=1000, starts=20, max_time=0.05)
    assert time.perf_counter() - began < 5  # 20000 iterations are far longer
    assert np.isfinite(cut.scalars["pulse_width_rms"])
    # the shortest limit is still one iteration, so always a pulse
    assert np.isfinite(run(frame, max_time=1e-9).scalars["frog_error"])
