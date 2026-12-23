"""The SHG-FROG model, the ptychographic retrieval, the frog_grid step and the frog_ptycho measure.

The retrieval hands back a physical quantity with no closed form, so it is
tested the way that means something: build a pulse whose phase is known,
make the spectrogram it would produce, and see whether the answer comes
back. Ported from the BELLA compressor study's tests where they apply.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from matplotlib.text import Text
from geecs_data_utils.frames import Frame

from geecs_analysis.algorithms import frog_ptycho
from geecs_analysis.measures.frog_ptycho import LAYOUT, SCALARS, FrogPtychoSpec
from geecs_analysis.measures.frog_quick import FrogQuickSpec
from geecs_analysis.render import single
from geecs_analysis.render.specs import FigureSpec
from geecs_analysis.run import analyze
from geecs_analysis.specs import Analysis
from geecs_analysis.steps.frog_grid import FrogGridSpec, frog_grid_of

_spec = importlib.util.spec_from_file_location(
    "synthetic_frog", Path(__file__).with_name("synthetic_frog.py")
)
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

#: A GRENOUILLE-like calibration for the camera tests.
CALIBRATION = {
    "delay_fs_per_pixel": 0.9,
    "sh_nm_per_pixel": -0.085,
    "sh_nm_at_pixel0": 437.7,
    "lambda0_nm": 807.5,
}


# ------------------------------------------------------------------ the model


def test_frequency_grid_is_the_fourier_conjugate():
    grid = frog_ptycho.frequency_grid(64, 2.0)
    assert grid.size == 64
    assert np.diff(grid).std() == pytest.approx(0.0, abs=1e-12)
    assert np.diff(grid)[0] == pytest.approx(2.0 * np.pi / (64 * 2.0))
    assert grid[32] == 0.0 and frog_ptycho.time_grid(64, 2.0)[32] == 0.0


def test_an_unchirped_pulse_gives_a_trace_symmetric_in_both_axes():
    field, _ = synth.pulse(64, 2.0, 30.0)
    trace = frog_ptycho.shg_trace(field)
    tol = 1e-10 * trace.max()
    assert np.allclose(trace[1:, :], trace[1:, :][::-1, :], atol=tol)
    assert np.allclose(trace[:, 1:], trace[:, 1:][:, ::-1], atol=tol)


def test_chirp_widens_the_trace_in_delay_not_in_frequency():
    flat, _ = synth.pulse(128, 2.0, 30.0)
    chirped, _ = synth.pulse(128, 2.0, 30.0, phi2=2000.0)
    a, b = frog_ptycho.shg_trace(flat), frog_ptycho.shg_trace(chirped)

    def width(trace, axis):
        marginal = trace.sum(axis=axis)
        above = np.flatnonzero(marginal >= 0.5 * marginal.max())
        return above[-1] - above[0]

    assert width(b, 1) > 1.5 * width(a, 1)
    assert width(b, 0) == pytest.approx(width(a, 0), abs=2)


def test_frog_error_is_zero_for_a_match_and_blind_to_scale():
    field, _ = synth.pulse(64, 2.0, 30.0, phi2=800.0)
    trace = frog_ptycho.shg_trace(field)
    assert frog_ptycho.frog_error(trace, trace) == pytest.approx(0.0, abs=1e-12)
    assert frog_ptycho.frog_error(trace, 7.3 * trace) == pytest.approx(0.0, abs=1e-12)


def test_time_reversal_gives_the_same_trace():
    """The ambiguity every per-shot scalar must be blind to."""
    field, _ = synth.pulse(64, 2.0, 30.0, phi2=900.0, phi3=8000.0)
    reversed_ = np.conj(np.roll(field[::-1], 1))
    assert np.allclose(
        frog_ptycho.shg_trace(field), frog_ptycho.shg_trace(reversed_), atol=1e-12
    )


def test_temporal_fwhm_and_peak_power_of_a_gaussian():
    n, dt, want = 512, 0.5, 40.0
    t = frog_ptycho.time_grid(n, dt)
    sigma = want / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    field = np.exp(-0.25 * (t / sigma) ** 2)
    assert frog_ptycho.temporal_fwhm(field, dt) == pytest.approx(want, rel=2e-3)
    assert frog_ptycho.peak_power_per_joule(field, dt) == pytest.approx(
        939.4 / want, rel=2e-3
    )
    assert frog_ptycho.edge_fraction(field) < 1e-6


def test_edge_fraction_sees_a_pulse_against_the_window_edge():
    field = np.zeros(100, complex)
    field[[0, 50, 99]] = 1.0
    assert frog_ptycho.edge_fraction(field) == pytest.approx(2 / 3)


# ------------------------------------------------------------- the retrieval


@pytest.mark.parametrize("phi2,phi3", [(0.0, 0.0), (2000.0, 0.0), (1500.0, 20000.0)])
def test_retrieval_recovers_a_known_pulse(phi2, phi3):
    n, dt = 128, 2.0
    truth, _ = synth.pulse(n, dt, 40.0, phi2=phi2, phi3=phi3)
    out = frog_ptycho.retrieve(frog_ptycho.shg_trace(truth), 120, seed=1)
    assert out.error < 1e-3
    assert out.history[-1] <= out.history[0]
    assert frog_ptycho.temporal_fwhm(out.field, dt) == pytest.approx(
        frog_ptycho.temporal_fwhm(truth, dt), rel=0.02
    )


def test_the_spectrum_constraint_is_imposed():
    n, dt = 128, 2.0
    truth, spectrum = synth.pulse(n, dt, 40.0, phi2=1500.0, split=0.035)
    out = frog_ptycho.retrieve(
        frog_ptycho.shg_trace(truth), 60, spectrum=spectrum, seed=1
    )
    got = np.abs(frog_ptycho.to_frequency(out.field)) ** 2
    assert np.max(np.abs(got / got.max() - spectrum / spectrum.max())) < 1e-6


def test_the_constraint_does_not_fake_a_fit_to_noise():
    n, dt = 64, 2.0
    _, spectrum = synth.pulse(n, dt, 40.0)
    noise = np.random.default_rng(0).random((n, n))
    assert frog_ptycho.retrieve(noise, 40, spectrum=spectrum, seed=1).error > 0.05


def test_a_trace_that_is_not_square_is_refused():
    with pytest.raises(ValueError, match="square"):
        frog_ptycho.retrieve(np.ones((16, 32)))


def test_the_retrieval_keeps_the_best_iterate_of_the_second_half():
    n, dt = 64, 6.0
    grid = frog_ptycho.frequency_grid(n, dt)
    field = frog_ptycho.to_time(
        np.exp(-((grid / 0.05) ** 2)) * np.exp(1j * 40.0 * grid**2)
    )
    trace = frog_ptycho.shg_trace(field)
    rng = np.random.default_rng(3)
    trace = np.clip(
        trace + 0.02 * trace.max() * rng.standard_normal(trace.shape), 0, None
    )
    out = frog_ptycho.retrieve(trace, 40, seed=2)
    assert out.error == pytest.approx(float(out.history[20:].min()))
    assert 20 < out.iteration <= out.history.size
    assert frog_ptycho.frog_error(trace, out.trace) == pytest.approx(
        out.error, rel=1e-9
    )


def test_the_retrieval_is_reproducible_from_its_seed():
    truth, _ = synth.pulse(64, 3.0, 30.0, phi2=600.0)
    trace = frog_ptycho.shg_trace(truth)
    a, b = (
        frog_ptycho.retrieve(trace, 10, seed=4),
        frog_ptycho.retrieve(trace, 10, seed=4),
    )
    assert np.array_equal(a.field, b.field)


def test_delay_asymmetry_vanishes_for_any_pulse_wherever_it_sits():
    t = np.arange(64) - 32
    envelope = np.exp(-((t / 8.0) ** 2))
    for phase in (0.0 * t, 0.02 * t**2, 4e-4 * t**3, 0.3 * t):
        trace = frog_ptycho.shg_trace(envelope * np.exp(1j * phase))
        for shift in (0, 7, -5):
            assert frog_ptycho.delay_asymmetry(np.roll(trace, shift, axis=0))[0] < 1e-12


def test_delay_asymmetry_sees_a_per_delay_gain_and_ignores_scale():
    t = np.arange(64) - 32
    trace = frog_ptycho.shg_trace(np.exp(-((t / 8.0) ** 2)) * np.exp(1j * 0.02 * t**2))
    gained = trace * np.linspace(0.6, 1.4, 64)[:, None]
    a = frog_ptycho.delay_asymmetry(gained)[0]
    assert a > 1e-3
    assert frog_ptycho.delay_asymmetry(7.0 * gained)[0] == pytest.approx(a, abs=1e-12)


# --------------------------------------------------------- the camera's grid


def _camera(field, dt, **overrides):
    return synth.camera_frame(field, dt, **{**CALIBRATION, **overrides})


def test_camera_to_grid_recovers_the_model_trace():
    """A frame made from a known trace comes back onto the grid as that trace."""
    n, bin_delay = 128, 3
    dt = bin_delay * CALIBRATION["delay_fs_per_pixel"]
    field, _ = synth.pulse(n, dt, 35.0, phi2=600.0)
    image = _camera(field, dt)
    trace, got_dt = frog_ptycho.camera_to_grid(
        image, n=n, bin_delay=bin_delay, **CALIBRATION
    )
    assert got_dt == pytest.approx(dt)
    want = frog_ptycho.shg_trace(field)
    assert frog_ptycho.frog_error(trace, want / want.max()) < 0.02
    assert trace.max() == pytest.approx(1.0)


def test_the_frog_grid_step_makes_axes_the_measure_recognises():
    n, bin_delay = 64, 4
    dt = bin_delay * CALIBRATION["delay_fs_per_pixel"]
    field, _ = synth.pulse(n, dt, 35.0, phi2=600.0)
    frame = Frame.from_array(_camera(field, dt))
    spec = FrogGridSpec(n=n, bin_delay=bin_delay, **CALIBRATION)
    gridded = analyze(frame, Analysis(steps=(spec,), measure={"kind": "none"})).frame
    assert gridded.data.shape == (n, n)
    got_dt, carrier = frog_grid_of(gridded)
    assert got_dt == pytest.approx(dt)
    assert carrier == float(frog_ptycho.angular_frequency(CALIBRATION["lambda0_nm"]))


def test_the_frog_grid_step_reads_delay_from_columns_too():
    n, bin_delay = 64, 4
    dt = bin_delay * CALIBRATION["delay_fs_per_pixel"]
    field, _ = synth.pulse(n, dt, 35.0, phi2=600.0)
    image = _camera(field, dt)
    rows = analyze(
        Frame.from_array(image),
        Analysis(
            steps=(FrogGridSpec(n=n, bin_delay=bin_delay, **CALIBRATION),),
            measure={"kind": "none"},
        ),  # fmt: skip
    ).frame
    columns = analyze(
        Frame.from_array(image.T),
        Analysis(
            steps=(
                FrogGridSpec(
                    n=n, bin_delay=bin_delay, delay_axis="columns", **CALIBRATION
                ),
            ),  # fmt: skip
            measure={"kind": "none"},
        ),
    ).frame
    assert np.allclose(rows.data, columns.data)


def test_a_crop_before_the_grid_keeps_the_sensor_calibration():
    """roi keeps sensor coordinates, so the wavelength of a column does not move."""
    n, bin_delay = 64, 4
    dt = bin_delay * CALIBRATION["delay_fs_per_pixel"]
    field, _ = synth.pulse(n, dt, 35.0, phi2=600.0)
    frame = Frame.from_array(_camera(field, dt))
    grid = FrogGridSpec(n=n, bin_delay=bin_delay, subtract_median=False, **CALIBRATION)
    whole = analyze(frame, Analysis(steps=({"step": "background_constant", "level": 3.0}, grid), measure={"kind": "none"})).frame  # fmt: skip
    cropped = analyze(
        frame,
        Analysis(
            steps=(
                {"step": "background_constant", "level": 3.0},
                {"step": "roi", "bounds": [[2, 298], [80, 720]]},
                grid,
            ),
            measure={"kind": "none"},
        ),
    ).frame
    assert frog_ptycho.frog_error(cropped.data, whole.data) < 1e-3


def test_the_measure_refuses_a_trace_not_on_a_frog_grid():
    with pytest.raises(ValueError, match="frog_grid"):
        analyze(Frame.from_array(np.ones((64, 64))), Analysis(measure=FrogPtychoSpec()))


# -------------------------------------------------------------- the measure


@pytest.fixture(scope="module")
def measured():
    """One synthetic GRENOUILLE frame retrieved through the step and the measure."""
    n, bin_delay = 64, 4
    dt = bin_delay * CALIBRATION["delay_fs_per_pixel"]
    field, _ = synth.pulse(n, dt, 30.0, phi2=400.0, phi3=1000.0)
    frame = Frame.from_array(_camera(field, dt))
    recipe = Analysis(
        steps=(FrogGridSpec(n=n, bin_delay=bin_delay, **CALIBRATION),),
        measure=FrogPtychoSpec(iterations=60, spectrum="spectrum"),
    )
    _, spectrum = synth.pulse(n, dt, 30.0, phi2=400.0, phi3=1000.0)
    table = synth.table_of(spectrum, n, dt)
    result = analyze(frame, recipe, inputs={"spectrum": table})
    return result, field, dt


def dt_of(frame) -> float:
    return float(np.diff(frame.axes[0].values)[0])


def test_the_measure_emits_its_declared_scalars_and_lineouts(measured):
    result, _, _ = measured
    assert set(result.scalars) == set(SCALARS) == FrogPtychoSpec().emitted_scalars()
    assert "center_wavelength" in SCALARS and "centre_wavelength" not in SCALARS
    assert set(result.extras) == {
        "temporal_intensity",
        "temporal_phase",
        "power_tw_per_j",
        "spectral_intensity",
        "spectral_phase",
        "retrieved_trace",
    }
    assert result.extras["retrieved_trace"].data.shape == (64, 64)
    assert result.extras["temporal_intensity"].axes[0].unit == "fs"
    # TW/J against time: integrates to 1 J (1e3 TW fs), peaks at the scalar
    power = result.extras["power_tw_per_j"]
    assert power.unit == "TW/J"
    assert np.sum(power.data) * dt_of(power) == pytest.approx(1e3, rel=1e-9)
    assert power.data.max() == pytest.approx(result.scalars["tw_per_joule"], rel=1e-12)
    assert result.extras["spectral_intensity"].axes[0].unit == "nm"
    assert np.all(np.diff(result.extras["spectral_intensity"].axes[0].values) > 0)
    assert result.layout == LAYOUT
    assert result.frame.data.shape == (64, 64)


def test_the_measure_retrieves_the_pulse(measured):
    result, field, dt = measured
    s = result.scalars
    assert s["frog_error"] < 0.02  # the camera resampling, not the retrieval
    assert s["temporal_fwhm"] == pytest.approx(
        frog_ptycho.temporal_fwhm(field, dt), rel=0.08
    )
    assert s["center_wavelength"] == pytest.approx(807.5, abs=1.5)
    assert s["edge_fraction"] < 0.01
    assert s["delay_asymmetry"] < 0.01
    assert 30 < s["frog_iterations"] <= 60


def _phase_orders(extras) -> tuple[float, float]:
    """TOD (fs^3) of a measure's spectral phase, and the curvature of its temporal phase (rad/fs^2)."""
    phase, power = extras["spectral_phase"], extras["spectral_intensity"].data
    lit = (power > 0.05) & np.isfinite(phase.data)
    omega = frog_ptycho.angular_frequency(phase.axes[0].values[lit])
    omega = omega - float(frog_ptycho.angular_frequency(CALIBRATION["lambda0_nm"]))
    cubic = np.polyfit(omega, phase.data[lit], 3, w=np.sqrt(power[lit]))[0]
    phase, power = extras["temporal_phase"], extras["temporal_intensity"].data
    t = phase.axes[0].values
    lit = (power > 0.2) & (np.abs(t) < 40)
    return 6 * cubic, np.polyfit(t[lit], phase.data[lit], 2)[0]


def test_both_frog_measures_report_one_phase_convention():
    """Positive TOD puts the satellites late, in the spectral and the temporal phase of both measures."""
    n, bin_delay, tod = 256, 3, 3e4
    dt = bin_delay * CALIBRATION["delay_fs_per_pixel"]
    field, _ = synth.pulse(n, dt, 30.0, phi2=600.0, phi3=tod)
    frame = Frame.from_array(_camera(field, dt))
    middle = (frame.data.shape[1] - 1) / 2
    quick = FrogQuickSpec(
        delt=CALIBRATION["delay_fs_per_pixel"],
        dellam=CALIBRATION["sh_nm_per_pixel"],
        lam0=CALIBRATION["sh_nm_at_pixel0"] + middle * CALIBRATION["sh_nm_per_pixel"],
        N=128,
    )
    grid = FrogGridSpec(n=n, bin_delay=bin_delay, **CALIBRATION)
    for recipe in (
        Analysis(steps=(grid,), measure=FrogPtychoSpec(iterations=100)),
        Analysis(measure=quick),
    ):
        kind = recipe.measure.kind
        extras = analyze(frame, recipe).extras
        pulse = extras["temporal_intensity"]
        t = pulse.axes[0].values
        # One picture in time, or the signs would not compare.
        assert pulse.data[t > 40].sum() > 2 * pulse.data[t < -40].sum(), kind
        cubic, curvature = _phase_orders(extras)
        assert cubic == pytest.approx(tod, rel=0.2), kind
        assert curvature < -5e-5, kind  # positive GDD: red to blue, exp(-i w t)


def test_the_spectrum_table_must_reach_the_grid():
    n = 64
    frame = Frame.from_array(_camera(synth.pulse(n, 3.6, 30.0)[0], 3.6))
    recipe = Analysis(
        steps=(FrogGridSpec(n=n, bin_delay=4, **CALIBRATION),),
        measure=FrogPtychoSpec(iterations=4, spectrum="spectrum"),
    )
    far = synth.spectrum_table(centre_nm=1600.0, width_nm=5.0)
    with pytest.raises(ValueError, match="does not reach"):
        analyze(frame, recipe, inputs={"spectrum": far})


def test_the_layout_draws_a_shot_and_an_average(measured):
    from dataclasses import replace

    result, _, _ = measured
    fig = single(result, FigureSpec())
    assert len(fig.axes) == 6  # four panels and two phase twins
    words = " ".join(t.get_text() for t in fig.findobj(Text))
    assert (
        "centre 80" in words and "n/a" not in words
    )  # its numbers are scalars the measure writes
    averaged = replace(result, extras={})
    assert len(single(averaged, FigureSpec()).axes) == 1


def test_a_grid_of_frog_traces_is_not_drawn_at_equal_aspect(measured):
    """fs against rad/fs: an equal aspect would draw each panel as a line."""
    from dataclasses import replace

    from geecs_analysis.render import image_grid

    result, _, _ = measured
    averaged = replace(result, extras={}, layout=None)
    fig = image_grid([averaged, averaged], style=FigureSpec())
    assert all(ax.get_aspect() == "auto" for ax in fig.axes[:2])
    same_units = replace(
        averaged,
        frame=Frame.from_array(np.ones((4, 6))),  # px against px keeps its geometry
    )
    assert image_grid([same_units], style=FigureSpec()).axes[0].get_aspect() == 1.0


def _no_trace_frame(kind: str) -> np.ndarray:
    """A camera frame that holds no trace: blank, read noise, or a few stray pixels."""
    rng = np.random.default_rng(7)
    shape = (300, 800)
    if kind == "blank":
        return np.full(shape, 3.0)
    if kind == "stray":
        image = np.zeros(shape)
        image.flat[rng.choice(image.size, 40, replace=False)] = rng.integers(1, 4, 40)
        return image
    return 3.0 + rng.normal(0.0, float(kind), shape)


@pytest.mark.parametrize("kind", ["blank", "0.5", "1.5", "stray"])
@pytest.mark.parametrize("window", [False, True])
def test_a_frame_without_a_trace_gives_nan_and_a_note(kind, window):
    """Noise gridded and normalised looks like a trace: it must not become a pulse."""
    from geecs_analysis.measures.frog_ptycho import ANALYSIS_TABLES

    measure = FrogPtychoSpec(
        iterations=4,
        **({"window_material": "BK7", "window_thickness_mm": 3.0} if window else {}),
    )
    result = analyze(
        Frame.from_array(_no_trace_frame(kind)),
        Analysis(
            steps=(FrogGridSpec(n=64, bin_delay=4, **CALIBRATION),), measure=measure
        ),
    )
    assert set(result.scalars) == measure.emitted_scalars()
    assert np.isnan(list(result.scalars.values())).all()
    assert sum("no trace" in note for note in result.notes) == 1
    assert not result.extras  # no sidecar, and no table is owed:
    assert all(table.absent_from(result.extras) for table in ANALYSIS_TABLES)
    assert not result.frame.data.any()
    frog_grid_of(result.frame)  # still on the grid, so it averages with the others
    assert len(single(result, FigureSpec()).axes) == 1


@pytest.mark.parametrize("peak", [200.0, 8.0])
def test_the_trace_test_changes_nothing_for_a_real_trace(peak):
    field, _ = synth.pulse(64, 3.6, 30.0, phi2=400.0)
    noise = np.random.default_rng(3).normal(0.0, 0.5, (300, 800))
    image = (_camera(field, 3.6) - 3.0) * peak / 200.0 + 3.0 + noise
    gated, open_ = (
        analyze(
            Frame.from_array(image),
            Analysis(
                steps=(FrogGridSpec(n=64, bin_delay=4, **CALIBRATION, **gate),),
                measure=FrogPtychoSpec(iterations=20),
            ),
        )
        for gate in ({}, {"min_peak": 0.0})
    )
    assert np.isfinite(list(gated.scalars.values())).all()
    assert gated.scalars == open_.scalars


def test_min_peak_zero_turns_the_trace_test_off():
    """A recipe can opt out: every frame is then gridded as it is, noise included."""
    image = _no_trace_frame("1.5")
    recipe = {
        gate: Analysis(
            steps=(FrogGridSpec(n=64, bin_delay=4, **CALIBRATION, min_peak=gate),),
            measure={"kind": "none"},
        )
        for gate in (3.5, 0.0)
    }
    assert not analyze(Frame.from_array(image), recipe[3.5]).frame.data.any()
    assert analyze(Frame.from_array(image), recipe[0.0]).frame.data.max() == 1.0


def test_a_crop_too_small_to_have_a_border_is_gridded_untested():
    image = _camera(synth.pulse(64, 3.6, 30.0)[0], 3.6)[120:160, 300:500]
    grid = FrogGridSpec(n=64, bin_delay=4, **CALIBRATION)
    recipe = Analysis(steps=(grid,), measure={"kind": "none"})
    assert analyze(Frame.from_array(image), recipe).frame.data.max() == 1.0


def test_delays_outside_the_camera_are_zero_not_the_edge_row():
    """A window taller than the frame is padded with zeros, never the edge row repeated."""
    rng = np.random.default_rng(5)
    image = rng.normal(10.0, 1.0, (120, 200))
    image[50:70, 80:120] += 100.0
    trace, _ = frog_ptycho.camera_to_grid(image, n=128, bin_delay=2, **CALIBRATION)
    reach = 120 * CALIBRATION["delay_fs_per_pixel"] / 2
    delay = frog_ptycho.time_grid(128, 2 * CALIBRATION["delay_fs_per_pixel"])
    assert np.all(trace[np.abs(delay) > reach + 2] == 0.0)


def test_a_grid_whose_band_reaches_zero_frequency_is_refused():
    with pytest.raises(ValueError, match="zero frequency"):
        FrogGridSpec(**{**CALIBRATION, "delay_fs_per_pixel": 0.85, "bin_delay": 1})
    with pytest.raises(ValueError, match="must not be zero"):
        FrogGridSpec(**{**CALIBRATION, "sh_nm_per_pixel": 0.0})
    assert FrogGridSpec(**{**CALIBRATION, "delay_fs_per_pixel": 0.85, "bin_delay": 2})


def _centred_retrieve(
    measured,
    iterations,
    *,
    spectrum=None,
    beta=0.25,
    seed=0,
    field0=None,
    noise_floor=0.0,
):
    """The retrieval written in centred order, as first ported: the oracle for the fast loop."""
    measured = np.asarray(measured, dtype=float)
    n = measured.shape[0]
    rng = np.random.default_rng(seed)
    field = (
        frog_ptycho._seed(measured, rng)
        if field0 is None
        else np.asarray(field0, dtype=complex).copy()
    )
    amplitude = np.sqrt(np.clip(measured, 0.0, None))
    floor_amp = float(np.sqrt(max(noise_floor, 0.0)))
    shifts = np.arange(-(n // 2), n - n // 2)
    target = (
        None
        if spectrum is None
        else np.sqrt(np.clip(np.asarray(spectrum, dtype=float), 0.0, None))
    )
    history, best_score, best_field, best_at = [], float("inf"), None, 0
    for _ in range(iterations):
        for row in rng.permutation(n):
            shift = int(shifts[row])
            gate = np.roll(field, shift)
            signal = field * gate
            spectral = frog_ptycho.to_frequency(signal)
            magnitude = np.abs(spectral)
            safe = np.where(magnitude > 0, magnitude, 1.0)
            if floor_amp > 0.0:
                onto = np.where(
                    amplitude[row] > floor_amp,
                    amplitude[row],
                    np.minimum(magnitude, floor_amp),
                )
            else:
                onto = amplitude[row]
            projected = np.where(magnitude > 0, onto * spectral / safe, 0.0)
            delta = frog_ptycho.to_time(projected) - signal
            weight = max(float(np.max(np.abs(gate) ** 2)), 1e-300)
            update = beta * np.conj(gate) * delta / weight
            gate_update = (
                beta
                * np.roll(np.conj(field) * delta, -shift)
                / max(float(np.max(np.abs(field) ** 2)), 1e-300)
            )
            field = field + 0.5 * (update + gate_update)
        if target is not None:
            spectral = frog_ptycho.to_frequency(field)
            phase = np.where(
                np.abs(spectral) > 0,
                spectral / np.where(np.abs(spectral) > 0, np.abs(spectral), 1.0),
                1.0,
            )
            field = frog_ptycho.to_time(target * phase)
        gates = np.array([np.roll(field, s) for s in shifts])
        score = frog_ptycho.frog_error(
            measured, np.abs(frog_ptycho.to_frequency(field[None, :] * gates)) ** 2
        )
        history.append(score)
        if len(history) > iterations // 2 and score < best_score:
            best_score, best_field, best_at = score, field.copy(), len(history)
    return (
        (best_field if best_field is not None else field),
        best_score,
        best_at,
        np.array(history),
    )


@pytest.mark.parametrize(
    "options",
    [{}, {"noise_floor": 0.003}, {"spectrum": "table"}, {"field0": "seeded"}],
    ids=["plain", "noise floor", "spectrum", "field0"],
)
def test_the_fast_loop_equals_the_centred_formulation_bit_for_bit(options):
    """FFT-order bookkeeping is permutations only: every output bit is the centred loop's."""
    n, dt = 64, 4.0
    field, spectrum = synth.pulse(n, dt, 30.0, phi2=300.0)
    measured = frog_ptycho.shg_trace(field)
    measured = measured / measured.max()
    kwargs = dict(options)
    if kwargs.get("spectrum") == "table":
        kwargs["spectrum"] = spectrum / spectrum.max()
    if kwargs.get("field0") == "seeded":
        kwargs["field0"] = np.roll(field, 3) * 0.9
    got = frog_ptycho.retrieve(measured, 12, seed=7, **kwargs)
    field_ref, error_ref, at_ref, history_ref = _centred_retrieve(
        measured, 12, seed=7, **kwargs
    )
    assert np.array_equal(got.field, field_ref)
    assert got.error == error_ref and got.iteration == at_ref
    assert np.array_equal(got.history, history_ref)
    gates = np.array([np.roll(got.field, s) for s in range(-(n // 2), n - n // 2)])
    assert np.array_equal(
        got.trace, np.abs(frog_ptycho.to_frequency(got.field[None, :] * gates)) ** 2
    )


def test_time_reversal_keeps_the_trace_and_negates_the_spectral_phase():
    field, _ = synth.pulse(128, 4.0, 30.0, phi2=300.0, phi3=4000.0)
    other = frog_ptycho.time_reversed(field)
    assert np.allclose(
        frog_ptycho.shg_trace(other), frog_ptycho.shg_trace(field), atol=1e-12
    )
    assert frog_ptycho.phase_overlap(
        field, 4.0, (300.0, 4000.0), floor=0.05
    ) == pytest.approx(1.0, abs=1e-6)
    assert frog_ptycho.phase_overlap(
        other, 4.0, (300.0, 4000.0), floor=0.05
    ) == pytest.approx(-1.0, abs=1e-6)
    # a pure arrival time or absolute phase carries no direction
    shifted = np.roll(field, 7) * np.exp(1j * 0.4)
    assert frog_ptycho.phase_overlap(
        shifted, 4.0, (300.0, 4000.0), floor=0.05
    ) == pytest.approx(1.0, abs=1e-6)


def _retrieved_gdd_sign(phi2, **reference):
    n, bin_delay = 64, 4
    dt = bin_delay * CALIBRATION["delay_fs_per_pixel"]
    field, _ = synth.pulse(n, dt, 30.0, phi2=phi2, phi3=500.0)
    recipe = Analysis(
        steps=(FrogGridSpec(n=n, bin_delay=bin_delay, **CALIBRATION),),
        measure=FrogPtychoSpec(iterations=60, **reference),
    )
    result = analyze(Frame.from_array(_camera(field, dt)), recipe)
    phase = result.extras["spectral_phase"]
    lam = phase.axes[0].values
    omega = 2e-6 * np.pi * frog_ptycho.C_LIGHT / lam
    lit = result.extras["spectral_intensity"].data > 0.05
    gdd = 2.0 * np.polyfit(omega[lit], np.asarray(phase.data)[lit], 2)[0]
    return np.sign(gdd), result.scalars["direction_overlap"]


@pytest.mark.parametrize("phi2", [600.0, -600.0])
def test_without_a_reference_every_shot_takes_positive_gdd(phi2):
    """The convention: consistent, whichever way the retrieval landed."""
    sign, overlap = _retrieved_gdd_sign(phi2)
    assert sign == 1.0 and overlap > 0.5


@pytest.mark.parametrize("phi2", [600.0, -600.0])
def test_a_reference_puts_the_shot_on_its_own_branch(phi2):
    sign, overlap = _retrieved_gdd_sign(
        phi2, reference_gdd_fs2=-1.0 if phi2 < 0 else 1.0
    )
    assert sign == np.sign(phi2) and overlap > 0.5


def test_the_reference_drifts_with_the_stage_reading():
    spec = FrogPtychoSpec(
        reference_tod_fs3=2000.0, reference_fod_fs4=1e5, stage_column="stage",
        stage0_mm=5.8, gdd_fs2_per_mm=5000.0, tod_fs3_per_mm=-11000.0,
    )  # fmt: skip
    assert spec.reference(5.9) == pytest.approx((500.0, 900.0, 1e5))
    assert spec.reference(None) == (0.0, 2000.0, 1e5)
    assert FrogPtychoSpec().reference(None) == (1.0, 0.0, 0.0)  # the convention
    with pytest.raises(ValueError, match="gdd_fs2_per_mm"):
        FrogPtychoSpec(stage_column="stage")


def test_the_compressor_rates_match_the_closed_form_gdd():
    _, model = synth.compressor_scan([5.0], stage0=5.0, coeffs=(0.0,), n=256, dt_fs=2.0)
    gdd_rate, tod_rate = model.stage_rates()
    pair = synth.PAIR
    closed = (
        -(
            pair.gdd_s2(pair.separation_m + model.dl_per_mm * 1e-3)
            - pair.gdd_s2(pair.separation_m)
        )
        * 1e30
    )
    # shortening the pair by one mm of reading makes its GDD less negative
    assert gdd_rate == pytest.approx(closed, rel=0.02) and gdd_rate > 0
    # the grating pair's TOD/GDD ratio has the opposite sign
    assert tod_rate < 0


def test_the_overlap_judges_the_main_lobe_past_a_dip_or_a_spike():
    """A gap would join lobes across 2 pi; a tall narrow spike is not the pulse."""
    n, dt = 256, 4.0
    omega = frog_ptycho.frequency_grid(n, dt)
    phase = 0.5 * 1500.0 * omega**2
    for extra in (
        0.8 * np.exp(-0.5 * ((omega - 0.06) / 0.008) ** 2),  # a second lobe
        1.0 * np.exp(-0.5 * ((omega - 0.08) / 0.002) ** 2),
    ):  # a spike
        amplitude = 0.8 * np.exp(-0.5 * ((omega + 0.02) / 0.012) ** 2) + extra
        field = frog_ptycho.to_time(amplitude * np.exp(1j * phase))
        assert frog_ptycho.phase_overlap(
            field, dt, (1500.0,), floor=0.05
        ) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------- the pulse before the FROG's optics


def _retrieved_gdd(phi2, inputs=None, **options):
    """Retrieve a synthetic shot; the fitted GDD of its spectral lineout, fs².

    The corrected pulse's when the recipe corrects, else the retrieved one's.
    """
    n, bin_delay = 64, 4
    dt = bin_delay * CALIBRATION["delay_fs_per_pixel"]
    field, _ = synth.pulse(n, dt, 30.0, phi2=phi2)
    recipe = Analysis(
        steps=(FrogGridSpec(n=n, bin_delay=bin_delay, **CALIBRATION),),
        measure=FrogPtychoSpec(iterations=80, **options),
    )
    result = analyze(Frame.from_array(_camera(field, dt)), recipe, inputs=inputs or {})
    suffix = "_corrected" if recipe.measure.corrects else ""
    phase = result.extras[f"spectral_phase{suffix}"]
    omega = 2e-6 * np.pi * frog_ptycho.C_LIGHT / phase.axes[0].values
    lit = result.extras[f"spectral_intensity{suffix}"].data > 0.05
    return 2.0 * np.polyfit(omega[lit], np.asarray(phase.data)[lit], 2)[0], result


def test_the_sellmeier_indices_give_the_published_dispersion():
    from geecs_analysis.algorithms import dispersion

    assert float(dispersion.refractive_index("fused_silica", 0.8)) == pytest.approx(
        1.45332, abs=1e-5
    )
    assert dispersion.gdd_fs2("fused_silica", 1.0, 800.0) == pytest.approx(
        36.16, abs=0.05
    )
    assert dispersion.gdd_fs2("BK7", 1.0, 800.0) == pytest.approx(44.65, abs=0.05)
    assert dispersion.gdd_fs2("MgF2_o", 1.0, 800.0) == pytest.approx(19.8, abs=0.1)
    with pytest.raises(ValueError, match="unknown material"):
        dispersion.refractive_index("unobtainium", 0.8)


def test_the_window_phase_keeps_only_second_and_higher_orders():
    from geecs_analysis.algorithms import dispersion

    omega0 = 2.0 * np.pi * 0.299792458e3 / 805.0
    omega = omega0 + np.linspace(-0.1, 0.1, 201)
    phase = dispersion.window_phase("MgF2_o", 12.7, omega, omega0)
    fit = np.polyfit(omega - omega0, phase, 4)
    assert abs(fit[-1]) < 1e-6 and abs(fit[-2]) < 1e-3  # no constant, no delay
    assert 2.0 * fit[-3] == pytest.approx(
        dispersion.gdd_fs2("MgF2_o", 12.7, 805.0), rel=1e-3
    )


def test_removing_a_window_takes_its_gdd_off_the_pulse():
    """At the FROG the pulse carries the window's GDD; the measure reports it without."""
    from geecs_analysis.algorithms import dispersion

    window = dispersion.gdd_fs2("fused_silica", 10.0, 807.5)  # ~362 fs²
    at_frog, _ = _retrieved_gdd(600.0, reference_gdd_fs2=1.0)
    before, _ = _retrieved_gdd(
        600.0,
        reference_gdd_fs2=1.0,
        window_material="fused_silica",
        window_thickness_mm=10.0,
    )
    assert at_frog == pytest.approx(600.0, rel=0.1)
    assert before == pytest.approx(at_frog - window, abs=15.0)


def test_a_transfer_table_adds_its_phase_and_optionally_its_spectrum():
    from geecs_data_utils.tables import Table

    lam = np.linspace(700.0, 920.0, 221)
    omega = 2e-6 * np.pi * frog_ptycho.C_LIGHT / lam
    omega0 = 2e-6 * np.pi * frog_ptycho.C_LIGHT / 807.5
    extra = 0.5 * 200.0 * (omega - omega0) ** 2  # +200 fs² wanted minus measured
    ratio = np.exp(-(((lam - 790.0) / 15.0) ** 2))
    table = Table(
        columns=("wavelength_nm", "phase_rad", "amplitude_ratio"),
        rows=[(f"{a}", f"{b}", f"{c}") for a, b, c in zip(lam, extra, ratio)],
    )
    plain, _ = _retrieved_gdd(600.0, reference_gdd_fs2=1.0)
    shifted, result = _retrieved_gdd(
        600.0, {"xfer": table}, reference_gdd_fs2=1.0, transfer="xfer"
    )
    assert shifted == pytest.approx(plain + 200.0, abs=15.0)
    _, shaped = _retrieved_gdd(
        600.0,
        {"xfer": table},
        reference_gdd_fs2=1.0,
        transfer="xfer",
        transfer_spectrum=True,
    )
    # the spectrum takes the ratio's shape: its centre moves toward 790 nm
    assert (
        shaped.scalars["center_wavelength_corrected"]
        < result.scalars["center_wavelength_corrected"] - 5.0
    )
    with pytest.raises(ValueError, match="transfer_spectrum needs"):
        FrogPtychoSpec(transfer_spectrum=True)
    with pytest.raises(ValueError, match="go together"):
        FrogPtychoSpec(window_material="MgF2_o")
    with pytest.raises(ValueError, match="already holds the window"):
        FrogPtychoSpec(
            window_material="MgF2_o", window_thickness_mm=12.7, transfer="xfer"
        )


def test_the_flag_says_whether_a_reference_picked_the_branch():
    assert FrogPtychoSpec().referenced is False
    assert FrogPtychoSpec(reference_tod_fs3=-2600.0).referenced is True
    _, convention = _retrieved_gdd(600.0)
    _, referenced = _retrieved_gdd(600.0, reference_gdd_fs2=1.0)
    assert convention.scalars["direction_referenced"] == 0.0
    assert referenced.scalars["direction_referenced"] == 1.0


def test_the_temporal_outputs_are_in_physical_time():
    """Positive TOD (the grating model's convention) puts its satellites after the peak."""
    n, dt = 512, 2.0
    omega = frog_ptycho.frequency_grid(n, dt)
    time = frog_ptycho.time_grid(n, dt)
    spectral = np.exp(-((omega / 0.04) ** 2)) * np.exp(1j * 3e5 / 6.0 * omega**3)
    power = np.abs(frog_ptycho.physical_time(frog_ptycho.to_time(spectral))) ** 2
    peak = time[np.argmax(power)]
    assert np.sum((time - peak) * power) / np.sum(power) > 5.0
    assert frog_ptycho.physical_time(time.astype(complex)).real[1:] == pytest.approx(
        -time[1:]
    )


def _paired_shots(rng, flip=(), shots=40):
    """Two FROGs' spectra: a common shot-to-shot phase, a static difference, noise."""
    from geecs_analysis.algorithms.frog_transfer import Spectrum

    lam = np.linspace(760.0, 850.0, 300)
    x = (
        2e-6 * np.pi * frog_ptycho.C_LIGHT / lam
        - 2e-6 * np.pi * frog_ptycho.C_LIGHT / 805.0
    )
    static = 0.5 * 150.0 * x**2 + 3000.0 / 6.0 * x**3
    intensity = np.exp(-(((lam - 805.0) / 18.0) ** 2))
    wanted, measured = [], []
    for i in range(shots):
        common = 0.5 * rng.normal(0, 60) * x**2 + rng.normal(0, 800) / 6.0 * x**3
        b = (
            common
            + rng.normal(0, 0.01, lam.size)
            + rng.normal()
            + rng.normal() * x * 50
        )
        a = (
            common
            + static
            + rng.normal(0, 0.01, lam.size)
            + rng.normal()
            + rng.normal() * x * 50
        )
        measured.append(Spectrum(lam, intensity, -b if i in flip else b))
        wanted.append(Spectrum(lam, intensity, a))
    return wanted, measured, lam, x, static


def test_the_transfer_recovers_the_static_difference_and_the_flipped_shots():
    from geecs_analysis.algorithms.frog_transfer import transfer

    wanted, measured, lam, x, static = _paired_shots(
        np.random.default_rng(3), flip=(4, 17)
    )
    result = transfer(wanted, measured)
    assert result.shots == 40 and result.flipped == 2
    truth = np.interp(result.wavelength_nm, lam, static)
    omega = 2e-6 * np.pi * frog_ptycho.C_LIGHT / result.wavelength_nm
    a = np.vstack([np.ones_like(omega), omega]).T
    truth = (
        truth - a @ np.linalg.lstsq(a, truth, rcond=None)[0]
    )  # its linear part is not physics
    phase = result.phase_rad - a @ np.linalg.lstsq(a, result.phase_rad, rcond=None)[0]
    assert np.max(np.abs(phase - truth)) < 0.02
    assert result.rms_rad < 0.03
    assert np.allclose(result.amplitude_ratio, 1.0, atol=1e-6)


def test_the_transfer_refuses_unpaired_or_disjoint_spectra():
    from geecs_analysis.algorithms.frog_transfer import Spectrum, transfer

    lam = np.linspace(700, 720, 50)
    near = Spectrum(lam, np.ones(50), np.zeros(50))
    far = Spectrum(lam + 200, np.ones(50), np.zeros(50))
    with pytest.raises(ValueError, match="same, nonzero"):
        transfer([near], [])
    with pytest.raises(ValueError):
        transfer([near], [far])


def test_a_window_on_a_fine_delay_grid_gives_no_nan():
    """The grid's far edge reaches the Sellmeier pole; the phase there is 0, not NaN."""
    from geecs_analysis.algorithms import dispersion

    n, dt, carrier = 256, 1.40, 2e-6 * np.pi * frog_ptycho.C_LIGHT / 807.5
    omega = carrier + frog_ptycho.frequency_grid(n, dt)
    for material in dispersion.SELLMEIER:
        assert np.all(
            np.isfinite(dispersion.window_phase(material, 12.7, omega, carrier))
        )
    calibration = {**CALIBRATION, "delay_fs_per_pixel": 1.40}
    field, _ = synth.pulse(64, 1.40, 30.0, phi2=300.0)
    recipe = Analysis(
        steps=(FrogGridSpec(n=64, bin_delay=1, **calibration),),
        measure=FrogPtychoSpec(
            iterations=40, window_material="fused_silica", window_thickness_mm=5.0
        ),
    )
    result = analyze(Frame.from_array(_camera(field, 1.40, **calibration)), recipe)
    for key in ("temporal_fwhm", "tw_per_joule", "spectral_fwhm", "edge_fraction"):
        assert np.isfinite(result.scalars[f"{key}_corrected"]), key


def test_the_retrieved_trace_is_the_retrieval_not_the_corrected_pulse():
    _, plain = _retrieved_gdd(600.0, reference_gdd_fs2=1.0)
    _, windowed = _retrieved_gdd(
        600.0,
        reference_gdd_fs2=1.0,
        window_material="fused_silica",
        window_thickness_mm=10.0,
    )
    a = plain.extras["retrieved_trace"].data
    b = windowed.extras["retrieved_trace"].data
    assert np.max(np.abs(a - b)) < 1e-12  # same retrieval, the window aside
    assert frog_ptycho.frog_error(plain.frame.data, a) < 0.02


def test_a_correction_adds_the_corrected_pulse_beside_the_retrieved_one():
    """The plain outputs stay the retrieval; the corrected pulse has its own keys."""
    from geecs_analysis.measures.frog_ptycho import CORRECTED, SCALARS

    _, plain = _retrieved_gdd(600.0, reference_gdd_fs2=1.0)
    _, windowed = _retrieved_gdd(
        600.0,
        reference_gdd_fs2=1.0,
        window_material="fused_silica",
        window_thickness_mm=10.0,
    )
    corrected = {f"{key}_corrected" for key in CORRECTED}
    assert set(plain.scalars) == set(SCALARS)
    assert set(windowed.scalars) == set(SCALARS) | corrected
    spec = FrogPtychoSpec(window_material="MgF2_o", window_thickness_mm=12.7)
    assert spec.emitted_scalars() == set(windowed.scalars)
    assert FrogPtychoSpec().emitted_scalars() == set(plain.scalars)
    for key in SCALARS:  # the retrieval is untouched by the window
        assert windowed.scalars[key] == plain.scalars[key], key
    for key in plain.extras:
        np.testing.assert_array_equal(windowed.extras[key].data, plain.extras[key].data)
    assert set(windowed.extras) - set(plain.extras) == {
        f"{key}_corrected" for key in plain.extras if key != "retrieved_trace"
    }
    # the window's GDD shortens a positively chirped pulse
    assert windowed.scalars["temporal_fwhm_corrected"] < plain.scalars["temporal_fwhm"]


def test_every_window_material_the_spec_names_has_an_index():
    from typing import get_args

    from geecs_analysis.algorithms.dispersion import SELLMEIER
    from geecs_analysis.measures.frog_ptycho import WindowMaterial

    assert set(get_args(WindowMaterial)) == set(SELLMEIER)


def test_undefined_phase_samples_do_not_bias_the_transfer():
    from geecs_analysis.algorithms.frog_transfer import Spectrum, transfer

    rng = np.random.default_rng(5)
    wanted, measured, lam, x, static = _paired_shots(rng, shots=20)
    for i in range(6):  # their phase undefined below 785 nm, inside the band
        p = measured[i].phase.copy()
        p[lam < 785.0] = np.nan
        measured[i] = Spectrum(lam, measured[i].intensity, p)
    result = transfer(wanted, measured)
    truth = np.interp(result.wavelength_nm, lam, static)
    omega = 2e-6 * np.pi * frog_ptycho.C_LIGHT / result.wavelength_nm
    a = np.vstack([np.ones_like(omega), omega]).T
    truth = truth - a @ np.linalg.lstsq(a, truth, rcond=None)[0]
    phase = result.phase_rad - a @ np.linalg.lstsq(a, result.phase_rad, rcond=None)[0]
    assert np.max(np.abs(phase - truth)) < 0.02
    assert result.flipped == 0
