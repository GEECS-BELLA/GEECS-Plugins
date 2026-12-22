"""The grating-pair compressor model, the scan fit and the ``frog_compressor`` summary.

The synthetic compressor scan is made by the model itself, from a known
``stage0`` and input phase, so the fit must give them back; the summary is
then run over those traces as bin panels, and its refusals are checked
(a noscan, another scan variable, too few positions), which a scan host
records as a skipped figure.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from geecs_data_utils.frames import Axis, Frame
from geecs_schemas.analysis import FrogCompressorSummary

from geecs_analysis.algorithms import grating_compressor as gc
from geecs_analysis.algorithms import frog_ptycho
from geecs_analysis.measurement import Measurement
from geecs_analysis.registry import summary_definition, summary_output
from geecs_analysis.render import RenderError
from geecs_analysis.render.specs import FigureSpec
from geecs_analysis.steps.frog_grid import DELAY_LABEL, FREQUENCY_LABEL
from geecs_analysis.summaries import frog_compressor

_spec = importlib.util.spec_from_file_location(
    "synthetic_frog", Path(__file__).with_name("synthetic_frog.py")
)
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

N, DT = 64, 8.0
STAGE0 = 5.03
COEFFS = (2.0e4, 1.0e5)  # fs^3, fs^4
STAGE = np.linspace(4.6, 5.4, 7)
STAGE_VARIABLE = "STAGE-Compressor:Position.Axis 1"


def test_gdd_is_the_second_derivative_of_the_exact_phase():
    pair = synth.PAIR
    omega0 = 2 * np.pi * gc.C_LIGHT / (pair.design_wavelength_nm * 1e-9)
    h = omega0 * 1e-4
    phase = pair.spectral_phase(
        np.array([omega0 - h, omega0, omega0 + h]), pair.separation_m
    )
    numeric = (phase[0] - 2 * phase[1] + phase[2]) / h**2
    assert pair.gdd_s2(pair.separation_m) == pytest.approx(numeric, rel=1e-4)
    assert pair.gdd_s2(pair.separation_m) < 0


def test_gdd_scales_with_separation_and_the_stage_travel_is_a_cosine():
    pair = synth.PAIR
    assert pair.gdd_s2(2 * pair.separation_m) == pytest.approx(
        2 * pair.gdd_s2(pair.separation_m)
    )
    assert gc.stage_travel(30.0, 30.0) == 1.0
    assert gc.stage_travel(46.84, 17.233) == pytest.approx(np.cos(np.radians(29.607)))


def test_the_grating_equation_refuses_an_evanescent_order():
    with pytest.raises(ValueError):
        synth.PAIR.diffraction_angle(np.array([2.0e-6]))


def test_the_model_phase_is_zero_at_stage0_without_input_phase():
    _, model = synth.compressor_scan(
        [STAGE0], stage0=STAGE0, coeffs=(0.0, 0.0), n=N, dt_fs=DT
    )
    assert np.allclose(model.phase(STAGE0, STAGE0, (0.0, 0.0)), 0.0)
    shorter = model.phase(STAGE0 + 0.1, STAGE0, (0.0, 0.0))
    lit = model.amplitude > 0.05 * model.amplitude.max()
    curvature = np.polyfit(model.grid[lit], shorter[lit], 2)[0] * 2  # fs^2
    want = (synth.PAIR.gdd_s2(synth.PAIR.separation_m - model.dl_per_mm * 1e-4) - synth.PAIR.gdd_s2(synth.PAIR.separation_m)) * 1e30  # fmt: skip
    # want is at the design wavelength; the fit spans the spectrum and its higher orders
    assert curvature == pytest.approx(want, rel=0.05)
    assert want > 0  # a shorter pair adds positive GDD relative to stage0


@pytest.fixture(scope="module")
def scan():
    """Seven traces of a known compressor scan and the fit to them."""
    traces, model = synth.compressor_scan(
        STAGE, stage0=STAGE0, coeffs=COEFFS, n=N, dt_fs=DT
    )
    return traces, model, gc.fit_scan(model, STAGE, traces, max_order=4)


def test_the_fit_recovers_stage0_and_the_input_phase(scan):
    _, _, fit = scan
    assert fit.cost < 1e-4
    assert fit.stage0 == pytest.approx(STAGE0, abs=2e-3)
    assert fit.coeffs[0] == pytest.approx(COEFFS[0], rel=0.05)
    assert fit.coeffs[1] == pytest.approx(COEFFS[1], rel=0.15)
    assert fit.per_frame.shape == STAGE.shape
    # the compressor's GDD from stage0 rises as the stage shortens the pair
    assert np.all(np.diff(fit.gdd_fs2) > 0)
    per_mm = fit.gdd_fs2 / (STAGE - fit.stage0)
    assert np.allclose(per_mm, per_mm.mean(), rtol=0.01)  # linear in the separation


def test_the_fit_refuses_an_order_it_cannot_scale(scan):
    traces, model, _ = scan
    with pytest.raises(ValueError, match="max_order"):
        gc.fit_scan(model, STAGE, traces, max_order=2)


# ------------------------------------------------------------- the summary


def _panel(trace) -> Measurement:
    carrier = float(frog_ptycho.angular_frequency(synth.CARRIER_NM))
    axes = (
        Axis(frog_ptycho.time_grid(N, DT), unit="fs", label=DELAY_LABEL),
        Axis(
            2 * carrier + frog_ptycho.frequency_grid(N, DT),
            unit="rad/fs",
            label=FREQUENCY_LABEL,
        ),
    )
    return Measurement({}, Frame.from_array(np.asarray(trace), axes=axes))


def _options(**overrides) -> FrogCompressorSummary:
    return FrogCompressorSummary(
        **{
            "stage_variable": STAGE_VARIABLE,
            "spectrum": "spectrum",
            "groove_density_per_mm": synth.PAIR.groove_density_per_mm,
            "alpha_deg": synth.PAIR.alpha_deg,
            "separation_m": synth.PAIR.separation_m,
            "design_wavelength_nm": synth.PAIR.design_wavelength_nm,
            "beta_offset_deg": synth.BETA_OFFSET_DEG,
            **overrides,
        }
    )


def _draw(results, positions, label, options, table=None):
    return summary_output(
        summary_definition(options).function(
            results,
            positions,
            label,
            options,
            FigureSpec(),
            spectrum=synth.spectrum_table() if table is None else table,
        )
    )


def test_the_summary_fits_the_bin_panels(scan):
    traces, _, _ = scan
    out = _draw(
        [_panel(t) for t in traces],
        list(STAGE),
        "STAGE-Compressor Position.Axis 1 Alias:Compression",
        _options(),
    )
    s = out.scalars
    assert s["stage0_mm"] == pytest.approx(STAGE0, abs=2e-3)
    assert s["phi_3_fs3"] == pytest.approx(COEFFS[0], rel=0.05)
    assert s["rms_frog_error"] < 1e-4
    assert s["positions"] == 7.0
    assert s["dl_per_mm"] == pytest.approx(gc.stage_travel(synth.PAIR.alpha_deg, synth.BETA_OFFSET_DEG))  # fmt: skip
    assert len(out.notes) == 7 and "GDD" in out.notes[0]
    assert len(out.figure.axes) == 4


def test_the_stage_scale_converts_the_readback(scan):
    traces, _, _ = scan
    out = _draw(
        [_panel(t) for t in traces],
        list(STAGE * 1000.0),  # a readback in micrometres
        STAGE_VARIABLE,
        _options(stage_scale=1e-3),
    )
    assert out.scalars["stage0_mm"] == pytest.approx(STAGE0, abs=2e-3)


@pytest.mark.parametrize(
    "positions,label,match",
    [
        ([None, None, None], "", "not a scan"),
        ([4.8, 5.0, 5.2], "Jet_X Position", "not the compressor stage"),
        ([4.8, 5.0, 5.0], STAGE_VARIABLE, "fewer than 3"),
    ],
)
def test_the_summary_declines_what_is_not_a_compressor_scan(
    scan, positions, label, match
):
    traces, _, _ = scan
    with pytest.raises(RenderError, match=match):
        _draw([_panel(t) for t in traces[:3]], positions, label, _options())


def test_the_summary_refuses_a_trace_off_the_frog_grid(scan):
    with pytest.raises(RenderError, match="FROG-grid"):
        _draw(
            [Measurement({}, Frame.from_array(np.ones((N, N))))] * 3,
            [4.8, 5.0, 5.2],
            STAGE_VARIABLE,
            _options(),
        )


def test_the_summary_needs_its_spectrum(scan):
    traces, _, _ = scan
    options = _options()
    with pytest.raises(RenderError, match="spectrum"):
        summary_definition(options).function(
            [_panel(t) for t in traces],
            list(STAGE),
            STAGE_VARIABLE,
            options,
            FigureSpec(),
        )


@pytest.mark.parametrize(
    "label,matches",
    [
        ("STAGE-Compressor:Position.Axis 1", True),
        ("STAGE-Compressor Position.Axis 1 Alias:Compression", True),
        ("stage-compressor position.axis 1", True),
        ("STAGE-Compressor:Position.Axis 10", False),
        ("STAGE-Compressor:Position.Axis 2", False),
        ("", False),
    ],
)
def test_the_stage_variable_matches_exactly_once_normalised(label, matches):
    assert frog_compressor.steps_the_stage(label, STAGE_VARIABLE) is matches
