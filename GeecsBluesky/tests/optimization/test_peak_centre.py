"""``peak_centre``: sequential design to a fitted centre, on simulated steps."""

import math

import numpy as np
import pytest
from gest_api.vocs import VOCS
from geecs_schemas.optimizer_config import OptimizerGenerator
from pydantic import ValidationError

from geecs_bluesky.optimization.driver import XoptDriver
from geecs_bluesky.optimization.inspection.dump_loader import load_xopt_dump

# The HPD telescope scan the generator was built for (2026-11-24 Scan011):
# a flat-topped supergaussian in GEECS-Analysis' convention, 63 counts of
# shot noise, five shots a step.
AMPLITUDE, CENTRE, WIDTH, POWER, OFFSET = 782.0, 28.76, 12.99, 3.48, 562.0
SHOT_NOISE, SHOTS = 63.0, 5
DOMAIN = [15.0, 45.0]


def peak(x):
    return AMPLITUDE * np.exp(-((abs(x - CENTRE) / WIDTH) ** POWER)) + OFFSET


def vocs(direction="MAXIMIZE", domain=DOMAIN):
    return VOCS(
        variables={"stage": domain},
        objectives={"counts": direction},
        observables=["counts_sem"],
    )


def driver(target=2.0, direction="MAXIMIZE", **options):
    return XoptDriver(
        vocs(direction),
        OptimizerGenerator(
            name="peak_centre",
            options={"target_stderr": target, "noise": "counts_sem", **options},
        ),
    )


def run(d, curve, rng, budget=12, shot_noise=SHOT_NOISE):
    """Ask and tell until done or out of budget; return the steps taken."""
    for step in range(1, budget + 1):
        x = d.ask()["stage"]
        shots = curve(x) + rng.normal(0.0, shot_noise, SHOTS)
        sem = float(np.std(shots, ddof=1) / math.sqrt(SHOTS))
        d.tell({"stage": x}, {"counts": float(shots.mean()), "counts_sem": sem})
        if d.done:
            return step
    return budget


def test_the_openers_span_the_domain_in_order():
    d = driver()
    asked = []
    for _ in range(5):
        x = d.ask()["stage"]
        asked.append(x)
        d.tell({"stage": x}, {"counts": float(peak(x)), "counts_sem": 10.0})
    assert asked == pytest.approx(np.linspace(16.5, 43.5, 5).tolist())


@pytest.mark.parametrize("seed", range(8))
def test_the_hpd_curve_reaches_2_mm_and_the_error_is_honest(seed):
    rng = np.random.default_rng(seed)
    d = driver(target=2.0)
    steps = run(d, peak, rng)
    best = d.best
    assert d.done and best is not None, d.status
    # Five free parameters: min_points is 6, then the confirmation; the
    # budget is never needed.
    assert 7 <= steps <= 9
    assert abs(best["stage"] - CENTRE) < 2.0
    assert best["counts"] == pytest.approx(AMPLITUDE + OFFSET, rel=0.05)


def test_a_tighter_target_takes_more_steps_on_the_slopes():
    rng = np.random.default_rng(11)
    d = driver(target=0.1)
    steps = run(d, peak, rng, budget=25)
    assert d.done and 6 < steps < 25, d.status
    assert abs(d.best["stage"] - CENTRE) < 0.5
    later = d.xopt.data["stage"].to_numpy()[5:]
    # The informative steps are mostly on the slopes, not the flat top (one
    # on top can pay: it pins the amplitude, which the centre shares).
    assert np.mean(abs(later - CENTRE) > 4.0) >= 0.5


def test_a_dip_is_found_when_minimizing():
    rng = np.random.default_rng(3)
    d = driver(direction="MINIMIZE")
    run(d, lambda x: 2 * OFFSET - peak(x), rng)
    assert d.done and abs(d.best["stage"] - CENTRE) < 2.0


def test_a_wrong_shape_is_rejected_and_recommends_nothing():
    def two_peaks(x):
        return 500 * np.exp(-(((x - 20) / 2) ** 2)) + 500 * np.exp(
            -(((x - 38) / 2) ** 2)
        )

    rng = np.random.default_rng(5)
    d = driver(target=0.01)
    steps = run(d, two_peaks, rng, budget=15, shot_noise=2.0)
    assert d.done and steps < 15
    assert d.best is None and "model rejected" in d.status


def test_no_peak_never_finishes_or_recommends():
    rng = np.random.default_rng(6)
    d = driver()
    run(d, lambda x: np.full_like(np.asarray(x, float), 700.0), rng, budget=9)
    assert not d.done and d.best is None


def test_a_peak_beyond_the_range_is_no_recommendation():
    rng = np.random.default_rng(7)
    d = XoptDriver(
        vocs(domain=[0.0, 20.0]),
        OptimizerGenerator(
            name="peak_centre", options={"target_stderr": 50.0, "noise": "counts_sem"}
        ),
    )
    run(d, peak, rng, budget=8)  # the peak is at 28.76, past the domain
    assert d.best is None


@pytest.mark.parametrize(
    "vocs_kwargs, options, match",
    [
        ({"variables": {"a": [0, 1], "b": [0, 1]}}, {}, "exactly one variable"),
        ({"observables": []}, {}, "must be one of the vocs observables"),
        ({}, {"min_points": 3}, "at least the 5 model parameters"),
    ],
)
def test_misconfigurations_refuse_at_construction(vocs_kwargs, options, match):
    spec = {
        "variables": {"stage": DOMAIN},
        "objectives": {"counts": "MAXIMIZE"},
        "observables": ["counts_sem"],
        **vocs_kwargs,
    }
    with pytest.raises(ValidationError, match=match):
        XoptDriver(
            VOCS(**spec),
            OptimizerGenerator(
                name="peak_centre",
                options={"target_stderr": 2.0, "noise": "counts_sem", **options},
            ),
        )


def test_the_record_dumps_and_seeds(tmp_path):
    rng = np.random.default_rng(8)
    d = driver()
    run(d, peak, rng)
    path = tmp_path / "xopt_dump.yaml"
    d.dump(path)
    _, data = load_xopt_dump(path)
    assert len(data) == 7  # six to the target, then the confirmation
    seeded = XoptDriver(
        vocs(),
        OptimizerGenerator(
            name="peak_centre", options={"target_stderr": 2.0, "noise": "counts_sem"}
        ),
        [path],
    )
    assert seeded.done and seeded.best == pytest.approx(d.best)


def test_a_generator_without_a_stop_rule_is_never_done():
    d = XoptDriver(
        VOCS(variables={"x": [-1, 1]}, objectives={"score": "MINIMIZE"}),
        OptimizerGenerator(name="random"),
    )
    d.tell({"x": 0.1}, {"score": 0.01})
    assert d.done is False and d.status is None


def test_a_noise_fit_does_not_steer_the_next_steps_fill_the_gaps():
    """Flat data's fit is rejected as noise; the steps then fill the widest gaps."""
    d = driver()
    for _ in range(5):
        x = d.ask()["stage"]
        d.tell({"stage": x}, {"counts": 700.0 + (x % 3), "counts_sem": 20.0})
    assert "no significant peak" in d.status or "wrong way" in d.status
    assert d.ask()["stage"] == pytest.approx((16.5 + 23.25) / 2)


def test_a_peak_narrower_than_the_openers_spacing_is_still_found():
    def narrow(x):
        return 800 * np.exp(-((abs(x - 27.0) / 1.5) ** 4)) + 500

    rng = np.random.default_rng(9)
    d = driver(target=0.5)
    run(d, narrow, rng, budget=15, shot_noise=20.0)
    assert d.done and abs(d.best["stage"] - 27.0) < 1.0, d.status


def test_refresh_fits_once_so_reading_best_does_not_fit_again(monkeypatch):
    d = driver()
    for x in [*np.linspace(16.5, 43.5, 6), CENTRE]:  # the last: the confirmation
        d.tell({"stage": x}, {"counts": float(peak(x)), "counts_sem": 10.0})
    d.refresh()
    generator = d.xopt.generator
    monkeypatch.setattr(
        generator.__class__, "_assess", lambda self: pytest.fail("refit on read")
    )
    # All three read the cache the refresh filled.
    assert d.done and d.best is not None and d.status.startswith("centre")


@pytest.mark.parametrize("seed", range(4))
def test_the_run_ends_on_a_step_at_the_fitted_centre(seed):
    rng = np.random.default_rng(seed)
    d = driver(target=2.0)
    run(d, peak, rng)
    last = d.xopt.data["stage"].to_numpy()[-1]
    assert d.done and abs(last - d.best["stage"]) <= 1.0  # half the target


def test_without_confirm_it_stops_at_the_target():
    rng = np.random.default_rng(0)
    with_confirm = run(driver(target=2.0), peak, np.random.default_rng(0))
    d = driver(target=2.0, confirm=False)
    assert run(d, peak, rng) == with_confirm - 1 and d.done


def test_a_budget_ending_before_the_confirmation_still_recommends():
    d = driver(target=2.0)
    for x in np.linspace(16.5, 43.5, 6):
        d.tell({"stage": x}, {"counts": float(peak(x)), "counts_sem": 10.0})
    assert not d.done and "confirming" in d.status
    assert d.ask()["stage"] == pytest.approx(d.best["stage"])
    assert abs(d.best["stage"] - CENTRE) < 2.0
