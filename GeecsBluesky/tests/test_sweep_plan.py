"""Sweep lifecycle and manager JSON contracts, with no hardware."""

import pytest
from bluesky import RunEngine, plan_stubs as bps
from bluesky.utils import FailedStatus, RunEngineInterrupted
from geecs_schemas import Sweep
from ophyd_async.core import AsyncStatus, callback_on_mock_put, set_mock_value

from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_bluesky.plans.registry import bind_plans
from geecs_bluesky.plans.sweep import sweep_plan
from tests.ca_mock_helpers import DocCollector, connect_mock, follow_setpoint
from tests import test_plan_registry as registry_tests
from tests.test_plan_registry import Magnet

RE, box, profiles = registry_tests.RE, registry_tests.box, registry_tests.profiles


def payload(relative=True):
    return {
        "trajectory": {
            "kind": "axes",
            "axes": [
                {
                    "kind": "list",
                    "axis": "X.current",
                    "positions": [1, 3],
                    "relative": relative,
                },
                {"kind": "list", "axis": "Y.current", "positions": [2, 4]},
            ],
        }
    }


def setup_axes(engine):
    x, y = Magnet("x"), Magnet("y")
    connect_mock(engine, x, y)
    follow_setpoint(x.current)
    follow_setpoint(y.current)
    engine(bps.mv(x.current, 10, y.current, 20))
    return x, y


@pytest.mark.parametrize("hinted", [False, True])
def test_mixed_frames_restore_before_close_and_unstage(monkeypatch, hinted):
    engine = RunEngine()
    x, y = setup_axes(engine)
    if hinted:
        monkeypatch.setattr(
            type(x.current), "hints", property(lambda m: {"fields": [m.position.name]})
        )
    order = []
    original_stage, original_unstage = x.current.stage, x.current.unstage

    @AsyncStatus.wrap
    async def stage():
        await original_stage()
        # Model the coordinate-frame reset of a relative pseudo at stage.
        set_mock_value(x.current.position, 0)
        order.append("stage")

    @AsyncStatus.wrap
    async def unstage():
        assert await x.current.position.get_value() == 0
        order.append("unstage")
        await original_unstage()

    x.stage, x.unstage = stage, unstage
    col = DocCollector()
    engine.subscribe(col)
    engine.subscribe(lambda name, doc: order.append("stop") if name == "stop" else None)
    engine(sweep_plan({"X": x, "Y": y})([], sweep=payload()))
    events = col.primary_events()
    assert [e["data"]["x-current-position"] for e in events] == [1, 3]
    assert [e["data"]["y-current-position"] for e in events] == [2, 4]
    assert order == ["stage", "stop", "unstage"]
    start = col.docs["start"][0]
    assert start["motors"] == ["x-current", "y-current"]
    if hinted:
        assert start["hints"]["dimensions"] == [
            (["x-current-position", "y-current-position"], "primary")
        ]
    else:
        assert start["hints"] == {}
    assert Sweep.model_validate(start["sweep"]).axis_references()[0].relative
    # The start document names the order, seed and centre whatever they are:
    # the payload's own dump leaves an unset one out.
    assert {key: start["sweep"][key] for key in ("order", "seed", "center")} == {
        "order": "authored",
        "seed": None,
        "center": None,
    }


def test_abort_restores_only_relative_axes():
    engine = RunEngine()
    x, y = setup_axes(engine)
    col = DocCollector()
    engine.subscribe(col)

    def pause_after_step(detectors, step, pos_cache):
        yield from bps.one_nd_step(detectors, step, pos_cache)
        yield from bps.pause()

    with pytest.raises(RunEngineInterrupted):
        engine(
            sweep_plan({"X": x, "Y": y})([], sweep=payload(), per_step=pause_after_step)
        )
    engine.abort()
    positions = {}

    def read():
        positions["x"] = yield from bps.rd(x.current)
        positions["y"] = yield from bps.rd(y.current)

    engine(read())
    assert positions == {"x": 10, "y": 2}
    assert col.docs["stop"][0]["exit_status"] == "abort"


def test_restore_failure_fails_run():
    engine = RunEngine()
    x, y = setup_axes(engine)

    def put(value, **kwargs):
        if value == 10:
            raise RuntimeError("restore refused")
        set_mock_value(x.current.position, value)

    callback_on_mock_put(x.current._setpoint, put)
    col = DocCollector()
    engine.subscribe(col)
    with pytest.raises(FailedStatus):
        engine(sweep_plan({"X": x, "Y": y})([], sweep=payload()))
    assert col.docs["stop"][0]["exit_status"] == "fail"
    assert "restore refused" in col.docs["stop"][0]["reason"]


@pytest.mark.parametrize(
    "bad", [None, {"trajectory": {"kind": "axes", "axes": []}}, payload()]
)
def test_invalid_payload_or_unknown_binding_never_moves_box(RE, box, profiles, bad):
    with pytest.raises((ValueError, GeecsConfigurationError)):
        RE(bind_plans(profiles, settables={})["sweep"]([], sweep=bad))
    assert box.puts == []


def test_manager_preserves_nested_axis_strings(RE, box, profiles):
    from bluesky_queueserver.manager.profile_ops import (
        existing_plans_and_devices_from_nspace,
        prepare_plan,
    )

    x, y = setup_axes(RE)
    namespace = {"X": x, "Y": y}
    namespace.update(bind_plans(profiles, settables=namespace))
    plans, devices, pns, dns = existing_plans_and_devices_from_nspace(nspace=namespace)
    result = prepare_plan(
        {
            "name": "sweep",
            "args": [["X.current"]],
            "kwargs": {"sweep": payload()},
            "user_group": "operator",
        },
        plans_in_nspace=pns,
        devices_in_nspace=dns,
        allowed_plans={"operator": plans},
        allowed_devices={"operator": devices},
        nspace=namespace,
    )
    assert result["args"][0] == [x.current]
    assert result["kwargs"]["sweep"] == payload()


@pytest.mark.parametrize("kind", ["zip", "product", "x2x", "spiral"])
def test_motion_metadata_keeps_axis_flags_and_grid_hints(kind):
    body = payload(False)
    if kind in {"zip", "product"}:
        body["trajectory"].update(combine=kind, snake=kind == "product")
    else:
        params = (
            {"start": -1, "stop": 1, "num": 3}
            if kind == "x2x"
            else {
                "x_center": 0,
                "y_center": 0,
                "x_range": 2,
                "y_range": 2,
                "dr": 1,
                "nth": 4,
            }
        )
        body["trajectory"] = {
            "kind": kind,
            "x": {"axis": "X.current", "relative": True},
            "y": {"axis": "Y.current", "relative": True},
            **params,
        }
    engine = RunEngine()
    x, y = setup_axes(engine)
    col = DocCollector()
    engine.subscribe(col)
    engine(sweep_plan({"X": x, "Y": y})([], sweep=body))
    start = col.docs["start"][0]
    assert len(start["snaking"]) == len(start["motors"]) == 2
    assert start["snaking"] == [False, kind == "product"]
    assert "gridding" not in start["hints"]
    if kind == "product":
        assert start["shape"] == [2, 2]
    else:
        assert start["shape"] == [start["num_points"]]


def test_multishot_nonuniform_grid_does_not_claim_livegrid_layout(RE, box, profiles):
    x, y = setup_axes(RE)
    body = payload(False)
    body["trajectory"].update(combine="product", snake=True)
    body["trajectory"]["axes"][0]["positions"] = [1, 3, 8]
    body["trajectory"]["axes"][1]["positions"] = [4, 2]
    col = DocCollector()
    RE.subscribe(col)
    RE(
        bind_plans(profiles, settables={"X": x, "Y": y})["sweep"](
            [], sweep=body, shots_per_step=2
        )
    )
    start = col.docs["start"][0]
    assert start["shape"] == [3, 2]
    assert start["snaking"] == [False, True]
    assert len(col.primary_events()) == 12
    assert "gridding" not in start["hints"]


def test_random_order_bins_each_step_by_its_authored_position(RE, box, profiles):
    """Bin # is the position's place in the authored order, whenever it ran."""
    from geecs_bluesky.trajectory import visit_order

    x, y = setup_axes(RE)
    body = payload(False)
    body["trajectory"]["axes"][0]["positions"] = [1, 3, 5, 7, 9]
    body["trajectory"]["axes"][1]["positions"] = [2, 4, 6, 8, 10]
    body.update(order="random", seed=11)
    col = DocCollector()
    RE.subscribe(col)
    RE(
        bind_plans(profiles, settables={"X": x, "Y": y})["sweep"](
            [], sweep=body, shots_per_step=2
        )
    )
    start = col.docs["start"][0]
    assert start["sweep"]["order"] == "random" and start["sweep"]["seed"] == 11
    order = visit_order(Sweep.model_validate(body), 5)
    assert order != list(range(5))
    rows = col.primary_events()
    assert len(rows) == 10
    bins = [row["data"]["bin_number"] for row in rows]
    assert bins == [i + 1 for i in order for _ in range(2)]
    authored = [1, 3, 5, 7, 9]
    for row in rows:
        moved = [
            v for k, v in row["data"].items() if k.startswith("x") and "current" in k
        ]
        assert moved and moved[0] == authored[row["data"]["bin_number"] - 1]


def test_center_out_bins_each_step_by_its_authored_position(RE, box, profiles):
    x, y = setup_axes(RE)
    body = payload(False)
    body["trajectory"]["axes"][0]["positions"] = [1, 3, 5, 7, 9]
    body["trajectory"]["axes"][1]["positions"] = [2, 4, 6, 8, 10]
    body.update(order="center_out", center=4.5)
    col = DocCollector()
    RE.subscribe(col)
    RE(
        bind_plans(profiles, settables={"X": x, "Y": y})["sweep"](
            [], sweep=body, shots_per_step=1
        )
    )
    start = col.docs["start"][0]
    assert start["sweep"]["order"] == "center_out" and start["sweep"]["center"] == 4.5
    bins = [row["data"]["bin_number"] for row in col.primary_events()]
    # 5 is nearest 4.5, then 3 below, 7 above, 1, 9
    assert bins == [3, 2, 4, 1, 5]


def test_a_random_sweep_without_a_seed_records_the_one_it_drew(RE, box, profiles):
    x, y = setup_axes(RE)
    body = payload(False)
    body["order"] = "random"
    col = DocCollector()
    RE.subscribe(col)
    RE(bind_plans(profiles, settables={"X": x, "Y": y})["sweep"]([], sweep=body))
    seed = col.docs["start"][0]["sweep"]["seed"]
    assert isinstance(seed, int) and 0 <= seed < 2**32


def test_a_random_grid_claims_no_raster_shape():
    body = payload(False)
    body["trajectory"]["combine"] = "product"
    body.update(order="random", seed=1)
    engine = RunEngine()
    x, y = setup_axes(engine)
    col = DocCollector()
    engine.subscribe(col)
    engine(sweep_plan({"X": x, "Y": y})([], sweep=body, per_step=_counting_hook()))
    start = col.docs["start"][0]
    assert start["shape"] == [4] and start["snaking"] == [False, False]


def test_a_random_pattern_records_its_first_axis_in_authored_order():
    from geecs_bluesky.trajectory import sweep_to_cycler

    body = {
        "trajectory": {
            "kind": "spiral",
            "x": {"axis": "X.current"},
            "y": {"axis": "Y.current"},
            "x_center": 0,
            "y_center": 0,
            "x_range": 2,
            "y_range": 2,
            "dr": 1,
            "nth": 4,
        },
        "order": "random",
        "seed": 3,
    }
    engine = RunEngine()
    x, y = setup_axes(engine)
    col = DocCollector()
    engine.subscribe(col)
    engine(sweep_plan({"X": x, "Y": y})([], sweep=body, per_step=_counting_hook()))
    recorded = col.docs["start"][0]["sweep_first_axis"]
    authored = {k: v for k, v in body.items() if k not in {"order", "seed"}}
    expected = sweep_to_cycler(Sweep.model_validate(authored), str).by_key()[
        "X.current"
    ]
    shuffled = sweep_to_cycler(Sweep.model_validate(body), str).by_key()["X.current"]

    def projection(xs):
        return [xs[0], xs[-1], xs[1] - xs[0]]

    assert projection(shuffled) != pytest.approx(projection(expected))
    assert recorded == pytest.approx(projection(expected))


def test_a_random_sweep_refuses_a_hook_that_cannot_number_bins():
    body = payload(False)
    body.update(order="random", seed=1)
    engine = RunEngine()
    x, y = setup_axes(engine)
    with pytest.raises(GeecsConfigurationError, match="per_step"):
        sweep_plan({"X": x, "Y": y})([], sweep=body)


def _counting_hook():
    from bluesky.plan_stubs import one_nd_step

    from geecs_bluesky.plans.strict import BinCounter

    def per_step(detectors, step, pos_cache, take_reading=None):
        bins.advance()
        return (yield from one_nd_step(detectors, step, pos_cache))

    bins = BinCounter()
    per_step.bins = bins
    return per_step
