"""An open-loop native settable (the registry's ``confirm: none``), on mocks.

The case: the gas jet's NI USB-6211, ``U_HP_Daq``, whose analog output
``Ao2`` drives the jet's pressure controller and which nothing reads back.
Pinned here: the settable binds as a Movable child whose row column is the
written record itself; a set keeps every check a put allows (a finite
value, the drive limits, an INVALID record, before the put and after it)
and is done after the settle with no readback and no tolerance read; a
bound sweep records the trusted sets in ``unconfirmed_sets`` and reads no
tolerance for them; the liveness gate judges the device by the record's
severity.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("aioca")

from bluesky import RunEngine
from ophyd_async.core import callback_on_mock_put, get_mock_put, set_mock_value

from geecs_schemas import NativeDevices

from geecs_bluesky.devices import native_setpoint
from geecs_bluesky.devices.native_setpoint import NativeSetpoint
from geecs_bluesky.devices.shot_control import ShotControl
from geecs_bluesky.exceptions import (
    GeecsConfigurationError,
    GeecsDeviceDownError,
    GeecsSetpointRefusedError,
)
from geecs_bluesky.namespace import GeecsNamespace
from geecs_bluesky.plans.registry import TriggerProfiles, bind_plans, liveness_gate
from tests.ca_mock_helpers import DocCollector, connect_mock
from tests.test_namespace import ROSTER
from tests.test_plan_registry import payload
from tests.test_strict_plans import WRITES, FakeBox, _camera

SETTLE_S = 0.2

JET = {
    "kind": "setpoint_device",
    "template": "niusb_621x",
    "settables": {"Ao2": {"confirm": "none", "settle": SETTLE_S}},
}


def _run(RE: RunEngine, make_awaitable):
    async def call():
        return await make_awaitable()

    return asyncio.run_coroutine_threadsafe(call(), RE._loop).result(timeout=10.0)


@pytest.fixture
def RE() -> RunEngine:
    return RunEngine()


def _jet(RE: RunEngine):
    """A connected mock U_HP_Daq: Ao2 limited to 0-10 V (the IOC's limits.db), no alarm."""
    ns = GeecsNamespace(
        ROSTER,
        file_plugin_hosts=None,
        native_devices=NativeDevices.model_validate({"devices": {"U_HP_Daq": JET}}),
    )
    jet = ns["U_HP_Daq"]
    connect_mock(RE, jet)
    ao2 = jet.ao2
    set_mock_value(ao2.drive_high, 10.0)
    set_mock_value(ao2.drive_low, 0.0)
    for signal in (ao2.setpoint_severity, ao2.readback_severity):
        set_mock_value(signal, "NO_ALARM")
    # The record read back is the record written: a put shows in both.
    callback_on_mock_put(
        ao2.setpoint, lambda value, **_: set_mock_value(ao2.readback, value)
    )
    return ns, jet


# -------------------------------------------------------------- the binding
def test_the_open_loop_settable_is_a_child_reading_the_record_it_writes(RE) -> None:
    _, jet = _jet(RE)
    ao2 = jet.ao2
    assert isinstance(ao2, NativeSetpoint)
    assert ao2.open_loop and ao2.settle == SETTLE_S
    assert ao2.tolerance_pv is None
    assert ao2.setpoint_pv == "testexp:u_hp_daq:Ao2"
    assert ao2._readback_pv == ao2.setpoint_pv  # the column is the value commanded
    assert ao2._column_headers == {ao2.readback.name: "U_HP_Daq Ao2"}


@pytest.mark.parametrize(
    "tolerance, settle", [("current:TOL", 1.0), (None, None)], ids=["both", "neither"]
)
def test_a_settable_is_confirmed_or_open_loop_never_both_or_neither(
    tolerance, settle
) -> None:
    with pytest.raises(GeecsConfigurationError, match="settle time"):
        NativeSetpoint(
            "U_X",
            "Ao2",
            "testexp:u_x:",
            setpoint="Ao2",
            tolerance=tolerance,
            timeout=1.0,
            settle=settle,
        )


# --------------------------------------------------------------------- a set
def test_a_set_is_the_put_then_the_settle_with_no_tolerance_read(
    RE, monkeypatch
) -> None:
    _, jet = _jet(RE)
    ao2 = jet.ao2

    async def no_tolerance(*_a, **_k):  # pragma: no cover - the assertion
        raise AssertionError("an open-loop set read a tolerance")

    monkeypatch.setattr(ao2, "read_tolerance", no_tolerance)
    status = _run(RE, lambda: asyncio.sleep(0, result=ao2.set(3.0)))
    _run(RE, lambda: asyncio.sleep(SETTLE_S / 4))
    get_mock_put(ao2.setpoint).assert_called_once_with(3.0)
    assert not status.done  # written, still settling
    _run(RE, lambda: status)
    assert status.success


def test_the_set_says_it_is_unconfirmed(RE, caplog) -> None:
    _, jet = _jet(RE)
    with caplog.at_level("INFO", logger=native_setpoint.__name__):
        _run(RE, lambda: jet.ao2.set(1.0))
    assert "open loop: unconfirmed" in caplog.text
    assert f"settling {SETTLE_S:g} s" in caplog.text


@pytest.mark.parametrize("value", [10.5, -0.1, float("nan")])
def test_a_value_past_the_drive_limits_is_refused_before_any_put(RE, value) -> None:
    """limits.db clamps to 0-10 V and writes: 12 V would run at 10 with the row saying 12."""
    _, jet = _jet(RE)
    with pytest.raises(GeecsSetpointRefusedError) as e:
        _run(RE, lambda: jet.ao2.set(value))
    assert e.value.written is False
    get_mock_put(jet.ao2.setpoint).assert_not_called()


def test_an_invalid_record_refuses_before_any_put(RE) -> None:
    """The device unplugged: the IOC marks the record INVALID."""
    _, jet = _jet(RE)
    set_mock_value(jet.ao2.readback_severity, "INVALID")
    set_mock_value(jet.ao2.readback_alarm, "COMM")
    with pytest.raises(GeecsSetpointRefusedError, match=r"INVALID \(COMM\)"):
        _run(RE, lambda: jet.ao2.set(1.0))
    get_mock_put(jet.ao2.setpoint).assert_not_called()


def test_a_write_the_record_refuses_fails_at_once(RE) -> None:
    _, jet = _jet(RE)
    ao2 = jet.ao2

    def refused(value: float, **_) -> None:
        set_mock_value(ao2.setpoint_severity, "INVALID")
        set_mock_value(ao2.setpoint_alarm, "WRITE")

    callback_on_mock_put(ao2.setpoint, refused)
    with pytest.raises(GeecsSetpointRefusedError, match=r"INVALID \(WRITE\)") as e:
        _run(RE, lambda: ao2.set(2.0))
    assert e.value.written is True


def test_a_record_gone_invalid_while_settling_fails_the_set(RE) -> None:
    _, jet = _jet(RE)
    ao2 = jet.ao2

    def drops_later(value: float, **_) -> None:
        async def later() -> None:
            await asyncio.sleep(SETTLE_S / 2)
            set_mock_value(ao2.readback_severity, "INVALID")
            set_mock_value(ao2.readback_alarm, "COMM")

        asyncio.get_running_loop().create_task(later())

    callback_on_mock_put(ao2.setpoint, drops_later)
    with pytest.raises(GeecsSetpointRefusedError, match=r"INVALID \(COMM\)") as e:
        _run(RE, lambda: ao2.set(2.0))
    assert e.value.written is True


# ------------------------------------------------------------------- the run
def _bound(RE):
    box = FakeBox()
    sc = ShotControl(WRITES, experiment="TestExp", name="htu_test", setter_factory=box)
    connect_mock(RE, sc)
    profiles = TriggerProfiles({"HTU-Test": sc}, default="HTU-Test")
    ns, jet = _jet(RE)
    cam = _camera(RE, box, "UC_Cam")
    col = DocCollector()
    RE.subscribe(col)
    return jet, cam, col, bind_plans(profiles, settables=ns)


def test_a_sweep_records_its_trusted_sets_and_reads_no_tolerance(RE) -> None:
    jet, cam, col, plans = _bound(RE)
    RE(plans["sweep"]([cam], sweep=payload("U_HP_Daq.ao2", 1.0, 3.0, 3)))
    (start,) = col.docs["start"]
    assert "set_tolerances" not in start
    assert start["unconfirmed_sets"] == {
        "U_HP_Daq:Ao2": {"pv": "testexp:u_hp_daq:Ao2", "settle_s": SETTLE_S}
    }
    assert [
        c.args[0] for c in get_mock_put(jet.ao2.setpoint).call_args_list
    ] == pytest.approx([1.0, 2.0, 3.0])
    assert "u_hp_daq-ao2-readback" in col.primary_events()[0]["data"]


def test_the_liveness_gate_judges_the_device_by_its_record(RE) -> None:
    _, jet = _jet(RE)
    RE(liveness_gate(object(), [jet]))
    set_mock_value(jet.ao2.readback_severity, "INVALID")
    with pytest.raises(GeecsDeviceDownError, match="U_HP_Daq"):
        RE(liveness_gate(object(), [jet]))


def test_a_relative_sweep_of_an_open_loop_axis_is_refused_before_anything_moves(
    RE,
) -> None:
    """Its baseline would be the record (0 after an IOC restart), and the reset would write it."""
    from geecs_bluesky.exceptions import GeecsConfigurationError

    jet, cam, col, plans = _bound(RE)
    with pytest.raises(GeecsConfigurationError, match="cannot be swept relative"):
        RE(
            plans["sweep"](
                [cam], sweep=payload("U_HP_Daq.ao2", -0.5, 0.5, 3, relative=True)
            )
        )
    assert col.docs["start"] == []  # nothing claimed
    get_mock_put(jet.ao2.setpoint).assert_not_called()


def test_an_open_loop_settable_does_not_honour_a_catalog_motor_opt_in(RE) -> None:
    """A ``kind: motor`` opt-in asks for readback confirmation; an open-loop axis has none."""
    ns, _ = _jet(RE)
    assert "u_hp_daq:ao2" not in ns._bound_motors


# -------------------------------------------------------------- the optimizer
def _optimize(RE, tmp_path, *, min_shots: int):
    """``optimize`` over the jet, its record its own measurement, the start read 0."""
    from types import SimpleNamespace

    from geecs_schemas import OptimizerConfig

    from geecs_bluesky.plans.claim_scan import claim_scan_preprocessor

    box = FakeBox()
    sc = ShotControl(WRITES, experiment="TestExp", name="htu_test", setter_factory=box)
    connect_mock(RE, sc)
    profiles = TriggerProfiles({"HTU-Test": sc}, default="HTU-Test")
    ns, jet = _jet(RE)
    cfg = OptimizerConfig(
        vocs={
            "variables": {"U_HP_Daq:Ao2": [1, 3]},
            "objectives": {"score": "MINIMIZE"},
        },
        measurements={"ao2": {"signal": "U_HP_Daq:Ao2", "min_shots": min_shots}},
        derived={"score": "ao2**2"},
        generator={"name": "random"},
        run={"max_iterations": 1, "shots_per_step": 2},
    )
    resolver = SimpleNamespace(
        resolve_optimizer_config=lambda name: cfg,
        scan_variable_catalog=lambda: SimpleNamespace(variables={}),
        optimizer_config_path=lambda name: tmp_path / "optimizer.yaml",
    )
    plan = bind_plans(profiles, resolver=resolver, settables=ns)["optimize"]
    tag = SimpleNamespace(number=1, year=2026, month=1, day=1, experiment="TestExp")
    RE.preprocessors.append(
        lambda p: claim_scan_preprocessor(
            p, experiment="TestExp", claim=lambda ex: (tag, str(tmp_path))
        )
    )
    RE(plan([jet], optimizer_config="test"))
    return [c.args[0] for c in get_mock_put(jet.ao2.setpoint).call_args_list]


def test_an_optimize_with_no_best_leaves_the_output_at_its_last_command(
    RE, tmp_path, caplog
) -> None:
    """Its start is the record, which reads 0 after an IOC restart while the output holds."""
    puts = _optimize(RE, tmp_path, min_shots=3)  # two shots a bin: never a valid one
    assert len(puts) == 1 and 1.0 <= puts[0] <= 3.0  # the proposal, no restore to 0
    assert "left at its last command" in caplog.text


def test_an_optimize_with_a_best_moves_the_output_there(RE, tmp_path) -> None:
    puts = _optimize(RE, tmp_path, min_shots=1)
    assert len(puts) == 2 and puts[1] == pytest.approx(puts[0])


def test_with_no_best_only_the_open_loop_settable_is_held(RE) -> None:
    """A confirmed native settable reads its hardware, so its start is still restored."""
    from geecs_bluesky.plans.optimize import _finish_moves
    from tests.test_native_setpoint import _supply

    current = _supply(RE).current
    _, jet = _jet(RE)
    movables = {"U_VS1H:current": current, "U_HP_Daq:Ao2": jet.ao2}
    start = {"U_VS1H:current": 1.5, "U_HP_Daq:Ao2": 0.0}
    assert _finish_moves(movables, None, start) == [current, 1.5]
    best = {"U_VS1H:current": 2.0, "U_HP_Daq:Ao2": 4.0}
    assert _finish_moves(movables, best, start) == [current, 2.0, jet.ao2, 4.0]
