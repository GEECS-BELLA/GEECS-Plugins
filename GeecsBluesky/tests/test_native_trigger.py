"""A trigger profile writing a native device: roles resolved to records, confirmed puts, liveness."""

from __future__ import annotations

import asyncio
import math
from typing import Any

import pytest

pytest.importorskip("aioca")

from bluesky import RunEngine
from bluesky.plan_stubs import mv
from bluesky.utils import FailedStatus
from geecs_schemas.epics import NativeDevices
from geecs_schemas.epics.panel_devices import PanelDevices
from geecs_schemas.trigger_profile import TriggerProfile

import geecs_bluesky.devices.native_setpoint as native_setpoint
import geecs_bluesky.devices.native_trigger as native_trigger
import geecs_bluesky.devices.shot_control as shot_control_module
from geecs_bluesky.devices.native_setpoint import NativeSetpointDevice
from geecs_bluesky.devices.native_trigger import (
    NativeTarget,
    NativeTriggerPut,
    NativeTriggerWriteError,
)
from geecs_bluesky.devices.shot_control import ShotControl
from geecs_bluesky.exceptions import GeecsConfigurationError, GeecsDeviceDownError
from geecs_bluesky.plans import registry
from geecs_bluesky.plans.strict import needed_device_names
from tests.ca_mock_helpers import connect_mock

P = "testexp:u_box:"

#: What a DG645 lacks, as the B-cave boxes' panel entries omit it.
DG645_OMITS = [
    "t0_load", "t0_mode", "a_amplitude", "a_amplitude_tol", "a_offset", "a_polarity",
    "a_load", "a_mode", "b_amplitude", "b_amplitude_tol", "b_offset", "b_polarity",
    "b_load", "b_mode", "ab_load", "ab_mode", "c_amplitude", "c_amplitude_tol",
    "c_offset", "c_polarity", "c_load", "c_mode", "d_amplitude", "d_amplitude_tol",
    "d_offset", "d_polarity", "d_load", "d_mode", "cd_load", "cd_mode", "ef_load",
    "ef_mode", "gh_load", "gh_mode", "trigger_slope", "trigger_load",
]  # fmt: skip

NATIVE = NativeDevices.model_validate(
    {
        "devices": {
            "U_Box": {
                "kind": "setpoint_device",
                "template": "delay_generator",
                "settables": {"A:Delay_RBV": {}},
            },
            "U_Axes": {"kind": "epics_motor", "axes": ["m1"]},
        }
    }
)
PANEL = PanelDevices.model_validate(
    {"devices": {"U_Box": {"family": "delay_generator", "omit": DG645_OMITS}}}
)


def _profile(
    states: dict[str, list[dict[str, str]]], name: str = "Native"
) -> TriggerProfile:
    return TriggerProfile.model_validate(
        {"schema_version": 2, "name": name, "states": states}
    )


def _w(variable: str, value: str, device: str = "U_Box") -> dict[str, str]:
    return {"device": device, "variable": variable, "value": value}


NATIVE_PROFILE = _profile(
    {
        "ARMED": [_w("ab_amplitude", "4.0"), _w("trigger_source", "SS ext rise edge")],
        "STANDBY": [_w("ab_amplitude", "0.5"), _w("trigger_source", "Ext rising edge")],
        "OFF": [_w("ab_amplitude", "0.5"), _w("trigger_source", "SS ext rise edge")],
        "SCAN": [_w("ab_amplitude", "4.0"), _w("trigger_source", "Ext rising edge")],
        "SINGLESHOT": [_w("single_shot", "1")],
    }
)


class FakeIOC:
    """The CA calls of a native trigger put, against a dict of records."""

    def __init__(self, values: dict[str, Any] | None = None) -> None:
        self.values: dict[str, Any] = dict(values or {})
        self.severity: dict[str, int] = {}
        self.puts: list[tuple[str, Any]] = []
        #: PV → what a put to it does to the records (the IOC's processing chain).
        self.effects: dict[str, Any] = {}
        self.refuse: set[str] = set()

    async def caput(self, pv: str, value: Any, timeout: float) -> None:
        if pv in self.refuse:
            raise OSError(f"{pv}: put refused")
        self.puts.append((pv, value))
        self.values[pv] = value
        effect = self.effects.get(pv)
        if effect is not None:
            effect(self, value)

    async def get(self, pv: str, *, as_string: bool, timeout: float) -> tuple[Any, int]:
        if pv not in self.values:
            raise TimeoutError(pv)
        value = self.values[pv]
        return (str(value) if as_string else value), self.severity.get(pv, 0)


def _dg645() -> FakeIOC:
    """A DG645 behind the contract: each setpoint re-reads its readback, *TRG leaves LERR 0."""
    ioc = FakeIOC(
        {
            P + "AB:Amplitude_RBV:TOL": 0.005,
            P + "AB:Amplitude_RBV": 0.5,
            P + "TriggerSource_RBV": "Internal",
            P + "Error_RBV": 0,
        }
    )
    ioc.effects[P + "AB:Amplitude"] = lambda io, v: io.values.__setitem__(
        P + "AB:Amplitude_RBV", round(v, 2)
    )
    ioc.effects[P + "TriggerSource"] = lambda io, v: io.values.__setitem__(
        P + "TriggerSource_RBV", v
    )
    return ioc


@pytest.fixture(autouse=True)
def _fast(monkeypatch) -> None:
    monkeypatch.setattr(native_trigger, "ERROR_SETTLE_S", 0.0)
    monkeypatch.setattr(native_trigger, "CONFIRM_TIMEOUT_S", 0.1)
    monkeypatch.setattr(native_trigger, "CONFIRM_POLL_S", 0.01)


@pytest.fixture
def RE() -> RunEngine:
    return RunEngine()


def _box(
    ioc: FakeIOC, profile: TriggerProfile = NATIVE_PROFILE, **kw: Any
) -> ShotControl:
    return ShotControl.from_profile(
        profile,
        experiment="TestExp",
        native_devices=NATIVE,
        panel_devices=PANEL,
        native_backend=ioc,
        name="box",
        **kw,
    )


# ------------------------------------------------------------ the resolution
def test_a_native_write_resolves_its_role_to_the_contracts_records() -> None:
    targets = shot_control_module.native_targets(
        shot_control_module.trigger_writes_from_profile(NATIVE_PROFILE),
        experiment="TestExp",
        native_devices=NATIVE,
        panel_devices=PANEL,
    )
    assert targets[("U_Box", "trigger_source")] == NativeTarget(
        "U_Box", "trigger_source", "enum", P + "TriggerSource", readback_pv=P + "TriggerSource_RBV"
    )  # fmt: skip
    assert targets[("U_Box", "ab_amplitude")] == NativeTarget(
        "U_Box",
        "ab_amplitude",
        "numeric",
        P + "AB:Amplitude",
        readback_pv=P + "AB:Amplitude_RBV",
        tolerance_pv=P + "AB:Amplitude_RBV:TOL",
    )
    # the single shot: no readback; confirmed on the instrument's error
    assert targets[("U_Box", "single_shot")] == NativeTarget(
        "U_Box", "single_shot", "command", P + "SingleShot", error_pv=P + "Error_RBV"
    )


def test_a_device_without_panel_data_keeps_every_family_role() -> None:
    sc = ShotControl.from_profile(
        _profile({"ARMED": [_w("a_amplitude", "4.0")]}),
        experiment="TestExp",
        native_devices=NATIVE,
    )
    assert sc.native_liveness["U_Box"] is not None


@pytest.mark.parametrize(
    ("write", "words"),
    [
        (_w("no_such_role", "1"), "not one of the family's roles"),
        (_w("a_amplitude", "4.0"), "omitted on this device"),
        (_w("unverified", "1"), "read only"),
        (_w("ab_amplitude", "high"), "takes a number"),
        (_w("single_shot", "on"), "takes a whole number"),
        (_w("trigger_level", "1.0"), "no set tolerance"),
        (_w("m1", "1", device="U_Axes"), "is a epics_motor"),
    ],
)
def test_a_write_the_native_device_cannot_take_is_refused_at_load(write, words) -> None:
    with pytest.raises(GeecsConfigurationError, match=words) as info:
        _box(FakeIOC(), _profile({"ARMED": [write]}, name="Bad"))
    assert "trigger profile 'Bad'" in str(info.value)


def test_an_amplitude_whose_tolerance_the_device_omits_is_refused() -> None:
    panel = PanelDevices.model_validate(
        {
            "devices": {
                "U_Box": {
                    "family": "delay_generator",
                    "omit": [*DG645_OMITS, "ab_amplitude_tol"],
                }
            }
        }  # fmt: skip
    )
    with pytest.raises(GeecsConfigurationError, match="no set tolerance"):
        ShotControl.from_profile(
            NATIVE_PROFILE,
            experiment="TestExp",
            native_devices=NATIVE,
            panel_devices=panel,
        )


def test_an_unreadable_panel_file_refuses_only_a_native_profile() -> None:
    with pytest.raises(GeecsConfigurationError, match="omits is unknown"):
        ShotControl.from_profile(
            NATIVE_PROFILE,
            experiment="TestExp",
            native_devices=NATIVE,
            panel_devices=None,
        )
    gateway = _profile({"ARMED": [_w("Trigger.Source", "Single shot", device="DG")]})
    sc = ShotControl.from_profile(
        gateway, experiment="TestExp", native_devices=NATIVE, panel_devices=None
    )
    assert list(sc.liveness_signals) == ["DG"] and sc.native_liveness == {}


# ------------------------------------------------------------ the confirmed put
def _put(target_role: str, ioc: FakeIOC) -> NativeTriggerPut:
    targets = shot_control_module.native_targets(
        shot_control_module.trigger_writes_from_profile(NATIVE_PROFILE),
        experiment="TestExp",
        native_devices=NATIVE,
        panel_devices=PANEL,
    )
    return NativeTriggerPut(targets[("U_Box", target_role)], backend=ioc)


def test_an_enum_is_confirmed_on_its_readbacks_label() -> None:
    ioc = _dg645()
    asyncio.run(_put("trigger_source", ioc).put("SS ext rise edge"))
    assert ioc.puts == [(P + "TriggerSource", "SS ext rise edge")]


def test_an_enum_whose_readback_disagrees_is_refused_after_the_write() -> None:
    ioc = _dg645()
    ioc.effects.clear()  # the readback never follows
    with pytest.raises(NativeTriggerWriteError, match="reads 'Internal'") as info:
        asyncio.run(_put("trigger_source", ioc).put("SS ext rise edge"))
    assert info.value.written


def test_a_number_is_put_as_a_number_and_confirmed_within_the_iocs_tolerance() -> None:
    ioc = _dg645()
    asyncio.run(_put("ab_amplitude", ioc).put("4.0"))
    assert ioc.puts == [(P + "AB:Amplitude", 4.0)]
    ioc.effects[P + "AB:Amplitude"] = lambda io, v: io.values.__setitem__(
        P + "AB:Amplitude_RBV", v + 0.02
    )
    with pytest.raises(NativeTriggerWriteError, match="within 0.005"):
        asyncio.run(_put("ab_amplitude", ioc).put("4.0"))


@pytest.mark.parametrize(
    ("tolerance", "severity"),
    [(0.0, 0), (-1.0, 0), (math.nan, 0), (0.005, 3), (None, 0)],
)
def test_no_tolerance_refuses_before_the_put(tolerance, severity) -> None:
    ioc = _dg645()
    if tolerance is None:
        del ioc.values[P + "AB:Amplitude_RBV:TOL"]
    else:
        ioc.values[P + "AB:Amplitude_RBV:TOL"] = tolerance
        ioc.severity[P + "AB:Amplitude_RBV:TOL"] = severity
    with pytest.raises(NativeTriggerWriteError, match="no set tolerance") as info:
        asyncio.run(_put("ab_amplitude", ioc).put("4.0"))
    assert not info.value.written and ioc.puts == []


def test_the_single_shot_is_confirmed_on_the_instruments_error() -> None:
    ioc = _dg645()
    asyncio.run(_put("single_shot", ioc).put("1"))
    assert ioc.puts == [(P + "SingleShot", 1)]
    # *TRG on a source that is not single shot: the DG645's error 15, Not Allowed
    ioc.effects[P + "SingleShot"] = lambda io, v: io.values.__setitem__(P + "Error_RBV", 15)  # fmt: skip
    with pytest.raises(NativeTriggerWriteError, match="error 15") as info:
        asyncio.run(_put("single_shot", ioc).put("1"))
    assert info.value.written


def test_a_refused_put_and_an_invalid_setpoint_are_refusals() -> None:
    ioc = _dg645()
    ioc.refuse.add(P + "TriggerSource")
    with pytest.raises(NativeTriggerWriteError, match="put refused"):
        asyncio.run(_put("trigger_source", ioc).put("Line"))
    ioc = _dg645()
    ioc.effects[P + "SingleShot"] = lambda io, v: io.severity.__setitem__(P + "SingleShot", 3)  # fmt: skip
    with pytest.raises(NativeTriggerWriteError, match="went INVALID"):
        asyncio.run(_put("single_shot", ioc).put("1"))


# ------------------------------------------------------------ the controller
def test_the_box_drives_a_native_device_in_declared_order(RE: RunEngine) -> None:
    ioc = _dg645()
    sc = _box(ioc)
    connect_mock(RE, sc)
    RE(mv(sc, "ARMED"))
    RE(mv(sc, "SINGLESHOT"))
    assert ioc.puts == [
        (P + "AB:Amplitude", 4.0),
        (P + "TriggerSource", "SS ext rise edge"),
        (P + "SingleShot", 1),
    ]
    assert sc.standing_state == "ARMED"


def test_a_mixed_profile_writes_both_transports_in_order(
    RE: RunEngine, monkeypatch
) -> None:
    log: list[tuple[str, Any]] = []

    class GatewayRecorder:
        def __init__(self, pv: str, timeout: float = 10.0) -> None:
            self.pv = pv

        async def put(self, value: str) -> None:
            log.append((self.pv, value))

    monkeypatch.setattr(shot_control_module, "CaPutSetter", GatewayRecorder)
    ioc = _dg645()

    async def caput(pv: str, value: Any, timeout: float) -> None:
        log.append((pv, value))
        await FakeIOC.caput(ioc, pv, value, timeout)

    ioc.caput = caput  # type: ignore[method-assign]
    profile = _profile(
        {
            "ARMED": [
                _w("Jet", "on", device="U_GasJet"),
                _w("trigger_source", "SS ext rise edge"),
            ]
        }  # fmt: skip
    )
    sc = _box(ioc, profile)
    connect_mock(RE, sc)
    RE(mv(sc, "ARMED"))
    assert [pv for pv, _ in log] == ["testexp:u_gasjet:jet:SP", P + "TriggerSource"]
    assert list(sc.liveness_signals) == ["U_GasJet"]
    assert list(sc.native_liveness) == ["U_Box"]
    assert sc.box_devices == ["U_GasJet", "U_Box"]


def test_a_refused_native_fire_raises_and_is_not_refired(RE: RunEngine) -> None:
    ioc = _dg645()
    ioc.effects[P + "SingleShot"] = lambda io, v: io.values.__setitem__(P + "Error_RBV", 15)  # fmt: skip
    sc = _box(ioc)
    connect_mock(RE, sc)
    with pytest.raises(FailedStatus):
        RE(mv(sc, "SINGLESHOT"))
    assert ioc.puts == [(P + "SingleShot", 1)]


def test_pause_from_scan_drives_the_native_box_off_and_resume_restores(
    RE: RunEngine,
) -> None:
    ioc = _dg645()
    sc = _box(ioc)
    connect_mock(RE, sc)
    RE(mv(sc, "SCAN"))
    ioc.puts.clear()

    async def pause_resume() -> None:
        await sc.pause()
        await sc.resume()

    asyncio.run_coroutine_threadsafe(pause_resume(), RE._loop).result(timeout=10)
    assert ioc.puts == [
        (P + "AB:Amplitude", 0.5),
        (P + "TriggerSource", "SS ext rise edge"),
        (P + "AB:Amplitude", 4.0),
        (P + "TriggerSource", "Ext rising edge"),
    ]


# ------------------------------------------------------------ liveness
def test_the_native_liveness_noun_reads_what_the_writes_confirm_on() -> None:
    sc = _box(_dg645())
    noun = sc.native_liveness["U_Box"]
    assert isinstance(noun, NativeSetpointDevice)
    sources = sorted(s.source for s in noun.severity_signals())
    assert sources == sorted(
        f"ca://{P}{r}.SEVR"
        for r in ("AB:Amplitude_RBV", "TriggerSource_RBV", "Error_RBV")
    )
    # never a child of the box (its connect would fail the box when the IOC is down)
    assert noun not in dict(sc.children()).values()
    assert "U_Box" in needed_device_names([], [], sc)


def test_a_native_box_down_refuses_the_run_before_the_first_move(
    RE: RunEngine, monkeypatch
) -> None:
    sc = _box(_dg645())

    async def down(device: Any) -> bool:
        return device is sc.native_liveness["U_Box"]

    monkeypatch.setattr(native_setpoint, "_down", down)
    with pytest.raises(GeecsDeviceDownError, match="U_Box"):
        RE(registry.liveness_gate(sc, []))


def test_a_native_box_is_never_spared_as_optional(RE: RunEngine, monkeypatch) -> None:
    sc = _box(_dg645())
    noun = sc.native_liveness["U_Box"]

    async def down(device: Any) -> bool:
        return True

    monkeypatch.setattr(native_setpoint, "_down", down)
    with pytest.raises(GeecsDeviceDownError):
        RE(registry.liveness_gate(sc, [noun], optional=[noun]))


# ------------------------------------------------------------ loading
def test_profiles_from_a_resolver_resolve_native_writes() -> None:
    class Resolver:
        def list_trigger_profiles(self):
            return ["Native", "Broken"]

        def resolve_trigger_profile(self, name):
            if name == "Broken":
                return _profile({"ARMED": [_w("a_amplitude", "4.0")]}, name="Broken")
            return NATIVE_PROFILE

        def resolve_native_devices(self):
            return NATIVE

        def resolve_panel_devices(self):
            return PANEL

        def resolve_experiment_defaults(self):
            return None

    profiles = registry.TriggerProfiles.from_resolver(Resolver(), experiment="TestExp")
    # the one writing an omitted role is skipped loudly, the other loads
    assert profiles.names == ["Native"]
    assert list(profiles.resolve("Native").native_liveness) == ["U_Box"]


def test_the_client_preflight_probes_no_gateway_pv_for_a_native_box() -> None:
    from geecs_bluesky.qs_client import submit_preflight

    class Resolver:
        def resolve_native_devices(self):
            return NATIVE

    assert submit_preflight._gateway_box(["U_Box", "DG"], Resolver()) == ["DG"]

    class Broken:
        def resolve_native_devices(self):
            raise OSError("share down")

    assert submit_preflight._gateway_box(["U_Box"], Broken()) == ["U_Box"]
