"""A trigger profile writing a native device: roles resolved to records, confirmed puts, liveness."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("aioca")

from bluesky import RunEngine
from bluesky.plan_stubs import mv
from bluesky.utils import FailedStatus
from geecs_schemas.epics import NativeDevices
from geecs_schemas.epics.panel_devices import PanelDevices
from geecs_schemas.trigger_profile import TriggerProfile
from ophyd_async.core import callback_on_mock_put, set_mock_value

import geecs_bluesky.devices.native_setpoint as native_setpoint
import geecs_bluesky.devices.native_trigger as native_trigger
import geecs_bluesky.devices.shot_control as shot_control_module
from geecs_bluesky.devices.native_setpoint import NativeSetpoint, NativeSetpointDevice
from geecs_bluesky.devices.native_trigger import (
    NativeTarget,
    NativeTriggerPut,
    NativeTriggerWriteError,
)
from geecs_bluesky.devices.shot_control import ShotControl
from geecs_bluesky.exceptions import (
    GeecsConfigurationError,
    GeecsDeviceDownError,
    GeecsNoSetToleranceError,
    GeecsSetpointRefusedError,
)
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
                "status": ["Unverified_RBV"],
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
    """The CA calls of an enum or command put, against a dict of records."""

    def __init__(self, values: dict[str, Any] | None = None) -> None:
        self.values: dict[str, Any] = dict(values or {})
        self.severity: dict[str, int] = {}
        self.puts: list[tuple[str, Any]] = []
        #: PV → what a put to it does to the records (the IOC's processing chain).
        self.effects: dict[str, Any] = {}
        #: PV → the exception a put to it raises.
        self.refuse: dict[str, BaseException] = {}
        #: Every put, the numeric setpoints' included (``_prime`` adds them), in order.
        self.log: list[tuple[str, Any]] = []

    async def caput(self, pv: str, value: Any, timeout: float) -> None:
        if pv in self.refuse:
            raise self.refuse[pv]
        self.puts.append((pv, value))
        self.log.append((pv, value))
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
    """A DG645 behind the contract: the source re-reads its readback, *TRG leaves LERR 0."""
    ioc = FakeIOC({P + "TriggerSource_RBV": "Internal", P + "Error_RBV": 0})
    ioc.effects[P + "TriggerSource"] = lambda io, v: io.values.__setitem__(
        P + "TriggerSource_RBV", v
    )
    return ioc


@pytest.fixture(autouse=True)
def _fast(monkeypatch) -> None:
    monkeypatch.setattr(native_trigger, "ERROR_SETTLE_S", 0.0)
    monkeypatch.setattr(native_trigger, "CONFIRM_TIMEOUT_S", 0.1)
    monkeypatch.setattr(native_trigger, "CONFIRM_POLL_S", 0.01)
    monkeypatch.setattr(native_setpoint, "POLL_INTERVAL_S", 0.01)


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
        put_timeout=0.5,
        **kw,
    )


def _prime(
    RE: RunEngine, sc: ShotControl, ioc: FakeIOC, tolerance: float = 0.005
) -> NativeSetpoint:
    """Connect the box and its amplitude's setpoint on mocks: a DG645's AB output, 0.01 V steps."""
    connect_mock(RE, sc)
    amplitude = sc.native_setpoints[("U_Box", "ab_amplitude")]
    connect_mock(RE, amplitude)
    set_mock_value(amplitude.drive_high, 5.0)
    set_mock_value(amplitude.drive_low, 0.5)
    for child in (amplitude.setpoint_severity, amplitude.readback_severity):
        set_mock_value(child, "NO_ALARM")
    record = amplitude._tolerance
    set_mock_value(record.value, tolerance)
    set_mock_value(record.severity, "NO_ALARM")
    set_mock_value(record.alarm, "NO_ALARM")

    def follows(value: float, **_: Any) -> None:
        ioc.log.append((P + "AB:Amplitude", value))
        set_mock_value(amplitude.readback, round(value, 2))

    callback_on_mock_put(amplitude.setpoint, follows)
    return amplitude


def _run(RE: RunEngine, make_awaitable):
    async def call():
        return await make_awaitable()

    return asyncio.run_coroutine_threadsafe(call(), RE._loop).result(timeout=10.0)


# ------------------------------------------------------------ the resolution
def test_a_native_write_resolves_its_role_to_the_contracts_records() -> None:
    targets = shot_control_module.native_targets(
        shot_control_module.trigger_writes_from_profile(NATIVE_PROFILE),
        experiment="TestExp",
        native_devices=NATIVE,
        panel_devices=PANEL,
    )
    assert targets[("U_Box", "trigger_source")] == NativeTarget(
        "U_Box", "trigger_source", "enum", P, P + "TriggerSource", readback_pv=P + "TriggerSource_RBV"
    )  # fmt: skip
    assert targets[("U_Box", "ab_amplitude")] == NativeTarget(
        "U_Box",
        "ab_amplitude",
        "numeric",
        P,
        P + "AB:Amplitude",
        readback_pv=P + "AB:Amplitude_RBV",
        tolerance_pv=P + "AB:Amplitude_RBV:TOL",
        status=("Unverified_RBV",),
    )
    # the single shot: no readback; confirmed on the instrument's error
    assert targets[("U_Box", "single_shot")] == NativeTarget(
        "U_Box", "single_shot", "command", P, P + "SingleShot", error_pv=P + "Error_RBV"
    )


def test_a_numeric_write_sets_through_the_native_setpoint_device() -> None:
    sc = _box(FakeIOC())
    amplitude = sc.native_setpoints[("U_Box", "ab_amplitude")]
    assert isinstance(amplitude, NativeSetpoint)
    assert (amplitude.setpoint.source, amplitude.readback.source) == (
        f"ca://{P}AB:Amplitude",
        f"ca://{P}AB:Amplitude_RBV",
    )
    assert amplitude.tolerance_pv == P + "AB:Amplitude_RBV:TOL"
    # never a child of the box (its connect would fail the box when the IOC is down)
    assert amplitude not in dict(sc.children()).values()


def test_a_device_without_panel_data_keeps_every_family_role() -> None:
    sc = ShotControl.from_profile(
        _profile({"ARMED": [_w("a_amplitude", "4.0")]}),
        experiment="TestExp",
        native_devices=NATIVE,
    )
    assert list(sc.native_setpoints) == [("U_Box", "a_amplitude")]


def test_the_registry_must_be_named() -> None:
    """``native_devices`` has no default: a forgotten one would send role writes to gateway names."""
    with pytest.raises(TypeError, match="native_devices"):
        ShotControl.from_profile(NATIVE_PROFILE, experiment="TestExp")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("write", "words"),
    [
        (_w("no_such_role", "1"), "not one of the family's roles"),
        (_w("Trigger.ExecuteSingleShot", "on"), "not one of the family's roles"),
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


def test_a_panel_family_other_than_the_registrys_is_refused() -> None:
    """The schema layer's join (``device_roles``) refuses two families for one device."""
    panel = PanelDevices.model_validate(
        {"devices": {"U_Box": {"family": "easydriver"}}}
    )
    with pytest.raises(GeecsConfigurationError, match="a easydriver in the panel file"):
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


# ------------------------------------------------------------ the enum and the command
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
    assert info.value.written is True


def test_a_put_the_ioc_refuses_wrote_nothing_and_a_timed_out_one_is_unknown() -> None:
    """A label outside the record's choices is refused by the IOC: nothing was written."""
    from aioca import CANothing

    ioc = _dg645()
    ioc.refuse[P + "TriggerSource"] = CANothing(P + "TriggerSource", 160)  # ECA_PUTFAIL
    with pytest.raises(NativeTriggerWriteError, match="nothing was written") as info:
        asyncio.run(
            _put("trigger_source", ioc).put("Single shot external rising edges")
        )
    assert info.value.written is False
    ioc.refuse[P + "TriggerSource"] = TimeoutError("put timed out")
    with pytest.raises(NativeTriggerWriteError, match="not known") as info:
        asyncio.run(_put("trigger_source", ioc).put("Line"))
    assert info.value.written is None


def test_a_disconnect_after_the_single_shot_is_sent_is_unknown_never_unwritten() -> (
    None
):
    """CA promises nothing after a circuit disconnect: the shot may have fired."""
    from aioca import CANothing

    ioc = _dg645()
    fired: list[int] = []

    async def caput(pv: str, value: Any, timeout: float) -> None:
        fired.append(value)  # the IOC executed *TRG ...
        raise CANothing(pv, 192)  # ... then the circuit dropped (ECA_DISCONN)

    ioc.caput = caput  # type: ignore[method-assign]
    with pytest.raises(NativeTriggerWriteError, match="not known") as info:
        asyncio.run(_put("single_shot", ioc).put("1"))
    assert fired == [1] and info.value.written is None
    # a command refused for access, and only that, wrote nothing
    ioc2 = _dg645()
    from epicscorelibs.ca.cadef import CAException, ca_array_put_callback

    # as real aioca raises it: the CA call's own status, before anything is sent
    ioc2.refuse[P + "SingleShot"] = CAException(
        376, ca_array_put_callback
    )  # ECA_NOWTACCESS
    with pytest.raises(NativeTriggerWriteError, match="nothing was written") as info:
        asyncio.run(_put("single_shot", ioc2).put("1"))
    assert info.value.written is False
    ioc2.refuse[P + "SingleShot"] = CANothing(
        P + "SingleShot", 160
    )  # PUTFAIL on a command
    with pytest.raises(NativeTriggerWriteError, match="not known") as info:
        asyncio.run(_put("single_shot", ioc2).put("1"))
    assert info.value.written is None


def test_the_single_shot_is_confirmed_on_the_instruments_error() -> None:
    ioc = _dg645()
    asyncio.run(_put("single_shot", ioc).put("1"))
    assert ioc.puts == [(P + "SingleShot", 1)]
    # *TRG on a source that is not single shot: the DG645's error 15, Not Allowed
    ioc.effects[P + "SingleShot"] = lambda io, v: io.values.__setitem__(P + "Error_RBV", 15)  # fmt: skip
    with pytest.raises(NativeTriggerWriteError, match="error 15") as info:
        asyncio.run(_put("single_shot", ioc).put("1"))
    assert info.value.written is True


def test_an_invalid_setpoint_after_the_put_is_a_refusal() -> None:
    ioc = _dg645()
    ioc.effects[P + "SingleShot"] = lambda io, v: io.severity.__setitem__(P + "SingleShot", 3)  # fmt: skip
    with pytest.raises(NativeTriggerWriteError, match="went INVALID"):
        asyncio.run(_put("single_shot", ioc).put("1"))


# ------------------------------------------------------------ the number: NativeSetpoint's set
def test_a_number_is_confirmed_within_the_iocs_tolerance(RE: RunEngine) -> None:
    ioc = _dg645()
    sc = _box(ioc)
    _prime(RE, sc, ioc)
    RE(mv(sc, "ARMED"))
    assert ioc.log == [
        (P + "AB:Amplitude", 4.0),
        (P + "TriggerSource", "SS ext rise edge"),
    ]


def test_a_number_past_the_drive_limit_is_refused_before_the_put(RE: RunEngine) -> None:
    """The native ``ao`` would clamp and write: refused first, as every native set is."""
    ioc = _dg645()
    profile = _profile({"ARMED": [_w("ab_amplitude", "6.0")]})
    sc = _box(ioc, profile)
    _prime(RE, sc, ioc)
    with pytest.raises(FailedStatus) as info:
        RE(mv(sc, "ARMED"))
    cause = info.value.__cause__ or info.value.args[0].exception()
    assert isinstance(cause, GeecsSetpointRefusedError) and not cause.written
    assert "drive limits" in str(cause) and ioc.log == []


@pytest.mark.parametrize("tolerance", [0.0, -1.0])
def test_no_tolerance_refuses_the_number_before_the_put(
    RE: RunEngine, tolerance
) -> None:
    ioc = _dg645()
    sc = _box(ioc, _profile({"ARMED": [_w("ab_amplitude", "4.0")]}))
    _prime(RE, sc, ioc, tolerance=tolerance)
    with pytest.raises(FailedStatus) as info:
        RE(mv(sc, "ARMED"))
    cause = info.value.__cause__ or info.value.args[0].exception()
    assert isinstance(cause, GeecsNoSetToleranceError) and ioc.log == []


def test_a_number_whose_readback_is_already_invalid_is_refused_before_the_put(
    RE: RunEngine,
) -> None:
    ioc = _dg645()
    sc = _box(ioc, _profile({"ARMED": [_w("ab_amplitude", "4.0")]}))
    amplitude = _prime(RE, sc, ioc)
    set_mock_value(amplitude.readback_severity, "INVALID")
    with pytest.raises(FailedStatus):
        RE(mv(sc, "ARMED"))
    assert ioc.log == []


# ------------------------------------------------------------ the controller
def test_the_box_drives_a_native_device_in_declared_order(RE: RunEngine) -> None:
    ioc = _dg645()
    sc = _box(ioc)
    _prime(RE, sc, ioc)
    RE(mv(sc, "ARMED"))
    RE(mv(sc, "SINGLESHOT"))
    assert ioc.log == [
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


def test_a_refused_native_fire_raises_and_is_not_refired(RE: RunEngine) -> None:
    ioc = _dg645()
    ioc.effects[P + "SingleShot"] = lambda io, v: io.values.__setitem__(P + "Error_RBV", 15)  # fmt: skip
    sc = _box(ioc)
    _prime(RE, sc, ioc)
    with pytest.raises(FailedStatus):
        RE(mv(sc, "SINGLESHOT"))
    assert ioc.puts == [(P + "SingleShot", 1)]


def test_pause_from_scan_drives_the_native_box_off_and_resume_restores(
    RE: RunEngine,
) -> None:
    ioc = _dg645()
    sc = _box(ioc)
    _prime(RE, sc, ioc)
    RE(mv(sc, "SCAN"))
    ioc.log.clear()

    async def pause_resume() -> None:
        await sc.pause()
        await sc.resume()

    _run(RE, pause_resume)
    assert ioc.log == [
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


# ------------------------------------------------------------ loading and the preflight
class Resolver:
    """A configs repo with the box in its registry and panel file."""

    def __init__(self, profiles: dict[str, TriggerProfile] | None = None) -> None:
        self.profiles = profiles or {}

    def list_trigger_profiles(self):
        return list(self.profiles)

    def resolve_trigger_profile(self, name):
        return self.profiles[name]

    def resolve_native_devices(self):
        return NATIVE

    def resolve_panel_devices(self):
        return PANEL

    def resolve_experiment_defaults(self):
        return None


LABVIEW_NAMES = _profile(
    {"ARMED": [_w("Trigger.Source", "Single shot external rising edges")]}, name="Stale"
)


def test_profiles_from_a_resolver_resolve_native_writes() -> None:
    resolver = Resolver({"Native": NATIVE_PROFILE, "Stale": LABVIEW_NAMES})
    profiles = registry.TriggerProfiles.from_resolver(resolver, experiment="TestExp")
    # the one still naming the LabVIEW variable is skipped loudly, the other loads
    assert profiles.names == ["Native"]
    assert list(profiles.resolve("Native").native_liveness) == ["U_Box"]


def test_profiles_load_with_no_configs_root_for_the_panel_file() -> None:
    """A resolver with no configs root raises RuntimeError on the panel read: logged, never fatal."""

    class NoRoot(Resolver):
        def resolve_panel_devices(self):
            raise RuntimeError("no scanner config root")

    profiles = registry.TriggerProfiles.from_resolver(
        NoRoot({"Native": NATIVE_PROFILE, "Gateway": LABVIEW_NAMES}),
        experiment="TestExp",
    )
    assert profiles.names == []  # both name U_Box, a native device: skipped, not raised


def test_the_dry_run_refuses_what_the_worker_would_drop(monkeypatch) -> None:
    """The configurator's dry run runs the worker's native resolution, so a saved draft loads."""
    from geecs_bluesky.qs_client import run_trigger_profile_preflight, submit_preflight

    probed: list[list[str]] = []
    monkeypatch.setattr(
        submit_preflight,
        "_liveness_fail_open",
        lambda report, devices, experiment, **_: probed.append(devices),
    )
    report = run_trigger_profile_preflight(
        LABVIEW_NAMES.model_dump(mode="json"), "TestExp", resolver=Resolver()
    )
    assert report.refusal and "not one of the family's roles" in report.refusal
    assert probed == []
    report = run_trigger_profile_preflight(
        NATIVE_PROFILE.model_dump(mode="json"), "TestExp", resolver=Resolver()
    )
    assert (
        report.refusal is None and probed == []
    )  # every device native: no gateway probe
    assert [(o.check, o.result.value) for o in report.outcomes] == [
        ("validate", "passed"),
        ("gateway_liveness", "skipped"),
    ]


def test_what_a_profile_may_write_is_what_the_worker_resolves() -> None:
    from geecs_bluesky.qs_client import native_profile_writes

    writes = native_profile_writes("U_Box", "TestExp", NATIVE, PANEL)
    assert (writes["trigger_source"], writes["ab_amplitude"], writes["single_shot"]) == ("enum", "numeric", "command")  # fmt: skip
    # writable, but with no set tolerance to confirm it by; read only; omitted
    assert not {"trigger_rate", "error", "a_amplitude"} & set(writes)
    # a motor, and a device not in the registry
    assert native_profile_writes("U_Axes", "TestExp", NATIVE, PANEL) == {}
    assert native_profile_writes("U_Other", "TestExp", NATIVE, PANEL) == {}


def test_the_native_refusal_is_fail_open_on_an_unreadable_registry() -> None:
    from geecs_bluesky.qs_client.submit_preflight import native_profile_refusal

    class Broken(Resolver):
        def resolve_native_devices(self):
            raise OSError("share down")

    assert native_profile_refusal(LABVIEW_NAMES, "TestExp", Broken()) is None
    assert "Trigger.Source" in (native_profile_refusal(LABVIEW_NAMES, "TestExp", Resolver()) or "")  # fmt: skip


def test_the_client_preflight_probes_no_gateway_pv_for_a_native_box() -> None:
    from geecs_bluesky.qs_client import submit_preflight

    assert submit_preflight._gateway_box(["U_Box", "DG"], Resolver()) == ["DG"]

    class Broken:
        def resolve_native_devices(self):
            raise OSError("share down")

    assert submit_preflight._gateway_box(["U_Box"], Broken()) == ["U_Box"]
