"""The one device list: its two sources, the names a setup stores, what may be written, and the live read."""

from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from geecs_schemas import (
    NativeDevices,
    OperatorPolicy,
    PanelDevices,
    Setup,
    load_families,
    set_role,
    role_places,
    setup_hazards,
    step_role,
    writable_roles,
)
from geecs_schemas.screens import device_roles

from geecs_core.db.variable_types import effective_vartype

from geecs_scanner.service.device_list import DeviceList, _metadata
from geecs_scanner.service.native_axes import native_axes
from geecs_scanner.service.native_readback import NativeReadbacks, NoReadback

_NATIVE = {
    "U_S1H": {"kind": "setpoint_device", "settables": {"current": {}}},
    "U_Velmex": {"kind": "epics_motor", "axes": ["m1", "m2"]},
    "UC_Cam": {"kind": "aravis_camera", "trigger_source": "software"},
}
_PANEL = {
    "U_S1H": {"family": "easydriver", "aliases": {"current": "S1H"}},
    "U_Velmex": {
        "family": "motor_record",
        "description": "Jet stage.",
        "aliases": {"m1": "Jet_Z (mm)"},
        "labels": {"velo": "speed"},
        "allow": ["move", "stop"],
    },
    "Loop": {"family": "loop_contract", "axes": ["x", "y"], "aliases": {"x": "Aim"}},
}


def _row(name: str, vartype: str = "numeric", *, settable: bool = True, **meta) -> dict:
    return {"name": name, "variabletype": vartype, "settable": settable, "choices": None, **meta}  # fmt: skip


_ROWS = {
    "U_PLC": [
        _row("DO.Ch1", "choice", choices="off,on"),
        _row("Mode", "choice", choices=",".join(f"m{i}" for i in range(17))),
        _row("Path", "path"),
        _row("LastFile", "path", settable=False),
        _row("Trace", "1darray"),
        _row("Pressure", settable=False, units="torr", min=0, max=9),
        _row("Unserved", settable=False),
        _row("Gain", units="V", alias="The gain", min=-1, max=1),
        _row("Offset", min=0, max=0),
    ]
}


class _Files:
    """The resolver: each document, or an exception to raise for it."""

    def __init__(
        self, native: Any = None, panel: Any = None, policy: Any = None
    ) -> None:
        self.native, self.panel, self.policy = native or {}, panel or {}, policy or {}

    @staticmethod
    def _answer(model: Any, document: Any) -> Any:
        if isinstance(document, Exception):
            raise document
        return model.model_validate(document)

    def resolve_native_devices(self) -> NativeDevices:
        broken = isinstance(self.native, Exception)
        return self._answer(
            NativeDevices, self.native if broken else {"devices": self.native}
        )

    def resolve_panel_devices(self) -> PanelDevices:
        broken = isinstance(self.panel, Exception)
        return self._answer(
            PanelDevices, self.panel if broken else {"devices": self.panel}
        )

    def resolve_operator_policy(self) -> OperatorPolicy:
        return self._answer(OperatorPolicy, self.policy)


class _Db:
    def __init__(self, rows: dict | None = None) -> None:
        self.rows, self.calls = rows or {}, []
        self.error: Exception | None = None
        self.types_error: Exception | None = None

    def get_experiment_device_variables(self, experiment: str) -> dict:
        self.calls.append("rows")
        if self.error:
            raise self.error
        return self.rows

    def get_subscribed_variables(self, experiment: str) -> dict:
        self.calls.append("get")
        if self.types_error:
            raise self.types_error
        return {"U_PLC": ["Pressure", "LastFile"]}

    def get_experiment_device_types(self, experiment: str) -> dict:
        return {device: "PLC" for device in self.rows}


class _Ca:
    """Answers the PVs in *answers*; ``None`` for the rest."""

    def __init__(self, **answers: Any) -> None:
        self.answers, self.asked = answers, []

    def __call__(self, pvs: Any) -> list:
        self.asked.append(list(pvs))
        return [self.answers.get(pv) for pv in pvs]


class _Reading(float):
    severity = status = 0
    units, lower_ctrl_limit, upper_ctrl_limit = "", 0.0, 0.0


def _reading(value: float = 1.0, **meta: Any) -> _Reading:
    out = _Reading(value)
    out.__dict__.update(meta)
    return out


def _list(files: Any = None, db: Any = None, ca: Any = None) -> DeviceList:
    db = db or _Db()
    return DeviceList("Exp", files or _Files(), db=db, read_ctrl=ca or _Ca())  # fmt: skip


def _native(ca: Any = None, policy: Any = None) -> DeviceList:
    return _list(_Files(_NATIVE, _PANEL, policy), ca=ca)


def _read_pv(readbacks: NativeReadbacks, device: str, name: str) -> str | None:
    """The PV the readback route reads; ``None`` where it refuses."""
    try:
        return asyncio.run(readbacks.pv(device, name))
    except NoReadback:
        return None


def _by_name(source: DeviceList) -> dict:
    return {d.name: (d, {v.name: v for v in d.variables}) for d in source.devices().devices}  # fmt: skip


def test_native_devices_alone() -> None:
    out = _native().devices()
    assert [d.name for d in out.devices] == ["Loop", "U_S1H", "U_Velmex", "UC_Cam"]
    assert {d.source for d in out.devices} == {"native"} and out.detail == ""
    by_name = _by_name(_native())
    device, variables = by_name["U_Velmex"]
    assert (device.family, device.description) == ("motor_record", "Jet stage.")
    assert variables["m1.velo"].label == "speed"  # the device's own label
    assert variables["m1.rbv"].label == load_families()["motor_record"].role("rbv").label  # fmt: skip
    exposure = by_name["UC_Cam"][1]["exposure"]
    assert (exposure.kind, exposure.min, exposure.max) == ("number", 0, 60)
    assert exposure.readback_pv == "exp:uc_cam:cam1:AcquireTime_RBV"
    assert exposure.setpoint_pv == "exp:uc_cam:cam1:AcquireTime"


def test_db_devices_alone() -> None:
    ((device, variables),) = _by_name(_list(db=_Db(_ROWS))).values()
    assert (device.name, device.source, device.family) == ("U_PLC", "gateway", "PLC")
    # an array, a read-only long text and a variable the gateway does not serve are left out
    assert list(variables) == ["DO.Ch1", "Mode", "Path", "Pressure", "Gain", "Offset", "connected"]  # fmt: skip
    path, state = variables["Path"], variables["connected"]
    assert (path.kind, path.writable, path.setpoint_pv) == ("text", True, "exp:u_plc:path:SP")  # fmt: skip
    assert (state.kind, state.options) == ("choice", ["Disconnected", "Connected"])
    assert (state.writable, state.readback_pv) == (False, "exp:u_plc:connected")
    shutter, gain = variables["DO.Ch1"], variables["Gain"]
    assert (shutter.kind, shutter.options) == ("choice", ["off", "on"])
    # over 16 states: served as text, and still takes the DB's words alone
    assert (variables["Mode"].kind, variables["Mode"].options) == ("text", [f"m{i}" for i in range(17)])  # fmt: skip
    assert path.options == []
    assert (gain.alias, gain.units, gain.min, gain.max) == ("The gain", "V", -1, 1)
    assert (gain.readback_pv, gain.setpoint_pv) == ("exp:u_plc:gain", "exp:u_plc:gain:SP")  # fmt: skip
    assert (variables["Offset"].min, variables["Offset"].max) == (None, None)
    pressure = variables["Pressure"]
    assert not pressure.writable and pressure.setpoint_pv is None


def test_a_db_row_named_connected_is_listed_once() -> None:
    db = _Db({"U_PLC": [_row("connected", "choice", choices="no,yes")]})
    ((device, _),) = _by_name(_list(db=db)).values()
    assert [v.name for v in device.variables] == ["connected"]


def test_the_canonical_spelling_and_the_others_of_an_axis() -> None:
    by_name = _by_name(_native())
    m1 = by_name["U_Velmex"][1]["m1"]
    assert (m1.spellings, m1.axis, m1.role) == (["m1.val"], "m1", "val")
    assert (m1.alias, m1.writable) == ("Jet_Z (mm)", True)
    assert (m1.readback_pv, m1.setpoint_pv) == ("exp:u_velmex:m1.RBV", "exp:u_velmex:m1.VAL")  # fmt: skip
    assert "m1.val" not in by_name["U_Velmex"][1]  # listed once
    loop = by_name["Loop"][1]
    assert (loop["x"].role, loop["x"].alias) == ("setpoint", "Aim")
    assert loop["mode"].axis is None and "x.mode" not in loop  # the device's own
    supply = by_name["U_S1H"][1]
    assert supply["current_sp"].alias == "S1H" and supply["current"].alias == ""


def test_an_open_loop_settables_alias_is_its_roles() -> None:
    daq = {"kind": "setpoint_device", "template": "niusb_621x", "settables": {"Ao2": {"confirm": "none", "settle": 1.0}}}  # fmt: skip
    panel = {"DAQ": {"family": "niusb_621x", "aliases": {"Ao2": "Jet"}}}
    variables = _by_name(_list(_Files({"DAQ": daq}, panel)))["DAQ"][1]
    assert [v.name for v in variables.values() if v.alias == "Jet"] == ["ao2"]


def test_a_request_reads_back_at_the_role_that_says_what_the_device_did() -> None:
    supply = _by_name(_native())["U_S1H"][1]
    output = supply["output_sp"]
    assert output.readback_pv == "exp:u_s1h:enable_output"
    assert output.setpoint_pv == "exp:u_s1h:enable_output:SP"
    assert (output.kind, output.integer, output.min, output.max) == ("number", True, 0, 1)  # fmt: skip
    assert output.hazard and not supply["current_sp"].hazard


def test_a_press_is_listed_as_written_only() -> None:
    reset = _by_name(_native())["U_S1H"][1]["reset"]
    assert reset.writable and reset.readback_pv is None and reset.setpoint_pv
    assert (reset.kind, reset.min, reset.max) == ("number", 0, 1)


@pytest.mark.parametrize("family", sorted(load_families()))
def test_every_writable_of_one_value_is_listed(family: str) -> None:
    """What the device module writes is in the list, on every axis, read or not."""
    per_axis = load_families()[family].per_axis
    row = {"family": family, **({"axes": ["x", "y"]} if per_axis else {})}
    files = _Files(panel={"D": row})
    panel = files.resolve_panel_devices()
    template, roles, axes = device_roles("D", load_families(), panel, NativeDevices())
    allowed = writable_roles(template, panel.devices["D"])
    ((_, variables),) = _by_name(_list(files)).values()
    assert {(v.role, v.axis) for v in variables.values() if v.writable} == {
        (role.name, axis)
        for axis, role in role_places(list(roles.values()), axes)
        if role.name in allowed and role.type not in ("array", "image")
    }


def test_an_axis_matches_exactly_and_a_role_ignoring_case() -> None:
    files = _Files(_NATIVE, _PANEL)
    _, roles, axes = device_roles("U_Velmex", load_families(), files.resolve_panel_devices(), files.resolve_native_devices())  # fmt: skip
    listed = list(roles.values())
    assert step_role("M1", axes=axes, roles=listed)[0] is None
    assert step_role("m1.VELO", axes=axes, roles=listed) == (roles["velo"], "m1")


def test_what_a_write_may_name_is_the_modules_rule() -> None:
    """Read-only roles are listed for a check; an action the device does not allow is not writable."""
    motor = _by_name(_native())["U_Velmex"][1]
    assert motor["m1"].writable
    assert not motor["m1.rbv"].writable and motor["m1.rbv"].setpoint_pv is None
    assert not motor["m1.velo"].writable  # the family's, not in this device's allow


def test_a_settables_readback_names_the_variable_a_set_on_it_writes() -> None:
    by_name = _by_name(_native())
    supply = by_name["U_S1H"][1]
    assert supply["current"].set_as == "current_sp" and not supply["current"].writable
    assert supply["output"].set_as is None and supply["current_sp"].set_as is None
    assert by_name["U_Velmex"][1]["m1.rbv"].set_as is None
    withheld = {"U_S1H": {"family": "easydriver", "allow": ["output"]}}
    supply = _by_name(_list(_Files(_NATIVE, withheld)))["U_S1H"][1]
    assert not supply["current_sp"].writable and supply["current"].set_as is None


def test_a_set_by_the_readbacks_name_is_a_hazard_on_either_name() -> None:
    for role in ("current", "current_sp"):
        policy = {"hazards": [{"devices": ["U_S1H"], "roles": [role]}]}
        assert _by_name(_native(policy=policy))["U_S1H"][1]["current"].hazard
    assert not _by_name(_native())["U_S1H"][1]["current"].hazard


def test_arrays_long_text_and_images_are_left_out() -> None:
    camera = _by_name(_native())["UC_Cam"][1]
    assert not {"image", "raw_frame"} & set(camera)
    scope = _by_name(_list(_Files(panel={"S": {"family": "scope_contract"}})))["S"][1]
    assert not {"data", "last_error"} & set(scope) and "manufacturer" in scope


@pytest.mark.parametrize("family", sorted(load_families()))
def test_every_name_means_the_same_to_the_module_and_the_readback(family: str) -> None:
    """Each writable's names give one role and axis by ``step_role``, and its readback PV is the readback route's."""
    axes = {"axes": ["x", "y"]} if load_families()[family].per_axis else {}
    files = _Files(panel={"D": {"family": family, **axes}})
    readbacks = NativeReadbacks(files, "Exp")
    _, roles, places = device_roles("D", load_families(), files.resolve_panel_devices(), NativeDevices())  # fmt: skip
    ((_, variables),) = _by_name(_list(files)).values()
    for v in variables.values():
        assert v.writable <= roles[v.role].writable
        setter = set_role(roles[v.role], v.axis, list(roles.values()))
        assert v.set_as == (None if setter.name == v.role else setter.name)
        for name in [v.name, *v.spellings]:
            role, axis = step_role(name, axes=places, roles=list(roles.values()))
            assert (role.name, axis) == (v.role, v.axis)
            assert _read_pv(readbacks, "D", name) == v.readback_pv


def test_registry_devices_read_back_as_the_readback_route_says() -> None:
    files = _Files(_NATIVE, _PANEL)
    readbacks = NativeReadbacks(files, "Exp")
    for device in _list(files).devices().devices:
        for v in device.variables:
            for name in [v.name, *v.spellings]:
                assert _read_pv(readbacks, device.name, name) == v.readback_pv


def test_the_hazards_are_the_ones_a_setup_asks_about() -> None:
    policy = {"hazards": [{"families": ["PLC"], "roles": ["do_ch1"]}, {"devices": ["U_Velmex"], "roles": ["val"]}]}  # fmt: skip
    files, db = _Files(_NATIVE, _PANEL, policy), _Db(_ROWS)
    by_name = _by_name(_list(files, db))
    assert by_name["U_PLC"][1]["DO.Ch1"].hazard and by_name["U_Velmex"][1]["m2"].hazard
    for name, (_, variables) in by_name.items():
        for v in variables.values():
            if not v.writable or v.name not in ("DO.Ch1", "Gain", "m1", "output_sp", "current_sp"):  # fmt: skip
                continue
            step = {"do": "set", "device": name, "variable": v.name, "value": 1}
            setup = Setup.model_validate({"name": "s", "steps": [step]})
            asked = setup_hazards(
                [(setup.steps[0], None)],
                policy=OperatorPolicy.model_validate(policy),
                families=load_families(),
                native=files.resolve_native_devices(),
                panels=files.resolve_panel_devices(),
                db_families={"U_PLC": "PLC"},
            )
            assert bool(asked) == v.hazard, (name, v.name)


def test_an_unknown_family_is_a_hazard_wherever_the_policy_names_the_role() -> None:
    db = _Db(_ROWS)
    db.types_error = RuntimeError("gone")
    policy = {"hazards": [{"families": ["PLC"], "roles": ["DO.Ch1"]}]}
    source = _list(_Files(policy=policy), db)
    ((device, variables),) = _by_name(source).values()
    assert variables["DO.Ch1"].hazard and not variables["Gain"].hazard
    # without the get-list the settables stand, and the detail says what is missing
    assert device.family == "" and "Pressure" not in variables
    assert "read-only variables are missing" in source.devices().detail


def test_native_wins_a_device_in_both() -> None:
    db = _Db({**_ROWS, "u_s1h": [_row("Current")]})
    out = _list(_Files(_NATIVE), db).devices()
    assert [(d.name, d.source) for d in out.devices] == [
        ("U_PLC", "gateway"),
        ("U_S1H", "native"),
        ("U_Velmex", "native"),
        ("UC_Cam", "native"),
    ]
    assert "taken as native: u_s1h" in out.detail


def test_a_dead_db_leaves_the_native_devices() -> None:
    db = _Db(_ROWS)
    db.error = RuntimeError("2003: can't connect")
    out = _list(_Files(_NATIVE), db).devices()
    assert len(out.devices) == 3 and "GEECS DB: 2003" in out.detail
    assert db.calls == ["rows"]  # one connect timeout, not two


def test_unreadable_files_leave_the_db_devices() -> None:
    error = ValueError("not mounted")
    out = _list(_Files(error, error, error), _Db(_ROWS)).devices()
    assert [d.name for d in out.devices] == ["U_PLC"]
    for what in ("native device registry", "panel devices", "operator policy"):
        assert f"{what}: not mounted" in out.detail
    assert not out.complete


@pytest.mark.parametrize("source", ["native", "panel", "policy", "rows", "types"])
def test_the_list_is_complete_once_each_source_was_read(source: str) -> None:
    """A source never read says so; its last good copy counts as read."""
    files, db = _Files(_NATIVE, _PANEL), _Db(_ROWS)
    kept = _list(files, db)
    assert kept.devices().complete
    if source in ("rows", "types"):
        setattr(db, {"rows": "error", "types": "types_error"}[source], OSError("gone"))
    else:
        setattr(files, source, OSError("gone"))
    kept.forget()
    for source_list, complete in ((kept, True), (_list(files, db), False)):
        out = source_list.devices()
        assert out.complete is complete and "gone" in out.detail


def test_a_policy_never_read_makes_every_write_a_hazard() -> None:
    files = _Files(_NATIVE, _PANEL, OSError("gone"))
    source = _list(files, _Db(_ROWS))
    for device in source.devices().devices:
        for v in device.variables:
            assert v.hazard == (v.writable or v.set_as is not None), v.name
    files.policy = {}
    assert not _by_name(source)["U_PLC"][1]["Gain"].hazard
    files.policy = OSError("gone")  # the last good copy judges
    assert not _by_name(source)["U_PLC"][1]["Gain"].hazard


def test_a_file_that_stops_reading_keeps_its_last_good_copy() -> None:
    files = _Files(_NATIVE, _PANEL)
    source = _list(files)
    before = source.devices()
    files.native = files.panel = OSError("share blip")
    after = source.devices()
    assert after.devices == before.devices and "last good copy" in after.detail
    files.native, files.panel = {}, {}  # read again: really empty
    assert source.devices().devices == []


def test_a_device_whose_files_disagree_costs_itself_alone() -> None:
    panel = {**_PANEL, "U_S1H": {"family": "fastps"}}
    out = _list(_Files(_NATIVE, panel)).devices()
    assert "U_S1H" not in [d.name for d in out.devices] and len(out.devices) == 3
    assert "U_S1H is a easydriver in the registry" in out.detail
    assert out.left_out == ["U_S1H"] and out.complete


def test_live_metadata_is_one_batch_of_what_the_files_leave_out() -> None:
    ca = _Ca(
        **{
            "exp:u_velmex:m1.VAL": _reading(units="mm", lower_ctrl_limit=0.0, upper_ctrl_limit=150.0),
            "exp:loop:Mode": _reading(enums=["Off", "Hold", "On"]),
        }
    )  # fmt: skip
    by_name = _by_name(_native(ca))
    m1, m2 = (by_name["U_Velmex"][1][n] for n in ("m1", "m2"))
    assert (m1.units, m1.min, m1.max) == ("mm", 0.0, 150.0)
    assert (m2.units, m2.min, m2.max) == ("", None, None)  # silent: its own fields
    assert by_name["Loop"][1]["mode"].options == ["Off", "Hold", "On"]
    (asked,) = ca.asked
    assert len(asked) == len(set(asked))
    # what the family gives and a read-only choice cost no read
    for known in ("exp:uc_cam:cam1:AcquireTime", "exp:uc_cam:cam1:PixelFormat_RBV"):
        assert known not in asked


def test_a_bit_says_what_a_check_reads_of_it() -> None:
    """Its record's words, none for a plain number, null for no answer; a set takes 0 or 1 all the same."""
    ca = _Ca(
        **{
            "exp:u_s1h:enable_output": _reading(enums=["off", "on"]),
            "exp:u_s1h:enable_output:SP": _reading(enums=["Disable", "Enable"]),
            "exp:u_velmex:m1.DMOV": _reading(),
        }
    )
    by_name = _by_name(_native(ca))
    supply, motor = by_name["U_S1H"][1], by_name["U_Velmex"][1]
    # each by its own record, as a check compares it: a request too
    words = {"output": ["off", "on"], "output_sp": ["Disable", "Enable"]}
    for name, said in words.items():
        out = supply[name]
        assert out.reads == said and out.options == []
        assert (out.kind, out.integer, out.min, out.max) == ("number", True, 0, 1)
    assert (motor["m1.dmov"].reads, motor["m2.dmov"].reads) == ([], None)
    # nothing else is asked for its words
    assert supply["current"].reads == [] and supply["reset"].reads == []


def test_connected_is_true_false_or_not_known() -> None:
    off = {"severity": 3, "status": 9}
    ca = _Ca(
        **{
            "exp:u_s1h:current": _reading(0.0, **off),  # held, INVALID
            "exp:uc_cam:cam1:DetectorState_RBV": _reading(0.0),  # state 0 is Idle
            "exp:u_plc:connected": _reading(0.0, severity=2, status=9),
            "exp:daq:Connected": _reading(0.0),  # the family's own connection role
        }
    )
    panel = {**_PANEL, "DAQ": {"family": "niusb_621x"}}
    out = _list(_Files(_NATIVE, panel), _Db(_ROWS), ca).devices()
    assert {d.name: d.connected for d in out.devices} == {
        "U_S1H": False,
        "UC_Cam": True,
        "U_PLC": False,
        "DAQ": False,
        "U_Velmex": None,
        "Loop": None,
    }


def test_a_record_never_processed_says_nothing_of_the_connection() -> None:
    undefined = _reading(0.0, severity=3, status=17)
    pvs = ("exp:u_s1h:current", "exp:daq:Connected", "exp:u_plc:connected")
    panel = {**_PANEL, "DAQ": {"family": "niusb_621x"}}
    ca = _Ca(**dict.fromkeys(pvs, undefined))
    out = _list(_Files(_NATIVE, panel), _Db(_ROWS), ca).devices()
    states = {d.name: d.connected for d in out.devices}
    assert (states["U_S1H"], states["DAQ"], states["U_PLC"]) == (None, None, None)


def test_the_db_is_read_once_until_a_reopen(service) -> None:
    db = _Db(_ROWS)
    source = service._device_list = _list(db=db)
    source.devices(scannable=True)
    source.devices()
    assert db.calls == ["rows", "get"]
    service._forget_device_lists()  # an environment reopen
    source.devices()
    assert db.calls == ["rows", "get"] * 2


def test_the_demo_route_lists_each_kind(client) -> None:
    r = client.get("/api/device-list")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    out = r.json()
    devices = {d["name"]: d for d in out["devices"]}
    names = {d: {v["name"]: v for v in devices[d]["variables"]} for d in devices}
    assert out["detail"] == "" and out["complete"] is True
    axis, jet = names["U_Stage"]["m1"], names["U_HP_Daq"]
    assert (axis["alias"], axis["spellings"]) == ("Jet_Z (mm)", ["m1.val"])
    assert (jet["Jet pressure"]["min"], jet["Jet pressure"]["max"]) == (0, 100)
    assert names["U_148_PLC"]["shutter1"]["options"] == ["off", "on"]
    assert jet["Gas"]["kind"] == "text" and not jet["Gauge"]["writable"]
    assert devices["U_S2H"]["connected"] is False and devices["U_S1H"]["connected"]
    # the older route of the manager's bare names is as it was
    assert all(isinstance(name, str) for name in client.get("/api/devices").json())


def test_a_trigger_profile_may_write_what_the_worker_can() -> None:
    by_name = _by_name(_native())
    supply = {name: v.trigger for name, v in by_name["U_S1H"][1].items() if v.trigger}
    # a bit by its state's name, whatever a setup's set gives
    assert supply == {"current_sp": "number", "output_sp": "word", "reset": "command"}
    # no camera, no motor, and no device of the panel file alone, which the worker takes for a LabVIEW one
    for device in ("UC_Cam", "U_Velmex", "Loop"):
        variables = by_name[device][1].values()
        assert any(v.writable for v in variables), device
        assert not any(v.trigger for v in variables), device
    ((_, plc),) = _by_name(_list(db=_Db(_ROWS))).values()
    assert {name: v.trigger for name, v in plc.items()} == {"DO.Ch1": "word", "Mode": "word", "Path": "word", "Pressure": None, "Gain": "number", "Offset": "number", "connected": None}  # fmt: skip


def test_what_this_device_does_not_let_be_written_no_profile_is_offered() -> None:
    withheld = {"U_S1H": {"family": "easydriver", "allow": ["output"]}}
    supply = _by_name(_list(_Files(_NATIVE, withheld)))["U_S1H"][1]
    assert not supply["current_sp"].writable and supply["current_sp"].trigger is None
    assert supply["output_sp"].trigger == "word"


def test_a_device_not_in_the_registry_yet_is_written_through_the_gateway() -> None:
    db = _Db({"u_new": [_row("Current")], "U_S1H": [_row("Current")]})
    panel = {**_PANEL, "U_New": {"family": "easydriver"}}
    by_name = _by_name(_list(_Files(_NATIVE, panel), db))
    # the panel file and the DB; the registry too; the panel file alone
    assert [by_name[d][0].trigger_by_gateway for d in ("U_New", "U_S1H", "Loop")] == [True, False, False]  # fmt: skip
    # a registry never read proves nothing of what is not in it; its last good copy does
    unread = _list(_Files(OSError("gone"), panel), db).devices()
    assert not unread.complete and not any(d.trigger_by_gateway for d in unread.devices)
    files = _Files(_NATIVE, panel)
    kept = _list(files, db)
    kept.devices()
    files.native = OSError("gone")
    assert _by_name(kept)["U_New"][0].trigger_by_gateway
    # a setup's view of it stays the IOC's
    assert by_name["U_New"][0].source == "native" and by_name["U_New"][1]["current_sp"].writable  # fmt: skip


def test_a_reading_without_metadata_is_no_error() -> None:
    ca = _Ca(**{"exp:u_velmex:m1.VAL": SimpleNamespace(), "exp:loop:Mode": _reading()})
    by_name = _by_name(_native(ca))
    assert by_name["U_Velmex"][1]["m1"].min is None
    assert by_name["Loop"][1]["mode"].options == []


class _Connecting(_Ca):
    """A fresh CA client: each read connects *each* more PVs; *dead* ones never do."""

    def __init__(self, each: int, dead: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.each, self.dead = each, dead

    def __call__(self, pvs: Any) -> list:
        new = [pv for pv in pvs if pv not in self.answers and pv not in self.dead]
        self.answers.update({pv: _reading() for pv in new[: self.each]})
        return super().__call__(pvs)


def test_warming_reads_until_nothing_new_answers(caplog) -> None:
    caplog.set_level(logging.INFO)
    ca = _Connecting(20, dead=("exp:u_s1h:current",))
    _native(ca).warm(pause=pytest.fail)
    asked = len(ca.asked[0])
    assert len(ca.answers) == asked - 1  # all that ever will
    assert len(ca.asked) == -(-(asked - 1) // 20) + 1  # one more, that brought nothing
    (line,) = [r.getMessage() for r in caplog.records]
    assert f"1 of {asked} PVs did not answer" in line and "incomplete" not in line
    whole = _Connecting(1000)
    _native(whole).warm(pause=pytest.fail)
    assert len(whole.asked) == 1
    slow = _Connecting(1)
    _native(slow).warm(pause=pytest.fail)
    assert len(slow.asked) == 10


def test_a_read_that_fails_whole_does_not_end_the_warming() -> None:
    ca, waits, reads = _Connecting(1000), [], []

    def read(pvs: Any) -> list:
        reads.append(len(pvs))
        return [None] * len(pvs) if len(reads) <= 2 else ca(pvs)

    _native(read).warm(pause=waits.append)
    assert len(reads) == 3 and waits == [5.0] * 2 and ca.answers


def test_warming_waits_for_a_source_that_is_down_at_start(caplog) -> None:
    caplog.set_level(logging.INFO)
    db, ca, waits = _Db(_ROWS), _Connecting(1000), []
    db.error = OSError("gone")

    def pause(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 3:
            db.error = None

    _list(_Files(_NATIVE), db, ca).warm(pause=pause)
    assert waits == [5.0] * 3 and "exp:u_plc:connected" in ca.answers
    db.error, waits[:] = OSError("gone"), [0] * 3  # never back
    _list(_Files(_NATIVE), db, ca).warm(pause=pause)
    assert len(waits) == 12 and "incomplete: GEECS DB: gone" in caplog.messages[-1]


class _Warmed:
    """A list whose warm-up waits to be let go."""

    def __init__(self) -> None:
        self.go, self.threads = threading.Event(), []

    def warm(self) -> None:
        self.threads.append(threading.current_thread())
        self.go.wait(5)
        raise OSError("no CA")

    def forget(self) -> None: ...


def test_the_service_warms_in_the_background_and_again_after_a_reopen(service, caplog) -> None:  # fmt: skip
    source = service._device_list = _Warmed()
    service._forget_device_lists()
    assert source.threads == []  # never asked for: a demo or a test's service
    with service._lock:
        service.warm_device_list()  # returns while the warm-up still waits
    service._forget_device_lists()
    source.go.set()
    for thread in [t for t in threading.enumerate() if t.name == "scanner-device-list"]:
        assert thread.daemon
        thread.join(5)
    assert len(source.threads) == 2 and threading.current_thread() not in source.threads
    assert [r.levelname for r in caplog.records if "not warmed" in r.getMessage()] == ["ERROR"] * 2  # fmt: skip


@pytest.mark.parametrize("args, warmed", [(["--demo"], 0), (["--experiment", "Exp"], 1)])  # fmt: skip
def test_only_the_served_scanner_warms_the_list(args: list, warmed: int, monkeypatch) -> None:  # fmt: skip
    from geecs_scanner import __main__ as entry

    calls: list = []
    fake = SimpleNamespace(warm_device_list=lambda: calls.append(1))
    monkeypatch.setattr("sys.argv", ["geecs-scanner", *args])
    monkeypatch.setattr(entry, "build_service", lambda **_: fake)
    monkeypatch.setattr("geecs_scanner.web.create_app", lambda *a, **k: None)
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, **k: None)
    entry.main()
    assert len(calls) == warmed


# ------------------------------------------------------------ what can be scanned

#: Every kind a scan takes or refuses, a device in both sources and one on its way to EPICS among them.
_MIXED = {
    **_NATIVE,
    "DAQ": {"kind": "setpoint_device", "template": "niusb_621x", "settables": {"Ao2": {"confirm": "none", "settle": 1.0}}},
    "Box": {"kind": "setpoint_device", "template": "delay_generator", "settables": {"C:Delay_RBV": {}}},
}  # fmt: skip
_MIXED_PANEL = {**_PANEL, "U_New": {"family": "easydriver"}}
_MIXED_ROWS = {
    **_ROWS,
    "U_PLC": [*_ROWS["U_PLC"], _row(" Gap ", ""), _row("Note", "string"), _row("  ")],
    "u_s1h": [_row("Current")],
    "U_New": [_row("Current", units="amps")],
}


def _scans(out: Any) -> dict:
    """The scannable names, as a scan sends them, each with its variable."""
    found = [(f"{d.name}:{v.scan_as}", v) for d in out.devices for v in d.variables if v.scan_as]  # fmt: skip
    assert len(found) == len(dict(found))  # each once
    return dict(found)


def _worker_binds(registry: dict, rows: dict) -> set[str]:
    """The names a scan may give, read off the sources: the registry's axes and settables, and the numeric settables of the DB's other devices."""
    names = {f"{d}:{v}" for d, entry in registry.items() for v in (*entry.get("axes", ()), *entry.get("settables", ()))}  # fmt: skip
    native = {d.lower() for d in registry}
    for device, listed in rows.items():
        for row in listed:
            numeric = effective_vartype(row["variabletype"], row["choices"]) == "numeric"  # fmt: skip
            if device.lower() not in native and row["settable"] and numeric and row["name"].strip():  # fmt: skip
                names.add(f"{device}:{row['name'].strip()}")
    return names


def test_the_scannable_view_is_what_the_worker_can_scan() -> None:
    out = _list(_Files(_MIXED, _MIXED_PANEL), _Db(_MIXED_ROWS)).devices(scannable=True)
    names = set(_scans(out))
    assert names == _worker_binds(_MIXED, _MIXED_ROWS)
    assert names == {
        "U_S1H:current", "U_Velmex:m1", "U_Velmex:m2", "DAQ:Ao2", "Box:C:Delay_RBV",
        "U_PLC:Gain", "U_PLC:Offset", "U_PLC:Gap", "U_New:Current",
    }  # fmt: skip
    # nothing else is in it
    assert all(v.scan_as for d in out.devices for v in d.variables)
    assert "u_s1h" in out.detail and "refuses to open" in out.detail


def test_the_scannable_view_has_the_full_lists_values_and_asks_for_no_more() -> None:
    ca = _Ca(**{"exp:u_velmex:m1.VAL": _reading(units="mm", lower_ctrl_limit=0.0, upper_ctrl_limit=150.0), "exp:u_s1h:current:SP": _reading(units="A", lower_ctrl_limit=-8.0, upper_ctrl_limit=8.0)})  # fmt: skip
    source = _list(_Files(_NATIVE, _PANEL), _Db(_ROWS), ca)
    part, whole = _scans(source.devices(scannable=True)), _scans(source.devices())
    assert part == whole
    supply, stage, gain = (part[n] for n in ("U_S1H:current", "U_Velmex:m1", "U_PLC:Gain"))  # fmt: skip
    # a supply's numbers are its setpoint's, whatever name a scan gives it
    assert (supply.name, supply.alias, supply.units, supply.min, supply.max) == ("current_sp", "S1H", "A", -8.0, 8.0)  # fmt: skip
    assert (stage.name, stage.alias, stage.units, stage.max) == ("m1", "Jet_Z (mm)", "mm", 150.0)  # fmt: skip
    assert (gain.alias, gain.units, gain.min, gain.max) == ("The gain", "V", -1, 1)
    assert sorted(ca.asked[0]) == ["exp:u_s1h:current:SP", "exp:u_velmex:m1.VAL", "exp:u_velmex:m2.VAL"]  # fmt: skip


def test_a_device_not_in_the_registry_yet_is_scanned_by_its_db_names() -> None:
    source = _list(_Files(_NATIVE, _MIXED_PANEL), _Db(_MIXED_ROWS))
    (new,) = [d for d in source.devices(scannable=True).devices if d.name == "U_New"]
    assert (new.source, [v.scan_as for v in new.variables]) == ("gateway", ["Current"])
    # the whole list has its EPICS names, none of which a scan takes yet
    device, variables = _by_name(source)["U_New"]
    assert device.trigger_by_gateway and not any(v.scan_as for v in variables.values())


def test_a_setting_a_panel_withholds_is_still_scanned() -> None:
    """The panel's allow bounds the Control Room's writes, not the worker's."""
    ca = _Ca(**{"exp:u_s1h:current:SP": _reading(units="A")})
    files = _Files(_NATIVE, {"U_S1H": {"family": "easydriver", "allow": ["output"]}})
    source = _list(files, ca=ca)
    assert "U_S1H:current" in _scans(source.devices(scannable=True))
    supply = _scans(source.devices())["U_S1H:current"]
    assert (supply.writable, supply.setpoint_pv, supply.units) == (False, None, "A")


def _every_axis() -> dict:
    """A registry of one device per family, with every axis the schema lets it scan."""
    registry: dict = {}
    for template, family in load_families().items():
        if family.kind == "epics_motor":
            registry[template] = {"kind": "epics_motor", "template": template, "axes": ["m1"]}  # fmt: skip
        if family.kind != "setpoint_device":
            continue
        for role in family.roles:
            for entry in ({}, {"confirm": "none", "settle": 1.0}):
                one = {"kind": "setpoint_device", "template": template, "settables": {role.suffix: entry}}  # fmt: skip
                try:
                    NativeDevices.model_validate({"devices": {"X": one}})
                except ValueError:
                    continue
                registry.setdefault(template, {**one, "settables": {}})["settables"][role.suffix] = entry  # fmt: skip
    return registry


def test_every_familys_axes_are_each_listed_once() -> None:
    """Whatever a registry can bind, of any family, both views name, whatever the panel withholds or omits."""
    registry = _every_axis()
    assert len(registry) > 3
    axes = native_axes(NativeDevices.model_validate({"devices": registry}), "Exp")
    withheld = {name: {"family": name, "allow": []} for name in registry}
    omitted: dict = {}
    for name in registry:
        roles = load_families()[name].roles
        gone = {a.role for a in axes if a.device == name}
        while more := {r.name for r in roles if {r.settled_by, r.readback, r.fresh_by, r.computed_by} & gone} - gone:  # fmt: skip
            gone |= more  # a kept role may not link to an omitted one
        omitted[name] = {"family": name, "omit": sorted(gone)}
    for panel in (withheld, omitted):
        source = _list(_Files(registry, panel))
        for scannable in (True, False):
            assert set(_scans(source.devices(scannable=scannable))) == _worker_binds(registry, {})  # fmt: skip


@pytest.mark.parametrize("device, omit, name, written", [
    ("U_S1H", ["current_sp"], "U_S1H:current", "current_sp"),
    ("U_S1H", ["current_sp", "current"], "U_S1H:current", "current_sp"),  # its readback role
    ("U_Velmex", ["val"], "U_Velmex:m1", "m1"),
])  # fmt: skip
def test_what_a_panel_omits_is_still_scanned(device: str, omit: list, name: str, written: str) -> None:  # fmt: skip
    row = {k: v for k, v in _PANEL[device].items() if k != "allow"}
    files = _Files(_NATIVE, {**_PANEL, device: {**row, "omit": omit}})
    source = _list(files)
    plain = _list(_Files(_NATIVE, {**_PANEL, device: row})).devices(scannable=True)
    assert source.devices(scannable=True).devices == plain.devices
    # the whole list keeps the axis for its name; the panel has it neither read nor written
    var = _scans(source.devices())[name]
    assert (var.name, var.writable, var.readback_pv) == (written, False, None)
    left = {v.role for v in _by_name(source)[device][1].values()}
    assert not left & (set(omit) - {var.role})


def test_files_that_disagree_cost_no_scanned_setting() -> None:
    """The worker binds an axis from the registry alone."""
    panel = {**_PANEL, "U_S1H": {"family": "fastps", "aliases": {"current": "S1H"}}}
    found = _scans(_list(_Files(_NATIVE, panel)).devices(scannable=True))
    assert set(found) == {"U_S1H:current", "U_Velmex:m1", "U_Velmex:m2"}
    var = found["U_S1H:current"]
    assert (var.alias, var.setpoint_pv) == ("S1H", "exp:u_s1h:current:SP")


def test_a_panel_device_without_its_axes_is_scanned_by_its_db_names() -> None:
    files = _Files(_NATIVE, {**_PANEL, "U_New": {"family": "motor_record"}})
    source = _list(files, _Db({"U_New": [_row("Position")]}))
    assert "U_New:Position" in _scans(source.devices(scannable=True))
    assert source.devices().left_out == ["U_New"]


def test_a_silent_ioc_or_a_broken_panel_file_costs_no_setting() -> None:
    whole = {"U_S1H:current", "U_Velmex:m1", "U_Velmex:m2"}
    files = _Files(_NATIVE, ValueError("panel_devices.yaml is invalid"))
    found = _scans(_list(files).devices(scannable=True))
    assert set(found) == whole and {v.alias for v in found.values()} == {""}
    assert (found["U_Velmex:m1"].units, found["U_Velmex:m1"].max) == ("", None)
    # no registry file: the DB alone
    alone = DeviceList("Exp", object(), db=_Db(_ROWS), read_ctrl=_Ca())
    assert set(_scans(alone.devices(scannable=True))) == {"U_PLC:Gain", "U_PLC:Offset"}


@pytest.mark.parametrize(
    "record, low, high, expected",
    [
        ("A", -8.0, 8.0, ("A", -1.0, 1.0)),
        ("", -8.0, 8.0, ("V", -1.0, 1.0)),  # the record carries none
    ],
)
def test_units_follow_the_schema_and_limits_canopys_gate(record, low, high, expected) -> None:  # fmt: skip
    """A record's EGU wins (Role.units: "where the record carries none"); the role's limits win (the gate's order)."""
    role = SimpleNamespace(units="V", limits=(-1.0, 1.0))
    reading = _reading(units=record, lower_ctrl_limit=low, upper_ctrl_limit=high)
    assert _metadata(role, reading) == expected
    assert _metadata(role, None) == ("V", -1.0, 1.0)
    # equal limits are none
    assert _metadata(SimpleNamespace(units=None, limits=None), _reading(units="mm")) == ("mm", None, None)  # fmt: skip


def test_the_route_serves_the_scannable_part_in_the_same_shape(client) -> None:
    r = client.get("/api/device-list?scannable=true")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    part, whole = r.json(), client.get("/api/device-list").json()
    assert part.keys() == whole.keys()
    names = {f"{d['name']}:{v['scan_as']}" for d in part["devices"] for v in d["variables"]}  # fmt: skip
    assert names == {"U_HP_Daq:Jet pressure", "U_S1H:current", "U_S2H:current", "U_Stage:m1"}  # fmt: skip
    assert client.get("/api/settables").status_code == 404
