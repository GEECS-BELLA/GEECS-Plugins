"""A setup's steps against the scanner's device list: what is a problem, what a warning, and what is not known and so not said."""

from __future__ import annotations

from typing import Any

import pytest
from geecs_schemas import ScanVariables, Setup, TriggerProfile

from geecs_configurator.setup_check import DeviceCheck, DeviceList, check_devices

_HUGE = 10**400  # past every float

_VARIABLE = {"spellings": [], "axis": None, "role": None, "units": "", "kind": "number", "integer": False, "min": None, "max": None, "options": [], "reads": [], "writable": True, "set_as": None, "trigger": None, "readback_pv": "pv"}  # fmt: skip


def _var(name: str, **fields: Any) -> dict:
    return {**_VARIABLE, "name": name, **fields}


SUPPLY = {
    "name": "U_S1H",
    "source": "native",
    "connected": True,
    "variables": [
        _var("current_sp", role="current_sp", units="A", min=-5.0, max=5.0),
        _var("current", role="current", writable=False, set_as="current_sp"),
        _var("voltage", role="voltage", writable=False),
        _var("reset", role="reset", integer=True, min=0, max=1, readback_pv=None),
        _var(
            "shots",
            role="shots",
            integer=True,
            min=0,
            max=100,
            spellings=["shot count"],
        ),
        _var("output", role="output", integer=True, min=0, max=1, reads=["off", "on"]),
        _var("ready", role="ready", integer=True, min=0, max=1),
        _var("fault", role="fault", integer=True, min=0, max=1, reads=None),
    ],
}
STAGE = {
    "name": "U_Stage",
    "source": "native",
    "connected": None,
    "variables": [
        _var("m1", spellings=["m1.val"], axis="m1", role="val", min=0.0),
        _var("m1.velo", axis="m1", role="velo"),
    ],
}
PLC = {
    "name": "U_PLC",
    "source": "gateway",
    "connected": False,
    "variables": [
        _var("Shutter 1", kind="choice", options=["off", "on"]),
        _var("Wheel", kind="choice", options=["1", "2"]),
        _var("Mode", kind="choice"),
        _var("Path", kind="text"),
    ],
}


def _check(*steps: dict, complete: bool = True, detail: str = "") -> DeviceCheck:
    listed = DeviceList.model_validate({"devices": [SUPPLY, STAGE, PLC], "complete": complete, "detail": detail})  # fmt: skip
    return check_devices(Setup.model_validate({"name": "s", "steps": steps}), listed)


def _set(device: str, variable: str, value: Any) -> dict:
    return {"do": "set", "device": device, "variable": variable, "value": value}


def _read(device: str, variable: str, expected: Any, tolerance: float = 0.0) -> dict:
    step = {"do": "check", "device": device, "variable": variable, "expected": expected}
    return step | ({"tolerance": tolerance} if tolerance else {})


@pytest.mark.parametrize("step, field, says", [
    (_set("U_Gone", "x", 1), "device", "no device 'U_Gone'"),
    (_set("u_s1h", "current", 1), "device", "spelled U_S1H"),
    (_set("U_S1H", "curent", 1), "variable", "no variable 'curent'"),
    (_set("U_S1H", "voltage", 1), "variable", "read only"),
    (_read("U_S1H", "reset", 1), "variable", "written only"),
    (_set("U_S1H", "current_sp", 5.5), "value", "limit, 5.0 A"),
    (_set("U_S1H", "current", -5.5), "value", "limit, -5.0 A"),  # judged as current_sp
    (_set("U_Stage", "m1.val", -1), "value", "limit, 0.0"),
    (_set("U_S1H", "current", "on"), "value", "takes a number"),
    (_set("U_S1H", "current", "1.0"), "value", "takes a number"),
    (_read("U_S1H", "voltage", "on"), "expected", "reads a number"),
    (_set("U_S1H", "current", float("inf")), "value", "infinite"),
    (_set("U_S1H", "shots", 1.5), "value", "whole number"),
    (_read("U_S1H", "shots", 1.5, 0.2), "expected", "whole number"),
    (_read("U_S1H", "output", 1), "expected", "reads one of off, on, not 1"),
    (_read("U_S1H", "output", "On"), "expected", "reads one of off, on"),
    (_set("U_S1H", "output", "on"), "value", "takes a number"),  # its words are a check's
    (_read("U_S1H", "ready", "on"), "expected", "reads a number"),
    (_set("U_S1H", "current", _HUGE), "value", "too large"),
    (_set("U_S1H", "shots", _HUGE), "value", "too large"),
    (_read("U_S1H", "voltage", _HUGE), "expected", "too large"),
    (_read("U_S1H", "fault", _HUGE), "expected", "too large"),
    # an axis matches exactly
    (_set("U_Stage", "M1.velo", 1), "variable", "no variable 'M1.velo'"),
])  # fmt: skip
def test_a_problem_is_at_its_steps_field(step: dict, field: str, says: str) -> None:
    out = _check({"do": "wait", "seconds": 1}, step)
    assert [p.loc for p in out.problems] == [["steps", 1, field]]
    assert says in out.problems[0].msg and out.warnings == []


@pytest.mark.parametrize("step, field, says", [
    (_set("U_PLC", "Shutter 1", "On"), "value", "takes one of off, on, not 'On'"),
    (_set("U_PLC", "Shutter 1", 2), "value", "takes a word, not the number 2"),
    (_set("U_PLC", "Shutter 1", -1), "value", "takes a word"),
    (_set("U_PLC", "Shutter 1", 0.5), "value", "takes a word"),
    (_set("U_PLC", "Shutter 1", _HUGE), "value", "too large"),
    (_set("U_PLC", "Mode", 1.5), "value", "takes a word"),
    (_set("U_PLC", "Path", 1), "value", "takes a word"),
    (_read("U_PLC", "Shutter 1", 1), "expected", "reads one of off, on"),
])  # fmt: skip
def test_a_word_is_one_the_variable_takes(step: dict, field: str, says: str) -> None:
    out = _check(step)
    assert [(p.loc[2], says in p.msg) for p in out.problems] == [(field, True)]


@pytest.mark.parametrize("step, says", [
    (_set("U_PLC", "Shutter 1", 1), "sent as a position (on): write the word"),
    (_set("U_PLC", "Wheel", 1), "position (2)"),  # its position, not "1"
    (_set("U_PLC", "Mode", 1), "sent as a position: write the word"),
    (_set("U_Stage", "m1", 1e9), "the Control Room refuses a write without limits"),  # one limit alone
    (_set("U_Stage", "m1.velo", 1), "no limits known now for m1.velo"),
])  # fmt: skip
def test_a_position_and_a_number_with_no_limits_are_warned_of(step: dict, says: str) -> None:  # fmt: skip
    out = _check(step)
    warned = [w.msg for w in out.warnings if w.loc[2] == "value"]
    assert out.problems == [] and len(warned) == 1 and says in warned[0]


@pytest.mark.parametrize("step", [
    _set("U_S1H", "current", 5.0),
    _set("U_S1H", "output", 1),
    _read("U_S1H", "output", "on"),
    _read("U_S1H", "ready", 1),
    _read("U_S1H", "fault", "on"),  # what it reads is not known
    _read("U_S1H", "fault", 1),
    _set("U_S1H", "CURRENT", 1),  # a role ignoring case
    _read("U_Stage", "m1.VELO", 1),
    _set("U_S1H", "shot count", 1),
    _read("U_Stage", "m1.val", 1),
    _read("U_S1H", "current", 99),
    _read("U_S1H", "current_sp", 99),  # the limits are a write's
    _read("U_Stage", "m1", -1),
    _read("U_S1H", "shots", 1.5, 0.5),
    {"do": "apply", "setup": "another"},
])  # fmt: skip
def test_what_is_right_or_not_known_is_not_said(step: dict) -> None:
    out = _check(step)
    assert out.checked and (out.problems, out.warnings) == ([], [])


def test_an_applied_setup_is_named_and_not_judged() -> None:
    low, high = ({"do": "apply", "setup": name} for name in ("low", "high"))
    out = _check(low, high, low, {"do": "wait", "seconds": 1})
    assert (out.applied, out.judged) == (["low", "high"], 0)
    assert _check(low, _set("U_S1H", "current", 1)).judged == 1


def test_a_choice_or_text_with_nothing_known_against_it_is_only_disconnected() -> None:
    out = _check(
        _set("U_PLC", "Mode", "any"),
        _read("U_PLC", "Mode", 1),
        _read("U_PLC", "Wheel", 1),  # the reading "1" floats to it
        _read("U_PLC", "Path", 1),
        _set("U_PLC", "shutter 1", "on"),
    )
    assert out.problems == []
    assert [w.loc for w in out.warnings] == [["steps", i, "device"] for i in range(5)]
    assert "disconnected" in out.warnings[0].msg


def test_an_incomplete_list_makes_a_missing_or_read_only_name_a_warning() -> None:
    steps = (_set("U_Gone", "x", 1), _set("U_S1H", "x", 1), _set("U_S1H", "voltage", 1), _set("U_S1H", "current", 9))  # fmt: skip
    out = _check(*steps, complete=False, detail="GEECS DB: no answer")
    assert [w.loc[2] for w in out.warnings] == ["device", "variable", "variable"]
    assert all("incomplete" in w.msg and "GEECS DB: no answer" in w.msg for w in out.warnings)  # fmt: skip
    assert [p.loc for p in out.problems] == [["steps", 3, "value"]]
    assert out.detail == "GEECS DB: no answer"


def test_an_unknown_device_shows_why_the_list_left_one_out() -> None:
    out = _check(_set("U_Odd", "x", 1), detail="U_Odd: the files disagree")
    assert "U_Odd: the files disagree" in out.problems[0].msg and out.detail == ""


def test_two_names_alike_but_for_case_are_told_apart_or_unknown() -> None:
    twins = {"name": "D", "source": "native", "connected": True, "variables": [_var("Gas", min=0, max=5), _var("gas", writable=False)]}  # fmt: skip
    listed = DeviceList.model_validate({"devices": [twins], "complete": True, "detail": ""})  # fmt: skip
    setup = Setup.model_validate({"name": "s", "steps": [_set("D", "Gas", 1), _set("D", "GAS", 1)]})  # fmt: skip
    assert [p.loc for p in check_devices(setup, listed).problems] == [["steps", 1, "variable"]]  # fmt: skip


BOX = {
    "name": "U_Box",
    "source": "native",
    "connected": True,
    "variables": [
        _var("trigger_source", trigger="word", kind="choice", options=["Internal", "Ext rising edge"]),
        _var("ab_amplitude", trigger="number", units="V", min=0.499, max=5.0),
        _var("a_delay", trigger="number"),
        _var("single_shot", trigger="command", integer=True, min=0, max=1, readback_pv=None),
        _var("output_sp", trigger="word", integer=True, min=0, max=1, reads=["off", "on"]),
        _var("gate_sp", trigger="word", integer=True, min=0, max=1, reads=None),
        _var("trigger_rate", min=0, max=9),
        _var("ab_level", writable=False, set_as="ab_amplitude"),
    ],
}  # fmt: skip
LABVIEW = {
    "name": "DG-Shot",
    "source": "gateway",
    "connected": True,
    "variables": [
        # served as text: a word of it is too long for an EPICS enum
        _var("Trigger.Source", trigger="word", kind="text", options=["Internal", "Single shot external rising edges"]),
        _var("Note", trigger="word", kind="text"),
        _var("Trigger.ExecuteSingleShot", trigger="word", kind="choice", options=["on", "off"]),
        _var("Slot", trigger="word", kind="choice", options=["off", "1", "2"]),
        _var("Amplitude.Ch AB", trigger="number", min=0.5, max=5.0),
        _var("Error", writable=False),
    ],
}  # fmt: skip


def _write(device: str, variable: str, value: str) -> dict:
    return {"device": device, "variable": variable, "value": value}


def _profile(*writes: dict, complete: bool = True, detail: str = "") -> DeviceCheck:
    listed = DeviceList.model_validate({"devices": [BOX, LABVIEW, PLC], "complete": complete, "detail": detail})  # fmt: skip
    # a bare OFF: key, as YAML 1.1 reads it
    profile = TriggerProfile.model_validate({"name": "p", "states": {False: writes, "SCAN": []}})  # fmt: skip
    return check_devices(profile, listed)


def test_a_profile_written_for_its_devices_is_right() -> None:
    out = _profile(
        _write("U_Box", "trigger_source", "Ext rising edge"),
        _write("U_Box", "ab_amplitude", "0.5"),
        _write("U_Box", "a_delay", "1e-3"),  # the worker needs no limits
        _write("U_Box", "single_shot", "1"),
        _write("U_Box", "output_sp", "on"),
        _write("DG-Shot", "Trigger.Source", "Single shot external rising edges"),
        _write("DG-Shot", "Trigger.ExecuteSingleShot", "on"),
        _write("DG-Shot", "Amplitude.Ch AB", "4.0"),
        _write("DG-Shot", "Slot", "2.0"),
    )
    assert out.checked and (out.judged, out.problems, out.warnings) == (9, [], [])


@pytest.mark.parametrize("write, field, says", [
    (_write("U_Gone", "x", "1"), "device", "no device 'U_Gone'"),
    (_write("u_box", "single_shot", "1"), "device", "spelled U_Box"),
    # the LabVIEW name of a device since moved to EPICS
    (_write("U_Box", "Trigger.Source", "Internal"), "variable", "no variable 'Trigger.Source'"),
    (_write("U_Box", "Single_Shot", "1"), "variable", "it is spelled single_shot"),
    (_write("U_Box", "ab_level", "1"), "variable", "read only: write ab_amplitude"),
    (_write("DG-Shot", "Error", "1"), "variable", "Error is read only"),
    (_write("U_Box", "trigger_rate", "1"), "variable", "cannot write trigger_rate: the scan worker takes no such write"),
    (_write("U_Box", "trigger_source", "External rising edges"), "value", "takes one of Internal, Ext rising edge"),
    (_write("U_Box", "trigger_source", "1"), "value", "takes one of"),  # confirmed by the word
    (_write("U_Box", "output_sp", "1"), "value", "takes one of off, on, not '1'"),
    (_write("U_Box", "ab_amplitude", "on"), "value", "takes a number, not the word 'on'"),
    (_write("U_Box", "ab_amplitude", "0"), "value", "0 is past ab_amplitude's limit, 0.499 V"),
    (_write("U_Box", "ab_amplitude", "inf"), "value", "infinite"),
    (_write("U_Box", "single_shot", "on"), "value", "takes a number"),
    (_write("U_Box", "single_shot", "1.0"), "value", "takes a whole number, not '1.0'"),
    (_write("DG-Shot", "Trigger.ExecuteSingleShot", "yes"), "value", "takes one of on, off"),
    (_write("DG-Shot", "Slot", "7"), "value", "takes one of off, 1, 2"),
])  # fmt: skip
def test_a_write_the_worker_could_not_make_is_a_problem(write: dict, field: str, says: str) -> None:  # fmt: skip
    out = _profile(_write("U_Box", "a_delay", "1"), write)
    assert [p.loc for p in out.problems] == [["states", "OFF", 1, field]]
    assert says in out.problems[0].msg and out.warnings == []


@pytest.mark.parametrize("write, field, says", [
    (_write("dg-shot", "Trigger.Source", "Internal"), "device", "spelled DG-Shot"),
    (_write("DG-Shot", "Trigger.ExecuteSingleShot", "0"), "value", "position (on): write the word"),
    # served as text, so nothing refuses it, and the DB's list may be old
    (_write("DG-Shot", "Trigger.Source", "Singel shot extrnal rising edges"), "value", "not one of the words the GEECS DB lists for Trigger.Source: Internal, Single shot"),
    (_write("DG-Shot", "Trigger.Source", "1"), "value", "not one of the words"),  # text has no positions
    (_write("dg_shot", "Trigger.Source", "Internal"), "device", "spelled DG-Shot"),
    (_write("DG-Shot", "amplitude.ch ab", "4.0"), "variable", "spelled Amplitude.Ch AB"),
    (_write("DG-Shot", "Amplitude Ch_AB", "4.0"), "variable", "spelled Amplitude.Ch AB"),
])  # fmt: skip
def test_what_the_gateway_takes_all_the_same_is_a_warning(write: dict, field: str, says: str) -> None:  # fmt: skip
    out = _profile(write)
    assert out.problems == [] and [w.loc[3] for w in out.warnings] == [field]
    assert says in out.warnings[0].msg


def test_an_incomplete_list_proves_no_name_of_a_write_wrong() -> None:
    out = _profile(_write("U_Gone", "x", "1"), _write("U_Box", "x", "1"), _write("U_Box", "Single_Shot", "1"), _write("U_Box", "trigger_rate", "1"), complete=False, detail="GEECS DB: no answer")  # fmt: skip
    assert out.problems == [] and len(out.warnings) == 4
    assert all("incomplete" in w.msg and "GEECS DB" in w.msg for w in out.warnings)


def test_a_misspelled_labview_device_is_judged_on() -> None:
    out = _profile(_write("dg-shot", "Bogus", "1"), _write("dg-shot", "Slot", "Bogus"))  # fmt: skip
    assert [p.loc[2:] for p in out.problems] == [[0, "variable"], [1, "value"]]
    assert [w.loc[2:] for w in out.warnings] == [[0, "device"], [1, "device"]]


def test_a_value_nothing_can_judge_is_a_warning() -> None:
    silent = {**BOX, "variables": [_var("trigger_source", trigger="word", kind="choice"), _var("gate_sp", trigger="word", integer=True, min=0, max=1, reads=None)]}  # fmt: skip
    writes = [_write("U_Box", "trigger_source", "Bogus"), _write("U_Box", "gate_sp", "Open"), _write("DG-Shot", "Note", "x")]  # fmt: skip
    listed = DeviceList.model_validate({"devices": [silent, LABVIEW], "complete": True, "detail": ""})  # fmt: skip
    out = check_devices(TriggerProfile.model_validate({"name": "p", "states": {"SCAN": writes}}), listed)  # fmt: skip
    assert out.problems == []
    assert [w.loc[2:] for w in out.warnings] == [[i, "value"] for i in range(3)]
    assert all("was not judged" in w.msg for w in out.warnings)


@pytest.mark.parametrize("device", ["U_New", "u-new"])
def test_a_device_the_worker_still_writes_through_the_gateway_is_not_judged(device: str) -> None:  # fmt: skip
    """The bench stage of a migration: the list has the IOC's names, the worker the GEECS DB's."""
    bench = {"name": "U_New", "source": "native", "connected": False, "trigger_by_gateway": True, "variables": [_var("current_sp", min=0, max=1)]}  # fmt: skip
    listed = DeviceList.model_validate({"devices": [bench], "complete": True, "detail": ""})  # fmt: skip
    write = _write(device, "Current", "1")
    out = check_devices(TriggerProfile.model_validate({"name": "p", "states": {"SCAN": [write]}}), listed)  # fmt: skip
    assert out.problems == [] and "as a LabVIEW device" in out.warnings[-1].msg
    assert not any("disconnected" in w.msg for w in out.warnings)
    # a setup is run by its EPICS names, as ever
    setup = Setup.model_validate({"name": "s", "steps": [_set("U_New", "Current", 1)]})
    assert [p.loc[2] for p in check_devices(setup, listed).problems] == ["variable"]


def test_an_older_scanners_list_checks_setups_and_no_profile() -> None:
    variable = _var("current_sp", min=0, max=1)
    del variable["trigger"]
    old = {"name": "U_S1H", "source": "native", "connected": True, "variables": [variable]}  # fmt: skip
    listed = DeviceList.model_validate({"devices": [old], "complete": True, "detail": ""})  # fmt: skip
    setup = Setup.model_validate({"name": "s", "steps": [_set("U_S1H", "current_sp", 9)]})  # fmt: skip
    out = check_devices(setup, listed)
    assert out.checked and [p.loc for p in out.problems] == [["steps", 0, "value"]]
    profile = TriggerProfile.model_validate({"name": "p", "states": {"SCAN": [_write("U_S1H", "current_sp", "9")]}})  # fmt: skip
    out = check_devices(profile, listed)
    assert not out.checked and "older version" in out.detail


def test_a_setups_word_the_db_does_not_list_for_a_text_is_a_warning() -> None:
    """A real enum's wrong word stays a problem; a text's is refused by nothing, and a device may send "2" as "2.000000"."""
    listed = DeviceList.model_validate({"devices": [LABVIEW], "complete": True, "detail": ""})  # fmt: skip
    steps = [{"do": do, "device": "DG-Shot", "variable": "Trigger.Source", field: word} for do, field in (("set", "value"), ("check", "expected")) for word in ("Internal", "2.000000")]  # fmt: skip
    steps.append(_set("DG-Shot", "Slot", "2.000000"))
    out = check_devices(Setup.model_validate({"name": "s", "steps": steps}), listed)
    assert [p.loc for p in out.problems] == [["steps", 4, "value"]]
    assert [w.loc for w in out.warnings] == [["steps", 1, "value"], ["steps", 3, "expected"]]  # fmt: skip
    assert all("the words the GEECS DB lists" in w.msg for w in out.warnings)


NATIVE_BOX = {
    "name": "U_Box",
    "source": "native",
    "connected": False,  # a catalogue names a device whether or not it is on
    "variables": [
        _var("current_sp", role="current_sp", scan_as="current"),
        _var("current", role="current", writable=False, set_as="current_sp", scan_as=None),
        _var("c_delay", role="c_delay", scan_as="C:Delay_RBV"),
        _var("trigger_rate", role="trigger_rate", scan_as=None),
        _var("trigger_source", role="trigger_source", kind="choice", scan_as=None),
        _var("m1.velo", role="velo", axis="m1", scan_as=None),
    ],
}  # fmt: skip
DB_BOX = {
    "name": "DG-Shot",
    "source": "gateway",
    "connected": True,
    "variables": [
        _var("Amplitude.Ch AB", scan_as="Amplitude.Ch AB"),
        _var("Slot", kind="choice", scan_as=None),
        _var("Path", kind="text", scan_as=None),
        _var("Error", writable=False, scan_as=None),
    ],
}  # fmt: skip


def _scan_check(*targets: str, complete: bool = True, detail: str = "", devices: Any = None) -> DeviceCheck:  # fmt: skip
    listed = DeviceList.model_validate({"devices": devices or [NATIVE_BOX, DB_BOX], "complete": complete, "detail": detail})  # fmt: skip
    entries = {f"v{i}": {"target": target} for i, target in enumerate(targets)}
    return check_devices(ScanVariables.model_validate({"variables": entries}), listed)


_SCANNED = ["U_Box:current", "U_Box:Current", "U_Box:C:Delay_RBV", "U_Box:c.delay rbv", "DG-Shot:Amplitude.Ch AB", "dg_shot:amplitude ch_ab"]  # fmt: skip


def test_a_target_the_worker_binds_is_right_however_it_is_spelled() -> None:
    out = _scan_check(*_SCANNED)
    assert out.checked and (out.judged, out.problems, out.warnings) == (6, [], [])


@pytest.mark.parametrize("target, says", [
    ("U_Gone:x", "no device 'U_Gone'"),
    ("u_box:current", "spelled U_Box"),  # the worker keeps a device's case
    ("U_Box:Position", "no variable 'Position'"),
    ("U_Box:current_sp", "a scan names current_sp as U_Box:current"),
    ("U_Box:c_delay", "as U_Box:C:Delay_RBV"),
    ("U_Box:trigger_rate", "once its device lists it under EPICS devices for scanning"),
    ("U_Box:m1.velo", "only the axis itself (m1)"),
    ("U_Box:trigger_source", "takes a choice, and only a number"),
    ("DG-Shot:Slot", "takes a choice, and only a number"),
    ("DG-Shot:path", "takes text, and only a number"),
    ("DG-Shot:Error", "read only"),
])  # fmt: skip
def test_a_target_no_scan_can_use_is_a_problem_saying_what_it_takes(target: str, says: str) -> None:  # fmt: skip
    out = _scan_check("U_Box:current", target)
    assert [p.loc for p in out.problems] == [["variables", "v1", "target"]]
    assert says in out.problems[0].msg and out.warnings == []
    # an incomplete list proves none of it
    out = _scan_check(target, complete=False, detail="GEECS DB: no answer")
    assert out.problems == [] and "incomplete" in out.warnings[0].msg


def test_the_targets_accepted_are_the_references_the_worker_binds() -> None:
    """The worker's own spelling of a reference: two names are one exactly when it is one."""
    from geecs_bluesky.qs_client.presets import scan_variable_reference

    bound = {scan_variable_reference(f"{d['name']}:{v['scan_as']}") for d in (NATIVE_BOX, DB_BOX) for v in d["variables"] if v["scan_as"]}  # fmt: skip
    others = ["u_box:current", "U_Box:current_sp", "DG_Shot:Amplitude.Ch AB", "DG Shot:Amplitude.Ch AB", " U_Box:current", "U_Box: current", "U_Box:Current-"]  # fmt: skip
    for target in _SCANNED + others:
        right = _scan_check(target).problems == []
        assert right == (scan_variable_reference(target) in bound), target


def test_a_target_on_a_device_not_in_the_registry_yet_is_not_judged() -> None:
    new = {**NATIVE_BOX, "trigger_by_gateway": True, "variables": [_var("current_sp", scan_as=None)]}  # fmt: skip
    out = _scan_check("U_Box:Current", devices=[new])
    assert out.problems == [] and "was not checked" in out.warnings[0].msg


def test_an_older_scanners_list_checks_no_scan_variables() -> None:
    out = _scan_check("U_S1H:gone", devices=[SUPPLY])
    assert not out.checked and "what can be scanned" in out.detail


def test_a_device_whose_files_disagree_is_a_doubt_in_every_kind() -> None:
    detail = "U_Odd is a easydriver in the registry, a fastps in the panel file"
    listed = DeviceList.model_validate({"devices": [NATIVE_BOX], "complete": True, "detail": detail, "left_out": ["U_Odd"]})  # fmt: skip
    documents = [
        ScanVariables.model_validate({"variables": {"odd": {"target": "U_Odd:current"}}}),
        Setup.model_validate({"name": "s", "steps": [{"do": "check", "device": "U_Odd", "variable": "current", "expected": 1}]}),
        TriggerProfile.model_validate({"name": "p", "states": {"OFF": [{"device": "U_Odd", "variable": "current_sp", "value": "1"}]}}),
    ]  # fmt: skip
    for document in documents:
        out = check_devices(document, listed)
        assert out.checked and out.problems == [], document
        (said,) = out.warnings
        assert "U_Odd could not be judged" in said.msg and "fastps" in said.msg
    # the worker keeps a device's case: that much is proven
    wrong = ScanVariables.model_validate({"variables": {"odd": {"target": "u_odd:current"}}})  # fmt: skip
    assert "spelled U_Odd" in check_devices(wrong, listed).problems[0].msg
