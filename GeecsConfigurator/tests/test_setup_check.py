"""A setup's steps against the scanner's device list: what is a problem, what a warning, and what is not known and so not said."""

from __future__ import annotations

from typing import Any

import pytest
from geecs_schemas import Setup

from geecs_configurator.setup_check import DeviceCheck, DeviceList, check_setup

_VARIABLE = {"spellings": [], "axis": None, "role": None, "units": "", "kind": "number", "integer": False, "min": None, "max": None, "options": [], "writable": True, "set_as": None, "readback_pv": "pv"}  # fmt: skip


def _var(name: str, **fields: Any) -> dict:
    return {**_VARIABLE, "name": name, **fields}


SUPPLY = {
    "name": "U_S1H",
    "connected": True,
    "variables": [
        _var("current_sp", role="current_sp", units="A", min=-5.0, max=5.0),
        _var("current", role="current", writable=False, set_as="current_sp"),
        _var("voltage", role="voltage", writable=False),
        _var("reset", role="reset", integer=True, min=0, max=1, readback_pv=None),
        _var("shots", role="shots", integer=True, spellings=["shot count"]),
    ],
}
STAGE = {
    "name": "U_Stage",
    "connected": None,
    "variables": [
        _var("m1", spellings=["m1.val"], axis="m1", role="val", min=0.0),
        _var("m1.velo", axis="m1", role="velo"),
    ],
}
PLC = {
    "name": "U_PLC",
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
    return check_setup(Setup.model_validate({"name": "s", "steps": steps}), listed)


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
    (_set("U_S1H", "current", float("inf")), "value", "not a finite number"),
    (_set("U_S1H", "shots", 1.5), "value", "whole number"),
    (_read("U_S1H", "shots", 1.5, 0.2), "expected", "whole number"),
    (_read("U_Stage", "m1", -1, 0.5), "expected", "limit, 0.0"),
    # an axis matches exactly
    (_set("U_Stage", "M1.velo", 1), "variable", "no variable 'M1.velo'"),
])  # fmt: skip
def test_a_problem_is_at_its_steps_field(step: dict, field: str, says: str) -> None:
    out = _check({"do": "wait", "seconds": 1}, step)
    assert [p.loc for p in out.problems] == [["steps", 1, field]]
    assert says in out.problems[0].msg and out.warnings == []


@pytest.mark.parametrize("step, field, says", [
    (_set("U_PLC", "Shutter 1", "On"), "value", "takes one of off, on, not 'On'"),
    (_set("U_PLC", "Shutter 1", 1), "value", "takes one of off, on, not 1"),
    (_set("U_PLC", "Wheel", 1), "value", "takes one of 1, 2, not 1"),  # its position, not "1"
    (_set("U_PLC", "Mode", 1), "value", "takes a word"),
    (_set("U_PLC", "Path", 1), "value", "takes a word"),
    (_read("U_PLC", "Shutter 1", 1), "expected", "reads one of off, on"),
])  # fmt: skip
def test_a_word_is_one_the_variable_takes(step: dict, field: str, says: str) -> None:
    out = _check(step)
    assert [(p.loc[2], says in p.msg) for p in out.problems] == [(field, True)]


@pytest.mark.parametrize("step", [
    _set("U_S1H", "current", 5.0),
    _set("U_S1H", "CURRENT", 1),  # a role ignoring case
    _set("U_Stage", "m1.VELO", 1),
    _set("U_S1H", "shot count", 1),
    _set("U_Stage", "m1", 1e9),  # no highest limit known
    _read("U_Stage", "m1.val", 1),
    _read("U_S1H", "current", 99),  # its own limits are not known
    _read("U_S1H", "current_sp", 5.1, 0.1),
    _read("U_S1H", "shots", 1.5, 0.5),
    {"do": "apply", "setup": "another"},
])  # fmt: skip
def test_what_is_right_or_not_known_is_not_said(step: dict) -> None:
    out = _check(step)
    assert out.checked and (out.problems, out.warnings) == ([], [])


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
    twins = {"name": "D", "connected": True, "variables": [_var("Gas"), _var("gas", writable=False)]}  # fmt: skip
    listed = DeviceList.model_validate({"devices": [twins], "complete": True, "detail": ""})  # fmt: skip
    setup = Setup.model_validate({"name": "s", "steps": [_set("D", "Gas", 1), _set("D", "GAS", 1)]})  # fmt: skip
    assert [p.loc for p in check_setup(setup, listed).problems] == [["steps", 1, "variable"]]  # fmt: skip
