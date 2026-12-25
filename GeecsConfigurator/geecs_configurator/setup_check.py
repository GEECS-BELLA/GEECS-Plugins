"""A setup's steps, a trigger profile's writes, or the scan variables' targets, against the devices as the scanner lists them (``GET /api/device-list``): pure, no request made here.

- A **problem** is a step that cannot do what it says: a name the list does
  not hold, a set on something read only, a check on something with no
  readback, a value the variable never takes or never reads.
- A **warning** is a step that may be right: its device is disconnected now,
  no limits are known for the number it sets, it sets a choice by position,
  or the list is not ``complete``, so a missing or read-only name proves
  nothing.
- What else the list does not know (``connected``, and for a setup a choice's
  options or what a bit reads as) is no finding.

What is right is what the Control Room accepts (``geecs_canopy``'s gates and
its check); the queue worker takes fewer names. An ``apply`` step is not
followed, only counted.

A trigger profile's write is the scan worker's instead, by the list's
``trigger``: a native device's role by its exact name, a bit by its state's
name, and every value the text that is sent. The gateway takes a LabVIEW name
in any case or punctuation, so another spelling is a warning; so is a value
nothing here can judge (free text, a state whose words are not known now), as
in a setup is a word the DB does not list for a choice served as text, and
a device the worker still writes through the gateway while the list has its
EPICS names. The scanner's preflight, which a save asks, refuses a role or a
kind of value the worker cannot load; the states' names, the limits and the
LabVIEW devices are judged here alone.

A scan variable's target is right when the worker binds it: the list's
``scan_as``, the device and the variable matched as the worker matches them
(:func:`_binding`, ``normalize_component``), so another case of a variable is
no finding. A catalogue is not a run, so a device disconnected now is none
either.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Literal

from geecs_core.pv_naming import normalize_component
from geecs_schemas import (
    ScanVariables,
    Setup,
    SetupApplyStep,
    SetupCheckStep,
    SetupSetStep,
    TriggerProfile,
    TriggerWrite,
    setup_value_matches,
    split_step_variable,
)
from pydantic import BaseModel, Field


class Variable(BaseModel):
    """What the check reads of one listed variable; every field a setup needs is required, so a renamed one fails."""

    name: str
    spellings: list[str]
    axis: str | None
    role: str | None
    units: str
    kind: str
    integer: bool
    min: float | None
    max: float | None
    options: list[str]
    reads: list[str] | None
    writable: bool
    set_as: str | None
    #: Not given at all by an older scanner, which a profile alone needs.
    trigger: Literal["word", "number", "command"] | None = None
    #: The same, for the scan variables.
    scan_as: str | None = None
    readback_pv: str | None


class Device(BaseModel):
    """What the check reads of one listed device."""

    name: str
    source: Literal["native", "gateway"]
    connected: bool | None
    trigger_by_gateway: bool = False
    variables: list[Variable]


class DeviceList(BaseModel):
    """The scanner's device list, as far as the check reads it."""

    devices: list[Device]
    complete: bool
    detail: str
    #: Devices it names without their variables: nothing there is proven wrong.
    left_out: list[str] = []


class Finding(BaseModel):
    """One finding at a step's field, in the shape the form draws an error."""

    loc: list[str | int]
    msg: str


class DeviceCheck(BaseModel):
    """What the devices say of a setup, a trigger profile or the scan variables."""

    checked: bool = Field(default=False, description="false: not judged, `detail` why")
    problems: list[Finding] = []
    warnings: list[Finding] = []
    judged: int = Field(
        default=0,
        description="The set and check steps, the writes, or the targets, judged",
    )
    applied: list[str] = Field(default=[], description="The setups it applies, which are not checked here")  # fmt: skip
    detail: str = ""


def find_variable(device: Device, name: str) -> Variable | None:
    """The variable a step's *name* means on *device*: a listed spelling, else its axis exactly and the rest ignoring case, when one alone fits."""
    exact = [v for v in device.variables if name in (v.name, *v.spellings)]
    if exact:
        return exact[0]
    axes = [v.axis for v in device.variables if v.axis]
    role, axis = split_step_variable(name, axes=axes, roles=())
    folded = [v for v in device.variables if v.axis == axis and (v.role or v.name).lower() == role.lower()]  # fmt: skip
    return folded[0] if len(folded) == 1 else None


def _finite(value: str | int | float) -> bool:
    """Whether *value* is a word or a number a float holds."""
    try:
        return isinstance(value, str) or math.isfinite(value)
    except OverflowError:  # an integer past every float
        return False


def check_problem(step: SetupCheckStep, var: Variable) -> str | None:
    """Why *var* never reads what *step* expects (a text's words are the DB's, no proof); ``None``: it may, or what it reads is not known."""
    value, slack = step.expected, step.tolerance
    if not _finite(value):
        return "the number is infinite, or too large"
    words = var.reads if var.kind == "number" else var.options
    if words:
        if any(setup_value_matches(value, word, slack) for word in words):
            return None
        return _unlisted(value, var) if var.kind == "text" else f"{var.name} reads one of {', '.join(words)}, not {value!r}"  # fmt: skip
    if words is None or var.kind != "number":
        return None
    if isinstance(value, str):
        return f"{var.name} reads a number, not the word {value!r}"
    if var.integer and not setup_value_matches(value, round(value), slack):
        return f"{var.name} reads a whole number, not {value!r}"
    return None


def _unlisted(value: str | int | float, var: Variable) -> str:
    """What is said of a word the DB does not list for a LabVIEW choice served as text: no more than a doubt, since nothing refuses it and the DB's list may be old."""
    return f"{value!r} is not one of the words the GEECS DB lists for {var.name}: {', '.join(var.options)}"  # fmt: skip


def _set_word(value: str | int | float, var: Variable) -> tuple[str, bool] | None:
    """:func:`set_finding` for a choice or a text; a number picks a choice by position."""
    states = var.options
    if isinstance(value, str):
        if states and value not in states:
            if var.kind == "text":
                return _unlisted(value, var), False
            return f"{var.name} takes one of {', '.join(states)}, not {value!r}", True
        return None
    whole = value == int(value) and value >= 0
    if var.kind == "choice" and whole and (not states or value < len(states)):
        state = f" ({states[int(value)]})" if states else ""
        return f"{value!r} is sent as a position{state}: write the word", False
    return f"{var.name} takes a word, not the number {value!r}", True


def set_finding(value: str | int | float, var: Variable) -> tuple[str, bool] | None:
    """What is wrong with setting *var* to *value*, and whether it is a problem (else a warning)."""
    if not _finite(value):
        return "the number is infinite, or too large", True
    if var.kind != "number":
        return _set_word(value, var)
    if isinstance(value, str):
        return f"{var.name} takes a number, not the word {value!r}", True
    if var.integer and value != int(value):
        return f"{var.name} takes a whole number, not {value!r}", True
    low, high = var.min, var.max
    past = low if low is not None and value < low else high if high is not None and value > high else None  # fmt: skip
    if past is not None:
        return f"{value!r} is past {var.name}'s limit, {past} {var.units}".rstrip(), True  # fmt: skip
    if low is None or high is None:
        return f"no limits known now for {var.name}; the Control Room refuses a write without limits", False  # fmt: skip
    return None


def _written_word(value: str, var: Variable, source: str) -> tuple[str, bool] | None:
    """:func:`write_finding` for a state's name or a text."""
    text = value.strip() if source == "gateway" else value
    words = var.reads if var.kind == "number" else var.options
    if not words:
        unknown = "takes any text" if var.kind == "text" else "has states whose names are not known now"  # fmt: skip
        return f"{value!r} was not judged: {var.name} {unknown}", False
    if text in words:
        return None
    if var.kind == "text":
        return _unlisted(value, var), False
    number = _number(text)
    if source == "gateway" and var.kind == "choice" and number is not None:
        numeric = [n for n in map(_number, words) if n is not None]
        if number in numeric:  # the gateway takes "2.0" for the state 2
            return None
        if not numeric and _finite(number):
            return _set_word(number, var)
    return f"{var.name} takes one of {', '.join(words)}, not {value!r}", True


def write_finding(value: str, var: Variable, source: str) -> tuple[str, bool] | None:
    """:func:`set_finding` for a trigger profile's write of *value*, the text the worker sends."""
    if var.trigger == "word":
        return _written_word(value, var, source)
    number = _number(value)
    if var.trigger == "command" and isinstance(number, float):  # "1.0" too
        return f"{var.name} takes a whole number, not {value!r}", True
    found = set_finding(value if number is None else number, var)
    return found if found and found[1] else None  # the worker needs no limits


def _number(text: str) -> int | float | None:
    """The number *text* is, as it was typed (``9``, never ``9.0``), else ``None``."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            continue
    return None


def _written_variable(device: Device, name: str) -> Variable | None:
    """The variable a write's *name* means: on a LabVIEW device by its PV name, which folds case and punctuation."""
    if device.source == "native":
        return find_variable(device, name)
    exact = [v for v in device.variables if v.name == name]
    folded = [v for v in device.variables if normalize_component(v.name) == normalize_component(name)]  # fmt: skip
    return next(iter(exact + folded), None)


def _judge_write(
    write: TriggerWrite, device: Device, doubt: str, why: str
) -> Iterator[tuple[str, str, bool]]:
    """A trigger profile's write to a listed device."""
    proven, native = not doubt, device.source == "native"
    if device.trigger_by_gateway:
        yield "device", f"{device.name} was not checked: it is not in the EPICS device registry yet, so the scan worker writes it as a LabVIEW device, by its GEECS names", False  # fmt: skip
        return
    var = _written_variable(device, write.variable)
    if var is None:
        yield "variable", f"{device.name} has no variable {write.variable!r}{doubt or why}", proven  # fmt: skip
        return
    if write.variable != var.name:
        yield "variable", f"{device.name} has no variable {write.variable!r}: it is spelled {var.name}{doubt}", proven and native  # fmt: skip
        if native:
            return
    if var.trigger is not None:
        if found := write_finding(write.value, var, device.source):
            yield "value", *found
    elif var.writable:
        yield "variable", f"a trigger profile cannot write {var.name}: the scan worker takes no such write{doubt}", proven  # fmt: skip
    else:
        instead = f": write {var.set_as}" if var.set_as else ""
        yield "variable", f"{var.name} is read only{instead}{doubt}", proven


def _judge_step(
    step: SetupSetStep | SetupCheckStep, device: Device, doubt: str, why: str
) -> Iterator[tuple[str, str, bool]]:
    """A setup's set or check step on a listed device."""
    var = find_variable(device, step.variable)
    if var is None:
        yield "variable", f"{device.name} has no variable {step.variable!r}{doubt or why}", not doubt  # fmt: skip
        return
    if isinstance(step, SetupCheckStep):
        if var.readback_pv is None:
            yield "variable", f"{var.name} is written only: nothing reads it back", True
        elif said := check_problem(step, var):
            yield "expected", said, var.kind != "text"
        return
    if not var.writable:
        target = next((v for v in device.variables if v.name == var.set_as), None)
        if target is None:
            yield "variable", f"{var.name} is read only{doubt}", not doubt
            return
        var = target
    if found := set_finding(step.value, var):
        yield "value", *found


def _not_judged(name: str, listed: DeviceList) -> str:
    """What is said of a device the list leaves out."""
    return f"{name} could not be judged: its device files do not agree on it, or give no axes ({listed.detail})"  # fmt: skip


def _judge(
    step: SetupSetStep | SetupCheckStep | TriggerWrite, listed: DeviceList
) -> Iterator[tuple[str, str, bool]]:
    """Each finding on one step or write: the field, what is wrong, and whether it is a problem."""
    proven, write = listed.complete, isinstance(step, TriggerWrite)
    why = f" ({listed.detail})" if listed.detail else ""
    doubt = "" if proven else f"; the device list is incomplete, so it may still be right{why}"  # fmt: skip
    device = next((d for d in listed.devices if d.name == step.device), None)
    if device is None:
        folded = normalize_component(step.device)
        if any(normalize_component(name) == folded for name in listed.left_out):
            yield "device", _not_judged(step.device, listed), False
            return
        device = next((d for d in listed.devices if normalize_component(d.name) == folded), None)  # fmt: skip
        hint = f": it is spelled {device.name}" if device else ""
        # the gateway takes the worker's write all the same, so its variable is judged too
        works = write and device is not None and (device.source == "gateway" or device.trigger_by_gateway)  # fmt: skip
        yield "device", f"no device {step.device!r}{hint}{doubt or why}", proven and not works  # fmt: skip
        if device is None or not works:
            return
    if device.connected is False and not (write and device.trigger_by_gateway):
        yield "device", f"{device.name} is disconnected now", False
    if isinstance(step, TriggerWrite):
        yield from _judge_write(step, device, doubt, why)
    else:
        yield from _judge_step(step, device, doubt, why)


def _binding(device: str) -> str:
    """The name the worker binds a device to: its own when an identifier (case kept), else its PV name."""
    return device if device.isidentifier() else normalize_component(device)


def _unscannable(var: Variable, device: Device) -> str:
    """Why no scan names the listed *var*, and what it takes where that can change."""
    if var.scan_as:
        return f"a scan names {var.name} as {device.name}:{var.scan_as}"
    if not var.writable:
        return f"{var.name} is read only, so it cannot be scanned"
    if var.kind != "number":
        what = "a choice" if var.kind == "choice" else "text"
        return f"{var.name} takes {what}, and only a number can be scanned"
    if device.source == "gateway":
        return f"{var.name} is not a number in the GEECS DB, so it cannot be scanned"
    if var.axis:
        return f"{var.name} cannot be scanned: of a motor, only the axis itself ({var.axis}) can be"  # fmt: skip
    return f"{var.name} cannot be scanned now: a number can be, once its device lists it under EPICS devices for scanning, and only where the device's type can confirm a set or allows one unconfirmed; otherwise it takes a code change"  # fmt: skip


def _judge_target(target: str, listed: DeviceList) -> tuple[str, bool] | None:
    """What is wrong with a scan variable's *target*, and whether it is proven; ``None``: the worker can scan it."""
    name, _, variable = target.partition(":")
    why = f" ({listed.detail})" if listed.detail else ""
    doubt = "" if listed.complete else f"; the device list is incomplete, so it may still be right{why}"  # fmt: skip
    device = next((d for d in listed.devices if _binding(d.name) == _binding(name)), None)  # fmt: skip
    if device is None:
        if any(_binding(left) == _binding(name) for left in listed.left_out):
            return _not_judged(name, listed), False
        names = [*(d.name for d in listed.devices), *listed.left_out]
        near = next((n for n in names if normalize_component(n) == normalize_component(name)), None)  # fmt: skip
        hint = f": it is spelled {near}" if near else ""
        return f"no device {name!r}{hint}{doubt or why}", listed.complete
    wanted = normalize_component(variable)
    if any(v.scan_as and normalize_component(v.scan_as) == wanted for v in device.variables):  # fmt: skip
        return None
    if device.trigger_by_gateway:
        return f"{target} was not checked: {device.name} is not in the EPICS device registry yet, so a scan takes it as a LabVIEW device, by its GEECS names", False  # fmt: skip
    var = find_variable(device, variable) or _written_variable(device, variable)
    if var is None:
        return f"{device.name} has no variable {variable!r}{doubt or why}", listed.complete  # fmt: skip
    return f"{_unscannable(var, device)}{doubt}", listed.complete


def _says(listed: DeviceList, field: str) -> bool:
    """Whether every variable of the list gives *field* (an older scanner's does not)."""
    return all(field in v.model_fields_set for d in listed.devices for v in d.variables)  # fmt: skip


#: What a kind needs the list to say, and what an older scanner's list then does not.
_NEEDS: dict[type, tuple[str, str]] = {
    TriggerProfile: ("trigger", "what a trigger profile may write"),
    ScanVariables: ("scan_as", "what can be scanned"),
}


def check_devices(document: Setup | TriggerProfile | ScanVariables, listed: DeviceList) -> DeviceCheck:  # fmt: skip
    """Judge each ``set`` and ``check`` step of a setup, each write of a trigger profile, or each scan variable's target by *listed*, the scanner's device list; name the setups a setup applies."""
    field, what = _NEEDS.get(type(document), ("", ""))
    if field and not _says(listed, field):
        return DeviceCheck(detail=f"the scanner is an older version, whose device list does not say {what}")  # fmt: skip
    out = DeviceCheck(checked=True, detail="" if listed.complete else listed.detail)
    if isinstance(document, ScanVariables):
        out.judged = len(document.variables)
        for name, variable in document.variables.items():
            if found := _judge_target(variable.target, listed):
                into = out.problems if found[1] else out.warnings
                into.append(Finding(loc=["variables", name, "target"], msg=found[0]))
        return out
    steps: list[tuple[list[str | int], object]]
    if isinstance(document, TriggerProfile):
        steps = [(["states", state.value, i], w) for state, writes in document.states.items() for i, w in enumerate(writes)]  # fmt: skip
    else:
        steps = [(["steps", i], step) for i, step in enumerate(document.steps)]
    for at, step in steps:
        if isinstance(step, SetupApplyStep) and step.setup not in out.applied:
            out.applied.append(step.setup)
        if isinstance(step, (SetupSetStep, SetupCheckStep, TriggerWrite)):
            out.judged += 1
            for field, msg, proven in _judge(step, listed):
                into = out.problems if proven else out.warnings
                into.append(Finding(loc=[*at, field], msg=msg))
    return out
