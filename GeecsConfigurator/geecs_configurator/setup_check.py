"""A setup's steps against the devices as the scanner lists them (``GET /api/device-list``): pure, no request made here.

- A **problem** is a step that cannot do what it says: a name the list does
  not hold, a set on something read only, a check on something with no
  readback, a value the variable never takes or never reads.
- A **warning** is a step that may be right: its device is disconnected now,
  no limits are known for the number it sets, it sets a choice by position,
  or the list is not ``complete``, so a missing or read-only name proves
  nothing.
- What else the list does not know (``connected``, a choice's options, what a
  bit reads as) is no finding.

What is right is what the Control Room accepts (``geecs_canopy``'s gates and
its check); the queue worker takes fewer names. An ``apply`` step is not
followed, only counted.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from geecs_schemas import (
    Setup,
    SetupApplyStep,
    SetupCheckStep,
    SetupSetStep,
    setup_value_matches,
    split_step_variable,
)
from pydantic import BaseModel, Field


class Variable(BaseModel):
    """What the check reads of one listed variable; every field is required, so a renamed one fails."""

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
    readback_pv: str | None


class Device(BaseModel):
    """What the check reads of one listed device."""

    name: str
    connected: bool | None
    variables: list[Variable]


class DeviceList(BaseModel):
    """The scanner's device list, as far as the check reads it."""

    devices: list[Device]
    complete: bool
    detail: str


class Finding(BaseModel):
    """One finding at a step's field, in the shape the form draws an error."""

    loc: list[str | int]
    msg: str


class DeviceCheck(BaseModel):
    """What the devices say of a setup."""

    checked: bool = Field(default=False, description="false: not judged, `detail` why")
    problems: list[Finding] = []
    warnings: list[Finding] = []
    judged: int = Field(default=0, description="The set and check steps judged")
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
    """Why *var* never reads what *step* expects; ``None``: it may, or what it reads is not known."""
    value, slack = step.expected, step.tolerance
    if not _finite(value):
        return "the number is infinite, or too large"
    words = var.reads if var.kind == "number" else var.options
    if words:
        if any(setup_value_matches(value, word, slack) for word in words):
            return None
        return f"{var.name} reads one of {', '.join(words)}, not {value!r}"
    if words is None or var.kind != "number":
        return None
    if isinstance(value, str):
        return f"{var.name} reads a number, not the word {value!r}"
    if var.integer and not setup_value_matches(value, round(value), slack):
        return f"{var.name} reads a whole number, not {value!r}"
    return None


def _set_word(value: str | int | float, var: Variable) -> tuple[str, bool] | None:
    """:func:`set_finding` for a choice or a text; a number picks a choice by position."""
    states = var.options
    if isinstance(value, str):
        if states and value not in states:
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


def _judge(
    step: SetupSetStep | SetupCheckStep, listed: DeviceList
) -> Iterator[tuple[str, str, bool]]:
    """Each finding on one step: the field, what is wrong, and whether it is a problem."""
    proven = listed.complete
    why = f" ({listed.detail})" if listed.detail else ""
    doubt = "" if proven else f"; the device list is incomplete, so it may still be right{why}"  # fmt: skip
    device = next((d for d in listed.devices if d.name == step.device), None)
    if device is None:
        near = next((d.name for d in listed.devices if d.name.lower() == step.device.lower()), None)  # fmt: skip
        hint = f": it is spelled {near}" if near else ""
        yield "device", f"no device {step.device!r}{hint}{doubt or why}", proven
        return
    if device.connected is False:
        yield "device", f"{device.name} is disconnected now", False
    var = find_variable(device, step.variable)
    if var is None:
        yield "variable", f"{device.name} has no variable {step.variable!r}{doubt or why}", proven  # fmt: skip
        return
    if isinstance(step, SetupCheckStep):
        if var.readback_pv is None:
            yield "variable", f"{var.name} is written only: nothing reads it back", True
        elif said := check_problem(step, var):
            yield "expected", said, True
        return
    if not var.writable:
        target = next((v for v in device.variables if v.name == var.set_as), None)
        if target is None:
            yield "variable", f"{var.name} is read only{doubt}", proven
            return
        var = target
    if found := set_finding(step.value, var):
        yield "value", *found


def check_setup(setup: Setup, listed: DeviceList) -> DeviceCheck:
    """Judge each ``set`` and ``check`` step of *setup* by *listed*, the scanner's device list, and name the setups it applies."""
    out = DeviceCheck(checked=True, detail="" if listed.complete else listed.detail)
    for i, step in enumerate(setup.steps):
        if isinstance(step, SetupApplyStep) and step.setup not in out.applied:
            out.applied.append(step.setup)
        if isinstance(step, (SetupSetStep, SetupCheckStep)):
            out.judged += 1
            for field, msg, proven in _judge(step, listed):
                into = out.problems if proven else out.warnings
                into.append(Finding(loc=["steps", i, field], msg=msg))
    return out
