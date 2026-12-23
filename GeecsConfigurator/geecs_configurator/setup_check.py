"""A setup's steps against the devices as the scanner lists them (``GET /api/device-list``): pure, no request made here.

- A **problem** is a step that cannot do what it says: a name the list does
  not hold, a set on something read only, a check on something with no
  readback, a value the variable never takes or never reads.
- A **warning** is a step that may be right: its device is disconnected now,
  or the list is not ``complete``, so a missing or read-only name proves
  nothing.
- What the list does not know (``connected``, a limit, a choice's options)
  is no finding.

Each setup is judged as its own document: an ``apply`` step is not followed.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from geecs_schemas import (
    Setup,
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


def value_problem(
    value: str | int | float, var: Variable, *, tolerance: float | None = None
) -> str | None:
    """Why *value* is none *var* takes (a set), or none it can read within *tolerance* (a check); ``None``: no objection."""
    check = tolerance is not None
    verb, slack = ("reads", tolerance or 0.0) if check else ("takes", 0.0)
    if not isinstance(value, str) and not math.isfinite(value):
        return f"{value!r} is not a finite number"
    if var.kind != "number":
        # a check compares a number with a word that reads as one ("1"); a set of a number would pick by position
        fits = [o for o in var.options if (setup_value_matches(value, o, slack) if check else value == o)]  # fmt: skip
        if var.options and not fits:
            return f"{var.name} {verb} one of {', '.join(var.options)}, not {value!r}"
        if not check and not isinstance(value, str):
            return f"{var.name} takes a word, not the number {value!r}"
        return None
    if isinstance(value, str):
        return f"{var.name} {verb} a number, not the word {value!r}"
    if var.integer and not setup_value_matches(value, round(value), slack):
        return f"{var.name} {verb} a whole number, not {value!r}"
    nearest = value if var.min is None else max(value, var.min)
    nearest = nearest if var.max is None else min(nearest, var.max)
    if not setup_value_matches(value, nearest, slack):
        return f"{value!r} is past {var.name}'s limit, {nearest} {var.units}".rstrip()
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
        elif said := value_problem(step.expected, var, tolerance=step.tolerance):
            yield "expected", said, True
        return
    if not var.writable:
        target = next((v for v in device.variables if v.name == var.set_as), None)
        if target is None:
            yield "variable", f"{var.name} is read only{doubt}", proven
            return
        var = target
    if said := value_problem(step.value, var):
        yield "value", said, True


def check_setup(setup: Setup, listed: DeviceList) -> DeviceCheck:
    """Judge each ``set`` and ``check`` step of *setup* by *listed*, the scanner's device list."""
    out = DeviceCheck(checked=True, detail="" if listed.complete else listed.detail)
    for i, step in enumerate(setup.steps):
        if isinstance(step, (SetupSetStep, SetupCheckStep)):
            for field, msg, proven in _judge(step, listed):
                into = out.problems if proven else out.warnings
                into.append(Finding(loc=["steps", i, field], msg=msg))
    return out
