"""Every device of the experiment with its variables: the one list any picker or validator uses.

Two sources, and either may fail without losing the other: the experiment's
device files (native EPICS devices, by family role) and the GEECS DB (the
LabVIEW devices, the CA gateway's served set). A device in both is native,
whatever the DB still says of it.

A variable's name is what a setup stores. The spellings are GEECS-Schemas'
grammar run forward and kept only where ``step_role`` reads them back as the
same role and axis, so this list and the module that writes a setup cannot
disagree. What a write may name is ``writable_roles``, the module's own rule;
its readback PV is :func:`.native_readback.readback_pv`, the readback route's.

Metadata the files and the DB do not give (a writable's units, limits or
options) and whether each device is connected are one batched CA read per
request; a PV that does not answer costs its own fields alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

from geecs_scanner.service.ca_thread import CA_THREAD
from geecs_scanner.service.models import DeviceListOut, DeviceOut, DeviceVariableOut
from geecs_scanner.service.native_readback import (
    DeviceFiles,
    NoReadback,
    device_prefix,
    readback_pv,
)
from geecs_scanner.service.native_settables import CtrlReader, _metadata
from geecs_scanner.service.readback import not_live
from geecs_scanner.service.settables import CachedDbRead, DbSettables

#: What each PV of the live read fills in, given its reading (``None``: no answer).
_Asks = list[tuple[str, Callable[[Any], None]]]


def _hazard(
    policy: Any,  # Any: OperatorPolicy
    device: str,
    family: Optional[str],
    role: str,
) -> bool:
    """Whether the policy asks the confirm for *role*; with the family unknown, whether it does for any family."""
    unknown = [f for rule in policy.hazards for f in rule.families] or [""]
    families = unknown if family is None else [family]
    return any(policy.hazardous(device, f, role) for f in families)


def _spellings(
    role: Any,  # Any: geecs_schemas.Role
    axis: Optional[str],
    roles: Sequence[Any],
    axes: Sequence[str],
) -> list[str]:
    """Every name a step may give *role* on *axis*, the canonical one first (a bare axis for its own setpoint)."""
    from geecs_schemas import step_role, step_variable

    names = ([axis] if axis else []) + [step_variable(role.name, axis)]
    return [n for n in names if step_role(n, axes=axes, roles=roles) == (role, axis)]


def _kind(role: Any) -> dict[str, Any]:  # Any: geecs_schemas.Role
    """The value a role takes: a choice by its state's name, text, a 0/1 number for a bit or a press, else a number."""
    if role.type == "enum":
        return {"kind": "choice", "options": role.choices or []}
    if role.text:
        return {"kind": "text"}
    if role.type in ("bit", "command"):
        return {"kind": "number", "integer": True, "min": 0, "max": 1}
    units, low, high = _metadata(role, None)
    return {"kind": "number", "integer": role.integer, "units": units, "min": low, "max": high}  # fmt: skip


def _fill(out: DeviceVariableOut, role: Any) -> Callable[[Any], None]:
    """What a reading of *role*'s setpoint PV adds: a choice's options, a number's units and limits."""

    def fill(reading: Any) -> None:
        if out.kind == "choice":
            out.options = [str(o) for o in getattr(reading, "enums", None) or ()]
        else:
            out.units, out.min, out.max = _metadata(role, reading)

    return fill


def _needs_live(out: DeviceVariableOut, role: Any) -> bool:
    """Whether the family leaves out what an editor of this writable needs."""
    if not out.writable or role.type in ("bit", "command") or out.kind == "text":
        return False
    return not (role.choices if out.kind == "choice" else role.limits and role.units)


def _connected(out: DeviceOut, *, state: bool) -> Callable[[Any], None]:
    """Judge *out* by a reading: marked INVALID is disconnected, and so is a connection *state* that reads 0."""

    def judge(reading: Any) -> None:
        if reading is not None:
            out.connected = not not_live(reading) and (not state or bool(int(reading)))

    return judge


class DeviceList:
    """The experiment's devices and their variables, from the device files and the GEECS DB.

    Parameters
    ----------
    experiment : str
        The experiment (the DB's and the PV prefix's).
    resolver : ConfigsRepoResolver-like
        Reads the device files and the operator policy, per request.
    roster : DbSettables
        The scanner's one kept read of the DB's variable rows.
    db : GeecsDb-like, optional
        Tests inject a double.
    read_ctrl : callable, optional
        Reads a batch of PVs with their control metadata; the service's CA
        thread by default.
    """

    def __init__(
        self,
        experiment: str,
        resolver: Any,
        roster: DbSettables,
        *,
        db: Any = None,
        read_ctrl: Optional[CtrlReader] = None,
    ) -> None:
        self._experiment = experiment
        self._files = DeviceFiles(resolver)
        self._roster = roster
        self._served = CachedDbRead(
            lambda db: (
                db.get_subscribed_variables(experiment),
                db.get_experiment_device_types(experiment),
            ),
            what="device list",
            db=db,
        )
        self._read_ctrl = read_ctrl or CA_THREAD.read_ctrl

    def forget(self) -> None:
        """Read the DB again on the next request (the files always are)."""
        self._roster.forget()
        self._served.forget()

    def devices(self) -> DeviceListOut:
        """Both sources' devices by name, with the live metadata, and why a part is missing."""
        from geecs_core.pv_naming import normalize_component
        from geecs_schemas import OperatorPolicy

        policy, why = self._files.document("resolve_operator_policy", "operator policy")
        policy = policy or OperatorPolicy()
        details = [why] if why else []
        asks: _Asks = []
        native, named = self._native(policy, asks, details)
        rows, why = self._roster.db_rows()
        details += [why] if why else []
        owned = {normalize_component(name) for name in named}
        both = sorted(d for d in rows or () if normalize_component(d) in owned)
        if both:
            details.append(f"in the GEECS DB too, taken as native: {', '.join(both)}")
        mine = {d: r for d, r in (rows or {}).items() if d not in both}
        found = native + (self._gateway(mine, policy, asks, details) if mine else [])
        pvs = list(dict.fromkeys(pv for pv, _ in asks))
        answers = dict(zip(pvs, self._read_ctrl(pvs))) if pvs else {}
        for pv, take in asks:
            take(answers.get(pv))
        found.sort(key=lambda d: d.name.casefold())
        return DeviceListOut(devices=found, detail="; ".join(details))

    # ------------------------------------------------------- native devices

    def _native(
        self, policy: Any, asks: _Asks, details: list[str]
    ) -> tuple[list[DeviceOut], list[str]]:
        """The devices of the two files, and every name in them; one that does not resolve is left out, saying why."""
        from geecs_schemas import NativeDevices, PanelDevices

        native, panel, why = self._files.read()
        details += why
        native, panel = native or NativeDevices(), panel or PanelDevices()
        names = list(dict.fromkeys([*native.devices, *panel.devices]))
        out = []
        for name in names:
            try:
                out.append(self._native_device(name, native, panel, policy, asks))
            except KeyError as exc:  # the files disagree, or give no axes
                details.append(str(exc.args[0]))
        return out, names

    def _native_device(
        self, name: str, native: Any, panel: Any, policy: Any, asks: _Asks
    ) -> DeviceOut:
        from geecs_core.pv_naming import DEVICE_STATUS_VARIABLE
        from geecs_schemas import (
            load_families,
            role_places,
            role_pv,
            set_role,
            writable_roles,
        )
        from geecs_schemas.screens import device_roles

        family, roles, axes = device_roles(name, load_families(), panel, native)
        listed = list(roles.values())
        prefix = device_prefix(self._experiment, name, panel)
        writable = writable_roles(family, panel.devices.get(name))
        words = panel.names(name)
        # an alias names a scan axis: a motor's axis, or a settable by its record
        aliased = {}
        for record, alias in words.aliases.items():
            role = family.setpoint_role_for(record) or family.open_loop_role(record)
            aliased[role.name if role and not axes else record] = alias
        out = DeviceOut(name=name, source="native", family=family.template, description=words.description)  # fmt: skip
        for axis, role in role_places(listed, axes):
            spellings = _spellings(role, axis, listed, axes)
            try:
                read = readback_pv(prefix, axis, role, roles, axes)
            except NoReadback:
                continue
            if role.type == "image" or not spellings:
                continue
            write = role.name in writable
            setter = set_role(role, axis, listed)
            set_as = setter.name if setter is not role and setter.name in writable else None  # fmt: skip
            # a set by the readback's name asks for a hazard on either name
            written = [role] if write else [role, setter] if set_as else []
            var = DeviceVariableOut(
                name=spellings[0],
                spellings=spellings[1:],
                axis=axis,
                role=role.name,
                label=role.label,
                alias=aliased.get(spellings[0], ""),
                writable=write,
                set_as=set_as,
                hazard=any(
                    r.confirm == "hazard"
                    or _hazard(policy, name, family.template, r.name)
                    for r in written
                ),  # fmt: skip
                readback_pv=read,
                setpoint_pv=role_pv(prefix, axis, role, write=True) if write else None,
                **_kind(role),
            )
            out.variables.append(var)
            if var.setpoint_pv and _needs_live(var, role):
                asks.append((var.setpoint_pv, _fill(var, role)))
        # its own `connected` role says it, else how its first variable reads
        state = next((v for v in out.variables if v.role == DEVICE_STATUS_VARIABLE), None)  # fmt: skip
        if out.variables:
            probe = (state or out.variables[0]).readback_pv
            asks.append((probe, _connected(out, state=state is not None)))
        return out

    # ------------------------------------------------------ LabVIEW devices

    def _gateway(
        self,
        rows: Mapping[str, Sequence[Any]],  # Any: VariableMeta
        policy: Any,
        asks: _Asks,
        details: list[str],
    ) -> list[DeviceOut]:
        """The CA gateway's served set of *rows*; without the DB's get-list, the settables alone."""
        from geecs_core.db.served_set import served_variables
        from geecs_core.pv_naming import device_status_pv

        served, why = self._served.get()
        monitored, types = served or ({}, None)
        if why:
            missing = "" if served else " (families and read-only variables are missing)"  # fmt: skip
            details.append(why + missing)
        out = []
        for name, variables in served_variables(rows, monitored).items():
            family = None if types is None else types.get(name)
            device = DeviceOut(name=name, source="gateway", family=family or "")
            for var in variables:
                if var.vartype != "path":  # served as a long text
                    device.variables.append(self._served_out(name, family, var, policy))
            status = device_status_pv(self._experiment, name)
            asks.append((status, _connected(device, state=True)))
            out.append(device)
        return out

    def _served_out(
        self,
        device: str,
        family: Optional[str],
        var: Any,  # Any: ServedVariable
        policy: Any,
    ) -> DeviceVariableOut:
        from geecs_core.db.variable_types import enum_choices
        from geecs_core.pv_naming import pv_name, setpoint_pv

        read = pv_name(self._experiment, device, var.name)
        choice = var.vartype == "choice"
        low, high = var.limits or (None, None)
        return DeviceVariableOut(
            name=var.name,
            label=var.name,
            alias=str(var.row.get("alias") or "").strip(),
            units=str(var.row.get("units") or "").strip(),
            kind={"choice": "choice", "string": "text"}.get(var.vartype, "number"),
            options=enum_choices(var.row.get("choices")) or [] if choice else [],
            min=low,
            max=high,
            writable=var.settable,
            hazard=var.settable and _hazard(policy, device, family, var.name),
            readback_pv=read,
            setpoint_pv=setpoint_pv(read) if var.settable else None,
        )
