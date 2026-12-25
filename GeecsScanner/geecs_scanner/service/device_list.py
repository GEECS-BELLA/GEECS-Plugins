"""Every device of the experiment with its variables: the one list any picker or validator uses.

Two sources, and either may fail without losing the other: the experiment's
device files (native EPICS devices, by family role) and the GEECS DB (the
LabVIEW devices, the CA gateway's served set). A device in both is native,
whatever the DB still says of it.

A variable's name is what a setup stores. The spellings are GEECS-Schemas'
grammar run forward and kept only where ``step_role`` reads them back as the
same role and axis, so this list and the module that writes a setup cannot
disagree. What a write may name is ``writable_roles``, the module's own rule;
its readback PV is :func:`.native_readback.readback_pv`, the readback route's:
none for a variable that is written only (a stop, a reset). What a trigger
profile may write (``trigger``) is the scan worker's own resolution of such a
write, which takes less: a setpoint device's roles it can confirm, and of those
the ones this device lets be written. That resolution reads the registry
alone, so a device of the panel file that is not in it yet, and is in the GEECS
DB, is written through the gateway by its DB names (``trigger_by_gateway``).

What a scan or a move may name is ``scan_as``, on the variable it writes: a
numeric settable of the GEECS DB, or a native device's scan axis
(:func:`.native_axes.native_axes`). The **scannable view** is those variables
alone, asking the IOCs for nothing else. It follows the registry alone, as the
worker's binding does: the panel file gives a device's description and aliases
there, and what it omits, allows or contradicts changes no name. A device of
the panel file alone is still scanned by its DB names.

Metadata the files and the DB do not give (a writable's units, limits or
options, the words a native bit reads as) and whether each device is connected
are one batched CA read per request; a PV that does not answer costs its own
fields alone. A channel takes longer to connect than one request waits, so
:meth:`DeviceList.warm` asks ahead of the first one.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

from geecs_scanner.service.ca_thread import CA_THREAD
from geecs_scanner.service.db_read import CachedDbRead
from geecs_scanner.service.models import DeviceListOut, DeviceOut, DeviceVariableOut
from geecs_scanner.service.native_axes import native_axes
from geecs_scanner.service.native_readback import (
    DeviceFiles,
    NoReadback,
    device_prefix,
    readback_pv,
)
from geecs_scanner.service.readback import not_live

logger = logging.getLogger(__name__)

#: Reads a warm-up makes at most, and the seconds it waits after one a source did not answer.
WARM_TRIES, WARM_PAUSE_S = 10, 5.0

#: Reads each PV's control metadata (``None`` per PV that did not answer).
CtrlReader = Callable[[Sequence[str]], Sequence[Any]]

#: What each PV of the live read fills in, given its reading (``None``: no answer), and whether the scannable view needs it.
_Asks = list[tuple[str, Callable[[Any], None], bool]]

#: What a trigger profile's write gives, by the scan worker's kind of value.
_PROFILE_GIVES = {"enum": "word", "numeric": "number", "command": "command"}

#: EPICS alarm status of a record that was never processed.
_UDF = 17


class _Sources:
    """What the sources answered: why a part is missing, and whether each was ever read."""

    def __init__(self) -> None:
        self.details: list[str] = []
        self.complete = True

    def take(self, value: Any, why: str) -> Any:  # Any: the source's document or rows
        """*value*, noting *why* it is not read now; ``None`` with a reason was never read."""
        if why:
            self.details.append(why)
            self.complete = self.complete and value is not None
        return value


def _metadata(
    role: Any,
    ctrl: Any,  # Any: geecs_schemas.Role; a reading, or None
) -> tuple[str, Optional[float], Optional[float]]:
    """Units and limits by the schema's precedence; equal limits are none.

    Units: the record's ``EGU`` wins when it has one, else the role's
    (``Role.units``: "where the record carries none").  Limits: the role's
    own where the family gives them (the bridge's bounds where the record
    enforces none), else the control limits — GeecsCanopy's gate's order.
    """
    record_units = str(getattr(ctrl, "units", "") or "").strip()
    units = record_units or role.units or ""
    low, high = role.limits or (
        getattr(ctrl, "lower_ctrl_limit", None),
        getattr(ctrl, "upper_ctrl_limit", None),
    )
    try:
        low, high = float(low), float(high)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(units or "").strip(), None, None
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        return str(units or "").strip(), None, None
    return str(units or "").strip(), low, high


def _hazard(
    policy: Any,  # Any: OperatorPolicy, None: never read
    device: str,
    family: Optional[str],
    role: str,
) -> bool:
    """Whether the policy asks the confirm for *role*; with the family unknown, whether it does for any family; with no policy, always."""
    if policy is None:
        return True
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
    """Whether the family leaves out what an editor of this writable, or a scan of it, needs."""
    if (
        not (out.writable or out.scan_as)
        or role.type in ("bit", "command")
        or out.kind == "text"
    ):
        return False
    return not (role.choices if out.kind == "choice" else role.limits and role.units)


def _fill_reads(out: DeviceVariableOut) -> Callable[[Any], None]:
    """What a reading of a bit's own record adds: its states' names, none where the record is a plain number."""

    def fill(reading: Any) -> None:
        if reading is not None:
            out.reads = [str(o) for o in getattr(reading, "enums", None) or ()]

    return fill


def _connected(out: DeviceOut, *, state: bool) -> Callable[[Any], None]:
    """Judge *out* by a reading: marked INVALID is disconnected, and so is a connection *state* that reads 0; a record never processed says nothing."""

    def judge(reading: Any) -> None:
        undefined = not_live(reading) and getattr(reading, "status", 0) == _UDF
        if reading is not None and not undefined:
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
        *,
        db: Any = None,
        read_ctrl: Optional[CtrlReader] = None,
    ) -> None:
        self._experiment = experiment
        self._files = DeviceFiles(resolver)
        self._rows = CachedDbRead(
            lambda db: dict(db.get_experiment_device_variables(experiment)),
            what="device variables",
            db=db,
        )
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
        self._rows.forget()
        self._served.forget()

    def devices(self, *, scannable: bool = False) -> DeviceListOut:
        """Both sources' devices by name, with the live metadata, and why a part is missing; *scannable*: only what can be scanned."""
        return self._read(scannable=scannable)[0]

    def warm(self, *, pause: Callable[[float], None] = time.sleep) -> None:
        """Read the list until its PVs have connected: every source read, and nothing new answering (or :data:`WARM_TRIES`)."""
        silent: Optional[set[str]] = None
        start = time.monotonic()
        for tries in range(1, WARM_TRIES + 1):
            before = silent
            out, asked, silent = self._read()
            if not out.complete or (asked and len(silent) == asked):
                if tries < WARM_TRIES:  # a source is down, or the whole read failed
                    pause(WARM_PAUSE_S)
            elif not silent or (before is not None and before <= silent):
                break
        logger.info(
            "device list warmed in %.1f s (%d reads): %d of %d PVs did not answer%s",
            time.monotonic() - start,
            tries,
            len(silent or ()),
            asked,
            "" if out.complete else f"; incomplete: {out.detail}",
        )

    def _read(self, *, scannable: bool = False) -> tuple[DeviceListOut, int, set[str]]:  # fmt: skip
        """The list, how many PVs it asked, and those that did not answer."""
        from geecs_core.pv_naming import normalize_component
        from geecs_schemas import OperatorPolicy

        sources = _Sources()
        details = sources.details
        policy = sources.take(
            *self._files.document("resolve_operator_policy", "operator policy")
        )
        if policy is None and sources.complete:  # this resolver has none
            policy = OperatorPolicy()
        asks: _Asks = []
        native, named, left_out, registered = self._native(policy, asks, sources, scannable=scannable)  # fmt: skip
        rows = sources.take(*self._rows.get())
        in_registry = {normalize_component(name) for name in registered or ()}
        owned = {normalize_component(name) for name in named}
        both = sorted(d for d in rows or () if normalize_component(d) in owned)
        if both:
            details.append(f"in the GEECS DB too, taken as native: {', '.join(both)}")
        if refused := [d for d in both if normalize_component(d) in in_registry]:
            details.append(f"the worker refuses to open while the GEECS DB enables a device of the native device registry: {', '.join(refused)}")  # fmt: skip
        mine = {d: r for d, r in (rows or {}).items() if d not in both}
        in_db = {normalize_component(d) for d in both}
        for device in native:
            here = normalize_component(device.name) in in_db
            # a registry never read says nothing of what is not in it
            absent = registered is not None and device.name not in registered
            device.trigger_by_gateway = here and absent
        found = native + (self._gateway(mine, policy, asks, sources) if mine else [])
        if scannable:
            asks = [ask for ask in asks if ask[2]]
            for device in found:
                device.variables = [v for v in device.variables if v.scan_as]
            found = [device for device in found if device.variables]
        pvs = list(dict.fromkeys(pv for pv, _, _ in asks))
        answers = dict(zip(pvs, self._read_ctrl(pvs))) if pvs else {}
        for pv, take, _ in asks:
            take(answers.get(pv))
        found.sort(key=lambda d: d.name.casefold())
        out = DeviceListOut(devices=found, complete=sources.complete, detail="; ".join(details), left_out=left_out)  # fmt: skip
        return out, len(pvs), {pv for pv, answer in answers.items() if answer is None}

    # ------------------------------------------------------- native devices

    def _native(
        self, policy: Any, asks: _Asks, sources: _Sources, *, scannable: bool
    ) -> tuple[list[DeviceOut], list[str], list[str], Optional[set[str]]]:
        """The devices of the two files (*scannable*: the registry's alone), every name in them, those that do not resolve and so are left out, saying why, and the registry's own (``None``: never read)."""
        from geecs_schemas import NativeDevices, PanelDevices

        read = sources.take(*self._files.native())
        native = read or NativeDevices()
        panel = sources.take(*self._files.panel()) or PanelDevices()
        described = panel
        if scannable:  # as the worker binds: the panel file gives words alone
            panel = PanelDevices()
        names = list(dict.fromkeys([*native.devices, *panel.devices]))
        scans = {(a.device, a.axis, a.role): a.variable for a in native_axes(native, self._experiment)}  # fmt: skip
        out, left_out = [], []
        for name in names:
            words = described.names(name)
            try:
                out.append(self._native_device(name, native, panel, policy, asks, scans, words))  # fmt: skip
            except KeyError as exc:  # the files disagree, or give no axes
                sources.details.append(str(exc.args[0]))
                left_out.append(name)
        return out, names, left_out, None if read is None else set(native.devices)

    def _native_device(
        self,
        name: str,
        native: Any,
        panel: Any,
        policy: Any,
        asks: _Asks,
        scans: Mapping[tuple[str, Optional[str], str], str],
        words: Any,  # Any: geecs_schemas DeviceNames
    ) -> DeviceOut:
        from geecs_bluesky.qs_client import native_profile_writes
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
        # an axis the registry scans stays although the panel omits its role, which there nothing reads or writes
        scanned = {role for device, _, role in scans if device == name}
        listed = [roles.get(r.name, r) for r in family.roles if r.name in roles or r.name in scanned]  # fmt: skip
        prefix = device_prefix(self._experiment, name, panel)
        writable = writable_roles(family, panel.devices.get(name))
        in_profile = native_profile_writes(name, self._experiment, native, panel)
        # an alias names a scan axis: a motor's axis, or a settable by its record
        aliased = {}
        for record, alias in words.aliases.items():
            role = family.setpoint_role_for(record) or family.open_loop_role(record)
            aliased[role.name if role and not axes else record] = alias
        out = DeviceOut(name=name, source="native", family=family.template, description=words.description)  # fmt: skip
        for axis, role in role_places(listed, axes):
            spellings = _spellings(role, axis, listed, axes)
            if role.type in ("array", "image") or not spellings:
                continue
            write = role.name in writable
            scan_as = scans.get((name, axis, role.name))
            read: Optional[str] = None
            try:
                if role.name in roles:
                    read = readback_pv(prefix, axis, role, roles, axes)
            except NoReadback:
                if not write:
                    continue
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
                trigger=_PROFILE_GIVES.get(in_profile.get(role.name, ""))
                if write and not axis
                else None,
                scan_as=scan_as,
                readback_pv=read,
                setpoint_pv=role_pv(prefix, axis, role, write=True) if write else None,
                **_kind(role),
            )
            out.variables.append(var)
            if _needs_live(var, role):
                asks.append((role_pv(prefix, axis, role, write=True), _fill(var, role), bool(scan_as)))  # fmt: skip
            if read and role.type in ("bit", "command"):
                var.reads = None
                # a check reads the role's own record, a request's too
                asks.append((role_pv(prefix, axis, role), _fill_reads(var), False))
        # its own `connected` role says it, else how its first readable variable reads
        state = next((v for v in out.variables if v.role == DEVICE_STATUS_VARIABLE), None)  # fmt: skip
        readable = [v.readback_pv for v in out.variables if v.readback_pv]
        probe = state.readback_pv if state else next(iter(readable), None)
        if probe:
            asks.append((probe, _connected(out, state=state is not None), False))
        return out

    # ------------------------------------------------------ LabVIEW devices

    def _gateway(
        self,
        rows: Mapping[str, Sequence[Any]],  # Any: VariableMeta
        policy: Any,
        asks: _Asks,
        sources: _Sources,
    ) -> list[DeviceOut]:
        """The CA gateway's served set of *rows* and each device's ``connected``; without the DB's get-list, the settables alone."""
        from geecs_core.db.served_set import served_variables
        from geecs_core.pv_naming import DEVICE_STATUS_VARIABLE, device_status_pv

        served, why = self._served.get()
        monitored, types = served or ({}, None)
        missing = "" if served else " (families and read-only variables are missing)"
        sources.take(served, why and why + missing)
        out = []
        for name, variables in served_variables(rows, monitored).items():
            family = None if types is None else types.get(name)
            device = DeviceOut(name=name, source="gateway", family=family or "")
            for var in variables:
                # a path is long text, listed for its writes alone
                if var.settable or var.vartype != "path":
                    device.variables.append(self._served_out(name, family, var, policy))
            status = device_status_pv(self._experiment, name)
            if all(v.name != DEVICE_STATUS_VARIABLE for v in device.variables):
                device.variables.append(
                    DeviceVariableOut(
                        name=DEVICE_STATUS_VARIABLE,
                        label=DEVICE_STATUS_VARIABLE,
                        kind="choice",
                        options=["Disconnected", "Connected"],
                        readback_pv=status,
                    )
                )
            asks.append((status, _connected(device, state=True), False))
            out.append(device)
        return out

    def _served_out(
        self,
        device: str,
        family: Optional[str],
        var: Any,  # Any: ServedVariable
        policy: Any,
    ) -> DeviceVariableOut:
        from geecs_core.db.variable_types import choice_options, effective_vartype
        from geecs_core.pv_naming import pv_name, setpoint_pv

        read = pv_name(self._experiment, device, var.name)
        # a choice past CA's enum limits is served as text, and still takes its options alone
        choices = var.row.get("choices")
        choice = effective_vartype(var.row.get("variabletype"), choices) == "choice"
        low, high = var.limits or (None, None)
        return DeviceVariableOut(
            name=var.name,
            label=var.name,
            alias=str(var.row.get("alias") or "").strip(),
            units=str(var.row.get("units") or "").strip(),
            kind={"choice": "choice", "string": "text", "path": "text"}.get(
                var.vartype, "number"
            ),
            options=choice_options(choices) if choice else [],
            min=low,
            max=high,
            writable=var.settable,
            trigger=None
            if not var.settable
            else "word"
            if var.vartype in ("choice", "string", "path")
            else "number",
            hazard=var.settable and _hazard(policy, device, family, var.name),
            scan_as=(var.name.strip() or None)
            if var.settable and var.vartype == "numeric"
            else None,
            readback_pv=read,
            setpoint_pv=setpoint_pv(read) if var.settable else None,
        )
