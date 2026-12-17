"""The native EPICS devices' scan axes — the registry's half of the movable panel's list.

A device served by its own IOC is not in the GEECS DB: it is listed in the
experiment's ``native_devices.yaml`` (GEECS-Schemas ``NativeDevices``), read
here on every request through the same resolver call the worker opens its
environment with (``ConfigsRepoResolver.resolve_native_devices``), so the
picker lists what the worker binds, never a second list, and follows a
configurator apply as the worker's reopen does.

Every record name comes from the device's family file (GEECS-Schemas, the
one home for device facts), never from a per-kind table here.  An axis's
**set role** is the family's setpoint role confirmed on a readback within
a set tolerance (a ``readback`` and a ``tolerance_by``): for a
``setpoint_device`` the role for each ``settables`` key
(:meth:`FamilyFile.setpoint_role_for`, the rule the registry validates
by), for an ``epics_motor`` — a per-axis family — its one such role, under
each axis.  So a supply's ``current`` is written at ``current:SP`` and read
back at ``current``; a motor axis ``m1`` at ``m1.VAL`` and ``m1.RBV``.
An open-loop settable (``confirm: none``) has no such role: its set role is
:meth:`FamilyFile.open_loop_role`, read back at the record it writes.
Cameras and witnesses have no axes.  An axis's alias is the registry
entry's (``aliases``, by axis), the native counterpart of the GEECS DB's
per-instance ``variable.alias``, so a native axis sorts alias-first beside
the DB's.

Units are the record's ``EGU``, else the set role's ``units``; limits the
role's own ``limits`` where the family gives them, else the record's — both
from the setpoint PV's control metadata, one
``FORMAT_CTRL`` read per axis, the source GeecsCanopy's write gate bounds
by (an ``ao``'s ``DRVL``/``DRVH``, a motor record's ``LLM``/``HLM``, and
``EGU``); equal limits are none.  Read on every request in one batch, so
they are never stale; an axis whose IOC does not answer lists without them.
The read runs on this module's own persistent loop (:class:`_CaThread`):
the route is on the threadpool, never the app's loop, and GeecsBluesky's
one-shot reader (``devices/ca/oneshot``) is behind the scanner's import
contracts.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import Any, Optional

from geecs_core.exceptions import GeecsError

logger = logging.getLogger(__name__)

#: One CA budget for every metadata read of a request, all axes at once.
META_TIMEOUT_S = 1.0

#: What an unreadable registry raises: the resolver's configuration error
#: (GEECS-Core's base), a file it cannot read, a document that does not validate.
_REGISTRY_ERRORS = (GeecsError, OSError, ValueError)

#: Reads each setpoint PV's control metadata (``None`` per PV that did not answer).
CtrlReader = Callable[[Sequence[str]], Sequence[Any]]


@dataclass(frozen=True)
class NativeAxis:
    """One scan axis of a native device: its PVs and what its family says of it."""

    device: str
    variable: str
    readback_pv: str
    setpoint_pv: str
    units: Optional[str] = None  #: the set role's own, when the family gives them
    limits: Optional[tuple[float, float]] = None
    alias: str = ""  #: the registry entry's short name for the axis; ``""`` when none


def _set_role(family: Any, record: Optional[str]) -> Any:
    """The family's setpoint role confirmed on a readback within a tolerance: *record*'s, or a per-axis family's one."""
    if record is not None:
        return family.setpoint_role_for(record)
    roles = [
        r
        for r in family.roles
        if r.type == "setpoint" and r.readback and r.tolerance_by and not r.shared
    ]
    return roles[0] if len(roles) == 1 else None


def native_axes(registry: Any, experiment: str) -> list[NativeAxis]:
    """Every scan axis of the registry, in registry order (cameras and witnesses have none)."""
    from geecs_core.pv_naming import native_device_prefix
    from geecs_schemas import load_families, role_pv
    from geecs_schemas.epics import EpicsMotor, SetpointDevice

    families = load_families()
    axes: list[NativeAxis] = []
    for device, entry in registry.devices.items():
        if isinstance(entry, EpicsMotor):
            places = [(f"{axis}", axis, None) for axis in entry.axes]
        elif isinstance(entry, SetpointDevice):
            places = [("", record, record) for record in entry.settables]
        else:
            continue
        family = families.get(entry.family_template)
        prefix = native_device_prefix(experiment, device)
        for under, variable, record in places:
            role = _set_role(family, record) if family is not None else None
            readback = None if role is None else family.role(role.readback)
            if (
                role is None
                and family is not None
                and isinstance(entry, SetpointDevice)
                and entry.settables[variable].open_loop
            ):
                # Open loop: the settable is the setpoint record itself, which
                # no role reads back; its "readback" is the record written.
                role = readback = family.open_loop_role(record)
            if role is None:  # the registry validated against the same families
                logger.warning(
                    "native settables: %s:%s: family %r gives no set role; not listed",
                    device,
                    variable,
                    entry.family_template,
                )
                continue
            axes.append(
                NativeAxis(
                    device,
                    variable,
                    role_pv(prefix, under, readback),
                    role_pv(prefix, under, role, write=True),
                    role.units,
                    role.limits,
                    entry.aliases.get(variable, ""),
                )
            )
    return axes


def _metadata(
    axis: NativeAxis, ctrl: Any
) -> tuple[str, Optional[float], Optional[float]]:
    """Units and limits by the schema's precedence; equal limits are none.

    Units: the record's ``EGU`` wins when it has one, else the role's
    (``Role.units``: "where the record carries none").  Limits: the role's
    own where the family gives them (the bridge's bounds where the record
    enforces none), else the control limits — GeecsCanopy's gate's order.
    """
    record_units = str(getattr(ctrl, "units", "") or "").strip()
    units = record_units or axis.units or ""
    low, high = axis.limits or (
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


class _CaThread:
    """A persistent asyncio loop on a daemon thread for the blocking route's CA reads.

    aioca keeps its channels per loop, so one loop for the process (never a
    per-call ``asyncio.run``, which would open and tear down every channel
    each time).  Fail-open: a PV that does not answer, and a read that
    fails as a whole, are ``None``.
    """

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()

    def _ensure(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                threading.Thread(
                    target=loop.run_forever, name="scanner-ca-ctrl", daemon=True
                ).start()
                self._loop = loop
            return self._loop

    def read_ctrl(self, pvs: Sequence[str]) -> list[Any]:
        """Each PV's value with its control metadata (``FORMAT_CTRL``), or ``None``."""
        names = list(pvs)
        try:
            from aioca import FORMAT_CTRL, caget
        except ImportError as exc:  # the ca extra missing: no units, no limits
            logger.warning("native settables: no CA reads: %s", exc)
            return [None] * len(names)

        async def read_all() -> list[Any]:
            results = await caget(
                names, format=FORMAT_CTRL, timeout=META_TIMEOUT_S, throw=False
            )
            return [r if getattr(r, "ok", False) else None for r in results]

        future = asyncio.run_coroutine_threadsafe(read_all(), self._ensure())
        try:
            return future.result(META_TIMEOUT_S + 1.0)
        except (TimeoutError, CancelledError, OSError, RuntimeError) as exc:
            future.cancel()
            logger.warning("native settables: CA read failed: %r", exc)
            return [None] * len(names)


_CA = _CaThread()


class NativeSettables:
    """The registry's scan axes as DB-shaped rows, with the records' units and limits.

    Parameters
    ----------
    resolver : ConfigsRepoResolver-like
        Its ``resolve_native_devices()`` is the worker's own read; a
        resolver without it (the demo's) has no native devices.
    experiment : str
        The PV prefix's experiment.
    read_ctrl : callable, optional
        Reads a batch of setpoint PVs' control metadata (``None`` per PV
        that did not answer); the module's CA thread by default, a double
        in tests.
    """

    def __init__(
        self,
        resolver: Any,
        experiment: str,
        *,
        read_ctrl: Optional[CtrlReader] = None,
    ) -> None:
        self._resolver = resolver
        self._experiment = experiment
        self._read_ctrl = read_ctrl or _CA.read_ctrl
        self._lock = threading.Lock()
        #: ``(device, variable)`` casefolded → readback PV; ``None`` until a registry read succeeds.
        self._readback_pvs: Optional[dict[tuple[str, str], str]] = None

    def _axes(self) -> list[NativeAxis]:
        """Read the registry (raises on an unreadable one) and refresh the readback map."""
        read = getattr(self._resolver, "resolve_native_devices", None)
        axes = native_axes(read(), self._experiment) if read is not None else []
        with self._lock:
            self._readback_pvs = {
                (a.device.casefold(), a.variable.casefold()): a.readback_pv
                for a in axes
            }
        return axes

    def rows(self) -> tuple[dict[str, list[dict[str, Any]]], str]:
        """``({device: [row, ...]}, detail)`` in the DB's row shape; an unreadable registry is ``({}, why)``."""
        try:
            axes = self._axes()
        except _REGISTRY_ERRORS as exc:  # the worker refuses the same file; say so
            logger.warning("native device registry unreadable: %s", exc)
            return {}, f"native device registry: {exc}"
        ctrl = list(self._read_ctrl([a.setpoint_pv for a in axes])) if axes else []
        rows: dict[str, list[dict[str, Any]]] = {}
        for axis, meta in zip(axes, ctrl):
            units, low, high = _metadata(axis, meta)
            rows.setdefault(axis.device, []).append(
                {
                    "name": axis.variable,
                    "settable": True,
                    "variabletype": "numeric",
                    "choices": None,
                    "alias": axis.alias,
                    "units": units,
                    "min": low,
                    "max": high,
                }
            )
        return rows, ""

    def _load_readback_map(self) -> None:
        try:
            self._axes()
        except (
            _REGISTRY_ERRORS
        ) as exc:  # the last good map stands; the next call reads again
            logger.warning("native device registry unreadable: %s", exc)

    async def readback_pv(self, device: str, variable: str) -> Optional[str]:
        """The native readback PV of ``device:variable``, or ``None`` when it is not a native axis.

        Called on the app's loop.  The registry is read on every call, on a
        thread (as the list reads it per request), so a readback or a setup
        diff follows a registry change without waiting for a list request:
        a stale map would read a new motor axis at its bare record, the
        setpoint ``.VAL``, as its position.  A failed read keeps the last
        good map.
        """
        await asyncio.to_thread(self._load_readback_map)
        return (self._readback_pvs or {}).get((device.casefold(), variable.casefold()))
