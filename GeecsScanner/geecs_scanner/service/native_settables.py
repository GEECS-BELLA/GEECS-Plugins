"""The native EPICS devices' scan axes — the registry's half of the movable panel's list.

A device served by its own IOC is not in the GEECS DB: it is listed in the
experiment's ``native_devices.yaml`` (GEECS-Schemas ``NativeDevices``), read
here through the same resolver call the worker opens its environment with
(``ConfigsRepoResolver.resolve_native_devices``), so the picker lists what
the worker binds and never a second list.  The axes, by kind:

* ``setpoint_device`` — one per ``settables`` key (``U_S1H:current``),
  read back at ``<prefix><record>``; its units and limits are the
  setpoint record's ``EGU`` and ``DRVL``/``DRVH`` (the family's setpoint
  role for it, ``SetpointDevice.setpoint_records``);
* ``epics_motor`` — one per axis (``U_Velmex:m1``), read back at
  ``<prefix><axis>.RBV``; units and limits the motor record's ``EGU`` and
  ``LLM``/``HLM``.

Cameras and witnesses are no axes.  The prefix is
:func:`geecs_core.pv_naming.native_device_prefix`, and record names under it
are used verbatim (never :func:`~geecs_core.pv_naming.pv_name`, which
lowercases and turns a motor's ``.RBV`` into ``_rbv``).

The registry carries names only, so units and limits are read from the
records over CA, once per registry content: a record that answered is kept
until the registry changes; one that did not (its IOC down) lists its axis
without units or limits and is read again on the next request.  The file
itself is re-read on every request (it is small), so the list follows a
configurator apply as the worker's reopen does.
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

#: One CA budget for every metadata read of a request, all records at once.
META_TIMEOUT_S = 1.0

#: The fields read per record: units, low limit, high limit.
_SETPOINT_FIELDS = ("EGU", "DRVL", "DRVH")
_MOTOR_FIELDS = ("EGU", "LLM", "HLM")

#: What an unreadable registry raises: the resolver's configuration error
#: (GEECS-Core's base), a file it cannot read, a document that does not validate.
_REGISTRY_ERRORS = (GeecsError, OSError, ValueError)

#: Reads PV names, answering each value or ``None`` (no answer) in order.
FieldReader = Callable[[Sequence[str]], Sequence[Any]]


@dataclass(frozen=True)
class NativeAxis:
    """One scan axis of a native device, and where its live value and limits live."""

    device: str
    variable: str
    readback_pv: str
    #: The record holding ``EGU`` and the limits; ``None`` when the family names none.
    record: Optional[str]
    fields: tuple[str, str, str]


@dataclass(frozen=True)
class RecordMeta:
    """What one record says about its axis: units and limits (``None`` when unset)."""

    units: str
    min: Optional[float]
    max: Optional[float]


def native_axes(registry: Any, experiment: str) -> list[NativeAxis]:
    """Every scan axis of the registry, in registry order (cameras and witnesses have none)."""
    from geecs_core.pv_naming import native_device_prefix
    from geecs_schemas import load_families
    from geecs_schemas.epics import EpicsMotor, SetpointDevice

    axes: list[NativeAxis] = []
    for device, entry in registry.devices.items():
        prefix = native_device_prefix(experiment, device)
        if isinstance(entry, EpicsMotor):
            axes.extend(
                NativeAxis(
                    device,
                    axis,
                    f"{prefix}{axis}.RBV",
                    f"{prefix}{axis}",
                    _MOTOR_FIELDS,
                )
                for axis in entry.axes
            )
        elif isinstance(entry, SetpointDevice):
            try:
                setpoints = entry.setpoint_records(
                    load_families()[entry.family_template]
                )
            except (KeyError, ValueError) as exc:  # validated against the same families
                logger.warning("native settables: %s: no setpoint records: %s", device, exc)  # fmt: skip
                setpoints = {}
            axes.extend(
                NativeAxis(
                    device,
                    record,
                    f"{prefix}{record}",
                    f"{prefix}{setpoints[record]}" if record in setpoints else None,
                    _SETPOINT_FIELDS,
                )
                for record in entry.settables
            )
    return axes


def _meta(values: Sequence[Any]) -> Optional[RecordMeta]:
    """Units and limits from one record's three fields; ``None`` when any did not answer.

    Equal limits are the record's "no limits" (a motor's ``HLM = LLM = 0``,
    an ``ao``'s ``DRVH = DRVL``), listed as none.
    """
    if len(values) != 3 or any(v is None for v in values):
        return None
    units, lo, hi = values
    try:
        low, high = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        return RecordMeta(str(units).strip(), None, None)
    return RecordMeta(str(units).strip(), low, high)


class _CaThread:
    """A persistent asyncio loop on a daemon thread, for blocking callers' CA reads.

    The settables route runs on the threadpool, never on the app's loop
    (which ``/api/events`` shares), so its reads go through this one loop
    — aioca keeps its channels per loop, and a per-call ``asyncio.run``
    would open and tear down every channel each time.
    """

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()

    def _ensure(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                threading.Thread(
                    target=loop.run_forever, name="scanner-ca-meta", daemon=True
                ).start()
                self._loop = loop
            return self._loop

    def read(self, pvs: Sequence[str], timeout: float = META_TIMEOUT_S) -> list[Any]:
        """Each PV's value, or ``None`` where it did not answer within *timeout* (all at once)."""
        from aioca import caget

        async def read_all() -> list[Any]:
            results = await caget(list(pvs), timeout=timeout, throw=False)
            return [r if getattr(r, "ok", True) else None for r in results]

        if not pvs:
            return []
        future = asyncio.run_coroutine_threadsafe(read_all(), self._ensure())
        try:
            return future.result(timeout + 1.0)
        except (TimeoutError, CancelledError) as exc:  # the axes list without limits
            future.cancel()
            logger.warning("native settables: CA read failed: %r", exc)
            return [None] * len(pvs)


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
    read_fields : callable, optional
        Reads a batch of PVs (``None`` per PV that did not answer); the CA
        thread by default, a double in tests.
    """

    def __init__(
        self,
        resolver: Any,
        experiment: str,
        *,
        read_fields: Optional[FieldReader] = None,
    ) -> None:
        self._resolver = resolver
        self._experiment = experiment
        self._read_fields = read_fields or _CA.read
        self._lock = threading.Lock()
        self._registry_key: Optional[str] = None
        self._meta: dict[str, RecordMeta] = {}
        #: ``(device, variable)`` casefolded → readback PV; ``None`` until the registry is first read.
        self._readback_pvs: Optional[dict[tuple[str, str], str]] = None

    def _axes(self) -> list[NativeAxis]:
        """Read the registry (raises on an unreadable one) and refresh the readback map."""
        read = getattr(self._resolver, "resolve_native_devices", None)
        if read is None:
            axes: list[NativeAxis] = []
            key = ""
        else:
            registry = read()
            axes = native_axes(registry, self._experiment)
            key = registry.model_dump_json()
        if key != self._registry_key:  # a changed registry: every record is read again
            self._registry_key, self._meta = key, {}
        self._readback_pvs = {
            (a.device.casefold(), a.variable.casefold()): a.readback_pv for a in axes
        }
        return axes

    def rows(self) -> tuple[dict[str, list[dict[str, Any]]], str]:
        """``({device: [row, ...]}, detail)`` in the DB's row shape; an unreadable registry is ``({}, why)``."""
        with self._lock:
            try:
                axes = self._axes()
            except _REGISTRY_ERRORS as exc:  # the worker refuses the same file; say so
                logger.warning("native device registry unreadable: %s", exc)
                return {}, f"native device registry: {exc}"
            missing = sorted(
                {a.record for a in axes if a.record and a.record not in self._meta}
            )
            if missing:
                fields = {a.record: a.fields for a in axes if a.record}
                pvs = [f"{r}.{f}" for r in missing for f in fields[r]]
                values = list(self._read_fields(pvs))
                for i, record in enumerate(missing):
                    meta = _meta(values[3 * i : 3 * i + 3])
                    if (
                        meta is not None
                    ):  # an IOC that did not answer is asked again next time
                        self._meta[record] = meta
            rows: dict[str, list[dict[str, Any]]] = {}
            for axis in axes:
                meta = self._meta.get(axis.record or "")
                rows.setdefault(axis.device, []).append(
                    {
                        "name": axis.variable,
                        "settable": True,
                        "variabletype": "numeric",
                        "choices": None,
                        "alias": "",
                        "units": meta.units if meta else "",
                        "min": meta.min if meta else None,
                        "max": meta.max if meta else None,
                    }
                )
            return rows, ""

    def _load_readback_map(self) -> None:
        with self._lock:
            try:
                self._axes()
            except _REGISTRY_ERRORS as exc:  # the gateway name is the fallback
                logger.warning("native device registry unreadable: %s", exc)
                self._readback_pvs = {}

    async def readback_pv(self, device: str, variable: str) -> Optional[str]:
        """The native readback PV of ``device:variable``, or ``None`` when it is not a native axis.

        Called on the app's loop: a dict lookup, except the first call
        before any list was read, which reads the registry on a thread.
        """
        if self._readback_pvs is None:
            await asyncio.to_thread(self._load_readback_map)
        return (self._readback_pvs or {}).get((device.casefold(), variable.casefold()))
