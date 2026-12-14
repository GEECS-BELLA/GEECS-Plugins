"""A trigger profile's writes to a native EPICS device: role → records, and the confirmed put.

A trigger profile write ``{device, variable, value}`` whose ``device`` is in
the experiment's native registry (``native_devices.yaml``) names a **role**
of the device's family in ``variable`` (``trigger_source``,
``ab_amplitude``, ``single_shot``), never a GEECS variable.  The role
resolves to records the way every native reader names them: the family file
(``load_families``), the device's panel data where it has some
(``PanelDevice.resolve``: its omissions and its own suffixes), the prefix
``native_device_prefix(experiment, device)`` and
:func:`~geecs_schemas.epics.family.role_pv`.

What a write's success means — a native put's completion is not the
gateway's (there it means GEECS converged; here, that the IOC processed the
record), so each kind of role is confirmed on what the IOC serves:

- **An enum or a bit** — its readback reads the written label, exactly,
  within ``CONFIRM_TIMEOUT_S``.
- **A setpoint (a number)** — its readback within the IOC's own set
  tolerance, the family's ``tolerance_by`` record (geecs-epics decision 21;
  the rule ``NativeSetpoint`` applies): read before the put, a tolerance
  only while it connects, is not INVALID and is finite and above zero.  A
  numeric role with no ``tolerance_by``, or a device omitting it, is
  refused when the profile loads: there is no fallback number.
- **A command** (no readback: the delay generator's ``single_shot``) — the
  put completes, the written record is not INVALID, and the family's
  ``error`` record (the instrument's last error code) reads 0 after
  ``ERROR_SETTLE_S``: the driver queries the instrument's error after every
  write and posts a change on an I/O-interrupt record, so the code a write
  left is delivered just after the put completes.  A family with no
  ``error`` role confirms a command by completion and severity alone.

Every write first checks that the written record is not INVALID after the
put (an IOC's refusal).  A refusal raises :class:`NativeTriggerWriteError`
naming the device, the role and what was read; the controller never
retries it (a refire must never issue an extra physical shot).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from geecs_core.pv_naming import native_device_prefix
from geecs_schemas.epics.family import Role, load_families, role_pv

from geecs_bluesky.devices.ca.motor import within_tolerance
from geecs_bluesky.exceptions import GeecsConfigurationError, GeecsError

logger = logging.getLogger(__name__)

#: CA severity of an INVALID alarm (``FORMAT_TIME``'s ``.severity``).
INVALID_SEVERITY = 3

#: How long a written enum's or setpoint's readback has to arrive.  The
#: drivers re-read a readback in the written record's own processing chain
#: (a forward link), which a put with completion waits for, so it is there
#: at completion; the window covers a readback re-read by a separate scan.
CONFIRM_TIMEOUT_S = 2.0

#: Poll interval while a readback is awaited.
CONFIRM_POLL_S = 0.05

#: Wait after a command's put completes before its ``error`` record is read:
#: the driver's error query runs inside the write, the change is posted on
#: an I/O-interrupt record a callback thread processes (sub-millisecond on a
#: quiet IOC).  Comparable with the ~200 ms a gateway fire costs.
ERROR_SETTLE_S = 0.2

#: How long the tolerance record has to answer before the put.
TOLERANCE_TIMEOUT_S = 2.0

#: The family role every confirmed command reads, when the family has it.
ERROR_ROLE = "error"

RoleKind = Literal["enum", "numeric", "command"]

_KIND_OF_TYPE: Mapping[str, RoleKind] = {
    "enum": "enum",
    "bit": "enum",
    "setpoint": "numeric",
    "command": "command",
}


class NativeTriggerWriteError(GeecsError):
    """A trigger profile's write to a native device was refused, or not confirmed.

    ``written`` says whether the put was made.  Never retried by the
    controller: each needs the operator (a refused fire raised again would
    be an extra physical shot).
    """

    def __init__(
        self, device: str, role: str, value: str, reason: str, *, written: bool
    ) -> None:
        self.device_name = device
        self.role = role
        self.value = value
        self.reason = reason
        self.written = written
        outcome = "the write was made" if written else "nothing was written"
        super().__init__(f"{device}/{role}: {value!r} refused — {reason} ({outcome})")


@dataclass(frozen=True)
class NativeTarget:
    """One native trigger write's records, resolved once when the profile loads."""

    device: str
    role: str
    kind: RoleKind
    write_pv: str
    readback_pv: str | None = None
    tolerance_pv: str | None = None
    error_pv: str | None = None

    @property
    def liveness_records(self) -> tuple[str, ...]:
        """The records whose severity judges the device live: what a write is confirmed on."""
        return tuple(pv for pv in (self.readback_pv, self.error_pv) if pv is not None)


def native_device_roles(
    device: str, native_devices: Any, panel_devices: Any
) -> tuple[str, dict[str, Role]] | None:
    """The family template and roles of *device* as it has them, or ``None`` when it is not native.

    Parameters
    ----------
    device :
        The GEECS device name a profile write names.
    native_devices :
        The registry (``NativeDevices``), or ``None`` for none.
    panel_devices :
        The panel file (``PanelDevices``), whose entry for *device* (if any)
        applies its omissions and suffixes; ``None`` when it could not be
        read.

    Raises
    ------
    GeecsConfigurationError
        The device is native but not a setpoint device, its family is not
        installed, or the panel file could not be read (its omissions are
        unknown).
    """
    entries = getattr(native_devices, "devices", None) or {}
    entry = entries.get(device)
    if entry is None:
        return None
    if entry.kind != "setpoint_device":
        raise GeecsConfigurationError(
            f"{device}: a trigger profile writes only a native setpoint device's "
            f"roles; {device} is a {entry.kind}"
        )
    template = entry.family_template
    family = load_families().get(template)
    if family is None:
        raise GeecsConfigurationError(f"{device}: family {template!r} is not installed")
    if panel_devices is None:
        raise GeecsConfigurationError(
            f"{device}: the panel devices file could not be read, so which of "
            f"{template!r}'s roles the device omits is unknown"
        )
    panel = (getattr(panel_devices, "devices", None) or {}).get(device)
    roles = panel.resolve(family) if panel is not None else list(family.roles)
    return template, {r.name: r for r in roles}


def resolve_native_target(
    device: str,
    role_name: str,
    value: str,
    *,
    experiment: str | None,
    template: str,
    roles: Mapping[str, Role],
) -> NativeTarget:
    """Resolve one profile write to a native device into its records.

    Raises
    ------
    GeecsConfigurationError
        The role is not one of the family's, is omitted on this device, is
        not writable or of a kind a profile cannot confirm, the value is not
        the role's kind (a number, a whole number for a command), or a
        number has no set tolerance.
    """
    prefix = native_device_prefix(experiment, device)
    where = f"{device} ({template})"
    role = roles.get(role_name)
    if role is None:
        family = load_families()[template]
        why = (
            "omitted on this device (panel_devices.yaml)"
            if role_name in family.role_names()
            else "not one of the family's roles"
        )
        raise GeecsConfigurationError(
            f"{where}: trigger write {role_name!r} is {why}; a native device's "
            "variable is a family role"
        )
    if not role.writable:
        raise GeecsConfigurationError(f"{where}: role {role_name!r} is read only")
    kind = _KIND_OF_TYPE.get(role.type)
    if kind is None:
        raise GeecsConfigurationError(
            f"{where}: role {role_name!r} is a {role.type}, which a trigger "
            "profile cannot write"
        )
    write_pv = role_pv(prefix, None, role, write=True)
    if kind == "command":
        try:
            int(value)
        except ValueError:
            raise GeecsConfigurationError(
                f"{where}: command {role_name!r} takes a whole number, not {value!r}"
            ) from None
        error = roles.get(ERROR_ROLE)
        return NativeTarget(
            device,
            role_name,
            kind,
            write_pv,
            error_pv=role_pv(prefix, None, error) if error is not None else None,
        )
    readback = roles.get(role.readback) if role.readback else role
    if readback is None:
        raise GeecsConfigurationError(
            f"{where}: role {role_name!r} reads back on {role.readback!r}, omitted "
            "on this device"
        )
    readback_pv = role_pv(prefix, None, readback)
    if kind == "enum":
        return NativeTarget(device, role_name, kind, write_pv, readback_pv=readback_pv)
    try:
        float(value)
    except ValueError:
        raise GeecsConfigurationError(
            f"{where}: setpoint {role_name!r} takes a number, not {value!r}"
        ) from None
    tolerance = roles.get(role.tolerance_by) if role.tolerance_by else None
    if tolerance is None:
        raise GeecsConfigurationError(
            f"{where}: setpoint {role_name!r} has no set tolerance (the family's "
            "tolerance_by record, or the device omits it), so its write could "
            "not be confirmed (geecs-epics decision 21: no fallback number)"
        )
    return NativeTarget(
        device,
        role_name,
        kind,
        write_pv,
        readback_pv=readback_pv,
        tolerance_pv=role_pv(prefix, None, tolerance),
    )


class _AiocaBackend:
    """The CA calls a native trigger put makes, over aioca (the ``ca`` extra)."""

    async def caput(self, pv: str, value: Any, timeout: float) -> None:
        from aioca import caput

        await caput(pv, value, wait=True, timeout=timeout)

    async def get(self, pv: str, *, as_string: bool, timeout: float) -> tuple[Any, int]:
        from aioca import FORMAT_TIME, caget

        reading = await caget(
            pv, datatype=str if as_string else None, format=FORMAT_TIME, timeout=timeout
        )
        return reading, int(reading.severity)


class NativeTriggerPut:
    """Put one profile value to a native device's role and confirm it (module docstring).

    Parameters
    ----------
    target :
        The resolved records.
    timeout :
        The put's budget, seconds (the controller's ``put_timeout``).
    backend :
        ``caput(pv, value, timeout)`` and ``get(pv, *, as_string, timeout) →
        (value, severity)``; aioca by default, a fake in tests.
    """

    def __init__(
        self, target: NativeTarget, *, timeout: float = 10.0, backend: Any = None
    ) -> None:
        self.target = target
        self._timeout = timeout
        self._ca = backend or _AiocaBackend()

    def _refused(
        self, value: str, reason: str, *, written: bool
    ) -> NativeTriggerWriteError:
        return NativeTriggerWriteError(
            self.target.device, self.target.role, value, reason, written=written
        )

    async def _read_tolerance(self, value: str) -> float:
        pv = self.target.tolerance_pv
        assert pv is not None
        try:
            tol, severity = await self._ca.get(
                pv, as_string=False, timeout=TOLERANCE_TIMEOUT_S
            )
            tol = float(tol)
        except Exception as exc:  # every failure is the same answer
            raise self._refused(
                value,
                f"no set tolerance: {pv} did not answer ({type(exc).__name__})",
                written=False,
            ) from exc
        if severity >= INVALID_SEVERITY or not math.isfinite(tol) or tol <= 0:
            raise self._refused(
                value,
                f"no set tolerance: {pv} reads {tol:g}"
                f"{' INVALID' if severity >= INVALID_SEVERITY else ''} (a tolerance "
                "is that record connected, not INVALID and above zero)",
                written=False,
            )
        return tol

    async def put(self, value: str) -> None:
        """Write *value* and return once the IOC shows it took (module docstring)."""
        target = self.target
        tolerance = None
        if target.kind == "numeric":
            tolerance = await self._read_tolerance(value)
            wire: Any = float(value)
        elif target.kind == "command":
            wire = int(value)
        else:
            wire = value
        try:
            await self._ca.caput(target.write_pv, wire, self._timeout)
        except Exception as exc:  # a refused or unanswered put: the IOC said no
            raise self._refused(
                value,
                f"the put to {target.write_pv} failed ({type(exc).__name__}: "
                f"{' '.join(str(exc).split())})",
                written=True,
            ) from exc
        _, severity = await self._ca.get(
            target.write_pv, as_string=True, timeout=CONFIRM_TIMEOUT_S
        )
        if severity >= INVALID_SEVERITY:
            raise self._refused(
                value, f"{target.write_pv} went INVALID on the write", written=True
            )
        if target.kind == "command":
            await self._confirm_command(value)
        else:
            await self._confirm_readback(value, tolerance)
        logger.info("%s/%s: %s confirmed", target.device, target.role, value)

    async def _confirm_command(self, value: str) -> None:
        pv = self.target.error_pv
        if pv is None:
            return
        await asyncio.sleep(ERROR_SETTLE_S)
        code, severity = await self._ca.get(
            pv, as_string=False, timeout=CONFIRM_TIMEOUT_S
        )
        if severity >= INVALID_SEVERITY or int(code) != 0:
            raise self._refused(
                value,
                f"the instrument reports error {int(code)} after it ({pv}"
                f"{', INVALID' if severity >= INVALID_SEVERITY else ''})",
                written=True,
            )

    async def _confirm_readback(self, value: str, tolerance: float | None) -> None:
        pv = self.target.readback_pv
        assert pv is not None
        as_string = self.target.kind == "enum"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CONFIRM_TIMEOUT_S
        while True:
            current, severity = await self._ca.get(
                pv, as_string=as_string, timeout=CONFIRM_TIMEOUT_S
            )
            if severity < INVALID_SEVERITY and self._matches(current, value, tolerance):
                return
            if loop.time() >= deadline:
                extra = " INVALID" if severity >= INVALID_SEVERITY else ""
                within = "" if tolerance is None else f" within {tolerance:g}"
                raise self._refused(
                    value,
                    f"{pv} reads {current!r}{extra}, not {value!r}{within} after "
                    f"{CONFIRM_TIMEOUT_S:g} s",
                    written=True,
                )
            await asyncio.sleep(CONFIRM_POLL_S)

    @staticmethod
    def _matches(current: Any, value: str, tolerance: float | None) -> bool:
        if tolerance is None:
            return str(current) == value
        try:
            return within_tolerance(float(current), float(value), tolerance)
        except (TypeError, ValueError):
            return False
