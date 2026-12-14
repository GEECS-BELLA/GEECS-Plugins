"""A trigger profile's writes to a native EPICS device: role → records, and the confirmed put.

A trigger profile write ``{device, variable, value}`` whose ``device`` is in
the experiment's native registry (``native_devices.yaml``) names a **role**
of the device's family in ``variable`` (``trigger_source``,
``ab_amplitude``, ``single_shot``), never a GEECS variable.  The role
resolves to records the way every native reader names them: the registry
and the panel file joined by
:func:`~geecs_schemas.screens.device_roles` (the family, the device's
omissions and own suffixes; a panel family that differs from the
registry's is refused), the prefix ``native_device_prefix(experiment,
device)`` and :func:`~geecs_schemas.epics.family.role_pv`.  Only a
``setpoint_device`` takes part.

What a write's success means — a native put's completion is not the
gateway's (there it means GEECS converged; here, that the IOC processed the
record), so each kind of role is confirmed on what the IOC serves:

- **A setpoint (a number)** — the native setpoint device's own set
  (:class:`~geecs_bluesky.devices.native_setpoint.NativeSetpoint`, one
  implementation): refused before the put without the IOC's set tolerance
  (the family's ``tolerance_by`` record, geecs-epics decision 21), outside
  the setpoint's ``DRVL``/``DRVH``, with a status bit tripped or the
  readback INVALID; refused when the setpoint goes INVALID on the write;
  done when the readback is within the tolerance.  A numeric role with no
  ``tolerance_by``, or a device omitting it, is refused when the profile
  loads: there is no fallback number.
- **An enum or a bit** — the written record is not INVALID after the put,
  and its readback reads the written label, exactly, within
  ``CONFIRM_TIMEOUT_S`` (the native setpoint device has no enum settable).
- **A command** (no readback: the delay generator's ``single_shot``) — the
  put completes, the written record is not INVALID, and the family's
  ``error`` record (the instrument's last error code) reads 0 after
  ``ERROR_SETTLE_S``: the driver queries the instrument's error after every
  write and posts a change on an I/O-interrupt record, so the code a write
  left is delivered just after the put completes.  A family with no
  ``error`` role confirms a command by completion and severity alone.

A refusal raises (:class:`NativeTriggerWriteError` for an enum or a
command, the native setpoint device's errors for a number) naming the
device, the role or record and what was read; the controller never retries
it (a refire must never issue an extra physical shot).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from geecs_core.pv_naming import native_device_prefix
from geecs_schemas.epics.family import Role, load_families, role_pv
from geecs_schemas.screens import device_roles

from geecs_bluesky.devices.native_setpoint import NativeSetpoint
from geecs_bluesky.exceptions import GeecsConfigurationError, GeecsError
from geecs_bluesky.utils import is_connected

logger = logging.getLogger(__name__)

#: CA severity of an INVALID alarm (``FORMAT_TIME``'s ``.severity``).
INVALID_SEVERITY = 3

#: How long a written enum's readback has to arrive.  The drivers re-read a
#: readback in the written record's own processing chain (a forward link),
#: which a put with completion waits for, so it is there at completion; the
#: window covers a readback re-read by a separate scan.
CONFIRM_TIMEOUT_S = 2.0

#: Poll interval while a readback is awaited.
CONFIRM_POLL_S = 0.05

#: Wait after a command's put completes before its ``error`` record is read:
#: the driver's error query runs inside the write, the change is posted on
#: an I/O-interrupt record a callback thread processes (sub-millisecond on a
#: quiet IOC).  Comparable with the ~200 ms a gateway fire costs.
ERROR_SETTLE_S = 0.2

#: How long a numeric role's setpoint device has to connect at its first set.
CONNECT_TIMEOUT_S = 5.0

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
    """A trigger profile's write of an enum or a command to a native device was refused, or not confirmed.

    ``written`` says whether the put was made: ``True``, ``False``, or
    ``None`` when it cannot be known (a put that timed out).  Never retried
    by the controller: each needs the operator (a refused fire raised again
    would be an extra physical shot).
    """

    def __init__(
        self, device: str, role: str, value: str, reason: str, *, written: bool | None
    ) -> None:
        self.device_name = device
        self.role = role
        self.value = value
        self.reason = reason
        self.written = written
        outcome = {
            True: "the write was made",
            False: "nothing was written",
            None: "whether it was written is not known",
        }[written]
        super().__init__(f"{device}/{role}: {value!r} refused — {reason} ({outcome})")


@dataclass(frozen=True)
class NativeTarget:
    """One native trigger write's records, resolved once when the profile loads."""

    device: str
    role: str
    kind: RoleKind
    prefix: str
    write_pv: str
    readback_pv: str | None = None
    tolerance_pv: str | None = None
    error_pv: str | None = None
    #: The registry's status bits (records under the prefix), which a numeric set checks.
    status: tuple[str, ...] = ()

    @property
    def liveness_records(self) -> tuple[str, ...]:
        """The PVs whose severity judges the device live: what a write is confirmed on."""
        return tuple(pv for pv in (self.readback_pv, self.error_pv) if pv is not None)

    def record(self, pv: str | None) -> str:
        """*pv*'s record name under the device's prefix."""
        assert pv is not None and pv.startswith(self.prefix)
        return pv.removeprefix(self.prefix)


def native_device_roles(
    device: str, native_devices: Any, panel_devices: Any
) -> tuple[str, dict[str, Role], tuple[str, ...]] | None:
    """The family template, roles and status bits of *device* as it has them, or ``None`` when it is not native.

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
        The device is native but not a setpoint device, the panel file
        could not be read (its omissions are unknown), or the two files do
        not join (``device_roles``: a family not installed, two families).
    """
    entry = (getattr(native_devices, "devices", None) or {}).get(device)
    if entry is None:
        return None
    if entry.kind != "setpoint_device":
        raise GeecsConfigurationError(
            f"{device}: a trigger profile writes only a native setpoint device's "
            f"roles; {device} is a {entry.kind}"
        )
    if panel_devices is None:
        raise GeecsConfigurationError(
            f"{device}: the panel devices file could not be read, so which of "
            f"{entry.family_template!r}'s roles the device omits is unknown"
        )
    try:
        family, roles, _axes = device_roles(
            device, load_families(), panel_devices, native_devices
        )
    except KeyError as exc:
        raise GeecsConfigurationError(f"{device}: {exc.args[0]}") from None
    return family.template, roles, tuple(entry.status)


def resolve_native_target(
    device: str,
    role_name: str,
    value: str,
    *,
    experiment: str | None,
    template: str,
    roles: Mapping[str, Role],
    status: Sequence[str] = (),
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
            prefix,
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
        return NativeTarget(
            device, role_name, kind, prefix, write_pv, readback_pv=readback_pv
        )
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
        prefix,
        write_pv,
        readback_pv=readback_pv,
        tolerance_pv=role_pv(prefix, None, tolerance),
        status=tuple(status),
    )


class NativeSetpointPut:
    """A numeric role's write: the native setpoint device's confirmed set, connected at its first use.

    The setpoint is kept off the box's device tree, so an IOC that does not
    answer refuses the write (and, before a run, the liveness gate refuses
    the run), never the box's connect.

    Parameters
    ----------
    target :
        The resolved records (``kind == "numeric"``).
    timeout :
        Seconds the set waits for its readback (the controller's
        ``put_timeout``).
    """

    def __init__(self, target: NativeTarget, *, timeout: float = 10.0) -> None:
        assert target.kind == "numeric"
        self.target = target
        self.setpoint = NativeSetpoint(
            target.device,
            target.record(target.readback_pv),
            target.prefix,
            setpoint=target.record(target.write_pv),
            tolerance=target.record(target.tolerance_pv),
            timeout=timeout,
            status=target.status,
            name=f"{target.device}-{target.role}",
        )

    async def put(self, value: str) -> None:
        """Set *value*; returns once the readback is within the IOC's set tolerance."""
        if not is_connected(self.setpoint):
            try:
                await self.setpoint.connect(timeout=CONNECT_TIMEOUT_S)
            except Exception as exc:  # every failure is the same answer
                raise NativeTriggerWriteError(
                    self.target.device,
                    self.target.role,
                    value,
                    f"its records do not connect within {CONNECT_TIMEOUT_S:g} s "
                    f"({type(exc).__name__}): the IOC is down or does not serve them",
                    written=False,
                ) from exc
        await self.setpoint.set(float(value))


class _AiocaBackend:
    """The CA calls an enum or command put makes, over aioca (the ``ca`` extra)."""

    async def caput(self, pv: str, value: Any, timeout: float) -> None:
        from aioca import caput

        await caput(pv, value, wait=True, timeout=timeout)

    async def get(self, pv: str, *, as_string: bool, timeout: float) -> tuple[Any, int]:
        from aioca import FORMAT_TIME, caget

        reading = await caget(
            pv, datatype=str if as_string else None, format=FORMAT_TIME, timeout=timeout
        )
        return reading, int(reading.severity)


def _put_timed_out(exc: BaseException) -> bool:
    """Whether a failed put is a timeout (the IOC may have written), not a refusal."""
    return isinstance(exc, TimeoutError) or "timeout" in str(exc).lower()


class NativeTriggerPut:
    """Put one profile value to a native enum or command role and confirm it (module docstring).

    Parameters
    ----------
    target :
        The resolved records (``kind`` ``enum`` or ``command``).
    timeout :
        The put's budget, seconds (the controller's ``put_timeout``).
    backend :
        ``caput(pv, value, timeout)`` and ``get(pv, *, as_string, timeout) →
        (value, severity)``; aioca by default, a fake in tests.
    """

    def __init__(
        self, target: NativeTarget, *, timeout: float = 10.0, backend: Any = None
    ) -> None:
        assert target.kind in ("enum", "command")
        self.target = target
        self._timeout = timeout
        self._ca = backend or _AiocaBackend()

    def _refused(
        self, value: str, reason: str, *, written: bool | None
    ) -> NativeTriggerWriteError:
        return NativeTriggerWriteError(
            self.target.device, self.target.role, value, reason, written=written
        )

    async def put(self, value: str) -> None:
        """Write *value* and return once the IOC shows it took (module docstring)."""
        target = self.target
        wire: Any = int(value) if target.kind == "command" else value
        try:
            await self._ca.caput(target.write_pv, wire, self._timeout)
        except (
            Exception
        ) as exc:  # refused (a bad choice, no write access) or unanswered
            raise self._refused(
                value,
                f"the put to {target.write_pv} failed ({type(exc).__name__}: "
                f"{' '.join(str(exc).split())})",
                written=None if _put_timed_out(exc) else False,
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
            await self._confirm_label(value)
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

    async def _confirm_label(self, value: str) -> None:
        pv = self.target.readback_pv
        assert pv is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CONFIRM_TIMEOUT_S
        while True:
            current, severity = await self._ca.get(
                pv, as_string=True, timeout=CONFIRM_TIMEOUT_S
            )
            if severity < INVALID_SEVERITY and str(current) == value:
                return
            if loop.time() >= deadline:
                extra = " INVALID" if severity >= INVALID_SEVERITY else ""
                raise self._refused(
                    value,
                    f"{pv} reads {current!r}{extra}, not {value!r} after "
                    f"{CONFIRM_TIMEOUT_S:g} s",
                    written=True,
                )
            await asyncio.sleep(CONFIRM_POLL_S)


def native_setter(
    target: NativeTarget, *, timeout: float = 10.0, backend: Any = None
) -> NativeSetpointPut | NativeTriggerPut:
    """The setter for *target*: the native setpoint device's set for a number, the confirmed put otherwise."""
    if target.kind == "numeric":
        return NativeSetpointPut(target, timeout=timeout)
    return NativeTriggerPut(target, timeout=timeout, backend=backend)
