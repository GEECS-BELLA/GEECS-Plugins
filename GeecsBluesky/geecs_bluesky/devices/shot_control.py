"""ShotControl — the trigger box as an ophyd-async device.

- **Movable** over the profile's named states: ``bps.mv(shot_control,
  "ARMED")`` replays that state's ordered ``(device, variable, value)``
  writes, each completing before the next.  ``"SINGLESHOT"`` is the
  momentary fire, never a standing state.
- **Pausable**, keyed on the standing state: ``ARMED`` is quiescent by
  construction, so ``pause()`` does nothing; ``SCAN`` and ``STANDBY`` pass
  external edges (:data:`QUIESCE_FROM`), so a pause there drives ``OFF``
  and ``resume()`` restores what the plan had (the RunEngine calls both on
  every Pausable it has seen in a message).  Neither ever raises.

The box's GEECS devices carry the gateway's ``CONNECTED`` PV as one
``str`` signal each (:attr:`ShotControl.liveness_signals`); its native
devices (in the experiment's ``native_devices.yaml``) a liveness noun each,
judged by the native setpoint device's rule — a confirming readback
INVALID, or the IOC not answering (:attr:`ShotControl.native_liveness`).
Both are read once by the run's liveness gate before the first move, never
a column.

Writes go, in declared order, through one cached setter per target: a
gateway ``:SP`` put for a GEECS device
(:class:`~geecs_bluesky.devices.ca.gateway_put.CaPutSetter`), a confirmed
put to a family role's records for a native one, whose ``variable`` is the
role (:mod:`geecs_bluesky.devices.native_trigger`); a profile may mix
both.  The ``state`` config signal mirrors the standing state into every
descriptor.
:func:`trigger_writes_from_profile` adapts a configs-repo ``TriggerProfile``
into :class:`ShotControlWrites` (per state, the ordered writes as verbatim
wire strings; a state with no writes is "not defined" for this box).
Under ``use_scan_mode`` an all-empty profile is the box-less case — the
shot message is the only trigger — and builds a controller whose every
state is a logged no-op (:attr:`ShotControl.boxless`), not a refusal.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from enum import Enum
from types import SimpleNamespace
from typing import Any, Callable

from geecs_schemas.trigger_profile import ShotGateSpec, TriggerProfile, TriggerState
from ophyd_async.core import (
    AsyncStatus,
    SignalR,
    StandardReadable,
    StandardReadableFormat,
    soft_signal_r_and_setter,
)
from ophyd_async.epics.core import epics_signal_r
from pydantic import BaseModel, ConfigDict, Field

from geecs_bluesky.devices.ca._pv import ca_pv
from geecs_bluesky.devices.ca.gateway_put import CaPutSetter
from geecs_bluesky.devices.native_setpoint import NativeSetpoint, NativeSetpointDevice
from geecs_bluesky.devices.native_trigger import (
    NativeSetpointPut,
    NativeTarget,
    native_device_roles,
    native_setter,
    resolve_native_target,
)
from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_bluesky.shot_gate import ShotGate, gate_for
from geecs_bluesky.utils import safe_name
from geecs_core.pv_naming import native_device_prefix, pv_name, setpoint_pv

logger = logging.getLogger(__name__)


#: An experiment with no panel devices file (every native device keeps its
#: family's roles as they are).
NO_PANEL_DEVICES: Any = SimpleNamespace(devices={})

#: Standing states in which external edges reach the devices, so a RunEngine
#: pause must drive OFF (SCAN and STANDBY both pass edges — STANDBY is the
#: machine's idle state, not a quiet one).  ARMED/OFF are quiescent by
#: construction.  Consumed by the ShotControl device's ``pause()``.
QUIESCE_FROM: frozenset[str] = frozenset(
    {TriggerState.SCAN.value, TriggerState.STANDBY.value}
)


class ShotControlWrites(BaseModel):
    """Per-state **ordered** multi-device write lists.

    Parameters
    ----------
    name:
        Profile name, used in log/error messages (e.g. ``"HTU-NoGas"``).
    states:
        ``{state_name: [(device, variable, value), ...]}`` — the ordered
        writes per state.  Empty-string values are not expected here (the
        TriggerProfile schema rejects them; omission is the no-op).
    use_scan_mode:
        The profile's scan-mode flag: every run under it announces the scan
        and each shot to the devices (``devices/scan_mode.py``).
    shot_gate:
        The profile's permission-to-fire service, or ``None``: every
        SINGLESHOT under it waits for the gate (``geecs_bluesky.shot_gate``).
    """

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    states: dict[str, list[tuple[str, str, str]]] = Field(default_factory=dict)
    use_scan_mode: bool = False
    shot_gate: ShotGateSpec | None = None

    @staticmethod
    def _state_name(state: TriggerState | str) -> str:
        return state.value if isinstance(state, TriggerState) else str(state)

    @property
    def devices(self) -> list[str]:
        """Every device written, in order of first appearance."""
        seen: dict[str, None] = {}
        for writes in self.states.values():
            for device, _variable, _value in writes:
                seen.setdefault(device)
        return list(seen)

    def defines_state(self, state: TriggerState | str) -> bool:
        """Whether driving to *state* would write anything at all."""
        return bool(self.states.get(self._state_name(state)))

    def writes_for_state(self, state: TriggerState | str) -> list[tuple[str, str, str]]:
        """Return the ordered ``(device, variable, value)`` writes for *state*."""
        return list(self.states.get(self._state_name(state), []))


def trigger_writes_from_profile(profile: TriggerProfile) -> ShotControlWrites:
    """Adapt a TriggerProfile into the controller's ``ShotControlWrites``.

    Each state becomes the profile's **ordered** write list (possibly
    spanning several devices) as ``(device, variable, value)`` triples; the
    controller replays them sequentially, each write completing before the
    next.

    Raises
    ------
    GeecsConfigurationError
        The profile writes no device at all — unless it carries
        ``use_scan_mode``, the box-less case (the shot message is the only
        trigger; see the module docstring).
    """
    states: dict[str, list[tuple[str, str, str]]] = {}
    for state in TriggerState:
        writes = profile.writes_for(state)
        if writes:
            states[state.value] = [(w.device, w.variable, w.value) for w in writes]
    if not states and not profile.use_scan_mode:
        raise GeecsConfigurationError(
            f"trigger profile {profile.name!r} names no trigger device — "
            "it cannot drive a scan's trigger (a box-less profile needs "
            "use_scan_mode: the shot message is then the trigger)"
        )
    return ShotControlWrites(
        name=profile.name,
        states=states,
        use_scan_mode=profile.use_scan_mode,
        shot_gate=profile.shot_gate,
    )


class ShotControl(StandardReadable):
    """The trigger box: ``Movable`` over its named states, ``Pausable``.

    Parameters
    ----------
    writes :
        Per-state ordered write lists (the adapted TriggerProfile).
    experiment :
        Experiment PV-namespace prefix for the gateway ``:SP`` puts.
    name :
        ophyd-async device name.
    put_timeout :
        CA put budget per write (each put completes when GEECS accepts the
        set).
    setter_factory :
        ``factory(device, variable) → object with async put(value)``
        override of every target — tests inject recording setters;
        hardware uses the default gateway puts and, for the *native*
        targets, :func:`~geecs_bluesky.devices.native_trigger.native_setter`'s.
    native :
        ``(device, variable) → NativeTarget`` for each write to a native
        device (:meth:`from_profile` resolves them); every other target is
        a GEECS device behind the gateway.
    native_backend :
        The CA calls of the native enum and command puts (a fake in tests);
        aioca by default.
    """

    def __init__(
        self,
        writes: ShotControlWrites,
        *,
        experiment: str | None = None,
        name: str = "",
        put_timeout: float = 10.0,
        setter_factory: Callable[[str, str], Any] | None = None,
        native: Mapping[tuple[str, str], NativeTarget] | None = None,
        native_backend: Any = None,
    ) -> None:
        self._writes = writes
        native = dict(native or {})
        native_devices = {device for device, _variable in native}

        def default_factory(device: str, variable: str) -> Any:
            target = native.get((device, variable))
            if target is not None:
                return native_setter(
                    target, timeout=put_timeout, backend=native_backend
                )
            if device in native_devices:
                raise GeecsConfigurationError(
                    f"{device}: native, but {variable!r} was not resolved to its "
                    "records"
                )
            return CaPutSetter(
                setpoint_pv(pv_name(experiment, device, variable)), timeout=put_timeout
            )

        factory = setter_factory or default_factory
        # One setter per distinct target, cached across states; each state's
        # transition is its ordered (setter, value) list.
        setters: dict[tuple[str, str], Any] = {}
        self._transitions: dict[str, list[tuple[Any, str]]] = {}
        for state_name, state_writes in writes.states.items():
            ordered: list[tuple[Any, str]] = []
            for device, variable, value in state_writes:
                key = (device, variable)
                if key not in setters:
                    setters[key] = factory(device, variable)
                ordered.append((setters[key], value))
            if ordered:
                self._transitions[state_name] = ordered
        # Kept off the device tree, as the liveness nouns below.
        self._native_setpoints = {
            key: setter.setpoint
            for key, setter in setters.items()
            if isinstance(setter, NativeSetpointPut)
        }
        # The gateway's per-device liveness PV for every GEECS device the
        # profile writes: a plain child (connected with the device, never
        # read into an event), keyed by GEECS device name for the liveness
        # gate.  A native device gets a liveness noun instead, kept off the
        # children: the gate connects it (an IOC that does not answer is its
        # verdict, never a failed connect of the whole box).
        self._liveness: dict[str, SignalR[str]] = {}
        self._native_liveness: dict[str, NativeSetpointDevice] = {}
        for device in writes.devices:
            if device in native_devices:
                prefix = native_device_prefix(experiment, device)
                records = dict.fromkeys(
                    pv.removeprefix(prefix)
                    for target in native.values()
                    if target.device == device
                    for pv in target.liveness_records
                )
                self._native_liveness[device] = NativeSetpointDevice(
                    device,
                    prefix,
                    {},
                    setpoints={},
                    tolerances={},
                    severity_only=list(records),
                    name=f"{safe_name(device)}_liveness",
                )
                continue
            signal = epics_signal_r(str, ca_pv(experiment, device, "CONNECTED"))
            setattr(self, f"connected_{safe_name(device)}", signal)
            self._liveness[device] = signal
        #: The last *standing* state driven — never the momentary SINGLESHOT
        #: fire (recording it would make a later re-assert refire a shot).
        self._standing: str | None = None
        with self.add_children_as_readables(StandardReadableFormat.CONFIG_SIGNAL):
            # Mirrors the standing state; "" until the first move.
            self.state, self._set_state = soft_signal_r_and_setter(str, "")
        self._resume_to: str | None = None
        #: How many RunEngine pauses this box has seen — the strict slot reads
        #: it around a fire to learn a pause or suspension cut into the slot.
        self.pause_count = 0
        super().__init__(name=name)

    @classmethod
    def from_profile(
        cls,
        profile: TriggerProfile,
        *,
        experiment: str | None = None,
        native_devices: Any,
        panel_devices: Any = NO_PANEL_DEVICES,
        **kwargs: Any,
    ) -> ShotControl:
        """Build from a TriggerProfile (the configs-repo document).

        *native_devices* is required (``None`` states the experiment has no
        native devices): a caller that forgot it would send a native device's
        role writes to gateway names that do not exist.  A write to a device
        in it (the registry) names a role
        of its family, resolved here against the device's panel data in
        *panel_devices* (``None``: the file could not be read, so a profile
        writing a native device is refused — its omissions are unknown).

        Raises
        ------
        GeecsConfigurationError
            The profile writes nothing (and is not box-less), or a native
            write names a role the family lacks, the device omits, or no
            confirmation rule covers
            (:func:`~geecs_bluesky.devices.native_trigger.resolve_native_target`).
        """
        writes = trigger_writes_from_profile(profile)
        return cls(
            writes,
            experiment=experiment,
            native=native_targets(
                writes,
                experiment=experiment,
                native_devices=native_devices,
                panel_devices=panel_devices,
            ),
            **kwargs,
        )

    @property
    def profile_name(self) -> str:
        """The adapted profile's name (log/error messages)."""
        return self._writes.name

    @property
    def writes(self) -> ShotControlWrites:
        """The adapted profile: the ordered writes per state (the preflight reads them)."""
        return self._writes

    @property
    def use_scan_mode(self) -> bool:
        """Whether runs under this profile announce the scan and every shot to the devices."""
        return self._writes.use_scan_mode

    @property
    def shot_gate(self) -> ShotGate | None:
        """The profile's gate, or ``None``.

        The process's reader for its address under this profile's hold
        settings: a new view per read, so reading it never changes another
        profile's gate.

        ``None`` too under a box-less profile: the gate holds the SINGLESHOT
        put, and such a profile issues none (the schema refuses a gate on a
        profile without SINGLESHOT writes; this is the backstop).
        """
        spec = self._writes.shot_gate
        if spec is None or self.boxless:
            return None
        return gate_for(spec)

    @property
    def boxless(self) -> bool:
        """A scan-mode profile with no writes at all: no box, every state a logged no-op.

        The shot message is the only trigger; the strict loop skips the
        fire (``plans/strict.py``).  Only under ``use_scan_mode`` — without
        it the adapter refuses an empty profile.
        """
        return self.use_scan_mode and not self._transitions

    @property
    def liveness_signals(self) -> dict[str, SignalR[str]]:
        """GEECS device name → its ``CONNECTED`` signal, for every GEECS (gateway) device the profile writes."""
        return dict(self._liveness)

    @property
    def native_liveness(self) -> dict[str, NativeSetpointDevice]:
        """GEECS device name → its liveness noun, for every native device the profile writes.

        Judged by the native setpoint device's rule (``down_devices``): any
        record a write is confirmed on (a readback, the error) INVALID, or
        the IOC not answering.  A native device whose writes have no such
        record (a command on a family with no ``error`` role) is never
        judged down.
        """
        return dict(self._native_liveness)

    @property
    def native_setpoints(self) -> dict[tuple[str, str], NativeSetpoint]:
        """``(device, role)`` → the native setpoint device each numeric native write sets through."""
        return dict(self._native_setpoints)

    def defines(self, state: str | TriggerState) -> bool:
        """Whether the profile writes anything for *state* (``False`` for unknown names)."""
        try:
            name = _state(state).value
        except GeecsConfigurationError:
            return False
        return bool(self._transitions.get(name))

    @property
    def standing_state(self) -> str:
        """The last standing state driven, ``""`` before the first move."""
        return self._standing or ""

    @AsyncStatus.wrap
    async def set(self, value: str | TriggerState) -> None:
        """Drive the box to *value*: that state's writes, in order.

        A standing state the plan drives supersedes any pause bookkeeping:
        a run stopped while paused must not make a later, unrelated resume
        re-assert the state it was paused from.
        """
        state = _state(value)
        await self._drive(state)
        if state is not TriggerState.SINGLESHOT:
            self._resume_to = None

    async def _drive(self, state: TriggerState) -> None:
        setters = self._transitions.get(state.value, [])
        if not setters and self.boxless:
            # No box: the state is bookkeeping, nothing is written anywhere.
            logger.info(
                "%s: %s — box-less profile %r, no write",
                self.name,
                state.value,
                self.profile_name,
            )
        elif not setters:
            raise GeecsConfigurationError(
                f"trigger profile {self.profile_name!r} defines no writes for "
                f"{state.value}; it cannot drive the box there"
            )
        for setter, value in setters:
            await setter.put(value)
        if state is not TriggerState.SINGLESHOT:
            self._standing = state.value
        self._set_state(self.standing_state)

    async def pause(self) -> None:
        """Stop edges on a RunEngine pause if the standing state lets them flow."""
        self.pause_count += 1
        try:
            standing = self.standing_state
            if standing not in QUIESCE_FROM:
                logger.debug("%s: pause — %r needs no quiesce", self.name, standing)
                return
            if not self.defines(TriggerState.OFF):
                logger.warning(
                    "%s: trigger profile %r defines no OFF writes — paused with "
                    "the trigger still free-running (add an OFF state)",
                    self.name,
                    self.profile_name,
                )
                return
            self._resume_to = standing
            await self._drive(TriggerState.OFF)
            logger.info("%s: pause — %s → OFF", self.name, standing)
        except Exception:
            logger.exception(
                "%s: pause quiesce failed — the scan is paused but the trigger "
                "may still be running",
                self.name,
            )

    async def resume(self) -> None:
        """Restore, on RunEngine resume, the state ``pause`` left."""
        standing, self._resume_to = self._resume_to, None
        if standing is None:
            return
        try:
            await self._drive(TriggerState(standing))
            logger.info("%s: resume — → %s", self.name, standing)
        except Exception:
            logger.exception(
                "%s: could not re-assert %s on resume — check the trigger",
                self.name,
                standing,
            )


def native_targets(
    writes: ShotControlWrites,
    *,
    experiment: str | None,
    native_devices: Any,
    panel_devices: Any = NO_PANEL_DEVICES,
) -> dict[tuple[str, str], NativeTarget]:
    """Each write to a native device (in *native_devices*), resolved to its records.

    Raises
    ------
    GeecsConfigurationError
        Naming the profile and the write the device cannot take.
    """
    targets: dict[tuple[str, str], NativeTarget] = {}
    roles_of: dict[str, Any] = {}
    for state_writes in writes.states.values():
        for device, variable, value in state_writes:
            if device not in roles_of:
                try:
                    roles_of[device] = native_device_roles(
                        device, native_devices, panel_devices
                    )
                except GeecsConfigurationError as exc:
                    raise GeecsConfigurationError(
                        f"trigger profile {writes.name!r}: {exc}"
                    ) from exc
            resolved = roles_of[device]
            if resolved is None:
                continue
            template, roles, status = resolved
            try:
                target = resolve_native_target(
                    device,
                    variable,
                    value,
                    experiment=experiment,
                    template=template,
                    roles=roles,
                    status=status,
                )
            except GeecsConfigurationError as exc:
                raise GeecsConfigurationError(
                    f"trigger profile {writes.name!r}: {exc}"
                ) from exc
            targets.setdefault((device, variable), target)
    return targets


def _state(value: str | TriggerState) -> TriggerState:
    if isinstance(value, Enum):
        value = value.value
    try:
        return TriggerState(str(value).upper())
    except ValueError:
        names = ", ".join(s.value for s in TriggerState)
        raise GeecsConfigurationError(
            f"{value!r} is not a trigger state (one of {names})"
        ) from None
