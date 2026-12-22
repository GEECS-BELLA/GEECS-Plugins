"""The strict shot's shared helpers: the fire-and-await, the liveness, the bin.

The strict slot itself is :mod:`geecs_bluesky.plans.on_demand`.  Here:
:func:`fire_and_await_shot` (trigger every triggerable, fire between the
triggers and the wait, report the ones that missed — the shot-offset
calibration's shot), :func:`run_bracket` (the trigger box's run
bracket), the devices-down verdict, the confirmed-down read and the plugin's refusal reasons the
slot reports, :func:`name_failed_status`, and :class:`BinCounter`, the
``bin_number`` column.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable

import bluesky.plan_stubs as bps
from bluesky.preprocessors import finalize_wrapper
from bluesky.protocols import Triggerable
from bluesky.utils import FailedStatus, short_uid
from geecs_schemas.trigger_profile import TriggerState

from geecs_bluesky.devices.ca._view import geecs_device_name, geecs_device_of, owner_of
from geecs_bluesky.devices.ca.liveness import probe_stale_pvs, read_disconnected
from geecs_bluesky.devices.native import down_native_detectors, native_detectors
from geecs_bluesky.devices.native_setpoint import (
    down_native_setpoint_devices,
    native_setpoint_devices,
)
from geecs_bluesky.exceptions import (
    GeecsDeviceDownError,
    GeecsTriggerTimeoutError,
    failure_cause_text,
)

logger = logging.getLogger(__name__)


def _confirmed_down(devices: Sequence[Any], device_name: str):
    """Plan: ``True`` iff the named device's gateway ``CONNECTED`` PV reads down.

    Tells the two causes of a no-frame timeout apart: a dropped frame (the
    device is live, re-firing recovers) and a device whose TCP stream to
    the gateway died mid-scan (re-firing cannot help).  The read and its
    verdict rule are :func:`~geecs_bluesky.devices.ca.liveness.read_disconnected`
    — **fail-open**: no matching device, no ``connected_status`` child, or
    a failed read all return ``False``; only the exact ``Disconnected``
    choice string is a verdict, so a mock backend's ``""`` default reads
    live.
    """
    signal = getattr(_device_named(devices, device_name), "connected_status", None)
    if signal is None:
        return False
    down = yield from read_disconnected({device_name: signal})
    return bool(down)


def down_devices(devices: Sequence[Any], signals: Mapping[str, Any] | None = None):
    """Plan: the GEECS names of *devices* (and *signals*' devices) judged down — the one verdict.

    The rule every gate before a write shares (the run's
    :func:`~geecs_bluesky.plans.registry.liveness_gate`, a setup's
    :func:`~geecs_bluesky.plans.apply_setup.apply_setup_plan`): a native
    detector (a camera or a scope) is judged by its IOC
    (:func:`~geecs_bluesky.devices.native.down_native_detectors`: unreadable =
    down), a native setpoint device by its readbacks' severity
    (:func:`~geecs_bluesky.devices.native_setpoint.down_native_setpoint_devices`:
    INVALID or unreadable = down), and every other device carrying a
    ``connected_status`` by the gateway's ``CONNECTED``
    (:func:`~geecs_bluesky.devices.ca.liveness.read_disconnected`:
    fail-open, only the exact ``Disconnected`` string counts).  A device
    with none of these is not judged.

    Parameters
    ----------
    devices :
        Plan objects — devices or ``.scalars`` views (pass a child's owning
        device: a signal has no ``connected_status`` of its own).
    signals :
        Extra GEECS name → ``CONNECTED`` signal to read first (the trigger
        box's :attr:`~geecs_bluesky.devices.shot_control.ShotControl.liveness_signals`;
        its native devices come in *devices*, as their liveness nouns).

    Returns
    -------
    list of str
        The devices judged down: the natives first, then the gateway's.
    """
    natives = [*native_detectors(devices), *native_setpoint_devices(devices)]
    native_down = yield from down_native_detectors(natives)
    native_down += yield from down_native_setpoint_devices(natives)
    to_read: dict[str, Any] = dict(signals or {})
    for obj in devices:
        if owner_of(obj) in natives:
            continue
        signal = getattr(obj, "connected_status", None)
        if signal is None:
            continue
        to_read.setdefault(geecs_name(obj), signal)
    # An unreadable CONNECTED before a write is abnormal (the gateway serves
    # it for every DB device) and cost the connect timeout: say so.
    down = yield from read_disconnected(to_read, unreadable_level=logging.WARNING)
    return [*native_down, *down]


def stale_devices(objs: Sequence[Any]):
    """Plan: the GEECS devices among *objs* whose LabVIEW loop looks frozen, ``(name, age s | None)``.

    Each object's namespace device (:func:`device_root`) is judged by its
    ``systimestamp`` (:func:`~geecs_bluesky.devices.ca.liveness.probe_stale_pvs`:
    older than 30 s, or never set), the sibling of the ``CONNECTED`` PV
    its ``connected_status`` reads.  A device with no gateway
    ``connected_status`` (a native one, a pseudo itself — pass its
    components, :func:`mover_roots`) is not judged.  A
    warning's evidence, never a refusal.
    """
    from geecs_core.pv_naming import DEVICE_STATUS_VARIABLE, normalize_component

    from geecs_bluesky.devices.ca.gateway_put import bare_pv

    status = ":" + normalize_component(DEVICE_STATUS_VARIABLE)
    stamp = ":" + normalize_component("systimestamp")

    stamp_pvs: dict[str, str] = {}
    for obj in objs:
        root = device_root(obj)
        signal = getattr(root, "connected_status", None)
        source = getattr(signal, "source", None)
        if not isinstance(source, str):
            continue
        try:
            pv = bare_pv(source)
        except ValueError:
            continue  # not a gateway PV (a native device, a mock)
        if pv.endswith(
            status
        ):  # the device's status PV and its loop stamp are siblings
            stamp_pvs.setdefault(geecs_name(root), pv[: -len(status)] + stamp)
    if not stamp_pvs:
        return []
    found: list[tuple[str, float | None]] = []

    async def probe() -> None:
        found.extend(await asyncio.to_thread(probe_stale_pvs, stamp_pvs))

    yield from bps.wait_for([probe])
    return found


def device_root(obj: Any) -> Any | None:
    """The namespace device behind a plan object: itself, a view's owner, a child's GEECS parent.

    ``None`` when no GEECS device is behind it (a catalog pseudo, the bin
    counter).  What :func:`down_devices` judges for a mover: a settable
    child names its device but has no liveness of its own, so the walk goes
    on to the outermost ancestor carrying the same GEECS name (the
    namespace noun).
    """
    name = geecs_device_of(obj)
    if name is None:
        return None
    node: Any = owner_of(obj)
    root = node
    for _ in range(8):
        node = getattr(node, "parent", None)
        if node is None:
            break
        if getattr(node, "_geecs_device_name", None) == name:
            root = node
    return root


def mover_roots(movers: Sequence[Any]) -> list[Any]:
    """The namespace devices a run moves: each mover's :func:`device_root`.

    A pseudo positioner has no GEECS device of its own; it moves its
    components, so their devices are the ones moved.
    """
    roots: list[Any] = []
    for mover in movers:
        parts = getattr(mover, "component_settables", None)
        for part in parts if parts is not None else (mover,):
            root = device_root(part)
            if root is not None and all(root is not r for r in roots):
                roots.append(root)
    return roots


def needed_device_names(
    required: Sequence[Any], movers: Sequence[Any], shot_control: Any | None
) -> frozenset[str]:
    """The GEECS devices a run cannot go without — the one rule of what refuses it.

    The *required* per-shot devices, the devices the run moves (*movers*;
    a pseudo positioner's components, :func:`mover_roots`), and the
    trigger profile's box.  Any other device the run lists may be
    down at its start (``registry.drop_down_devices``: left out) or silent
    after ``ScanStart`` (left out of scan mode) without refusing it.
    """
    names = {geecs_name(obj) for obj in required}
    names |= {geecs_name(root) for root in mover_roots(movers)}
    names |= {str(d) for d in getattr(shot_control, "liveness_signals", None) or {}}
    names |= {str(d) for d in getattr(shot_control, "native_liveness", None) or {}}
    return frozenset(names)


def geecs_name(obj: Any) -> str:
    """The GEECS device name of a plan object (the one rule, :func:`geecs_device_name`)."""
    return geecs_device_name(obj)


def plugin_reasons(devices: Sequence[Any]):
    """Plan: each device's file-plugin reasons, joined; ``""`` without a plugin or a message.

    A plugin-backed camera that yields no frame may be delivering every
    frame to a plugin that refuses them — a stack that could not be
    opened, a frame of another shape than the open stack's — and the
    refusal reaches only the plugin's ``WriteMessage``.  Read once per miss through
    :meth:`~geecs_bluesky.devices.detector.GeecsDetector.plugin_reasons`
    (bounded per plugin), so the incomplete-shot warning and the step's
    failure carry the plugin's reason beside the device's name instead of
    blaming camera frame drops.  A device without the method — a scalars
    view, a scalar device — contributes ``""``.
    """
    reasons: list[str] = []
    for obj in devices:
        read = getattr(obj, "plugin_reasons", None)
        if read is None:
            reasons.append("")
            continue
        found: list[str] = []

        async def collect(read: Any = read, found: list[str] = found) -> None:
            found.extend(await read())

        yield from bps.wait_for([collect])
        reasons.append("; ".join(found))
    return reasons


def _device_named(devices: Sequence[Any], device_name: str) -> Any | None:
    return next(
        (
            obj
            for obj in devices
            if device_name
            in (getattr(obj, "_geecs_device_name", None), getattr(obj, "name", None))
        ),
        None,
    )


def name_failed_status(plan: Any):
    """Plan wrapper: a ``FailedStatus`` escaping *plan* reads as its cause.

    The stock ``run_wrapper`` writes ``str(exc)`` into the stop document's
    ``reason`` as the exception passes it, and a ``FailedStatus``'s own text
    is the status repr — which for a *falsy* cause (a refused
    ``aioca.CANothing``) is not even ``errored: …`` but ``done``.  The
    exception's text is replaced with the
    shared rendering (:func:`~geecs_bluesky.exceptions.failure_cause_text`:
    the cause by ``str`` plus its notes) as it passes; type, cause and
    traceback are untouched, so every ``except FailedStatus`` upstream still
    matches.  Idempotent, so the GEECS hooks (inside ``run_wrapper``, for the
    stop document) and the bound plan (outside it, for the manager's report
    of a failure before or after the run) can both apply it.
    """
    try:
        return (yield from plan)
    except FailedStatus as exc:
        if exc.__cause__ is not None:  # a cause-less status keeps its own text
            exc.args = (failure_cause_text(exc),)
        raise


def run_bracket(plan: Any, shot_control: Any, opening: TriggerState) -> Any:
    """Bracket a run *opening* → … → STANDBY through *shot_control*.

    A strict run opens ARMED (the single-shot source), the shot-offset
    calibration OFF (quiet).  Both close in the machine's idle state,
    whatever the plan did.
    """
    yield from bps.mv(shot_control, opening.value)

    def standby():
        yield from bps.mv(shot_control, TriggerState.STANDBY.value)

    return (yield from finalize_wrapper(plan, standby()))


def _log_non_frame_failure(exc: FailedStatus) -> None:
    """ERROR-log a failed status that is *not* a missing frame, naming its cause.

    This line is the scan log's record of what failed at the fire: the
    ``FailedStatus`` propagates unwrapped, rendered by the shared
    :func:`~geecs_bluesky.exceptions.failure_cause_text`.
    """
    logger.error(
        "shot failed, but not from a missing frame — another shot cannot "
        "help, so the failure propagates: %s",
        failure_cause_text(exc),
    )


def fire_and_await_shot(devices: Sequence[Any], fire: Callable):  # noqa: C901
    """Arm the waiters, fire one shot, await every device; return the ones that missed.

    The one GEECS line in the scan path: the fire sits *between* the
    triggers and the wait, so every detector has baselined its stamp before
    the shot exists.  Each triggerable is awaited in its own group, so
    every device's outcome is known — a no-frame timeout on one device
    (:exc:`~geecs_bluesky.exceptions.GeecsTriggerTimeoutError`) does not
    hide the others'.  The devices that missed are returned; the caller
    records the row with their columns empty and decides on another shot.
    A frameless device whose ``CONNECTED`` PV reads
    Disconnected went down mid-scan, so
    :exc:`~geecs_bluesky.exceptions.GeecsDeviceDownError` is raised instead —
    another shot cannot help.  Any other failed status (a refused
    SINGLESHOT put, an unexpected error) propagates untouched: re-firing on
    it could issue extra physical shots.

    The RunEngine delivers a failed status by *throwing* it into the plan
    at the next message, and a second failure landing meanwhile replaces
    the first, so the exceptions seen here are not a reliable census of
    the misses; the devices' own ``missed_shot`` flags are.  The waits are
    repeated until each group is consumed, so no stashed failure escapes to
    a later message.

    Parameters
    ----------
    devices:
        The devices of the shot.  Triggerable ones are armed and awaited.
    fire:
        Plan-stub callable emitting exactly one trigger.

    Yields
    ------
    Bluesky messages.

    Returns
    -------
    list
        The triggerables whose frame never arrived (empty for a complete shot).
    """
    triggerables = [obj for obj in devices if isinstance(obj, Triggerable)]
    groups = {
        obj: f"{short_uid('single_shot')}-{i}" for i, obj in enumerate(triggerables)
    }
    for obj, group in groups.items():
        yield from bps.trigger(obj, group=group, wait=False)
    fire_t0 = time.monotonic()
    try:
        yield from fire()
    except FailedStatus as exc:
        # The fire is a waited ``mv``, so a refused SINGLESHOT put fails
        # right here, before any wait — name it, then propagate untouched.
        # A detector's own no-frame timeout can also be thrown in here (its
        # wait budget started at trigger; a stalled put outlives it): that
        # is not this line's fault class, so it propagates unlabelled.
        if not isinstance(exc.__cause__, GeecsTriggerTimeoutError):
            _log_non_frame_failure(exc)
        raise
    fire_done = time.monotonic()
    for group in groups.values():
        for _ in range(2 * len(groups) + 2):
            try:
                yield from bps.wait(group=group)
                break
            except FailedStatus as exc:
                if not isinstance(exc.__cause__, GeecsTriggerTimeoutError):
                    _log_non_frame_failure(exc)
                    raise
        else:  # pragma: no cover - the RunEngine consumes a group per wait
            raise RuntimeError(f"trigger group {group!r} never settled")
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "shot phases: fire %.1f ms, frame wait %.1f ms (%d triggerables)",
            (fire_done - fire_t0) * 1e3,
            (time.monotonic() - fire_done) * 1e3,
            len(triggerables),
        )
    missed = [obj for obj in triggerables if getattr(obj, "missed_shot", False)]
    for obj in missed:
        device_name = geecs_name(obj)
        down = yield from _confirmed_down(devices, device_name)
        if down:
            raise GeecsDeviceDownError(
                f"{device_name}: the gateway reports this device "
                "DISCONNECTED — it went down mid-scan (not a frame "
                "drop; another shot cannot help). Check the GEECS device.",
                device_name=device_name,
            )
    return missed


class BinCounter:
    """The ``bin_number`` column: which step of the scan a row belongs to.

    GEECS analysis groups an s-file's rows by ``Bin #`` — one bin per scan
    step, every shot of that step in it — and the Tiled → s-file exporter
    reads it from a ``bin_number`` event column
    (``geecs_data_utils.tiled_export``).  The stock plans have no such
    notion (one row per step), so the GEECS ``per_step`` counts steps and
    reads this tiny ``Readable`` into every row.  Nothing ophyd about it: a
    plain Bluesky ``Readable`` — ``name``, ``parent``, ``read``,
    ``describe`` — with no connection to make.
    """

    name = "bin_number"
    parent = None

    def __init__(self) -> None:
        self.value = 0
        self._assigned: int | None = None

    def assign(self, value: int) -> None:
        """Name the next step's bin, in place of the next count.

        A random-order sweep visits its positions shuffled; each one keeps
        the bin of its place in the authored order, so the plan assigns it
        before the step (``sweep`` through ``per_step.bins``).
        """
        self._assigned = value

    def advance(self) -> None:
        """Move to the next step's bin: the assigned one, else the next count."""
        if self._assigned is None:
            self.value += 1
        else:
            self.value, self._assigned = self._assigned, None

    def read(self) -> dict[str, Any]:
        """The current bin number as a Bluesky reading."""
        return {self.name: {"value": self.value, "timestamp": time.time()}}

    def describe(self) -> dict[str, Any]:
        """The data key: a scalar integer sourced from the plan."""
        return {
            self.name: {"source": "plan:bin_number", "dtype": "integer", "shape": []}
        }
