"""Scan mode in the bound plans: the bracket, the run's device list, the preflight, the release plan.

The device is :class:`~geecs_bluesky.devices.scan_mode.ScanModeControl`;
``plans/registry.py`` and ``plans/optimize.py`` drive it through here:

- :func:`scan_mode_bracket` enters scan mode inside the trigger bracket,
  right after ARMED and before the stage and the claim (a refused entry
  claims no scan number, the liveness gate's posture), and ends it in a
  finalizer before STANDBY, on every exit path but ``RE.halt()``.
- :func:`run_device_names` is the ``ScanStart`` gate's list: the run's
  detectors (their owners) and the profile's box.  Movers and the background telemetry are not required: an unlocked
  mover still takes sets, and a background readback is read from the
  gateway's cache either way.
- :func:`scan_mode_preflight` refuses, before the box is driven, what scan
  mode cannot carry: a worker without the control or the
  experiment's endpoint, a run device the roster lacks, a profile write
  that disagrees with the device's own DB boundary row (the device applies
  its ``startvalue`` on ``ScanStart``, after the bracket's ARMED), an
  announced address that does not resolve to this host, a CA gateway on
  another host (``EPICS_CA_ADDR_LIST``), and a device-side root that is
  no drive or UNC path (every device would save on its own drive).  The
  DB's ``RootPath`` is cross-checked against that root (a WARNING).
- :func:`release_scan_mode_plan` is the registered ``release_scan_mode``
  plan: end scan mode on the devices of a run that never ended it.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import socket
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp
from bluesky.utils import Msg
from geecs_schemas.trigger_profile import TriggerState

from geecs_core.epics_env import pva_addr_tokens

from geecs_bluesky.data_paths import local_data_root
from geecs_bluesky.devices.ca._view import geecs_device_of, owner_of
from geecs_bluesky.devices.detector import GeecsDetector
from geecs_bluesky.devices.scan_mode import (
    EXIT,
    EnterScanMode,
    ScanModeControl,
    check_announce_address,
    resolve_ipv4,
)
from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_bluesky.plans.streams import is_per_shot
from geecs_core.configs_repo import read_config_entry

logger = logging.getLogger(__name__)

#: The profile state the device's DB ``startvalue`` must agree with (the
#: bracket opens ARMED, then ``ScanStart`` applies the row), and the one its
#: ``endvalue`` must agree with (``ScanEnd`` applies the row, then STANDBY).
_BOUNDARY_PAIRS: tuple[tuple[TriggerState, str], ...] = (
    (TriggerState.ARMED, "startvalue"),
    (TriggerState.STANDBY, "endvalue"),
)


def run_device_names(
    detectors: Sequence[Any], shot_control: Any | None = None
) -> tuple[str, ...]:
    """The GEECS devices the entry waits for, in plan order, each once.

    The detectors' owners (a ``.scalars`` view names its owner), then the
    trigger profile's device(s);
    a plan-side object with no GEECS device behind it (the bin counter,
    the background snapshot) is skipped.
    """
    names: dict[str, None] = {}
    for obj in detectors:
        device = geecs_device_of(obj)
        if device:
            names.setdefault(device)
    for device in getattr(shot_control, "liveness_signals", None) or {}:
        names.setdefault(str(device))
    return tuple(names)


def paused_device_names(detectors: Sequence[Any]) -> tuple[str, ...]:
    """The run devices that pause between announced shots: its per-shot detectors' owners.

    A GEECS detector, its ``.scalars`` view or a native detector
    (:func:`~geecs_bluesky.plans.streams.is_per_shot`).  A condition (a
    stampless scalar device) and the trigger box acknowledge ``ScanStart``
    but keep their readbacks flowing, so a move on them still confirms on
    its readback.
    """
    names: dict[str, None] = {}
    for obj in detectors:
        device = geecs_device_of(obj)
        if device and is_per_shot(obj):
            names.setdefault(device)
    return tuple(names)


def entered_device_names(
    control: ScanModeControl,
    run_devices: Sequence[str],
    shot_control: Any,
    *,
    needed: Collection[str] = (),
) -> tuple[str, ...]:
    """*run_devices* without those whose DB ``scanmode_lock`` is disabled (never the box).

    A device with the lock disabled keeps its normal acquisition: the entry
    does not wait for its acknowledgement, and it records as it acquires
    (its stream, joined by stamp).  Read after :func:`scan_mode_preflight`,
    which re-reads the locks.  The box is always waited for.  A *needed*
    one (required) is WARNED: it free-runs, out of step with the announced
    shots (under a box-less profile nothing triggers it per shot).
    """
    box = {str(d) for d in getattr(shot_control, "liveness_signals", None) or {}}
    off = control.scan_mode_disabled
    skipped = [d for d in run_devices if d in off and d not in box]
    if skipped:
        logger.info(
            "scan mode: %s — scanmode_lock disabled in the DB, never in scan "
            "mode: not waited for at ScanStart, recorded as they acquire",
            ", ".join(skipped),
        )
    required = [d for d in skipped if d in set(needed)]
    if required:
        logger.warning(
            "scan mode: %s required but scanmode_lock disabled — it free-runs "
            "and saves no shot-numbered files; its shots are its own, not the "
            "announced ones",
            ", ".join(required),
        )
    return tuple(d for d in run_devices if d not in skipped)


def in_scan_mode(objs: Sequence[Any], entered: Sequence[str]) -> list[Any]:
    """The objects among *objs* whose GEECS device is one of *entered*."""
    names = set(entered)
    return [o for o in objs if geecs_device_of(o) in names]


def scan_parameter_for(plan_name: str) -> str:
    """The second ``ScanStart`` argument: Master Control sends ``Shot #`` for a NoScan."""
    return "Shot #" if plan_name == "count" else plan_name


def _stamped_owners(per_shot: Sequence[Any]) -> list[GeecsDetector]:
    """The GEECS detectors among *per_shot* whose shot is a stamp (no file plugin), once each."""
    owners: dict[int, GeecsDetector] = {}
    for obj in per_shot:
        owner = owner_of(obj)
        if isinstance(owner, GeecsDetector) and not owner.plugin_backed:
            owners.setdefault(id(owner), owner)
    return list(owners.values())


def _set_stamp(owner: GeecsDetector, on: bool):
    """Retarget *owner*'s stamp monitor on the RunEngine's loop (a CA subscription)."""

    async def do() -> None:
        owner.shot_stamp_from_systimestamp(on)

    return do


def _read_stamp(owner: GeecsDetector):
    """``acq_timestamp`` read uncached on the RunEngine's loop; ``None`` when it fails."""

    async def do() -> float | None:
        with contextlib.suppress(Exception):
            return float(await owner.acq_timestamp.get_value(cached=False))
        return None

    return do


def choose_shot_stamps(per_shot: Sequence[Any]):
    """Plan: set each stamped per-shot device's shot stamp for a scan-mode run; return the GEECS names on ``systimestamp``.

    A device whose ``acq_timestamp`` reads ``0.0`` (its LabVIEW driver never
    sets it; the gateway's placeholder) takes its shots from
    ``systimestamp``, which a device in scan mode publishes once per
    announced shot; every other device keeps ``acq_timestamp``, and so does
    one whose ``acq_timestamp`` cannot be read (the liveness gate judged it
    up).  Run by :func:`scan_mode_bracket` before the entry, and undone by
    :func:`reset_shot_stamps` in its finalizer; a run outside scan mode
    resets first, so it never inherits a halted run's choice.
    """
    chosen: list[str] = []
    for owner in _stamped_owners(per_shot):
        (task,) = yield from bps.wait_for([_read_stamp(owner)])
        value = task.result()
        if value is None:
            logger.warning(
                "%s: acq_timestamp could not be read — its shots stay on it",
                owner._geecs_device_name,
            )
        use = value is not None and value <= 0
        yield from bps.wait_for([_set_stamp(owner, use)])
        if use:
            chosen.append(owner._geecs_device_name)
    if chosen:
        logger.info(
            "%s: acq_timestamp is never set — in scan mode its shots are its "
            "systimestamp (once per announced shot), recorded as its acq_timestamp",
            ", ".join(chosen),
        )
    return chosen


def reset_shot_stamps(per_shot: Sequence[Any]):
    """Plan: every stamped per-shot device back on ``acq_timestamp`` (the run's finalizer)."""
    for owner in _stamped_owners(per_shot):
        yield from bps.wait_for([_set_stamp(owner, False)])


def scan_mode_bracket(
    plan: Any,
    control: ScanModeControl,
    entry: EnterScanMode,
    *,
    stamped: Sequence[Any] = (),
):
    """Enter scan mode before *plan*; end it in a finalizer (every exit path but a halt).

    The entry sits inside the finalizer too: an abort while it waits for
    the acknowledgements, the connections or the drain still ends scan
    mode (the exit cancels the entry's outstanding task first).  Before
    the entry the run's per-shot devices (*stamped*) take their scan-mode
    shot stamp (:func:`choose_shot_stamps`); the names are set on *plan*'s
    ``open_run`` as ``shot_stamp_systimestamp`` (a plan that copied its
    metadata when it was built still records them).  The finalizer ends
    scan mode, then puts the stamps back, whether or not the exit failed.
    """

    def body():
        chosen = yield from choose_shot_stamps(stamped)
        yield from bps.mv(control, entry)
        # An optional device the entry left out (silent, or acknowledging
        # with an error) runs outside scan mode, where its systimestamp is
        # the loop tick, never a shot: it goes back on acq_timestamp.
        entered = {d.casefold() for d in control.run_devices}
        left_out = [
            o
            for o in _stamped_owners(stamped)
            if o._geecs_device_name.casefold() not in entered
        ]
        yield from reset_shot_stamps(left_out)
        dropped = {o._geecs_device_name for o in left_out}
        chosen = [name for name in chosen if name not in dropped]

        def name_them(msg: Msg) -> Msg:
            if msg.command != "open_run":
                return msg
            return msg._replace(
                kwargs={**msg.kwargs, "shot_stamp_systimestamp": chosen}
            )

        return (yield from bpp.msg_mutator(plan, name_them))

    def leave():
        yield from bpp.finalize_wrapper(
            bps.mv(control, EXIT), reset_shot_stamps(stamped)
        )

    return (yield from bpp.finalize_wrapper(body(), leave()))


def values_agree(a: str | None, b: str | None) -> bool:
    """Whether two wire strings name the same value (``'4'`` and ``'4.0'`` do).

    A ``None`` on either side (a blank DB column) agrees with anything:
    the device writes nothing for it.
    """
    if a is None or b is None:
        return True
    x, y = a.strip(), b.strip()
    if x == y:
        return True
    try:
        return float(x) == float(y)
    except ValueError:
        return x.lower() == y.lower()


def boundary_conflicts(
    shot_control: Any, boundary_writes: Mapping[str, Sequence[Mapping[str, Any]]]
) -> list[str]:
    """Profile writes that disagree with the device's own DB boundary row, described."""
    writes = getattr(shot_control, "writes", None)
    if writes is None:
        return []
    conflicts: list[str] = []
    for state, column in _BOUNDARY_PAIRS:
        for device, variable, value in writes.writes_for_state(state):
            for row in boundary_writes.get(device, ()):
                if row.get("variable") != variable:
                    continue
                db_value = row.get(column)
                if not values_agree(value, db_value):
                    conflicts.append(
                        f"{device}:{variable} — the profile's {state.value} "
                        f"writes {value!r}, the device's DB row applies "
                        f"{db_value!r} as its {column}"
                    )
    return conflicts


def gateway_hosts() -> tuple[str, ...]:
    """The CA gateway's address list: the worker's ``EPICS_CA_ADDR_LIST``, else config.ini's."""
    raw = os.environ.get("EPICS_CA_ADDR_LIST") or read_config_entry(
        "epics", "ca_addr_list"
    )
    return tuple(pva_addr_tokens(raw))


def _is_local_address(ip: str) -> bool:
    """Whether *ip* is one of this host's addresses (a socket binds only there)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind((ip, 0))
    except OSError:
        return False
    return True


def check_gateway_host(local_ip: str, gateways: Sequence[str]) -> None:
    """Refuse a worker on another host than the CA gateway.

    A device in scan mode takes commands only from the announced address,
    and the gateway's puts (the fire, every set) leave from the gateway's
    host — so the two must be one host: a gateway address is accepted
    when it is the announced one or any other address of this host
    (loopback, a second interface).  An empty *gateways* (no
    ``EPICS_CA_ADDR_LIST``) cannot be checked and only warns.
    """
    if not gateways:
        logger.warning(
            "scan mode: EPICS_CA_ADDR_LIST is not set — cannot check that this "
            "worker shares the CA gateway's host (a device in scan mode takes "
            "commands only from the announced address %s)",
            local_ip,
        )
        return
    known: set[str] = set()
    for gateway in gateways:
        known |= resolve_ipv4(gateway)
    if known and local_ip not in known and not any(map(_is_local_address, known)):
        raise GeecsConfigurationError(
            f"scan mode: this worker would announce {local_ip} but the CA "
            f"gateway is at {', '.join(gateways)} — a device in scan mode "
            "takes commands only from the announced address, so the worker "
            "and the gateway must run on one host"
        )


#: A device-side root: a drive letter or a UNC share.
_DEVICE_ROOT = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")


def device_root_check(control: ScanModeControl) -> str:
    """Refuse a device-side root the devices could not use; return the translated root.

    The pushed path is the claimed folder translated onto config.ini's
    ``[Paths] geecs_device_server_data_base_path``; with the key unset the
    translation is this host's own POSIX path, and every saving device of
    the experiment (``ScanStart`` is multicast) would create that folder
    on its own drive.
    """
    local = local_data_root()
    translated = control.device_path(str(local or "/geecs-data")).rstrip("\\/")
    if _DEVICE_ROOT.match(translated):
        return translated
    if local is None:
        raise GeecsConfigurationError(
            "scan mode pushes device-side paths, but this host's data root is "
            "unknown (config.ini [Paths] geecs_data, or the share is not "
            "mounted yet) — the claimed folder could not be translated onto "
            "the devices' root"
        )
    raise GeecsConfigurationError(
        f"scan mode pushes device-side paths, but the data root {local!r} "
        f"translates to {translated!r}, not a drive or UNC path — set "
        "config.ini [Paths] geecs_device_server_data_base_path to the "
        "devices' root (Z:/data, or \\\\server\\share\\data)"
    )


def root_path_check(control: ScanModeControl) -> None:
    """WARN when the DB's ``RootPath`` and the device-side root the paths use disagree."""
    db_root = control.db_root_path
    if not db_root:
        return
    local = local_data_root()
    if not local:
        return
    translated = control.device_path(str(local)).rstrip("\\/")
    if translated and not db_root.rstrip("\\/").lower().startswith(translated.lower()):
        logger.warning(
            "scan mode: the DB's RootPath for %r is %r but the shot paths are "
            "built on %r (config.ini [Paths] geecs_device_server_data_base_path) "
            "— the devices may not find the folder",
            control.experiment,
            db_root,
            translated,
        )


def scan_mode_preflight(
    shot_control: Any,
    control: ScanModeControl | None,
    *,
    run_devices: Sequence[str],
) -> None:
    """Refuse, before the box is driven, a run scan mode cannot carry.

    The rules are the module docstring's; every refusal is a
    :exc:`~geecs_bluesky.exceptions.GeecsConfigurationError` naming the
    cause.  Runs only for a profile with ``use_scan_mode``.
    """
    name = getattr(shot_control, "profile_name", "?")
    if control is None:
        raise GeecsConfigurationError(
            f"trigger profile {name!r} asks for scan mode but this worker has "
            "no scan-mode control (a hermetic worker, or the experiment's "
            "scan-mode facts could not be read at environment open)"
        )
    if not control.enabled:
        raise GeecsConfigurationError(
            f"trigger profile {name!r} asks for scan mode but experiment "
            f"{control.experiment!r} has no multicast endpoint in the GEECS DB "
            "(expt.MultiCastIP / MultiCastRemotePort)"
        )
    if not run_devices:
        raise GeecsConfigurationError(
            "scan mode: the run has no GEECS device to announce to"
        )
    endpoints = control.device_endpoints
    unknown = [d for d in run_devices if d not in endpoints]
    if unknown:
        raise GeecsConfigurationError(
            f"scan mode: {', '.join(unknown)} not in the experiment's device "
            "roster — a run device must be an enabled device of "
            f"{control.experiment!r}"
        )
    control.refresh_boundary_writes()  # the rows the device will apply now
    control.refresh_scan_mode_locks()  # which devices the entry waits for
    conflicts = boundary_conflicts(shot_control, control.boundary_writes)
    if conflicts:
        raise GeecsConfigurationError(
            f"trigger profile {name!r} conflicts with the devices' own "
            "scan-boundary rows (applied by the device on ScanStart/ScanEnd): "
            + "; ".join(conflicts)
            + " — make the profile and the DB rows agree, or drop the row"
        )
    local_ip = control.resolve_local_ip(endpoints[run_devices[0]][0])
    check_announce_address(control.announce_address(local_ip), local_ip)
    check_gateway_host(local_ip, gateway_hosts())
    device_root_check(control)
    root_path_check(control)


def release_scan_mode_plan(control: ScanModeControl | None):
    """Build the registered ``release_scan_mode`` plan over *control*."""

    def release_scan_mode():
        """End GEECS scan mode on the devices of the last run, if it never ended.

        A run's exit runs in its finalizer on every path but ``RE.halt()``;
        after a halt the devices stay in scan mode, paused, until this
        item (or the next scan-mode run, which ends the old one first).
        Nothing happens when no run is in scan mode.  Opens no run.
        """
        if control is None:
            raise GeecsConfigurationError(
                "this worker has no scan-mode control (a hermetic worker, or "
                "the experiment's scan-mode facts could not be read at "
                "environment open) — nothing to release"
            )
        yield from bps.mv(control, EXIT)

    return release_scan_mode


__all__ = [
    "boundary_conflicts",
    "check_gateway_host",
    "choose_shot_stamps",
    "device_root_check",
    "entered_device_names",
    "gateway_hosts",
    "in_scan_mode",
    "paused_device_names",
    "release_scan_mode_plan",
    "reset_shot_stamps",
    "root_path_check",
    "run_device_names",
    "scan_mode_bracket",
    "scan_mode_preflight",
    "scan_parameter_for",
    "values_agree",
]
