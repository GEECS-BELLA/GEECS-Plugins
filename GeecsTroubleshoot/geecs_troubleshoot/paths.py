"""The paths: for each kind of subject, the problems an operator can pick and the checks they run.

What is picked decides the standard checks. The problem is what the operator
saw: it may add a check and never removes one, so a wrong guess, or "I'm not
sure", loses nothing. A new problem is a new row here.
"""

from __future__ import annotations

from dataclasses import dataclass

from geecs_troubleshoot import checks as c
from geecs_troubleshoot.models import Kind

NOT_SURE = "I'm not sure"


@dataclass(frozen=True)
class Problem:
    """One button: its text and what it adds.

    ``cameras``: offered for a camera only. ``scan``: asks which scan.
    """

    title: str
    adds: tuple[c.Check, ...] = ()
    cameras: bool = False
    scan: bool = False


#: The checks every case of a kind runs, in the order they are shown.
STANDARD: dict[Kind, tuple[c.Check, ...]] = {
    "device": (c.device_state, c.device_message, c.device_ioc, c.device_ioc_log, c.recent_writes, c.other_devices),
    "ioc": (c.ioc_container, c.ioc_log, c.service_health, c.ioc_devices, c.ioc_faults),
    "scanner": (c.scanner_status, c.scanner_queue, c.scanner_progress, c.devices_with_faults),
}  # fmt: skip

#: How the subject is after its IOC was restarted: what is read now, not what is collected every few minutes.
AFTER: dict[Kind, tuple[c.Check, ...]] = {
    "device": (c.device_state, c.device_message),
    "ioc": (c.ioc_devices, c.ioc_faults),
    "scanner": (),
}

PROBLEMS: dict[Kind, dict[str, Problem]] = {
    "device": {
        "error": Problem("Error or alarm"),
        "frozen": Problem("Frozen or not responding"),
        "setting": Problem("Won't take a setting", (c.locked_settings,)),
        "image": Problem("Image looks wrong", (c.camera_values,), cameras=True),
        "not-sure": Problem(NOT_SURE),
    },
    "ioc": {
        "down": Problem("Down or restarting"),
        "not-working": Problem("Running but not working"),
        "not-sure": Problem(NOT_SURE),
    },
    "scanner": {
        "failed": Problem("Scan failed", (c.picked_scan,), scan=True),
        "wont-start": Problem("Won't start"),
        "stuck": Problem("Stuck"),
        "data": Problem("Data missing", (c.picked_scan,), scan=True),
        "not-sure": Problem(NOT_SURE),
    },
}


def checks_for(kind: Kind, problem: str) -> tuple[c.Check, ...]:
    """The checks of one path: what the problem adds, after the standard ones."""
    return STANDARD[kind] + PROBLEMS[kind][problem].adds
