"""Restarting the case's IOC: which one it is, whether it may be now, and the one question to the facility's helper.

This service holds no key and starts no program: it asks on a local socket
(README, "Restarting an IOC"), and what may be restarted is decided on the
IOC's own host. Whether a scan is running is asked here.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from geecs_troubleshoot.checks import SHARED, named, slug
from geecs_troubleshoot.models import Case
from geecs_troubleshoot.reads import NotHere, Reads, Unread
from geecs_troubleshoot.settings import Experiment

#: Longer than the helper itself waits for a host.
CHECK_S, RESTART_S = 30.0, 360.0
#: What the helper may answer (README, "Restarting an IOC").
RESULTS = {
    "check": ("can", "refused"),
    "restart": ("refused", "done", "no_camera", "not_ready", "failed", "unknown"),
}


class NotNow(Exception):
    """It is not restarted; the text says why."""


@dataclass(frozen=True)
class Target:
    """An IOC: its host, its service there, the devices it serves and their experiments."""

    host: str
    service: str
    devices: tuple[str, ...] = ()
    experiments: tuple[Experiment, ...] = field(default=(), compare=False)
    #: Its files on the host changed since it was last deployed.
    behind: bool = field(default=False, compare=False)


async def target(reads: Reads, case: Case) -> Target:
    """The IOC of the case's subject, on the one host that has it."""
    service, where = "", ""
    if case.subject.kind == "ioc":
        where, _, service = case.subject.name.partition("/")
    if case.subject.kind == "scanner" or where == SHARED:
        raise NotHere("not an IOC")
    devices: list[str] = []
    experiments = []
    for exp in reads.settings.experiments:
        registry = await reads.ioc_names(exp)
        if case.subject.kind == "device" and exp.name == case.experiment:
            if case.subject.name not in registry:
                raise NotHere("a LabVIEW device has no IOC")
            service = registry[case.subject.name] or slug(case.subject.name)
    for exp in reads.settings.experiments:
        served = sorted(n for n, ioc in (await reads.ioc_names(exp)).items() if (ioc or slug(n)) == service)  # fmt: skip
        if served:
            devices += served
            experiments.append(exp)
    found = [(h["host"], s.get("behind") is True) for h in (await reads.iocs())["hosts"] if where in ("", h["host"]) for s in h["services"] if s["name"] == service]  # fmt: skip
    if len(found) != 1:
        raise Unread(f"{service} is on more than one host" if found else f"no host that answered has {service}")  # fmt: skip
    # one that no registry names may be any experiment's
    return Target(found[0][0], service, tuple(devices), tuple(experiments) or reads.settings.experiments, found[0][1])  # fmt: skip


async def no_scan(reads: Reads, ioc: Target) -> None:
    """Refuse while a scan runs, or while nobody can say that none does."""
    for exp in ioc.experiments:
        try:
            s = await reads.scanner(exp, "status")
        except NotHere as exc:
            raise NotNow(f"nobody can say whether {exp.name} is scanning: {exc}") from exc  # fmt: skip
        except Unread as exc:
            raise NotNow(f"whether {exp.name} is scanning is not known: {exc}") from exc
        if s.get("connected") is not True:
            raise NotNow(f"whether {exp.name} is scanning is not known: its scanner is not connected")  # fmt: skip
        idle = s.get("manager_state") == "idle" and s.get("re_state") in (None, "idle")
        if not idle or s.get("running_item_uid"):
            raise NotNow(f"{exp.name} is scanning, or about to: wait for it to end")


async def ask(socket: Path, do: Literal["check", "restart"], ioc: Target) -> tuple[str, str]:  # fmt: skip
    """The helper's answer; an unanswered restart is ``unknown``, for it may have happened."""
    lost = "unknown" if do == "restart" else "refused"
    try:
        async with asyncio.timeout(RESTART_S if do == "restart" else CHECK_S):
            reader, writer = await asyncio.open_unix_connection(str(socket))
            try:
                question = {"do": do, "host": ioc.host, "service": ioc.service}
                writer.write(json.dumps(question).encode() + b"\n")
                await writer.drain()
                said = json.loads(await reader.readline())
            finally:
                writer.close()
    except (FileNotFoundError, ConnectionRefusedError, PermissionError):
        return "refused", "the restart helper does not answer on this machine"
    except TimeoutError:
        return lost, "no answer in time"
    except (OSError, ValueError):
        return lost, "the restart helper gave no answer"
    if not isinstance(said, dict) or said.get("result") not in RESULTS[do]:  # fmt: skip
        return lost, "the restart helper's answer could not be read"
    return said["result"], str(said.get("text") or "")[:300]


async def may(reads: Reads, ioc: Target) -> None:
    """Refuse unless the host says it may be restarted and no scan runs."""
    socket = reads.settings.restart_socket
    assert socket is not None  # the desk had it
    result, text = await ask(socket, "check", ioc)
    if result != "can":
        raise NotNow(text)
    await no_scan(reads, ioc)


def stops(ioc: Target) -> str:
    """What a restart takes away while it lasts, for the person who presses."""
    whose = f"{named(list(ioc.devices))} give{'s' if len(ioc.devices) == 1 else ''}" if ioc.devices else "Its devices give"  # fmt: skip
    changed = " Its files on the host have changed since it was deployed: it takes them up." if ioc.behind else ""  # fmt: skip
    return f"{whose} nothing for about a minute, and a setting it does not save goes back to its start value.{changed}"
