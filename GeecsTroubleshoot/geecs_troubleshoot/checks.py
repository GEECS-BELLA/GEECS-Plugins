"""The checks: each a read-only async function of a case, answering with findings.

A check says what its source says and how old that is. A source that does not
answer is ``unknown``, never a fault of the subject; one the facility has not
set (``NotHere``) is left out. Nothing here connects to a
device, its serial port or its IOC: each asks a service that already watches it
(a second client on a serial port has stopped a device before).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from geecs_troubleshoot.models import Case, Finding
from geecs_troubleshoot.reads import Answer, NotHere, Reads, Unread
from geecs_troubleshoot.settings import Experiment

logger = logging.getLogger(__name__)

#: Longer than the slowest read (the front page's 20 s).
CHECK_TIMEOUT_S = 25.0
#: An IOC status file older than this says what was, not what is (the front page's limit).
STATUS_OLD_S = 300
#: An IOC that started this recently is worth saying first.
RECENT_S = 3600
#: Names listed before "and N more".
NAMED = 6
#: The device module's words for a device or a value that has a fault.
FAULTS = ("error", "stale", "not answering", "unreachable")
#: The path segment that stands for a host in a shared service's name.
SHARED = "services"


@dataclass
class Context:
    """What a check is given."""

    case: Case
    experiment: Experiment
    reads: Reads
    now: dt.datetime


Check = Callable[[Context], Awaitable[list[Finding]]]


def named(names: list[str]) -> str:
    """The names, the first few in full."""
    more = len(names) - NAMED
    return ", ".join(names[:NAMED]) + (f" and {more} more" if more > 0 else "")


def ago(then: dt.datetime, now: dt.datetime) -> str:
    """How long since ``then``, in one unit."""
    seconds = max(0, int((now - then).total_seconds()))
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            n = seconds // size
            return f"{n} {unit}{'' if n == 1 else 's'}"
    return "less than a minute"


# ---- a device ---------------------------------------------------------------


async def device_state(ctx: Context) -> list[Finding]:
    """The device's state word, the values behind it and its heartbeat."""
    body = await ctx.reads.device(ctx.experiment, ctx.case.subject.name)
    word = body.get("state") or "unknown"
    if body.get("source") == "gateway":
        note = "This is a LabVIEW device, so little more than its connection can be checked."  # fmt: skip
        if word == "live":
            text, state = f"The gateway is connected to it. {note}", "ok"
        elif word in FAULTS:
            text, state = f"The gateway is not connected to it ({word}). {note}", "problem"  # fmt: skip
        else:
            text, state = f"Its connection is not known ({word}). {note}", "unknown"
        return [Finding(check="device_state", state=state, text=text)]

    if body.get("connection_only"):
        kit = {"live": "ok", "unreachable": "problem"}.get(word, "unknown")
        said = {"ok": "It is connected", "problem": "It is not connected"}.get(kit, "Its connection is not known")  # fmt: skip
        return [Finding(check="device_state", state=kit, text=said)]

    by_word: dict[str, list[str]] = {}
    for role in body.get("roles") or []:
        if (verdict := role.get("verdict")) not in (None, "live"):
            label = role.get("label") or role["role"]
            by_word.setdefault(verdict, []).append(f"{label} ({role['axis']})" if role.get("axis") else label)  # fmt: skip
    order = sorted(by_word, key=lambda w: (w not in FAULTS, w))
    causes = "; ".join(f"{w}: {named(by_word[w])}" for w in order)
    bad = word in FAULTS or any(w in FAULTS for w in by_word)
    state = "problem" if bad else "ok" if word == "live" else "unknown"
    text = f"Its state is {word}" + (f". {causes}" if causes else "")
    found = [Finding(check="device_state", state=state, text=text)]
    beat = body.get("heartbeat")
    if beat is None:  # its IOC serves none
        return found
    if beat == "live":
        text, state = "Its IOC's heartbeat is current", "ok"
    else:
        text, state = f"Its IOC's heartbeat is {beat}", "problem" if beat in FAULTS else "unknown"  # fmt: skip
    return [*found, Finding(check="heartbeat", state=state, text=text)]


async def camera_values(ctx: Context) -> list[Finding]:
    """What the camera says of itself: detector state, frame rate, exposure and the like, as read now."""
    body = await ctx.reads.device(ctx.experiment, ctx.case.subject.name)
    shown = []
    for role in body.get("roles") or []:
        if role.get("role") in ("rate", "exposure", "gain", "trigger_mode") and role.get("value") is not None:  # fmt: skip
            value = role["value"]
            value = f"{value:.4g}" if isinstance(value, float) else str(value)
            shown.append(f"{role.get('label') or role['role']} {value} {role.get('units') or ''}".strip())  # fmt: skip
    if not shown:
        raise Unread("its frame rate and exposure were not given")
    return [Finding(check="camera_values", state="ok", text="Camera values now: " + ", ".join(shown))]  # fmt: skip


async def locked_settings(ctx: Context) -> list[Finding]:
    """The settings that are refused while a scan holds the device."""
    body = await ctx.reads.device(ctx.experiment, ctx.case.subject.name)
    writable = [r for r in body.get("roles") or [] if r.get("writable")]
    if not writable:
        return [Finding(check="locked_settings", state="ok", text="It has no setting that can be changed from the pages")]  # fmt: skip
    locked = [r.get("label") or r["role"] for r in writable if r.get("locked")]
    if not locked:
        return [Finding(check="locked_settings", state="ok", text="No setting of it is locked during a scan")]  # fmt: skip
    return [Finding(check="locked_settings", state="ok", text=f"Refused while a scan is using it: {named(locked)}")]  # fmt: skip


async def _status(ctx: Context) -> tuple[Answer, dt.datetime]:
    """The IOC status file and its time; one too old is not evidence."""
    body = await ctx.reads.iocs()
    checked = dt.datetime.fromisoformat(body["checked"])
    if not -STATUS_OLD_S <= (ctx.now - checked).total_seconds() <= STATUS_OLD_S:
        raise Unread(f"the IOC status is {ago(checked, ctx.now)} old")
    return body, checked


def _service(ctx: Context, host: str, service: Answer, checked: dt.datetime) -> Finding:
    """What Docker says of one IOC's container; it does not say the IOC serves anything."""
    state = service["state"]
    text, kit = f"Its container on {host} is {state}", "problem"
    if state in ("running", "bench"):
        kit = "ok"
        if service.get("since"):
            since = dt.datetime.fromisoformat(service["since"])
            text += f", started {ago(since, ctx.now)} ago"
            if (ctx.now - since).total_seconds() < RECENT_S:
                kit = "problem"
    elif state == "unlisted":
        text += " (it is not in the host's list of what should run)"
    if n := service.get("restarts"):
        text += f", restarted by Docker {n} time{'' if n == 1 else 's'}"
    return Finding(check="container", state=kit, text=text, as_of=checked)


def _neighbours(host: Answer, own: str, checked: dt.datetime) -> Finding:
    """The rest of the host's services."""
    others = [s for s in host["services"] if s["name"] != own]
    down = [s["name"] for s in others if s["state"] not in ("running", "bench")]
    if not others:
        text = "Nothing else runs on this host"
    elif down:
        text = f"Also not running on this host: {named(down)}"
    else:
        text = "Everything else on this host is running"
    return Finding(check="same_host", state="problem" if down else "ok", text=text, as_of=checked)  # fmt: skip


async def device_ioc(ctx: Context) -> list[Finding]:
    """The device's IOC: its container, and the others on the same host."""
    name = ctx.case.subject.name
    registry = await ctx.reads.ioc_names(ctx.experiment)
    if name not in registry:  # a LabVIEW device has no IOC, and device_state says so
        return []
    ioc = registry[name] or slug(name)
    body, checked = await _status(ctx)
    for host in body["hosts"]:
        for service in host["services"]:
            if service["name"] == ioc:
                return [_service(ctx, host["host"], service, checked), _neighbours(host, ioc, checked)]  # fmt: skip
    if unread := [h["host"] for h in body["hosts"] if not h["ok"]]:
        raise Unread(f"no host that answered runs its IOC {ioc}; not answering: {named(unread)}")  # fmt: skip
    if not registry[name]:
        raise Unread("the device registry does not name its IOC")
    return [Finding(check="container", state="problem", text=f"No host runs its IOC {ioc}", as_of=checked)]  # fmt: skip


def slug(device: str) -> str:
    """The service name an IOC serving one device alone takes: ``U_HasoLift`` is ``u-hasolift``."""
    return device.lower().replace("_", "-")


def _faulty(rows: list[Answer]) -> list[str]:
    """The devices with a fault, dormant ones out."""
    return [r["name"] for r in rows if r.get("word") != "dormant" and (r.get("alarm") or r.get("word") in FAULTS)]  # fmt: skip


async def other_devices(ctx: Context) -> list[Finding]:
    """Whether the trouble is this device's alone: the devices sharing its IOC, and how many others have a fault."""
    own = ctx.case.subject.name
    faulty = [n for n in _faulty(await ctx.reads.devices(ctx.experiment)) if n != own]
    try:
        registry = await ctx.reads.ioc_names(ctx.experiment)
    except Unread:
        registry = {}
    ioc = registry.get(own)
    shared = [n for n, i in registry.items() if ioc and i == ioc and n != own]
    if both := [n for n in shared if n in faulty]:
        return [Finding(check="other_devices", state="problem", text=f"Other devices on the same IOC have a fault too: {named(both)}")]  # fmt: skip
    if faulty:
        return [Finding(check="other_devices", state="ok", text=f"Other devices with a fault now: {named(faulty)}")]  # fmt: skip
    return [Finding(check="other_devices", state="ok", text="No other device has a fault")]  # fmt: skip


# ---- an IOC or a shared service ----------------------------------------------


async def ioc_container(ctx: Context) -> list[Finding]:
    """The IOC's container, the rest of its host and the state of the devices it serves."""
    where, _, own = ctx.case.subject.name.partition("/")
    if where == SHARED:
        return []
    body, checked = await _status(ctx)
    host = next((h for h in body["hosts"] if h["host"] == where), None)
    if host is None:
        raise Unread(f"{where} is not in the IOC status")
    if not host["ok"]:
        why = host.get("error") or "no reason given"
        return [Finding(check="container", state="problem", text=f"{where} did not answer: {why}", as_of=checked)]  # fmt: skip
    service = next((s for s in host["services"] if s["name"] == own), None)
    if service is None:
        return [Finding(check="container", state="problem", text=f"{where} has no service {own}", as_of=checked), _neighbours(host, own, checked)]  # fmt: skip
    return [_service(ctx, where, service, checked), _neighbours(host, own, checked)]


async def ioc_devices(ctx: Context) -> list[Finding]:
    """The devices the IOC serves, and which have a fault."""
    where, _, own = ctx.case.subject.name.partition("/")
    if where == SHARED:
        return []
    registry = await ctx.reads.ioc_names(ctx.experiment)
    served = [n for n, ioc in registry.items() if (ioc or slug(n)) == own]
    if not served:
        return [Finding(check="devices_served", state="ok", text="The device registry lists no device on it")]  # fmt: skip
    faulty = [
        n for n in _faulty(await ctx.reads.devices(ctx.experiment)) if n in served
    ]
    text = f"It serves {named(served)}. " + (f"With a fault now: {named(faulty)}" if faulty else "None has a fault")  # fmt: skip
    return [Finding(check="devices_served", state="problem" if faulty else "ok", text=text)]  # fmt: skip


async def service_health(ctx: Context) -> list[Finding]:
    """A shared service's own health answer."""
    where, _, title = ctx.case.subject.name.partition("/")
    if where != SHARED:
        return []
    if url := ctx.reads.settings.health_urls.get(title):
        try:
            body = await ctx.reads.json(title, url)
        except Unread as exc:
            # its own health route: no answer is the finding
            return [Finding(check="health", state="problem", text=str(exc))]
        good = body.get("ok") is not False and str(body.get("status") or "ok").lower() in ("ok", "healthy", "up")  # fmt: skip
        return [Finding(check="health", state="ok" if good else "problem", text=f"{title} answers" + ("" if good else ", and reports a problem"))]  # fmt: skip
    page = await ctx.reads.front_page()
    service = next((s for s in page.get("services") or [] if s["title"] == title), None)
    if service is None or not service.get("health"):
        raise Unread(f"{title} has no health check")
    health = service["health"]
    state = {"ok": "ok", "failed": "problem", "degraded": "problem"}.get(health["kit"], "unknown")  # fmt: skip
    return [Finding(check="health", state=state, text=f"{title}: {health['word']}")]


# ---- a scanner ----------------------------------------------------------------


async def scanner_status(ctx: Context) -> list[Finding]:
    """Whether the scanner can run a scan, and what it says is in the way."""
    s = await ctx.reads.scanner(ctx.experiment, "status")
    word = s.get("run_word") or "unknown"
    why = [str(s[k]) for k in ("detail", "readiness_detail") if s.get(k)]
    good = s.get("connected") is True and s.get("readiness") == "ready"
    text = f"The scanner says it is {word}" + ("" if good else ", and not ready for a scan")  # fmt: skip
    found = [Finding(check="scanner_status", state="ok" if good else "problem", text=". ".join([text, *why]))]  # fmt: skip
    writer = s.get("tiled_writer") or {}
    if writer and (writer.get("state") != "ok" or writer.get("failed")):
        found.append(Finding(check="run_records", state="problem", text=f"Saving of run records: {writer.get('detail') or writer.get('state')}"))  # fmt: skip
    return found


async def scanner_queue(ctx: Context) -> list[Finding]:
    """What runs and what waits."""
    q = await ctx.reads.scanner(ctx.experiment, "queue")
    running, waiting = q.get("running"), q.get("waiting") or []
    text = f"Running: {running.get('summary') or running.get('plan')}" if running else "No scan is running"  # fmt: skip
    text += f". {len(waiting)} waiting in the queue"
    return [Finding(check="queue", state="ok", text=text)]


async def scanner_progress(ctx: Context) -> list[Finding]:
    """How far the current scan is, and what it waits on."""
    p = await ctx.reads.scanner(ctx.experiment, "progress")
    if not p.get("available"):
        raise Unread(p.get("detail") or "the scanner gives no progress")
    if p.get("scan_number") is None:
        return []
    text = f"Scan {p['scan_number']}: {p.get('shots_done') or 0} of {p.get('planned_total') or 'an unknown number of'} shots"  # fmt: skip
    if p.get("paused_reason"):
        text += f", paused: {p['paused_reason']}"
    if waits := p.get("waiting_on"):
        text += f", waiting on {named(waits) if isinstance(waits, list) else waits}"
        if p.get("waiting_s") is not None:
            text += f" for {p['waiting_s']:.0f} s"
    return [Finding(check="progress", state="problem" if waits or p.get("paused_reason") else "ok", text=text)]  # fmt: skip


async def devices_with_faults(ctx: Context) -> list[Finding]:
    """The experiment's devices with a fault: a scan that needs one cannot run."""
    faulty = _faulty(await ctx.reads.devices(ctx.experiment))
    if not faulty:
        return [Finding(check="devices", state="ok", text="No device has a fault")]
    return [Finding(check="devices", state="problem", text=f"Devices with a fault now: {named(faulty)}")]  # fmt: skip


async def picked_scan(ctx: Context) -> list[Finding]:
    """The scan that was picked: how it ended, in the scanner's words."""
    if ctx.case.scan is None:
        return []
    q = await ctx.reads.scanner(ctx.experiment, "queue")
    row = next((r for r in q.get("finished") or [] if r.get("item_uid") == ctx.case.scan), None)  # fmt: skip
    if row is None:
        raise Unread("the scanner no longer lists the scan that was picked")
    numbers = ", ".join(str(n) for n in row.get("scan_numbers") or []) or "no number"
    when = f", {dt.datetime.fromtimestamp(row['finished_at']).astimezone():%b %-d %H:%M}" if row.get("finished_at") else ""  # fmt: skip
    text = f"Scan {numbers}{when} ({row.get('summary') or row.get('plan')}) ended: {row.get('word') or row.get('state')}"  # fmt: skip
    good = row.get("state") == "ok"
    if not good and row.get("detail"):
        text += f". {row['detail']}"
    return [Finding(check="scan", state="ok" if good else "problem", text=text)]


async def run(ctx: Context, checks: tuple[Check, ...]) -> list[Finding]:
    """Every check at once, in the order given; one that fails or is slow is ``unknown`` and costs the others nothing."""

    async def one(check: Check) -> list[Finding]:
        def lost(why: str) -> list[Finding]:
            return [Finding(check=check.__name__, state="unknown", text=why[:1].upper() + why[1:])]  # fmt: skip

        try:
            return await asyncio.wait_for(check(ctx), CHECK_TIMEOUT_S)
        except NotHere:
            return []
        except Unread as exc:
            return lost(str(exc))
        except TimeoutError:
            return lost("no answer in time")
        except Exception:  # a source's answer in a shape no check expects
            logger.exception("check %s failed on case %s", check.__name__, ctx.case.id)
            return lost("the answer was not in the expected form")

    found = await asyncio.gather(*(one(c) for c in checks))
    return [f for findings in found for f in findings]
