"""The look tools: what an expert would look at when a device, its IOC or a scan does not work.

None changes anything. They are served by the read-only server alone
(``python -m geecs_mcp --read-only``): four of them reach the IOC hosts
over ssh (:mod:`geecs_mcp.look.hosts`), which the shared server must not.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, Optional
from urllib.parse import quote

import anyio
import anyio.lowlevel
import anyio.to_thread
from fastmcp import FastMCP

from geecs_mcp import clients, errors, guard, tool_names
from geecs_mcp.clients import ServiceRefusal
from geecs_mcp.identity import InvalidArgument
from geecs_mcp.look import hosts, logs, scan_log

look = FastMCP("geecs-look")

#: Numbers of an array value that are shown, points of a history, characters of an entry.
ARRAY, POINTS, ENTRY = 16, 300, 3000
#: Characters of a host's answer and of one value; bytes of a history that are read.
OUTPUT, VALUE, HISTORY_BYTES = 20_000, 400, 20_000_000
#: Bytes of a scan's log that are read, and shots told at once.
SCAN_LOG_BYTES, SHOTS = 8_000_000, 100
#: How long the logbook is searched: below the client's own limit (``waits.CALL_BUDGET_S``).
SEARCH_S = 80.0
#: One log is unpacked and told at a time.
_telling = anyio.Semaphore(1)
_ROLE_KEYS = ("role", "axis", "label", "value", "units", "verdict", "severity", "pv")


def _short(value: Any) -> Any:
    """An array value cut to its first numbers."""
    if isinstance(value, list) and len(value) > ARRAY:
        return {"first": value[:ARRAY], "of": len(value)}
    return value


async def _get(service: str, path: str, **params: Any) -> Any:
    """The one way the look tools ask a web service: they send no other method."""
    return await clients.call(service, "GET", path, params=params)


async def _state() -> dict[str, Any]:
    return await _get("control_room", "/api/state")


def _source(part: dict[str, Any]) -> dict[str, Any]:
    """Whether the Control Room could read a source: ``ok``, ``reading``, ``unread`` or ``none`` (not set), and why not."""
    told = {"state": part.get("state") or "none", "why": part.get("detail")}
    return {k: v for k, v in told.items() if v}


async def _where(ioc: str) -> str:
    """The host the IOC's container is on."""
    systems = (await _state()).get("systems") or {}
    if (source := _source(systems))["state"] != "ok":
        raise ServiceRefusal("service_unreachable", f"which host runs {ioc} is not known: the IOC status was not read", source=source)  # fmt: skip
    found = [h["host"] for h in systems.get("hosts") or [] if any(s["name"] == ioc for s in h.get("services") or [])]  # fmt: skip
    if len(found) != 1:
        why = "on more than one host" if found else "not among the hosts' services (look_facility lists them)"  # fmt: skip
        raise ServiceRefusal("not_found", f"{ioc} is {why}", hosts=found)
    return found[0]


async def _facility() -> str:
    state = await _state()
    experiments = []
    for exp in state.get("experiments") or []:
        d = exp.get("devices") or {}
        experiments.append({
            "experiment": exp.get("title"), "device_list": _source(d), "devices_live": d.get("live"), "devices": d.get("total"),
            "faults": [{k: r.get(k) for k in ("name", "word", "cause", "family", "place")} for r in d.get("attention") or []],
            "not_known": d.get("unsure"), "off_on_purpose": d.get("dormant"), "problem": d.get("problem") or d.get("silent"),
        })  # fmt: skip
    systems = state.get("systems") or {}
    ioc_hosts = [
        {
            "host": h["host"], "answers": h.get("ok"), "error": h.get("error"),
            "running": [s["name"] for s in h.get("services") or [] if s.get("state") == "running"],
            "not_running": [{k: s.get(k) for k in ("name", "state", "since", "restarts")} for s in h.get("services") or [] if s.get("state") != "running"],
        }
        for h in systems.get("hosts") or []
    ]  # fmt: skip
    services = [{"service": s.get("title"), "health": (s.get("health") or {}).get("word")} for s in state.get("services") or []]  # fmt: skip
    status = _source(systems) | {"checked": systems.get("checked"), "stale": systems.get("stale")}  # fmt: skip
    return errors.make_ok(experiments=experiments, ioc_status=status, ioc_hosts=ioc_hosts, services=services)  # fmt: skip


@look.tool(name=tool_names.LOOK_FACILITY)
async def look_facility() -> str:
    """The whole facility now: the devices with a fault and why, every IOC host with its services, the web services' health.

    A service's name there is the ``ioc`` the other look tools take. A
    ``device_list`` or ``ioc_status`` whose ``state`` is not ``ok`` was not
    read: no fault told there means nothing. Several
    devices failing at once usually share something: a host, a switch, a serial server.
    """
    return await guard.run_async(_facility)


async def _device(name: str) -> str:
    if not name.strip("."):  # not a name but a step up the address
        raise InvalidArgument(f"not a device's name: {name!r}")
    path = f"/api/devices/{quote(name, safe='')}"
    body = await _get("control_room", path)
    roles = [{k: _short(r.get(k)) for k in _ROLE_KEYS if r.get(k) is not None} for r in body.pop("roles", None) or []]  # fmt: skip
    keep = {k: body.get(k) for k in ("name", "family", "source", "state", "heartbeat")}
    try:
        writes: Any = (await _get("control_room", f"{path}/writes")).get("writes")  # fmt: skip
    except (ServiceRefusal, clients.ServiceUnavailable) as exc:
        writes = f"not read: {exc}"
    return errors.make_ok(**keep, roles=roles, writes_from_the_web_pages=writes[-20:] if isinstance(writes, list) else writes)  # fmt: skip


@look.tool(name=tool_names.LOOK_DEVICE)
async def look_device(name: str) -> str:
    """One device now: its state, its IOC's heartbeat, every value with its verdict and PV name, and what was set from the web pages lately.

    ``not answering``: the hardware is silent; ``unreachable``: the IOC does
    not serve it; ``stale``: nothing new arrives. A device whose ``source`` is
    ``gateway`` is a LabVIEW one, of which little more than its connection is known.
    """
    return await guard.run_async(_device, name)


async def _ioc_log(ioc: str, contains: Optional[str], since: Optional[str], until: Optional[str], last: int, first: int) -> str:  # fmt: skip
    host = await _where(ioc)
    packed = await hosts.log(host, ioc, since, until)

    def tell() -> dict[str, Any]:
        text, cut = hosts.unpacked(packed)
        older = {"older_part_left_out": "ask with until"} if cut else {}
        return logs.tell(text, contains, last, first) | older

    async with _telling:  # beside the event loop: a long log takes seconds
        told = await anyio.to_thread.run_sync(tell)
    return errors.make_ok(ioc=ioc, host=host, **told)


@look.tool(name=tool_names.LOOK_IOC_LOG)
async def look_ioc_log(ioc: str, contains: Optional[str] = None, since: Optional[str] = None, until: Optional[str] = None, last: int = 30, first: int = 0) -> str:  # fmt: skip
    """An IOC's log since its container was made: ``kinds`` (lines alike, with their count, first and last time) and raw lines.

    Read ``kinds`` first: what began when the trouble began matters more than
    what repeats most. ``contains`` keeps the lines with those words;
    ``since`` / ``until`` take a time (``2026-12-23T18:00:00Z``) or an age
    (``90m``, ``6h``); ``last`` and ``first`` are how many raw lines, at most
    200. Times are UTC. Of a very long log the newest part is read, before
    ``until`` when given. A restart of the container keeps its log, a recreate does not.
    """
    return await guard.run_async(_ioc_log, ioc, contains, since, until, last, first)


async def _ioc_values(ioc: str, pvs: list[str]) -> str:
    host = await _where(ioc)
    text = await hosts.values(host, ioc, pvs)
    return errors.make_ok(
        ioc=ioc, host=host, values=[line[:VALUE] for line in text.splitlines()]
    )


@look.tool(name=tool_names.LOOK_IOC_VALUES)
async def look_ioc_values(ioc: str, pvs: list[str]) -> str:
    """The present values of any PVs an IOC serves, records no page shows included, each with its time, status and severity.

    The time is when the value last changed or was read: a value that stopped
    says when. PV names come from ``look_device`` and the IOC's files, never invented.
    """
    return await guard.run_async(_ioc_values, ioc, pvs)


async def _host(host: str, topic: str) -> str:
    text = await hosts.topic(host, topic)
    older = {"older_part_left_out": True} if len(text) > OUTPUT else {}
    return errors.make_ok(host=host, topic=topic, output=text[-OUTPUT:], **older)


@look.tool(name=tool_names.LOOK_HOST)
async def look_host(host: str, topic: str) -> str:
    """One IOC host: ``containers``, ``network`` (its ports and the devices heard on them), ``usb`` (what is plugged in), ``load``, or ``kernel`` (its last messages, links and USB devices coming and going)."""
    return await guard.run_async(_host, host, topic)


async def _ping(host: str, address: str) -> str:
    return errors.make_ok(host=host, address=address, output=await hosts.ping(host, address))  # fmt: skip


@look.tool(name=tool_names.LOOK_PING)
async def look_ping(host: str, address: str) -> str:
    """Whether a device's network address answers from the host that serves it; the address is in the IOC's ``ioc.yaml``.

    A device that answers here while its IOC has lost it has power and a
    working cable: the trouble is in the IOC or its connection.
    """
    return await guard.run_async(_ping, host, address)


def _when(what: str, text: str) -> dt.datetime:
    try:
        at = dt.datetime.fromisoformat(text)
    except ValueError as exc:
        raise InvalidArgument(f"{what} is not a time such as 2026-12-23T18:00:00Z: {text!r}") from exc  # fmt: skip
    if at.tzinfo is None:
        raise InvalidArgument(f"{what} needs its zone (Z for UTC): {text!r}")
    return at.astimezone(dt.timezone.utc)


async def _history(pv: str, start: Optional[str], end: Optional[str]) -> str:
    if "*" in pv:
        names = await _get(
            "archiver", "/retrieval/bpl/getMatchingPVs", pv=pv, limit=200
        )
        return errors.make_ok(matching=names)
    now = dt.datetime.now(dt.timezone.utc)
    until = _when("end", end) if end else now
    since = _when("start", start) if start else until - dt.timedelta(hours=24)
    span = {"from": since.isoformat().replace("+00:00", "Z"), "to": until.isoformat().replace("+00:00", "Z")}  # fmt: skip
    try:
        raw, _, cut, _ = await clients.get_bytes("archiver", "/retrieval/data/getData.json", params={"pv": pv, **span}, max_bytes=HISTORY_BYTES)  # fmt: skip
    except ServiceRefusal as exc:
        if exc.kind != "not_found":
            raise
        raise ServiceRefusal("not_found", f"{pv} is not archived; a name with * lists those that are") from exc  # fmt: skip
    if cut:
        raise InvalidArgument(f"too many values of {pv} in that time: ask for a shorter one")  # fmt: skip
    try:
        body = await anyio.to_thread.run_sync(json.loads, raw or b"[]")
    except ValueError as exc:  # something else answers at that address
        raise clients.ServiceUnavailable("archiver", "[archiver] url", "answered with something that is not JSON") from exc  # fmt: skip
    data = (body or [{}])[0].get("data") or []
    step = max(1, -(-len(data) // POINTS))
    points = [{"at": dt.datetime.fromtimestamp(p["secs"], dt.timezone.utc).isoformat(), "value": _short(p.get("val")), "severity": p.get("severity")} for p in data[::step]]  # fmt: skip
    return errors.make_ok(pv=pv, **span, samples=len(data), every=step, points=points)


@look.tool(name=tool_names.LOOK_HISTORY)
async def look_history(pv: str, start: Optional[str] = None, end: Optional[str] = None) -> str:  # fmt: skip
    """A PV's past values from the archiver, the last 24 hours unless told; a name with ``*`` lists the archived PVs that match.

    Times carry their zone (``2026-12-23T18:00:00Z``). The first point may be
    older than ``start``: the value then. Only a part of the PVs is archived.
    """
    return await guard.run_async(_history, pv, start, end)


async def _logbook(contains: str, days: int) -> str:
    if not contains.strip():
        raise InvalidArgument("contains is empty: give a device's name or a word")
    days = max(1, min(days, 365))
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat()
    found: list[dict[str, Any]] = []
    cursor, read, complete = None, 0, False
    with anyio.move_on_after(SEARCH_S):
        while not complete:
            await anyio.lowlevel.checkpoint()  # the limit acts here at the latest
            page = await _get("logbook", "/api/entries", since=since, cursor=cursor, limit=200, include_deleted="false")  # fmt: skip
            read += len(page["entries"])
            # the logbook's posts escape an underscore in a device's name
            found += [e for e in page["entries"] if contains.lower() in (e.get("body_md") or "").replace("\\", "").lower()]  # fmt: skip
            cursor = page.get("next_cursor")
            complete = not cursor
    rows = [{k: e.get(k) for k in ("entry_id", "day", "book", "author", "kind", "created_at")} | {"text": (e.get("body_md") or "")[:ENTRY]} for e in found[-25:]]  # fmt: skip
    return errors.make_ok(
        entries=rows, matched=len(found), read=read, complete=complete
    )


@look.tool(name=tool_names.LOOK_LOGBOOK)
async def look_logbook(contains: str, days: int = 30) -> str:
    """The logbook's entries written or changed in the last ``days`` that hold these words (case ignored).

    Has this happened before, and what fixed it?
    """
    return await guard.run_async(_logbook, contains, days)


def _scan_path(day: str, scan_number: int, what: str) -> str:
    return f"/api/scan/{_day(day)}/{scan_number}/{what}"


def _day(day: str) -> str:
    try:
        return dt.date.fromisoformat(day).isoformat()
    except ValueError as exc:
        raise InvalidArgument(f"not a day such as 2026-12-08: {day!r}") from exc


_ROW_KEYS = ("scan_number", "started", "mode", "description", "shots", "shots_taken", "exit_status", "scan_variable", "scan_range")  # fmt: skip


async def _scans(day: str, experiment: Optional[str]) -> str:
    body = await _get("portal", f"/api/day/{_day(day)}", experiment=experiment)
    rows = [{k: r[k] for k in _ROW_KEYS if r.get(k) is not None} | ({} if r.get("exit_status") else {"exit_status": "none recorded: it runs, or its scanner died"}) for r in body["runs"]]  # fmt: skip
    return errors.make_ok(
        day=body["day"], experiment=body.get("experiment"), scans=rows
    )


@look.tool(name=tool_names.LOOK_SCANS)
async def look_scans(day: str, experiment: Optional[str] = None) -> str:
    """A day's scans, newest first: number, time, what was scanned, shots, how it ended. ``day`` is as ``2026-12-08``.

    The same scan that worked an hour before says more than any one log. A
    scan that a person stopped is a ``success`` here; ``look_scan`` tells it.
    """
    return await guard.run_async(_scans, day, experiment)


async def _scan(day: str, scan_number: int, experiment: Optional[str]) -> str:
    body = await _get("portal", _scan_path(day, scan_number, "report"), experiment=experiment)  # fmt: skip
    text = body["text"]
    cut = {"rest_left_out": "look_scan_log has it"} if len(text) > OUTPUT else {}
    return errors.make_ok(day=day, scan_number=scan_number, report=text[:OUTPUT], **cut)


@look.tool(name=tool_names.LOOK_SCAN)
async def look_scan(day: str, scan_number: int, experiment: Optional[str] = None) -> str:  # fmt: skip
    """How one scan went: how it ended and why, the shots, the time between them by what it waited for, the last device to deliver, those that missed shots, and its log's warnings and errors grouped.

    Begin with this. ``experiment`` only for another than the facility's main one.
    """
    return await guard.run_async(_scan, day, scan_number, experiment)


async def _scan_log(day: str, scan_number: int, contains: Optional[str], since: Optional[str], until: Optional[str], last: int, first: int, experiment: Optional[str]) -> str:  # fmt: skip
    since, until = scan_log.clock(since), scan_log.clock(until)
    raw, _, cut, _ = await clients.get_bytes("portal", _scan_path(day, scan_number, "log"), params={"experiment": experiment}, max_bytes=SCAN_LOG_BYTES)  # fmt: skip
    told = await anyio.to_thread.run_sync(lambda: logs.tell(scan_log.lines(raw.decode("utf-8", "replace"), since, until), contains, last, first, scan_log.kind_of))  # fmt: skip
    newer = {"newer_part_left_out": True} if cut else {}
    return errors.make_ok(day=day, scan_number=scan_number, **told, **newer)


@look.tool(name=tool_names.LOOK_SCAN_LOG)
async def look_scan_log(day: str, scan_number: int, contains: Optional[str] = None, since: Optional[str] = None, until: Optional[str] = None, last: int = 30, first: int = 0, experiment: Optional[str] = None) -> str:  # fmt: skip
    """The scanner's own log of one scan, a running one's so far: ``kinds`` (lines alike, with their count, first and last time) and raw lines.

    ``contains`` keeps the lines with those words (a device's name, ``setting``,
    ``ERROR``); ``since`` / ``until`` take a time as the log writes it
    (``2026-12-08T15:36``); ``last`` and ``first`` are how many raw lines, at
    most 200, a traceback's (``| ``) among them. Its times are the laboratory's local ones; an IOC's log
    is in UTC (``fired_at`` of ``look_scan_shots`` gives the difference).
    """
    return await guard.run_async(_scan_log, day, scan_number, contains, since, until, last, first, experiment)  # fmt: skip


async def _scan_shots(day: str, scan_number: int, start: int, count: int, incomplete: bool, experiment: Optional[str]) -> str:  # fmt: skip
    body = await _get("portal", _scan_path(day, scan_number, "shots"), start=max(1, start), count=max(1, min(count, SHOTS)), incomplete=str(incomplete).lower(), experiment=experiment)  # fmt: skip
    return errors.make_ok(day=day, scan_number=scan_number, **body)


@look.tool(name=tool_names.LOOK_SCAN_SHOTS)
async def look_scan_shots(day: str, scan_number: int, start: int = 1, count: int = 20, incomplete: bool = False, experiment: Optional[str] = None) -> str:  # fmt: skip
    """A finished scan's shot table, a row per time the scanner fired: when, the last device to deliver and its time, whether it was complete, who missed it.

    ``count`` rows (at most 100) from the ``start``-th; ``incomplete`` keeps
    the fires that lack a record. ``GeecsBluesky/EVENT_SCHEMA.md`` says what a
    column means. What the devices measured is not here: ``get_scan_scalars``
    gives it by bin, of a scan in the catalog and by the column's exact name.
    """
    return await guard.run_async(_scan_shots, day, scan_number, start, count, incomplete, experiment)  # fmt: skip
