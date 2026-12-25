"""``geecs-troubleshoot check``: what this facility has set, whether each source answers, and what is lost without it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from pathlib import Path
from typing import Optional

import httpx

from geecs_troubleshoot.checks import judge_health
from geecs_troubleshoot.reads import NotHere, Reads, Unread
from geecs_troubleshoot.settings import Experiment, Settings

Row = tuple[str, str, str]
ROW_TIMEOUT_S = 25.0


async def _logbook(reads: Reads, exp: Experiment) -> str:
    said = await reads.json("the logbook", f"{exp.logbook_url}/health")
    if said.get("writable") is False:
        raise Unread("the logbook takes no entries")
    if said.get("experiment", exp.name) != exp.name:
        raise Unread(f"it is {said['experiment']}'s logbook")
    return exp.logbook_url


async def _scanner(reads: Reads, exp: Experiment) -> str:
    await reads.scanner(exp, "status")
    return exp.scanner_url


async def _portal(reads: Reads) -> str:
    said = await reads.json("the Data Portal", f"{reads.settings.portal_url}/health")
    if said.get("ok") is False:
        raise Unread(f"it cannot list the scans ({said.get('catalog')})")
    return reads.settings.portal_url


async def _devices(reads: Reads, exp: Experiment) -> str:
    roster = await reads.roster(exp)
    if roster.problem:
        raise Unread(f"{len(roster.rows)} devices, and {roster.problem}")
    return f"{len(roster.rows)} devices"


async def _registry(reads: Reads, exp: Experiment) -> str:
    return f"{len(await reads.ioc_names(exp))} native devices"


async def _control_room(reads: Reads) -> str:
    page = await reads.front_page()
    return f"{len(page.get('experiments') or [])} experiments, {len(page.get('services') or [])} shared services"  # fmt: skip


async def _iocs(reads: Reads) -> str:
    hosts = (await reads.iocs())["hosts"]
    return f"{sum(len(h['services']) for h in hosts)} services on {len(hosts)} hosts"


async def _logs(reads: Reads) -> str:
    logs = await reads.ioc_logs()
    return f"{sum(len(h['services']) for h in logs.values())} logs of {len(logs)} hosts"


async def _health(reads: Reads, title: str, url: str) -> str:
    if (found := await judge_health(reads, title, url)).state == "problem":
        raise Unread(found.text)
    return found.text


async def _claude(reads: Reads, url: str) -> str:
    if not url:
        raise NotHere("GEECS_TROUBLESHOOT_CHAT_PORT is not set")
    await reads.json("the Claude service", f"{url}/healthz")
    return "its service runs; whether the model answers shows on a case"


async def _helper(socket: Optional[Path]) -> str:
    if socket is None:
        raise NotHere("no socket is set")
    try:
        _, writer = await asyncio.open_unix_connection(str(socket))
    except OSError as exc:
        raise Unread(f"nothing answers at {socket}") from exc
    writer.close()
    return str(socket)


async def _address(value: str) -> str:
    if not value:
        raise NotHere("no address is set")
    return value


async def _row(name: str, read: Awaitable[str], lost: str) -> Row:
    try:
        return "ok", name, await asyncio.wait_for(read, ROW_TIMEOUT_S)
    except NotHere as exc:
        return "not set", name, f"{exc}; without it: {lost}"
    except TimeoutError:
        return "FAILED", name, f"it did not answer in time; without it: {lost}"
    except Unread as exc:
        return "FAILED", name, f"{exc}; without it: {lost}"


async def survey(settings: Settings, reads: Reads) -> list[Row]:
    """One row per source: ``ok``, ``FAILED`` or ``not set``; its name; what it gave, or why not and what is lost."""
    rows: list[Awaitable[Row]] = []
    for exp in settings.experiments:
        rows += [
            _row(f"{exp.name} logbook", _logbook(reads, exp), "no case is posted"),
            _row(f"{exp.name} logbook links", _address(exp.logbook_browser_url), "a case does not link to its post"),
            _row(f"{exp.name} scanner", _scanner(reads, exp), "no scanner cases"),
            _row(f"{exp.name} devices", _devices(reads, exp), "no device cases"),
            _row(f"{exp.name} device registry", _registry(reads, exp), "a device is not matched to its IOC"),
        ]  # fmt: skip
    rows += [
        _row("Data Portal", _portal(reads), "no case about one scan"),
        _row("Data Portal links", _address(settings.portal_browser_url), "a case does not link to its scan"),
        _row("Control Room", _control_room(reads), "a device's connection only: no values, alarms or heartbeat"),
        _row("IOC status", _iocs(reads), "no IOC cases, and nothing about a device's IOC"),
        _row("IOC logs", _logs(reads), "nothing an IOC printed"),
        _row("Claude", _claude(reads, settings.chat_url), "no investigation on a case's page"),
        _row("Restart helper", _helper(settings.restart_socket), "no case offers a restart of its IOC"),
        _row("This page's address", _address(settings.browser_url), "a post does not link to its case"),
    ]  # fmt: skip
    rows += [_row(t, _health(reads, t, u), "its health is not known") for t, u in settings.health_urls.items()]  # fmt: skip
    return list(await asyncio.gather(*rows))


def main(settings: Settings, transport: Optional[httpx.AsyncBaseTransport] = None) -> int:  # fmt: skip
    """Print the survey and who can open the page; 1 when a source that is set does not answer."""

    async def go() -> list[Row]:
        reads = Reads(settings, transport)
        try:
            return await survey(settings, reads)
        finally:
            await reads.aclose()

    rows = asyncio.run(go())
    for word, name, text in rows:
        print(f"{word:8} {name:28} {text}")
    alone = settings.bind in ("127.0.0.1", "localhost", "::1")
    reach = "this machine alone (its front door, or set GEECS_TROUBLESHOOT_BIND=0.0.0.0)" if alone else "the network"  # fmt: skip
    print(f"Port {settings.port} can be opened from {reach}")
    return int(any(word == "FAILED" for word, _, _ in rows))
