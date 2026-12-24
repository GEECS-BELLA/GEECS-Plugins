"""``geecs-troubleshoot check``: what this facility has set, whether each source answers, and what is lost without it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from geecs_troubleshoot.reads import NotHere, Reads, Unread
from geecs_troubleshoot.settings import Settings


async def survey(settings: Settings, reads: Reads) -> list[tuple[str, str, str]]:
    """One row per source: ``ok``, ``FAILED`` or ``not set``; its name; what it gave, or why not and what is lost."""

    async def logbook(url: str) -> str:
        await reads.json("the logbook", f"{url}/health")
        return url

    async def count(read: Callable[[], Awaitable[Any]], what: str) -> str:
        return f"{len(await read())} {what}"

    async def front() -> str:
        page = await reads.front_page()
        return f"{len(page.get('experiments') or [])} experiments, {len(page.get('services') or [])} shared services"  # fmt: skip

    async def iocs() -> str:
        body = await reads.iocs()
        return f"{sum(len(h['services']) for h in body['hosts'])} services on {len(body['hosts'])} hosts"  # fmt: skip

    rows: list[tuple[str, Awaitable[str], str]] = []
    for exp in settings.experiments:
        rows += [
            (f"{exp.name} logbook", logbook(exp.logbook_url), "no case is posted"),
            (f"{exp.name} scanner", count(lambda e=exp: reads.scanner(e, "status"), "status fields"), "no scanner cases"),
            (f"{exp.name} devices", count(lambda e=exp: reads.devices(e), "devices"), "no device cases"),
            (f"{exp.name} device registry", count(lambda e=exp: reads.ioc_names(e), "native devices"), "a device is not matched to its IOC"),
        ]  # fmt: skip
    rows += [
        ("Control Room", front(), "a device's connection only: no values, alarms or heartbeat"),
        ("IOC status file", iocs(), "no IOC cases, and nothing about a device's IOC"),
    ]  # fmt: skip

    async def one(name: str, read: Awaitable[str], lost: str) -> tuple[str, str, str]:
        try:
            return "ok", name, await read
        except NotHere as exc:
            return "not set", name, f"{exc}; without it: {lost}"
        except Unread as exc:
            return "FAILED", name, f"{exc}; without it: {lost}"

    return list(await asyncio.gather(*(one(*r) for r in rows)))


def main(settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> int:
    """Print the survey; 1 when a source that is set does not answer."""

    async def go() -> list[tuple[str, str, str]]:
        reads = Reads(settings, transport)
        try:
            return await survey(settings, reads)
        finally:
            await reads.aclose()

    rows = asyncio.run(go())
    for word, name, text in rows:
        print(f"{word:8} {name:28} {text}")
    return int(any(word == "FAILED" for word, _, _ in rows))
