"""The pick lists: every device, IOC, shared service and scan this facility's sources name."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Optional

from geecs_troubleshoot.checks import SHARED, named
from geecs_troubleshoot.models import Subject
from geecs_troubleshoot.paths import PROBLEMS
from geecs_troubleshoot.reads import NotHere, Reads, Unread
from geecs_troubleshoot.settings import Experiment

logger = logging.getLogger(__name__)

#: How far back the last day with a scan is looked for.
SCAN_DAYS = 7
#: Longer than a Control Room that is still reading at first; a hung mount must not hold up the page.
LIST_TIMEOUT_S = 15.0

# Any: the page's JSON.
Listing = dict[str, Any]


def problems() -> dict[str, list[dict[str, Any]]]:
    """Every kind's buttons, for the page."""
    return {
        kind: [
            {"id": id, "title": p.title, "cameras": p.cameras} for id, p in rows.items()
        ]  # fmt: skip
        for kind, rows in PROBLEMS.items()
    }


def scan_row(day: dt.date, r: dict[str, Any]) -> dict[str, Any]:
    """One of the Data Portal's scans as the page lists it."""
    # the portal knows only that no end was recorded: it may have died long ago
    ended = "not finished" if r.get("running") else {"fail": "failed", "abort": "aborted"}.get(r["exit_status"], r["exit_status"])  # fmt: skip
    # none is also what a listing says that does not know
    shots = f"{r['shots_taken']} shots" if r.get("shots_taken") else ""
    note = [r.get("time"), ended, shots, " ".join((r.get("description") or "").split())]
    return {"id": f"{day}/{r['scan_number']}", "number": r["scan_number"], "title": f"Scan {r['scan_number']}", "note": " · ".join(filter(None, note))}  # fmt: skip


@dataclass(frozen=True)
class Part:
    """One source's rows; ``problem``: why some are missing, those whose names start with one of ``missing``."""

    rows: list[dict[str, Any]]
    problem: str = ""
    missing: tuple[str, ...] = ("",)


class Subjects:
    """The lists, and the last good copy of each on disk: a source that is down must not take away its own entry."""

    def __init__(self, reads: Reads) -> None:
        self._reads = reads
        self._copy: Path = reads.settings.state_dir / "lists.json"
        self._kept = self._read()
        #: The lists as last given.
        self.last: Listing = {}

    async def _devices(self, exp: Experiment) -> Part:
        roster = await self._reads.roster(exp)
        rows = [
            {"name": r.name, "experiment": exp.id, "type": r.family, "camera": r.kind == "camera" or "camera" in r.family.lower(), "labview": r.kind == "settables", "dormant": r.dormant}
            for r in roster.rows
        ]  # fmt: skip
        return Part(rows, roster.problem)

    async def _iocs(self) -> Part:
        body = await self._reads.iocs()
        rows = [{"name": f"{h['host']}/{s['name']}", "type": "IOC"} for h in body["hosts"] for s in h["services"]]  # fmt: skip
        silent = [h["host"] for h in body["hosts"] if not h["ok"]]
        # a silent host's services are not named: they stay from the last good list
        return Part(rows, f"not answering: {named(silent)}" if silent else "", tuple(f"{h}/" for h in silent))  # fmt: skip

    async def _services(self) -> Part:
        page = await self._reads.front_page()
        return Part([{"name": f"{SHARED}/{s['title']}", "type": "service"} for s in page.get("services") or [] if s.get("health")])  # fmt: skip

    async def listing(self) -> Listing:
        """Read the devices and the IOCs; what a source could not give now comes from its last good copy, and ``old`` says why."""
        settings = self._reads.settings
        parts = {f"devices {e.id}": self._devices(e) for e in settings.experiments}
        parts |= {"iocs": self._iocs(), "services": self._services()}
        # the read itself goes on, shared: the next listing has its answer
        answers = await asyncio.gather(*(asyncio.wait_for(p, LIST_TIMEOUT_S) for p in parts.values()), return_exceptions=True)  # fmt: skip
        lists: Listing = {}
        old = []
        for key, answer in zip(parts, answers):
            kept = self._kept.get(key, [])
            if isinstance(answer, Part):
                names = {r["name"] for r in answer.rows}
                more = [r for r in kept if r["name"] not in names and r["name"].startswith(answer.missing)] if answer.problem else []  # fmt: skip
                lists[key] = answer.rows + more
                if answer.problem:
                    old.append(answer.problem)
            elif isinstance(answer, NotHere):
                lists[key] = []
            else:
                late = isinstance(answer, TimeoutError)
                if not late and not isinstance(answer, Unread):
                    logger.error("the list %s failed", key, exc_info=answer)
                lists[key] = kept
                why = "did not answer in time" if late else "could not be read"
                what = "the IOC list" if key == "iocs" else f"the list of {key}"
                old.append(str(answer) if isinstance(answer, Unread) else f"{what} {why}")  # fmt: skip
        if lists != self._kept:
            self._kept = lists
            self._write(lists)
        own = [{"name": f"{SHARED}/{t}", "type": "service"} for t in settings.health_urls]  # fmt: skip
        devices = [d for e in settings.experiments for d in lists[f"devices {e.id}"]]
        self.last = {
            "device": sorted(devices, key=lambda d: d["name"].lower()),
            "ioc": sorted(own + [s for s in lists["services"] if s not in own], key=lambda s: s["name"].lower()) + sorted(lists["iocs"], key=lambda s: s["name"]),
            "scanner": [{"name": e.id, "title": e.name} for e in settings.experiments if e.scanner_url],
            "scan": [{"name": e.id, "title": e.name} for e in settings.experiments if e.scanner_url],
            "problems": problems(),
            "old": old,
        }  # fmt: skip
        return self.last

    async def find(self, subject: Subject) -> Optional[dict[str, Any]]:
        """Find the subject's row, in the lists last given first: a slow source must not hold up a report."""

        def look() -> Optional[dict[str, Any]]:
            rows = self.last.get(subject.kind, [])
            return next((r for r in rows if r["name"] == subject.name and subject.experiment in ("", r.get("experiment", ""))), None)  # fmt: skip

        if (row := look()) is None:
            await self.listing()
            row = look()
        return row

    async def scans(self, exp: Experiment, day: Optional[dt.date], today: dt.date) -> Listing:  # fmt: skip
        """The scans of ``day``, newest first; of none given, those of the last day that has any."""
        days = [day] if day else [today - dt.timedelta(days=n) for n in range(SCAN_DAYS)]  # fmt: skip
        rows: list[dict[str, Any]] = []
        for day in days:
            if rows := await self._reads.scans(exp, day):
                break
        else:
            day = days[0]
        return {"day": day.isoformat(), "scans": [scan_row(day, r) for r in rows]}

    def _read(self) -> Listing:
        try:
            body = json.loads(self._copy.read_text(encoding="utf-8"))
            return body if isinstance(body, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, lists: Listing) -> None:
        """Keep the copy; one that cannot be written costs the next start its fallback and nothing now."""
        fresh = self._copy.with_suffix(".new")
        try:
            fresh.write_text(json.dumps(lists), encoding="utf-8")
            fresh.replace(self._copy)
        except OSError:
            logger.exception("the lists were not kept")
