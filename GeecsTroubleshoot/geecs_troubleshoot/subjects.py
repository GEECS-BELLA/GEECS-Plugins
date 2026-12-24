"""The pick lists: every device, IOC, shared service and scan this facility's sources name."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from geecs_troubleshoot.checks import SHARED
from geecs_troubleshoot.paths import PROBLEMS
from geecs_troubleshoot.reads import NotHere, Reads, Unread
from geecs_troubleshoot.settings import Experiment

logger = logging.getLogger(__name__)

#: Finished scans offered, newest first.
SCANS = 8

# Any: the page's JSON.
Listing = dict[str, Any]


def problems() -> dict[str, list[dict[str, Any]]]:
    """Every kind's buttons, for the page."""
    return {
        kind: [
            {"id": id, "title": p.title, "cameras": p.cameras, "scan": p.scan}
            for id, p in rows.items()
        ]  # fmt: skip
        for kind, rows in PROBLEMS.items()
    }


class Subjects:
    """The lists, and the last good copy of each on disk: a source that is down must not take away its own entry."""

    def __init__(self, reads: Reads) -> None:
        self._reads = reads
        self._copy: Path = reads.settings.state_dir / "lists.json"

    async def _devices(self, exp: Experiment) -> list[dict[str, Any]]:
        rows = await self._reads.devices(exp)
        return [
            {"name": r["name"], "experiment": exp.id, "type": r.get("family") or "", "camera": r.get("kind") == "camera" or "camera" in (r.get("family") or "").lower(), "labview": r.get("kind") == "settables", "dormant": r.get("cause", "") if r.get("word") == "dormant" else None}
            for r in rows
        ]  # fmt: skip

    async def _iocs(self) -> list[dict[str, Any]]:
        body = await self._reads.iocs()
        return [{"name": f"{h['host']}/{s['name']}", "type": "IOC"} for h in body["hosts"] for s in h["services"]]  # fmt: skip

    async def _services(self) -> list[dict[str, Any]]:
        page = await self._reads.front_page()
        return [{"name": f"{SHARED}/{s['title']}", "type": "service"} for s in page.get("services") or [] if s.get("health")]  # fmt: skip

    async def listing(self) -> Listing:
        """The devices and the IOCs, each source's part from its last good copy when it does not answer (``old`` says which)."""
        parts = {f"devices {e.id}": self._devices(e) for e in self._reads.settings.experiments}  # fmt: skip
        parts |= {"iocs": self._iocs(), "services": self._services()}
        answers = await asyncio.gather(*parts.values(), return_exceptions=True)
        kept = await asyncio.to_thread(self._read)
        lists, old, fresh = {}, [], dict(kept)
        for key, answer in zip(parts, answers):
            if isinstance(answer, NotHere):
                lists[key] = []
            elif isinstance(answer, BaseException):
                if not isinstance(answer, Unread):
                    logger.error("the list %s failed", key, exc_info=answer)
                lists[key] = kept.get(key, [])
                old.append(str(answer) if isinstance(answer, Unread) else f"{key} could not be read")  # fmt: skip
            else:
                lists[key] = fresh[key] = answer
        if fresh != kept:
            await asyncio.to_thread(self._write, fresh)
        own = [{"name": f"{SHARED}/{t}", "type": "service"} for t in self._reads.settings.health_urls]  # fmt: skip
        devices = [d for e in self._reads.settings.experiments for d in lists[f"devices {e.id}"]]  # fmt: skip
        return {
            "device": sorted(devices, key=lambda d: d["name"].lower()),
            "ioc": sorted(own + [s for s in lists["services"] if s not in own], key=lambda s: s["name"].lower()) + sorted(lists["iocs"], key=lambda s: s["name"]),
            "scanner": [{"name": e.id, "title": e.name} for e in self._reads.settings.experiments if e.scanner_url],
            "problems": problems(),
            "old": old,
        }  # fmt: skip

    async def scans(self, exp: Experiment) -> list[dict[str, Any]]:
        """The scanner's last finished scans, newest first."""
        queue = await self._reads.scanner(exp, "queue")
        return [
            {"id": r["item_uid"], "title": f"Scan {', '.join(map(str, r.get('scan_numbers') or [])) or '(no number)'}", "note": f"{r.get('word') or r.get('state')} · {r.get('summary') or r.get('plan') or ''}", "finished_at": r.get("finished_at")}
            for r in (queue.get("finished") or [])[:SCANS]
            if r.get("item_uid")
        ]  # fmt: skip

    def _read(self) -> Listing:
        try:
            body = json.loads(self._copy.read_text(encoding="utf-8"))
            return body if isinstance(body, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, lists: Listing) -> None:
        fresh = self._copy.with_suffix(".new")
        fresh.write_text(json.dumps(lists), encoding="utf-8")
        fresh.replace(self._copy)
