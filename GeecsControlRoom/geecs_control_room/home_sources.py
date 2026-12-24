"""The home's reads: each scanner, other Control Room and health route over HTTP, each answer shared by every open tab.

A source that does not answer, or answers in another shape, is a state with a
reason, never an error page. The Control Room's read is slow, so it runs beside
the page: its last answer stands in while the next is read, for at most
``DEVICES_KEEP_S``, and a page that has none is told it is being read.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Optional

import httpx
import yaml

#: Seconds an answer is reused, whatever the number of tabs polling.
RUN_TTL_S, DEVICES_TTL_S, HEALTH_TTL_S, SYSTEMS_TTL_S = 2.0, 10.0, 15.0, 5.0
#: The oldest device answer shown while the next is read, and the longest a page waits for one.
DEVICES_KEEP_S, DEVICES_WAIT_S = 30.0, 2.5
#: The Control Room asks Canopy about every device, one read each.
RUN_TIMEOUT_S, DEVICES_TIMEOUT_S, HEALTH_TIMEOUT_S = 2.5, 15.0, 3.0
#: No answer, or not the answer's shape (RuntimeError: JSON nested too deep; the rest: this experiment's own files).
_UNREAD = (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, KeyError, AttributeError, OSError, RuntimeError, yaml.YAMLError)  # fmt: skip

#: A health route's ``status``, lower case; any other word only "answers".
_GOOD_HEALTH, _BAD_HEALTH = ("ok", "healthy", "up"), ("failed", "error", "down", "unhealthy", "degraded")  # fmt: skip

# Any: each value is another service's JSON answer.
Answer = dict[str, Any]
#: The fields a source may leave empty.
_OPTIONAL = (
    "kind",
    "plan_name",
    "scan_number",
    "shots_done",
    "planned_total",
    "since",
)


def _typed(answer: Answer, **types: type) -> Answer:
    """The answer, its named fields text or finite numbers as said; ``None`` passes where it stands for no value.

    What a read keeps is drawn outside its ``try``: a field of another type
    raises here, where it makes one source unread, not there, where it would
    be the whole page's error.
    """
    for field, kind in types.items():
        value = answer[field]
        if value is None and field in _OPTIONAL:
            continue
        if kind is str:
            good = isinstance(value, str)
            if good:
                value.encode()  # a lone surrogate would fail the page's answer
        else:
            good = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)  # fmt: skip
        if not good:
            raise TypeError(f"{field} is {value!r}")
    return answer


class Sources:
    """Cached GETs over one client; concurrent askers of one source share one read."""

    def __init__(self, client: httpx.AsyncClient, clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        self._client, self._clock = client, clock
        self._kept: dict[str, tuple[float, Answer]] = {}
        self._reads: dict[str, asyncio.Task[Answer]] = {}

    async def aclose(self) -> None:
        """Stop the reads in flight."""
        reads = list(self._reads.values())
        for task in reads:
            task.cancel()
        await asyncio.gather(*reads, return_exceptions=True)

    def _age(self, key: str) -> float:
        kept = self._kept.get(key)
        return self._clock() - kept[0] if kept else float("inf")

    def _read(self, key: str, read: Callable[[], Awaitable[Answer]]) -> asyncio.Task[Answer]:  # fmt: skip
        """The source's read in flight, started when there is none; a page that leaves does not stop it."""
        if (task := self._reads.get(key)) is None:

            async def keep() -> Answer:
                try:
                    answer = await read()
                    # stamped after the read: a slow source is not asked again at once
                    self._kept[key] = (self._clock(), answer)
                    return answer
                finally:
                    del self._reads[key]

            task = self._reads[key] = asyncio.create_task(keep())
        return task

    async def _shared(self, key: str, ttl: float, read: Callable[[], Awaitable[Answer]]) -> Answer:  # fmt: skip
        if self._age(key) < ttl:
            return self._kept[key][1]
        return await asyncio.shield(self._read(key, read))

    async def _json(self, url: str, timeout: float) -> Answer:
        body = (await self._client.get(url, timeout=timeout)).raise_for_status().json()
        if not isinstance(body, dict):
            raise ValueError("the answer is not an object")
        return body

    async def run(self, base: str) -> Answer:
        """The scanner's run word, kit state and progress."""

        async def read() -> Answer:
            try:
                status, progress = await asyncio.gather(
                    self._json(f"{base}/api/status", RUN_TIMEOUT_S),
                    self._json(f"{base}/api/progress", RUN_TIMEOUT_S),
                )
                run = {"word": status.get("run_word") or "unknown", "kit": status.get("run_kit") or "unknown"}  # fmt: skip
                run |= {k: progress.get(k) for k in ("scan_number", "plan_name", "shots_done", "planned_total")}  # fmt: skip
                _typed(run, word=str, kit=str, plan_name=str, scan_number=int, shots_done=int, planned_total=int)  # fmt: skip
            except _UNREAD:
                return {"ok": False, "word": "scanner not answering", "kit": "degraded"}
            return {"ok": True} | run

        return await self._shared(f"run {base}", RUN_TTL_S, read)

    async def devices(self, base: str, own: Optional[Callable[[], Awaitable[Answer]]] = None) -> Answer:  # fmt: skip
        """A Control Room's devices (``own``: this one's, read in process): ``rows`` by name, or why there are none (``reading``: not yet).

        One that answers without its module still names its devices: the rows
        are there, ``silent`` says why nothing is known of them.
        """

        async def read() -> Answer:
            try:
                body = await (own() if own else self._json(f"{base}/api/home/devices", DEVICES_TIMEOUT_S))  # fmt: skip
                said = {k: str(body.get(k) or "") for k in ("problem", "detail")}
                _typed(said, problem=str, detail=str)
                problem = said["problem"]
                if not body.get("ok"):
                    detail = said["detail"] or "no reason given"
                    rows = silent_rows(body.get("devices") or [])
                    if not rows:
                        return {"ok": False, "detail": detail}
                    return {"ok": True, "rows": rows, "silent": detail, "problem": problem}  # fmt: skip
                rows = device_rows(body)
            except httpx.HTTPError:
                return {"ok": False, "detail": "the Control Room did not answer"}
            except _UNREAD:
                return {"ok": False, "detail": "the Control Room's answer could not be read"}  # fmt: skip
            if not rows:
                return {"ok": False, "detail": problem or "the Control Room lists no devices"}  # fmt: skip
            return {"ok": True, "rows": rows, "silent": "", "problem": problem}

        key = f"devices {base}"
        if self._age(key) < DEVICES_TTL_S:
            return self._kept[key][1]
        task = self._read(key, read)
        if self._age(key) < DEVICES_KEEP_S:
            return self._kept[key][1]
        try:
            return await asyncio.wait_for(asyncio.shield(task), DEVICES_WAIT_S)
        except TimeoutError:
            return {"ok": False, "reading": True, "detail": "still waiting for the Control Room"}  # fmt: skip

    async def health(self, url: str) -> Answer:
        """Up when it says so (``ok: true`` or a good ``status``), or the reason; a page that says neither only ``answers``."""

        async def read() -> Answer:
            try:
                response = await self._client.get(url, timeout=HEALTH_TIMEOUT_S)
            except (httpx.HTTPError, httpx.InvalidURL):
                return {"kit": "failed", "word": "not answering"}
            if response.status_code != 200:
                return {"kit": "failed", "word": f"answers {response.status_code}"}
            try:
                body = response.json()
            except (ValueError, RecursionError):
                body = None
            said = body if isinstance(body, dict) else {}
            status = str(said.get("status") or "").lower()
            if said.get("ok") is False or status in _BAD_HEALTH:
                return {"kit": "degraded", "word": "up, with a problem"}
            if said.get("ok") is True or status in _GOOD_HEALTH:
                return {"kit": "ok", "word": "up"}
            return {"kit": "unknown", "word": "answers"}

        return await self._shared(f"health {url}", HEALTH_TTL_S, read)

    async def systems(self, path: Path) -> Answer:
        """The IOC status file: when it was ``checked`` and its ``hosts``, or why it was not read."""

        async def read() -> Answer:
            try:
                return {"ok": True} | ioc_status(await asyncio.to_thread(path.read_text, "utf-8"))  # fmt: skip
            except OSError:
                return {"ok": False, "detail": "the IOC status file is not there"}
            except _UNREAD:
                return {"ok": False, "detail": "the IOC status file could not be read"}

        return await self._shared(f"systems {path}", SYSTEMS_TTL_S, read)


def ioc_status(text: str) -> Answer:
    """The status file's ``checked``, ``wanted_at`` and ``hosts``, every field the page uses checked."""
    body = json.loads(text)

    def when(stamp: str) -> dt.datetime:
        if (time := dt.datetime.fromisoformat(stamp)).tzinfo is None:
            raise ValueError("a time without its zone")
        return time

    checked, wanted_at = when(body["checked"]), body.get("wanted_at")
    hosts = []
    for host in body["hosts"]:
        services = [
            _typed(
                {k: s[k] for k in ("name", "state", "since")},
                name=str,
                state=str,
                since=str,
            )  # fmt: skip
            | {"behind": s["behind"] if s["behind"] is None else s["behind"] is True}
            # Docker's count since the container was made: for Troubleshoot; an older file has none
            | {"restarts": n if type(n := s.get("restarts")) is int else None}
            for s in host["services"]
        ]
        for s in services:
            if s["since"] is not None:
                when(s["since"])
        name = _typed({"host": host["host"]}, host=str)["host"]
        hosts.append({"host": name, "ok": host["ok"] is True, "error": str(host["error"] or ""), "services": services})  # fmt: skip
    # a lone surrogate parses, and would fail the page's answer
    json.dumps(hosts, ensure_ascii=False).encode()
    return {
        "checked": checked,
        "wanted_at": when(wanted_at) if wanted_at else None,
        "hosts": hosts,
    }


def silent_rows(devices: list[Answer]) -> dict[str, Answer]:
    """The named devices, nothing known of them."""
    body = {"devices": devices, "words": {}, "not_live": [], "in_alarm": [], "unread": devices}  # fmt: skip
    return {name: row | {"word": "not read", "kit": "unknown"} for name, row in device_rows(body).items()}  # fmt: skip


def device_rows(body: Answer) -> dict[str, Answer]:
    """Each device by name from ``/api/home/devices``: its word, kit state, kind, family, cause.

    Every device any of the answer's lists names is here: ``words`` leaves out
    one the registry's files disagree on, ``devices`` one that is off the
    roster. ``not_live`` holds every rostered device that is not live, so a
    device it leaves out is. A device in alarm takes the alarm's colour and
    cause whatever its word; one whose alarms were not read is ``unread``.
    A missing list raises ``KeyError``: it is not an empty one. A field of
    another type raises ``TypeError``.
    """
    rows: dict[str, Answer] = {}

    def row(name: str) -> Answer:
        blank = {"name": name, "word": "live", "kit": "ok", "family": "", "kind": None}
        return rows.setdefault(name, blank | {"cause": "", "alarm": False, "unread": False})  # fmt: skip

    for info in body["devices"]:
        row(info["name"]).update(family=info.get("family") or "", kind=info.get("kind"))
    for name, word in body["words"].items():
        row(name).update(word=word["state"], kit=word["kit"])
    for info in body["not_live"]:
        row(info["name"]).update(word=info["state"], kit=info["kit"], cause=info.get("cause") or "")  # fmt: skip
    for info in body["in_alarm"]:
        row(info["name"]).update(alarm=True, kit="failed", cause=info.get("cause") or "")  # fmt: skip
    for info in body["unread"]:
        row(info["name"]).update(unread=True)
    for each in rows.values():
        _typed(each, name=str, word=str, kit=str, family=str, cause=str, kind=str)  # fmt: skip
    return rows
