"""The reads: each scanner, Control Room and health route over HTTP, each answer shared by every open tab.

A source that does not answer is a state with a reason, never an error page
and never its last good answer.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

#: Seconds an answer is reused, whatever the number of tabs polling.
RUN_TTL_S, DEVICES_TTL_S, HEALTH_TTL_S = 2.0, 10.0, 15.0
#: The Control Room asks Canopy about every device, one read each.
RUN_TIMEOUT_S, DEVICES_TIMEOUT_S, HEALTH_TIMEOUT_S = 2.5, 15.0, 3.0

# Any: each value is another service's JSON answer.
Answer = dict[str, Any]


class Sources:
    """Cached GETs over one client; concurrent askers of one source share one read."""

    def __init__(self, client: httpx.AsyncClient, clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        self._client, self._clock = client, clock
        self._kept: dict[str, tuple[float, Answer]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _shared(self, key: str, ttl: float, read: Callable[[], Awaitable[Answer]]) -> Answer:  # fmt: skip
        async with self._locks.setdefault(key, asyncio.Lock()):
            kept = self._kept.get(key)
            if kept is None or self._clock() - kept[0] >= ttl:
                answer = await read()
                # stamped after the read: a slow source is not asked again at once
                kept = self._kept[key] = (self._clock(), answer)
            return kept[1]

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
            except (httpx.HTTPError, ValueError):
                return {"ok": False, "word": "scanner not answering", "kit": "degraded"}
            keep = ("scan_number", "plan_name", "shots_done", "planned_total")
            word = status.get("run_word") or "unknown"
            return {"ok": True, "word": word, "kit": status.get("run_kit") or "unknown"} | {k: progress.get(k) for k in keep}  # fmt: skip

        return await self._shared(f"run {base}", RUN_TTL_S, read)

    async def devices(self, base: str) -> Answer:
        """The Control Room's devices: ``rows`` by name, or why there are none."""

        async def read() -> Answer:
            try:
                body = await self._json(f"{base}/api/home/devices", DEVICES_TIMEOUT_S)
            except (httpx.HTTPError, ValueError):
                return {"ok": False, "detail": "the Control Room did not answer"}
            if not body.get("ok"):
                return {"ok": False, "detail": body.get("detail") or "no reason given"}
            return {"ok": True, "rows": device_rows(body)}

        return await self._shared(f"devices {base}", DEVICES_TTL_S, read)

    async def health(self, url: str) -> Answer:
        """Up, or not, with the reason."""

        async def read() -> Answer:
            try:
                response = await self._client.get(url, timeout=HEALTH_TIMEOUT_S)
            except httpx.HTTPError:
                return {"kit": "failed", "word": "not answering"}
            if response.status_code != 200:
                return {"kit": "failed", "word": f"answers {response.status_code}"}
            try:
                body = response.json()
            except ValueError:
                body = {}
            if isinstance(body, dict) and body.get("ok") is False:
                return {"kit": "degraded", "word": "up, with a problem"}
            return {"kit": "ok", "word": "up"}

        return await self._shared(f"health {url}", HEALTH_TTL_S, read)


def device_rows(body: Answer) -> dict[str, Answer]:
    """Each device by name from ``/api/home/devices``: its word, kit state, kind, family, IOC, cause.

    A live device with a role in alarm keeps its live word but takes the
    alarm's colour and cause: "Needs attention" must show it.
    """
    rows: dict[str, Answer] = {}
    known = {d["name"]: d for d in body.get("devices", [])}
    for name, word in body.get("words", {}).items():
        info = known.get(name, {})
        rows[name] = {"name": name, "word": word.get("state") or "unknown", "kit": word.get("kit") or "unknown"}  # fmt: skip
        rows[name] |= {"family": info.get("family") or "", "kind": info.get("kind")}
        rows[name] |= {"ioc": None, "cause": "", "alarm": False}
    for listed in ("not_live", "in_alarm"):
        for row in body.get(listed, []):
            if (mine := rows.get(row["name"])) is None:
                continue
            mine |= {"ioc": row.get("ioc"), "cause": row.get("cause") or ""}
            if listed == "in_alarm":
                mine |= {"alarm": True, "kit": "failed"}
    return rows
