"""The presets page: Squirrel's snapshots, the module's (listed, saved, diffed, marked golden, restored), each write sent once.

The module resolves a scope, screens included. The ``baseline`` is the golden
snapshots' differing rows, polled slowly, and incomplete while a row of theirs
could not be compared.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Optional
from urllib.parse import quote

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from geecs_control_room.device_pages import catalogue, roster_of
from geecs_control_room.home import launcher
from geecs_control_room.module_client import ModuleClient, ModuleUnavailable
from geecs_control_room.screens import through
from geecs_control_room.settings import Settings

#: A save waits for Squirrel's job inside the module (60 s there); a diff reads every saved row live.
SAVE_TIMEOUT_S, DIFF_TIMEOUT_S = 65.0, 12.0
#: The baseline's diffs read every saved PV live: once per process per period, however many tabs poll.
BASELINE_TTL_S = 10.0


class SaveBody(BaseModel):
    """A save as the module takes it: the name, who saves, the scope."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=255)
    operator: str = Field(min_length=1)
    scope: dict[str, list[str]] = {}


class GoldenBody(BaseModel):
    """The golden mark as the module takes it: who sets it, for this scope (default the snapshot's own)."""

    model_config = ConfigDict(extra="forbid")

    operator: str = Field(min_length=1)
    scope: dict[str, list[str]] = {}


class RestoreBody(BaseModel):
    """A restore as the module takes it: who asks, the one hazard confirm, a device subset."""

    model_config = ConfigDict(extra="forbid")

    operator: str = Field(min_length=1)
    confirm: bool = False
    devices: Optional[list[str]] = None


async def _listing(module: ModuleClient) -> dict[str, Any]:
    """The module's presets, or why there are none to show."""
    try:
        status, body = await module.get("/presets")
    except ModuleUnavailable as exc:
        return {"ok": False, "detail": f"the module did not answer: {exc}"}
    if status != 200:
        return {"ok": False, "detail": f"the module answered {status}: {body.get('detail', body)}"}  # fmt: skip
    return {"ok": True, "presets": body.get("presets", [])}


async def presets(settings: Settings, module: ModuleClient) -> dict[str, Any]:
    """The module's presets, and what the save dialog's scope offers: the home's screens, and every family of the registry and the roster (a GEECS DB device's type is its family)."""
    listing, (roster, _) = await asyncio.gather(_listing(module), roster_of(module))
    if not listing["ok"]:
        return listing
    screens = [e.name for _, entries in launcher(settings).areas for e in entries if e.href]  # fmt: skip
    devices = [*catalogue(settings).rows, *(roster or [])]
    families = sorted({d["family"] for d in devices if d.get("family")})
    return listing | {"screens": screens, "families": families}


#: A diff row was compared only when its word is a comparison's outcome; any other word (the module's, present
#: or future: unread, unsaved, retired, unsupported) leaves the baseline verdict incomplete.
_COMPARED = ("same", "differs")


async def baseline(module: ModuleClient) -> dict[str, Any]:
    """The golden snapshots' differing rows, summed, and the rows that could not be compared (``incomplete``): "differs from baseline"; none without a golden."""
    listing = await _listing(module)
    if not listing["ok"]:
        return listing
    golden = [p for p in listing["presets"] if p.get("golden")]

    async def differs(p: dict[str, Any]) -> dict[str, Any]:
        try:
            status, body = await module.get(f"/presets/{quote(p['id'], safe='')}/diff", DIFF_TIMEOUT_S)  # fmt: skip
        except ModuleUnavailable as exc:
            return {"name": p["name"], "error": f"the module did not answer: {exc}"}
        if status != 200:
            return {"name": p["name"], "error": f"the module answered {status}: {body.get('detail', body)}"}  # fmt: skip
        incomplete = sum(r["word"] not in _COMPARED for r in body["rows"])
        return {
            "name": p["name"],
            "differs": body["counts"]["differs"],
            "incomplete": incomplete,
        }

    rows = await asyncio.gather(*(differs(p) for p in golden))
    if failed := [r for r in rows if "error" in r]:
        return {
            "ok": False,
            "detail": "; ".join(f"{r['name']}: {r['error']}" for r in failed),
        }
    total = {k: sum(r[k] for r in rows) for k in ("differs", "incomplete")}
    return {"ok": True, "golden": len(golden), "presets": rows} | total


class _Baseline:
    """The baseline, read at most every ``BASELINE_TTL_S`` for the whole process: every tab shares one diff of each golden."""

    def __init__(self) -> None:
        self._body: dict[str, Any] = {"ok": False, "detail": "not read yet"}
        self._at, self._lock = -math.inf, asyncio.Lock()

    def invalidate(self) -> None:
        """The next read is fresh (a golden mark changed what the baseline is)."""
        self._at = -math.inf

    async def read(self, settings: Settings, module: ModuleClient, fresh: bool = False) -> dict[str, Any]:  # fmt: skip
        """The cached body, or a fresh one when it is older than the period or ``fresh`` (a run just ended)."""
        async with self._lock:
            if fresh or time.monotonic() - self._at >= BASELINE_TTL_S:
                self._body = await baseline(module)
                self._at = time.monotonic()
            return self._body


def router(settings: Settings) -> APIRouter:
    """The presets: the page, the list and the baseline it polls, and the pass-throughs (a save, a diff, the golden mark, a restore), each sent once."""
    r = APIRouter()
    cached = _Baseline()

    @r.get("/presets", response_class=HTMLResponse)
    async def page(request: Request) -> Any:
        return request.app.state.templates.TemplateResponse(request, "presets.html")

    @r.get("/api/home/presets")
    async def preset_list(request: Request) -> dict[str, Any]:
        return await presets(settings, request.app.state.module)

    @r.get("/api/home/baseline")
    async def baseline_chip(request: Request, fresh: bool = False) -> dict[str, Any]:
        return await cached.read(settings, request.app.state.module, fresh)

    @r.post("/api/presets")
    async def save(request: Request, body: SaveBody) -> Any:
        call = request.app.state.module.post(
            "/presets", body.model_dump(), SAVE_TIMEOUT_S
        )
        return await through(
            call, "no answer; read the presets list before saving again"
        )

    @r.get("/api/presets/{preset_id}/diff")
    async def diff(request: Request, preset_id: str, devices: list[str] = Query([])) -> Any:  # fmt: skip
        call = request.app.state.module.get(f"/presets/{quote(preset_id, safe='')}/diff", DIFF_TIMEOUT_S, **({"devices": devices} if devices else {}))  # fmt: skip
        return await through(call, "the module did not answer")

    @r.post("/api/presets/{preset_id}/golden")
    async def golden(request: Request, preset_id: str, body: GoldenBody) -> Any:
        call = request.app.state.module.post(f"/presets/{quote(preset_id, safe='')}/golden", body.model_dump())  # fmt: skip
        answer = await through(call, "no answer; the list says whether the mark took")
        cached.invalidate()  # after the module answered: the baseline is another snapshot's now
        return answer

    @r.post("/api/presets/{preset_id}/restore")
    async def restore(request: Request, preset_id: str, body: RestoreBody) -> Any:
        call = request.app.state.module.post(f"/presets/{quote(preset_id, safe='')}/restore", body.model_dump(exclude_none=True))  # fmt: skip
        return await through(call, "no answer; read the journal before restoring again")

    return r
