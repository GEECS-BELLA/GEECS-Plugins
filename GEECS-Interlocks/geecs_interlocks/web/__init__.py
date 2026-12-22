"""The web client: a page on the kit, served by the interlock server itself.

Routes (JSON for the browser only — every file this package writes is YAML):

``GET /``
    The page.
``GET /api/status``
    The current snapshot.
``GET /api/stream``
    Server-sent events: one ``data:`` line per new snapshot, at most
    :data:`STREAM_HZ` a second. The page treats a silence past its own
    threshold as stale; it never keeps showing a verdict it has stopped
    hearing.
``GET /api/trend?name=``
    One series per check of an interlock, over the monitor's trend window.
``GET /api/events?limit=``
    The latest state changes, newest first.

``POST /api/arm`` ``{"operator", "interlock"?}``
    Arm the settings checks (of one interlock, when named): ``Monitor.arm``.
``GET /api/configs``
    The configuration running now and the ones saved beside it
    (``{"experiment", "running", "saved"}``), for a client that offers a
    switch; ``experiment`` is null for a server started on a bare file.

``POST /api/reload`` ``{"operator", "config"?}``
    Re-read the running configuration file (``Engine.reload``), or, with
    ``config``, switch to that saved configuration (``Engine.switch``: a
    name ``/api/configs`` lists, never a path). A switch lasts until the
    server restarts, which runs the file it was started with.

The two actions act on the server, never on the experiment. Each needs the
operator's name (400 without it), is logged with it, and answers the
engine's own message: 200 when done, 409 when refused (nothing to arm, a
setting with no value yet, a file that does not validate). The page asks
for a confirmation first. Configurations are edited in the configurator.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from geecs_web_theme.web import (
    ForwardedPrefixMiddleware,
    RevalidatingStaticFiles,
    make_templates,
    mount_theme,
)

from geecs_interlocks.engine import Engine
from geecs_interlocks.monitor import Event, InterlockStatus, Snapshot
from pydantic import BaseModel, Field

from geecs_interlocks.present import (
    KIT_STATE,
    is_age,
    number_text,
    stall_age,
    status_is_age,
    verdict_text,
)

logger = logging.getLogger(__name__)

_PKG = Path(__file__).parent
#: Snapshots sent per second at most, per browser.
STREAM_HZ = 4.0
#: Events ``/api/events`` returns when the page asks for no number.
EVENTS_DEFAULT = 100


class ActionIn(BaseModel):
    """An operator's request to arm or reload."""

    operator: str | None = Field(None, description="Who pressed the button")
    interlock: str | None = Field(
        None, description="Arm this interlock only (arm; ignored by reload)"
    )
    config: str | None = Field(
        None,
        description="Reload: switch to this saved configuration (a name, never a path)",
    )


class ConfigsOut(BaseModel):
    """The experiment served (``None``: started on a bare file), the configuration running now (``None``: no file) and the ones saved beside it."""

    experiment: str | None = None
    running: str | None
    saved: list[str] = Field(default_factory=list)


class ActionOut(BaseModel):
    """The engine's answer to an action."""

    ok: bool
    message: str
    armed: list[str] = Field(default_factory=list)


def _operator(body: ActionIn) -> str:
    operator = (body.operator or "").strip()
    if not operator:
        raise HTTPException(400, "enter your name (operator) before acting")
    return operator


def _answer(out: ActionOut) -> JSONResponse:
    return JSONResponse(out.model_dump(), status_code=200 if out.ok else 409)


def status_json(status: InterlockStatus) -> dict[str, Any]:
    """One interlock as the page reads it."""
    return {
        "name": status.name,
        "description": status.description,
        "condition": status.condition,
        "state": status.state,
        "kit_state": KIT_STATE[status.state],
        "diagnostic": status.diagnostic,
        "value": number_text(status.value, status_is_age(status)),
        "since": status.since,
        "armable": status.armable,
        "checks": [
            {
                "condition": c.condition,
                "device": c.device,
                "unsafe": c.unsafe,
                "diagnostic": c.diagnostic,
                "value": number_text(c.value, is_age(c.kind)),
            }
            for c in status.checks
        ],
    }


def snapshot_json(snapshot: Snapshot, engine: Engine) -> dict[str, Any]:
    """The whole snapshot as the page reads it: the verdict, every interlock, the stream."""
    headline, detail = verdict_text(snapshot)
    safe = snapshot.safe
    stalled = stall_age(snapshot)
    if stalled is not None:
        # Every reader treats an old snapshot as no snapshot, as the stream does.
        safe, headline = False, "Not updating"
        detail = f"evaluation stopped {stalled:.0f} s ago"
    order = ("tripped", "waiting", "settling", "ok", "off")
    statuses = sorted(snapshot.statuses, key=lambda s: order.index(s.state))
    return {
        "taken": snapshot.taken,
        "sent": time.time(),
        "safe": safe,
        "stalled": stalled is not None,
        "headline": headline,
        "detail": detail,
        "kit_state": "ok" if safe else "failed",
        "source": snapshot.source,
        "configuration": engine.path.stem if engine.path is not None else None,
        "clients": len(engine.stream.clients()),
        # The shot gate's readers (``None``: no gate served).
        "gate_clients": None if engine.gate is None else len(engine.gate.clients()),
        "statuses": [status_json(s) for s in statuses],
    }


def event_json(event: Event) -> dict[str, Any]:
    """One state change as the page reads it."""
    return {
        "at": event.at,
        "name": event.name,
        "old": event.old,
        "new": event.new,
        "kit_state": KIT_STATE[event.new],
        "diagnostic": event.diagnostic,
    }


def info_json(engine: Engine, experiment: str | None = None) -> dict[str, Any]:
    """Where the server listens and who reads it, for the page's Advanced box."""
    now = time.monotonic()

    def clients(server: Any) -> list[dict[str, Any]]:
        return [{"address": c.address, "since": c.since} for c in server.clients()]

    def where(server: Any) -> str:
        host, port = server.address
        return f"{host}:{port}"

    listeners = []
    for port in engine.signals.ports():
        listener = engine.signals.listener(port)
        reading = listener.reading() if listener is not None else None
        heard = reading is not None and reading.received is not None
        listeners.append(
            {
                "port": port,
                "last_packet": reading.raw if heard else None,
                "sender": reading.sender if heard else None,
                "age_s": now - reading.received if heard else None,
            }
        )
    settings = engine.settings
    return {
        "experiment": experiment,
        "source": engine.snapshot().source,
        "stream": {"address": where(engine.stream), "clients": clients(engine.stream)},
        "gate": None
        if engine.gate is None
        else {"address": where(engine.gate), "clients": clients(engine.gate)},
        "web": f"{settings.web_host}:{settings.web_port}",
        "external_host": settings.external_host,
        "listeners": listeners,
    }


def create_app(engine: Engine, *, experiment: str | None = None) -> FastAPI:
    """The web client's app over *engine*."""
    app = FastAPI(title="GEECS interlocks", docs_url=None, redoc_url=None)
    app.add_middleware(ForwardedPrefixMiddleware)
    mount_theme(app)
    app.mount(
        "/static",
        RevalidatingStaticFiles(directory=str(_PKG / "static")),
        name="static",
    )
    _add_page(app, engine, experiment)
    _add_api(app, engine)

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return info_json(engine, experiment)

    _add_actions(app, engine, experiment)
    return app


def _add_page(app: FastAPI, engine: Engine, experiment: str | None) -> None:
    templates = make_templates(_PKG / "templates")

    @app.get("/", response_class=HTMLResponse)
    def page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "experiment": experiment or "",
                "configuration": engine.path.stem if engine.path else "",
                "stream_hz": STREAM_HZ,
            },
        )

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        # Healthy only while it evaluates something: a stalled loop or a
        # configuration with no armed interlock answers 503 with the reason.
        snapshot = engine.snapshot()
        stalled = stall_age(snapshot)
        if stalled is not None:
            reason = f"evaluation stopped {stalled:.0f} s ago"
        elif snapshot.armed_count == 0:
            reason = f"no interlocks ({snapshot.source})"
        else:
            return JSONResponse({"status": "ok"})
        return JSONResponse({"status": "failed", "reason": reason}, status_code=503)


def _add_api(app: FastAPI, engine: Engine) -> None:
    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return snapshot_json(engine.snapshot(), engine)

    @app.get("/api/trend")
    def trend(name: str) -> dict[str, Any]:
        series = engine.monitor.trend(name)
        if not series:
            raise HTTPException(404, f"no interlock named {name!r}")
        return {
            "name": name,
            "series": [
                {
                    "condition": s.condition,
                    "limit": s.limit,
                    "t": [p[0] for p in s.points],
                    "v": [p[1] for p in s.points],
                }
                for s in series
            ],
        }

    @app.get("/api/events")
    def events(limit: int = EVENTS_DEFAULT) -> list[dict[str, Any]]:
        kept = engine.events()
        return [event_json(e) for e in reversed(kept[-max(1, limit) :])]

    @app.get("/api/stream")
    async def stream(request: Request) -> StreamingResponse:
        async def frames() -> AsyncIterator[str]:
            last: Snapshot | None = None
            while not await request.is_disconnected():
                snapshot = engine.snapshot()
                if snapshot is not last:
                    last = snapshot
                    yield f"data: {json.dumps(snapshot_json(snapshot, engine))}\n\n"
                await asyncio.sleep(1.0 / STREAM_HZ)

        return StreamingResponse(
            frames(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )


def _json_only(request: Request) -> None:
    """Refuse a body not sent as JSON (415).

    A page on another origin can POST ``text/plain`` without the browser
    asking first; only ``application/json`` needs a preflight this server
    never answers. Checked here rather than left to the FastAPI version.
    """
    kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if kind != "application/json":
        raise HTTPException(415, "send the action as application/json")


def _add_actions(app: FastAPI, engine: Engine, experiment: str | None) -> None:
    json_only = [Depends(_json_only)]

    @app.post("/api/arm", response_model=ActionOut, dependencies=json_only)
    def arm(body: ActionIn) -> JSONResponse:
        operator = _operator(body)
        name = (body.interlock or "").strip() or None
        try:
            armed = engine.arm(name)
        except ValueError as exc:  # NothingToArm too
            logger.warning("arm %s by %s refused: %s", name or "(all)", operator, exc)
            return _answer(ActionOut(ok=False, message=str(exc)))
        message = f"armed {', '.join(armed)}"
        logger.info("%s by %s", message, operator)
        return _answer(ActionOut(ok=True, message=message, armed=armed))

    @app.get("/api/configs", response_model=ConfigsOut)
    def configs() -> ConfigsOut:
        running = engine.path.stem if engine.path is not None else None
        return ConfigsOut(
            experiment=experiment, running=running, saved=engine.configurations()
        )

    @app.post("/api/reload", response_model=ActionOut, dependencies=json_only)
    def reload(body: ActionIn) -> JSONResponse:
        operator = _operator(body)
        name = (body.config or "").strip() or None
        if name is None:
            logger.info("reload asked by %s", operator)
            result = engine.reload()
        else:
            logger.info("switch to %s asked by %s", name, operator)
            result = engine.switch(name)
        log = logger.info if result.ok else logger.warning
        log("%s (by %s)", result.message, operator)
        return _answer(ActionOut(ok=result.ok, message=result.message))


__all__ = [
    "ActionIn",
    "ActionOut",
    "ConfigsOut",
    "EVENTS_DEFAULT",
    "STREAM_HZ",
    "create_app",
    "event_json",
    "snapshot_json",
    "status_json",
]
