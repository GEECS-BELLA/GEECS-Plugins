"""The app: the page, the one JSON read it polls, ``/healthz``. Every route is a read."""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from geecs_web_theme.web import (
    ForwardedPrefixMiddleware,
    RevalidatingStaticFiles,
    make_templates,
    mount_theme,
)

from geecs_home.site import Experiment, Service, Site
from geecs_home.sources import Answer, Sources
from geecs_home.view import experiment_view, systems_view

_PKG = Path(__file__).resolve().parent


def create_app(site: Site, client: Optional[httpx.AsyncClient] = None, now: Callable[[], dt.datetime] = lambda: dt.datetime.now().astimezone()) -> FastAPI:  # fmt: skip
    """Build the app over one facility's site file; ``client`` and ``now`` are the tests' seams."""
    client = client or httpx.AsyncClient()
    sources = Sources(client)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await sources.aclose()
        await client.aclose()

    app = FastAPI(title=f"GEECS {site.facility}", lifespan=lifespan, docs_url=None, redoc_url=None)  # fmt: skip
    app.add_middleware(ForwardedPrefixMiddleware)
    mount_theme(app)
    static = RevalidatingStaticFiles(directory=str(_PKG / "static"))
    app.mount("/static", static, name="static")
    templates = make_templates(_PKG / "templates")

    async def nothing() -> None:
        return None

    async def experiment(exp: Experiment) -> dict[str, Any]:
        scanner, room = exp.server_scanner_url, exp.server_control_room_url
        run, devices = await asyncio.gather(
            sources.run(scanner) if scanner else nothing(),
            sources.devices(room) if room else nothing(),
        )
        return experiment_view(site, exp, run, devices, now().date())

    async def service(svc: Service) -> Answer:
        health = await sources.health(svc.server_health_url) if svc.server_health_url else None  # fmt: skip
        return {"title": svc.title, "url": svc.url, "note": svc.note, "health": health}

    async def systems() -> dict[str, Any]:
        path = site.server_ioc_status_file
        return systems_view(site, await sources.systems(path) if path else None, now())

    @app.get("/", response_class=HTMLResponse)
    async def page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "home.html", {"site": site})

    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        experiments, services, hosts = await asyncio.gather(
            asyncio.gather(*(experiment(e) for e in site.experiments)),
            asyncio.gather(*(service(s) for s in site.services)),
            systems(),
        )
        return {"facility": site.facility, "experiments": experiments, "services": services, "systems": hosts}  # fmt: skip

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "facility": site.facility}

    return app
