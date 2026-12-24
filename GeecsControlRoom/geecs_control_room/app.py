"""The app factory: the kit at ``/theme``, the package's static files, the pages, ``/healthz``.

Every page extends ``base.html``, which carries what a page needs to reach
Canopy from the browser: Hare's WebSocket URL and the display's read key,
set here from the settings (a read key, never a write key;
every write goes through the module's put route).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any


import httpx
from fastapi import FastAPI, Request
from geecs_web_theme.web import (
    ForwardedPrefixMiddleware,
    RevalidatingStaticFiles,
    make_templates,
    mount_theme,
)

from geecs_control_room.http_pool import reclaiming_transport
from geecs_control_room import (
    camera_panels,
    device_pages,
    home,
    images,
    maps,
    presets,
    samples,
    screens,
    setups,
    traces,
    trends,
)
from geecs_control_room.home_site import load_site
from geecs_control_room.home_sources import Sources
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings

_PKG = Path(__file__).resolve().parent


def home_client() -> httpx.AsyncClient:
    """The home's client of every other service (scanners, other Control Rooms, health routes)."""
    return httpx.AsyncClient(transport=reclaiming_transport())


def create_app(
    settings: Settings,
    module: ModuleClient | None = None,
    others: httpx.AsyncClient | None = None,
    camera: images.Images | None = None,
    vole: trends.VoleClient | None = None,
    now: Callable[[], dt.datetime] = lambda: dt.datetime.now().astimezone(),
) -> FastAPI:
    """Build the app; ``module`` and ``vole`` default to clients of the settings' URLs, ``camera`` to CA; ``others`` is the home's client of every other service."""
    module = module or ModuleClient(settings.canopy_url, settings.read_key)
    vole = vole or trends.VoleClient(settings.canopy_url, settings.read_key)
    if camera is None:
        camera = images.Images(images.AiocaCa())
    others = others or home_client()
    sources = Sources(others)
    site, problem = load_site(settings.home_file, settings.experiment)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await sources.aclose()
        await module.aclose()
        await vole.aclose()
        await others.aclose()

    app = FastAPI(title="GEECS Control Room", lifespan=lifespan)
    app.add_middleware(ForwardedPrefixMiddleware)
    mount_theme(app)
    static = RevalidatingStaticFiles(directory=str(_PKG / "static"))
    app.mount("/static", static, name="static")
    app.state.settings, app.state.module = settings, module

    def canopy(_: Request) -> dict[str, Any]:
        return {
            "settings": settings,
            "facility": site.facility,
            "hare_url": settings.browser_url + "/hare/v1/ws/pvs",
        }

    templates = make_templates(_PKG / "templates", context_processors=[canopy])
    app.state.templates = templates
    app.include_router(screens.router(settings, device_pages.embedded))
    app.include_router(screens.action_router())
    app.include_router(setups.router(settings))
    app.include_router(camera_panels.router(settings))
    app.include_router(home.router(settings, site, problem, sources, now))
    app.include_router(presets.router(settings))
    app.include_router(images.router(camera))
    app.include_router(traces.router(traces.Traces(camera)))
    app.include_router(maps.router(maps.Maps(camera)))
    app.include_router(samples.router(samples.Samples(camera)))
    app.include_router(trends.router(vole))
    app.include_router(
        device_pages.router(
            settings, partial(home.restart_page, settings, site, sources)
        )
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "experiment": settings.experiment}

    return app
