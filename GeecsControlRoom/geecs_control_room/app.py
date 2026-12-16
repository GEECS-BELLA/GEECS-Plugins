"""The app factory: the kit at ``/theme``, the package's static files, the pages, ``/healthz``.

Every page extends ``base.html``, which carries what a page needs to reach
Canopy from the browser: Hare's WebSocket URL and the display's read key,
set here from the settings (a read key, never a write key;
every write goes through the module's put route).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
    camera_wall,
    device_pages,
    home,
    images,
    samples,
    screens,
    setups,
    traces,
    trends,
)
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings

_PKG = Path(__file__).resolve().parent


def scanner_client(url: str) -> httpx.AsyncClient:
    """The home's client of the scanner's API (its run state and queue)."""
    return httpx.AsyncClient(base_url=url, timeout=home.SCANNER_TIMEOUT_S, transport=reclaiming_transport())  # fmt: skip


def create_app(
    settings: Settings,
    module: ModuleClient | None = None,
    scanner: httpx.AsyncClient | None = None,
    camera: images.Images | None = None,
    vole: trends.VoleClient | None = None,
) -> FastAPI:
    """Build the app; ``module``, ``vole`` and ``scanner`` default to clients of the settings' URLs, ``camera`` to CA."""
    module = module or ModuleClient(settings.canopy_url, settings.read_key)
    vole = vole or trends.VoleClient(settings.canopy_url, settings.read_key)
    if camera is None:
        camera = images.Images(images.AiocaCa())
    if scanner is None and settings.scanner_url:
        scanner = scanner_client(settings.scanner_url)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await module.aclose()
        await vole.aclose()
        if scanner is not None:
            await scanner.aclose()

    app = FastAPI(title=settings.title, lifespan=lifespan)
    app.add_middleware(ForwardedPrefixMiddleware)
    mount_theme(app)
    static = RevalidatingStaticFiles(directory=str(_PKG / "static"))
    app.mount("/static", static, name="static")
    app.state.settings, app.state.module = settings, module

    def canopy(_: Request) -> dict[str, Any]:
        return {
            "settings": settings,
            "hare_url": settings.browser_url + "/hare/v1/ws/pvs",
        }

    templates = make_templates(_PKG / "templates", context_processors=[canopy])
    app.state.templates = templates
    app.include_router(screens.router(settings, device_pages.embedded))
    app.include_router(screens.action_router())
    app.include_router(setups.router(settings))
    app.include_router(camera_panels.router(settings))
    app.include_router(home.router(settings, scanner))
    app.include_router(home.preset_router(settings))
    app.include_router(images.router(camera))
    app.include_router(traces.router(traces.Traces(camera)))
    app.include_router(samples.router(samples.Samples(camera)))
    app.include_router(trends.router(vole))
    app.include_router(device_pages.router(settings))

    app.include_router(camera_wall.router(settings.camera_wall))

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "experiment": settings.experiment}

    return app
