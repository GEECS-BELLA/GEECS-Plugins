"""The camera panels page at /camera-panels: the experiment's saved panels, chosen from one list, and a camera picker to make or change one.

A panel is a configs-repo document (GEECS-Schemas ``CameraPanel``,
``<experiment>/camera_panels/<name>.yaml``): up to 8 cameras by registry name,
shown together by the viewer. This page lists the experiment's panels as its
configs checkout holds them and offers the experiment's cameras
(``registry_cameras``, each marked by whether a frame relay is mapped for it).
It never writes, and this process never calls the configurator: the browser
loads its ``embed.js`` and saves through its save flow (the operator the git
author, the etag, the gate that refuses a panel naming no camera of the
experiment). Without a configurator that answers, the page lists the panels
and saves nothing.
"""

from __future__ import annotations

from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from geecs_schemas import (
    CAMERA_PANEL_COLUMNS,
    CAMERA_PANEL_MAX,
    CAMERA_PANELS_FOLDER,
    CameraPanel,
    registry_cameras,
)
from pydantic import ValidationError

from geecs_control_room.screens import registry
from geecs_control_room.settings import Settings


def saved_panels(settings: Settings) -> list[dict[str, Any]]:
    """The experiment's panels by name, in name order: each one's title and cameras, or the reason it does not load."""
    folder = settings.experiment_dir / CAMERA_PANELS_FOLDER
    root = settings.configs_root.resolve()
    out = []
    for path in sorted(folder.glob("*.yaml")) if folder.is_dir() else []:
        try:
            if not path.resolve().is_relative_to(
                root
            ):  # as a screen file: never one outside the configs repo
                raise ValueError("outside the configs repository")
            panel = CameraPanel.from_path(path)
        except (OSError, ValueError, yaml.YAMLError) as exc:  # ValidationError included
            why = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) and exc.errors() else str(exc).splitlines()[0]  # fmt: skip
            out.append({"name": path.stem, "problem": why})
            continue
        out.append({"name": path.stem, **panel.model_dump(mode="json")})
    return out


def cameras(settings: Settings) -> tuple[list[dict[str, Any]], str | None]:
    """The experiment's cameras by name, each with whether a frame relay is mapped for it; the registry's problem when it does not load."""
    try:
        panel, native = registry(settings.experiment_dir)
    except (OSError, ValueError, yaml.YAMLError) as exc:  # ValidationError included
        return [], f"the experiment's device files do not load: {str(exc).splitlines()[0]}"  # fmt: skip
    names = sorted(registry_cameras(native, panel))
    return [{"name": n, "relay": n in settings.frame_relays} for n in names], None


#: The binning the viewer asks of each camera's relay overview (the camera wall's and the camera page's).
OVERVIEW_BIN = 2


def panel_tiles(
    settings: Settings, name: str
) -> tuple[CameraPanel, list[dict[str, Any]]]:
    """One saved panel and its tiles in order: each camera's label, its relay URL (``""``: none mapped) and why it cannot show, if it cannot.

    A name that is no saved panel is 404; a panel that does not load (or sits
    outside the configs repository) is 422 with why.
    """
    found = next((p for p in saved_panels(settings) if p["name"] == name), None)
    if found is None:
        raise HTTPException(404, f"no camera panel {name!r} in {settings.experiment}")
    if "problem" in found:
        raise HTTPException(
            422, f"camera panel {name!r} does not load: {found['problem']}"
        )
    panel = CameraPanel.model_validate({k: v for k, v in found.items() if k != "name"})
    known, problem = cameras(settings)
    registered = {c["name"] for c in known}
    tiles = []
    for tile in panel.cameras:
        why = problem or (
            None if tile.camera in registered else "not a camera of this experiment"
        )
        url = settings.frame_relays.get(tile.camera, "") if why is None else ""
        tiles.append(
            {
                "camera": tile.camera,
                "label": tile.label or tile.camera,
                "relay": url,
                "problem": why,
            }
        )
    return panel, tiles


def router(settings: Settings) -> APIRouter:
    """The camera panels page."""
    r = APIRouter()

    @r.get("/camera-panels", response_class=HTMLResponse)
    async def camera_panels_page(request: Request) -> HTMLResponse:
        found, problem = cameras(settings)
        context = {
            "config": {
                "api": settings.links.get("config_editor", "").rstrip("/"),
                "experiment": settings.experiment,
                "max": CAMERA_PANEL_MAX,
                "columns": CAMERA_PANEL_COLUMNS,
                "cameras": found,
                "panels": saved_panels(settings),
            },
            "camera_problem": problem,
            "library_url": settings.editor_url("camera_panel", ""),
        }
        return request.app.state.templates.TemplateResponse(
            request, "camera_panels.html", context
        )

    @r.get("/camera-panels/{name}", response_class=HTMLResponse)
    async def camera_panel_view(request: Request, name: str) -> HTMLResponse:
        panel, tiles = panel_tiles(settings, name)
        context = {
            "panel": panel,
            "view": {
                "name": name,
                "title": panel.title,
                "bin": OVERVIEW_BIN,
                "tiles": tiles,
            },
            "rows": -(-len(tiles) // CAMERA_PANEL_COLUMNS),
            "columns": min(len(tiles), CAMERA_PANEL_COLUMNS),
        }
        return request.app.state.templates.TemplateResponse(
            request, "camera_panel_view.html", context
        )

    return r
