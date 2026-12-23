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

import hashlib
import json
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from geecs_schemas import (
    CAMERA_PANEL_COLUMNS,
    CAMERA_PANEL_MAX,
    CAMERA_PANELS_FOLDER,
    CameraPanel,
    registry_cameras,
)
from pydantic import ValidationError

from geecs_web_theme.web import root_of

from geecs_control_room.screens import registry
from geecs_control_room.settings import Settings


def saved_panels(settings: Settings) -> list[dict[str, Any]]:
    """The experiment's panels by name, in name order: each one's title and cameras, or the reason it does not load."""
    folder = settings.experiment_dir / CAMERA_PANELS_FOLDER
    root = settings.configs_root.resolve()
    paths = sorted(folder.glob("*.yaml")) if folder.is_dir() else []
    return [_panel_entry(path, root) for path in paths]


def _panel_entry(path: Path, root: Path) -> dict[str, Any]:
    """One panel file as the list has it: its name and what it says, or its name and why it does not load."""
    try:
        if not path.resolve().is_relative_to(
            root
        ):  # as a screen file: never one outside the configs repo
            raise ValueError("outside the configs repository")
        panel = CameraPanel.from_path(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:  # ValidationError included
        why = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) and exc.errors() else str(exc).splitlines()[0]  # fmt: skip
        return {"name": path.stem, "problem": why}
    return {"name": path.stem, **panel.model_dump(mode="json")}


def cameras(settings: Settings) -> tuple[list[dict[str, Any]], str | None]:
    """The experiment's cameras by name, each with whether a frame relay is mapped for it; the registry's problem when it does not load."""
    try:
        panel, native = registry(settings.experiment_dir)
    except (OSError, ValueError, yaml.YAMLError) as exc:  # ValidationError included
        return [], f"the experiment's device files do not load: {str(exc).splitlines()[0]}"  # fmt: skip
    names = sorted(registry_cameras(native, panel))
    return [{"name": n, "relay": n in settings.frame_relays} for n in names], None


#: The binning the viewer asks of each camera's relay overview (the camera page's).
OVERVIEW_BIN = 2


def panel_version(found: dict[str, Any]) -> str:
    """A saved panel's version as this Control Room's checkout has it: a digest of what it says, so the viewer sees a change."""
    text = json.dumps(found, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def panel_tiles(
    settings: Settings, name: str
) -> tuple[CameraPanel, list[dict[str, Any]], str]:
    """One saved panel, its tiles in order and its version: each tile's camera label, relay URL (``""``: none mapped) and why it cannot show, if it cannot.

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
                # how the panel opens the tile (None: as each browser last showed the camera)
                "display": tile.display.model_dump(mode="json", exclude_none=True)
                if tile.display
                else None,
            }
        )
    return panel, tiles, panel_version(found)


def router(settings: Settings) -> APIRouter:
    """The camera panels page."""
    r = APIRouter()

    @r.get("/camera-wall")
    async def camera_wall(request: Request) -> RedirectResponse:
        # The four-camera wall this page replaced (#1669): a bookmark of it lands here. Its ?inspect= named a
        # tile of that one layout, no panel's (a panel's Enlarge shows it now), and is dropped; 302, not 301, so browsers do not cache the redirect past a rollback.
        return RedirectResponse(f"{root_of(request)}/camera-panels", status_code=302)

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
        panel, tiles, version = panel_tiles(settings, name)
        context = {
            "panel": panel,
            "view": {
                "name": name,
                "title": panel.title,
                "bin": OVERVIEW_BIN,
                "version": version,
                "tiles": tiles,
                # the configurator, for Save to panel (empty: not configured, nothing saved from the viewer)
                "api": settings.links.get("config_editor", "").rstrip("/"),
                "experiment": settings.experiment,
            },
            "rows": -(-len(tiles) // CAMERA_PANEL_COLUMNS),
            "columns": min(len(tiles), CAMERA_PANEL_COLUMNS),
        }
        return request.app.state.templates.TemplateResponse(
            request, "camera_panel_view.html", context
        )

    @r.get("/camera-panels/{name}/version")
    async def camera_panel_version(name: str) -> dict[str, Any]:
        # the viewer's check that its panel is still the one it drew: 404 once it is gone; a panel that no longer
        # loads says why (its window keeps what it drew, and says so)
        # only this panel's file, read every 15 s by each open window (the list's own reading of it)
        folder = settings.experiment_dir / CAMERA_PANELS_FOLDER
        path = folder / f"{name}.yaml"
        # the name exactly as a file of the folder has it (a case-insensitive disk would find "Amps" for amps.yaml)
        if path.parent != folder or path.name not in {
            f.name for f in folder.glob("*.yaml")
        }:
            raise HTTPException(
                404, f"no camera panel {name!r} in {settings.experiment}"
            )
        found = _panel_entry(path, settings.configs_root.resolve())
        # the panel itself too: a window that saved a tile's display recognises its own save
        panel = (
            None
            if "problem" in found
            else {"title": found["title"], "cameras": found["cameras"]}
        )
        return {
            "version": panel_version(found),
            "problem": found.get("problem"),
            "panel": panel,
        }

    return r
