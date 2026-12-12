"""The optional wall launcher supplies endpoints for direct browser-to-host reads."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, HttpUrl, TypeAdapter, ValidationError


class WallTile(BaseModel):
    """A camera-host endpoint and its optional Control Room device link."""

    label: str
    name: str | None = None
    url: HttpUrl


def router(wall_path: Path | None) -> APIRouter:
    """Include the wall page when its layout has been configured."""
    routes = APIRouter()
    if wall_path:
        tile_list = TypeAdapter(list[WallTile])

        @routes.get("/camera-wall")
        def camera_wall(request: Request):
            try:
                tiles = tile_list.validate_json(wall_path.read_bytes())
            except (OSError, ValidationError) as exc:
                raise HTTPException(503, "Camera wall layout is unavailable") from exc
            return request.app.state.templates.TemplateResponse(
                request, "camera_wall.html", {"tiles": tiles}
            )

    return routes
