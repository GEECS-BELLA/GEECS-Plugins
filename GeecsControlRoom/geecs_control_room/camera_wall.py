"""The optional wall launcher supplies endpoints for direct browser-to-host reads."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, HttpUrl, TypeAdapter, ValidationError


class WallTile(BaseModel):
    """A camera-host endpoint and its optional Control Room device link."""

    label: str
    name: str | None = None
    url: HttpUrl
    bin: int = Field(default=2, ge=1)

    @property
    def key(self) -> str:
        """Stable inspector identity even for layouts without registry names."""
        return self.name or str(self.url)


def router(wall_path: Path | None) -> APIRouter:
    """Include the wall page when its layout has been configured."""
    routes = APIRouter()
    if wall_path:
        tile_list = TypeAdapter(list[WallTile])

        @routes.get("/camera-wall")
        def camera_wall(request: Request, inspect: str | None = None):
            try:
                tiles = tile_list.validate_json(wall_path.read_bytes())
            except (OSError, ValidationError) as exc:
                raise HTTPException(503, "Camera wall layout is unavailable") from exc
            if len({tile.key for tile in tiles}) != len(tiles):
                raise HTTPException(
                    503, "Camera wall layout contains duplicate cameras"
                )
            selected = None
            if inspect is not None:
                selected = next((tile for tile in tiles if tile.key == inspect), None)
                if selected is None:
                    raise HTTPException(404, "Camera is absent from the panel")
            return request.app.state.templates.TemplateResponse(
                request, "camera_wall.html", {"tiles": tiles, "selected": selected}
            )

    return routes
