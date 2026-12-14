"""The optional wall launcher supplies endpoints for direct browser-to-host reads."""

from pathlib import Path
from typing import Self

from fastapi import APIRouter, HTTPException, Request
from pydantic import (
    BaseModel,
    Field,
    HttpUrl,
    TypeAdapter,
    ValidationError,
    model_validator,
)


class WallTile(BaseModel):
    """A camera-host endpoint and its optional Control Room device link."""

    label: str
    name: str | None = None
    url: HttpUrl | None = None
    offline: bool = False
    bin: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        """A placeholder reserves a named position and never has a relay endpoint."""
        if self.offline and (not self.name or self.url is not None):
            raise ValueError("Offline camera requires a name and no URL")
        if not self.offline and self.url is None:
            raise ValueError("Live camera requires a relay URL")
        return self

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
                if selected is None or selected.offline:
                    raise HTTPException(404, "Camera is absent from the panel")
            return request.app.state.templates.TemplateResponse(
                request, "camera_wall.html", {"tiles": tiles, "selected": selected}
            )

    return routes
