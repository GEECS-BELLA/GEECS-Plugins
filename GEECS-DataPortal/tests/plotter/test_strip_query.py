"""A strip's identity survives its URLs: what the server writes, its routes read back.

A field the URL builder or a route drops makes a tile and its scale
describe different shots with no error, so every field is sent through
each URL at a value that is not its default.
"""

from __future__ import annotations

from dataclasses import fields, replace
from datetime import date

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient

from geecs_portal.plotter.routes import images as image_routes
from geecs_portal.plotter.routes.strip_query import StripQuery, strip_query

SAMPLES = {
    "day": date(2026, 10, 2),
    "scan": 7,
    "device": "UC_Cam & co",
    "strip": "shots",
    "filters": '{"groups":[]}',
    "bins": '{"bin_col":"Shotnumber","bin_width":2}',
    "bg": "2026-10-03:1",
    "channel": (0, 2),
    "scans": "2026-10-03:1,2026-10-04:2",
    "mtol": 0.25,
    "bx": "U_Jet Position",
    "xmin": 1e-9,
    "xmax": 4e-9,
    "hits": "hot",
    "centre": 0.5,
}
#: Every field set, on the strip whose tiles use them all: a tile per bin.
BINS = StripQuery(**{**SAMPLES, "strip": "bins"})
SHOTS = StripQuery(**SAMPLES)


def _read(url: str) -> StripQuery:
    """*url* parsed by the dependency of the route it names."""
    path = "/" + url.split("?")[0]
    router = APIRouter()
    image_routes.register(router, None)  # only its parsing is asked
    route = next(r for r in router.routes if r.path == path)
    found: list[StripQuery] = []
    probe = FastAPI()

    @probe.get(path)
    def read(ask=Depends(route.dependant.dependencies[0].call)) -> None:
        found.append(ask)

    response = TestClient(probe).get(url)
    assert response.status_code == 200, response.text
    return found[0]


def test_every_field_has_a_sample_that_is_not_its_default() -> None:
    assert set(SAMPLES) == {f.name for f in fields(StripQuery)}
    assert not [f.name for f in fields(StripQuery) if SAMPLES[f.name] == f.default]


@pytest.mark.parametrize(
    ("ask", "moot"),
    [(BINS, {}), (SHOTS, {"bins": ""})],  # a shot has no bins to build
    ids=["bins", "shots"],
)
def test_the_urls_read_back_as_the_strip(ask: StripQuery, moot: dict) -> None:
    assert _read(ask.levels_url(roi="", axes="true")) == replace(ask, **moot)
    # A shot tile's index is its row, whatever the filters keep.
    tile = replace(ask, **moot, **({"filters": ""} if ask.strip == "shots" else {}))
    url = ask.tile_url(3)
    assert "index=3" in url and _read(url) == tile
    # The big view asks for a tile's figure at the tile's own query (images.js);
    # a trace takes no background and no clean-ups.
    trace = url.replace("tile.png?", "trace?")
    assert _read(trace) == replace(tile, bg="", hits="none", centre=None)


def test_a_route_cannot_leave_out_a_name_that_is_no_field() -> None:
    with pytest.raises(ValueError, match="not a strip field: bgg"):
        strip_query(without=("bgg",))
