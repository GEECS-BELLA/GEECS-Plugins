"""The map route over the fake CA: one array as bytes, held while its frame and its analysis are the same, the refusals."""

from __future__ import annotations

import gzip
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from geecs_schemas import load_families

from geecs_control_room.maps import LIFT, MAP_HOLD_S, MAP_ROLES, Maps, router
from tests.test_images import Env

P = "bench:haso:"
URL = "/api/devices/Cam/map"
STEP = MAP_HOLD_S * 1.01


def sensor(lift: bool = True) -> Env:
    """A 3 × 2 live grid and a 6 × 4 LIFT one, the family's own roles."""
    family = load_families()["live_wavefront"]
    env = Env([{"role": r.name, "pv": P + r.suffix, "read": r.read_mode, "type": r.type} for r in family.roles if lift or not r.name.startswith(LIFT)])  # fmt: skip
    live = np.array([0.5, np.nan, -0.25, 0.0, 1.5, -2.0], np.float32)
    env.ca.floats_by = {P + "PhaseMap_RBV": live, P + "Lift:PhaseMap_RBV": np.arange(24, dtype=np.float32)}  # fmt: skip
    env.ca.scalars = {P + "MapX_RBV": 3, P + "MapY_RBV": 2, P + "UniqueId_RBV": 41, P + "AnalysisTime_RBV": 12.5, P + "Revision_RBV": 3,
                      P + "Lift:MapX_RBV": 6, P + "Lift:MapY_RBV": 4, P + "Lift:UniqueId_RBV": 40, P + "Lift:AnalysisTime_RBV": 6100.0, P + "Lift:Revision_RBV": 2}  # fmt: skip
    env.maps = Maps(env.images, clock=lambda: env.clock[0])
    return env


def client(env: Env) -> httpx.AsyncClient:
    app = FastAPI()
    app.state.module = env.module
    app.include_router(router(env.maps))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://room.test")  # fmt: skip


def arrays(env: Env) -> list[Any]:
    return [pvs for kind, pvs in env.ca.calls if kind == "floats"]


def test_the_routes_map_roles_are_the_familys_arrays() -> None:
    family = load_families()["live_wavefront"]
    assert {r.name for r in family.roles if r.type == "array"} == {*MAP_ROLES, *(LIFT + m for m in MAP_ROLES)}  # fmt: skip


async def test_a_map_is_its_floats_gzip_framed_with_its_grid_and_its_shot() -> None:
    env = sensor()
    async with client(env) as c:
        async with c.stream("GET", URL) as r:
            sent = b"".join([chunk async for chunk in r.aiter_raw()])
        lift = await c.get(URL, params={"of": "lift_phase_map"})
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip"
    assert [r.headers[f"x-map-{h}"] for h in ("columns", "rows", "shot", "revision")] == ["3", "2", "41", "3"]  # fmt: skip
    assert r.headers["cache-control"] == "no-store"
    np.testing.assert_array_equal(np.frombuffer(gzip.decompress(sent), "<f4"), env.ca.floats_by[P + "PhaseMap_RBV"])  # fmt: skip
    assert [lift.headers[f"x-map-{h}"] for h in ("columns", "rows", "shot", "revision")] == ["6", "4", "40", "2"]  # fmt: skip
    # one array an ask: a LIFT map is never read because a live one is shown
    assert arrays(env) == [(P + "PhaseMap_RBV",), (P + "Lift:PhaseMap_RBV",)]


async def test_an_unchanged_map_costs_three_scalars_and_a_304() -> None:
    env = sensor()
    of = {"of": "lift_phase_map"}
    async with client(env) as c:
        tag = (await c.get(URL, params=of)).headers["etag"]
        env.ca.calls.clear()
        env.clock[0] += STEP
        same = await c.get(URL, params=of, headers={"If-None-Match": tag})
        assert (same.status_code, same.content) == (304, b"")
        assert sorted(env.ca.calls) == [("scalar", P + f"Lift:{r}_RBV") for r in ("AnalysisTime", "Revision", "UniqueId")]  # fmt: skip
        # LIFT asked again about the same shot, under other settings: its time alone moved, and it is another map
        env.ca.scalars[P + "Lift:AnalysisTime_RBV"] = 6234.0
        env.clock[0] += STEP
        again = await c.get(URL, params=of, headers={"If-None-Match": tag})
        # and settings alone, at the same time to the millisecond
        env.ca.scalars[P + "Lift:Revision_RBV"] = 3
        env.clock[0] += STEP
        reset = await c.get(URL, params=of, headers={"If-None-Match": again.headers["etag"]})  # fmt: skip
    assert again.status_code == 200 and again.headers["etag"] != tag
    assert again.headers["x-map-shot"] == "40"
    assert reset.status_code == 200 and reset.headers["x-map-revision"] == "3"


async def test_a_frame_landing_mid_read_is_read_again_and_named_by_the_second() -> None:
    env = sensor()
    read, seen = env.ca.floats, []

    async def floats(pvs, count=None):
        got = await read(pvs, count)
        if not seen:  # the next frame lands while the first is on its way
            env.ca.scalars[P + "UniqueId_RBV"] = 42
            env.ca.floats_by[P + "PhaseMap_RBV"] = np.full(6, 7, np.float32)
        seen.append(pvs)
        return got

    env.ca.floats = floats  # type: ignore[method-assign]
    async with client(env) as c:
        r = await c.get(URL)
    assert r.headers["x-map-shot"] == "42" and len(seen) == 2
    assert set(np.frombuffer(r.content, "<f4")) == {7.0}


async def test_a_frame_with_no_wavefront_has_a_map_of_nan_and_a_tag() -> None:
    """The time of such a frame is NaN too: still a tag, so it is sent once and never an error."""
    env = sensor()
    env.ca.scalars[P + "AnalysisTime_RBV"] = float("nan")
    env.ca.floats_by[P + "PhaseMap_RBV"] = np.full(6, np.nan, np.float32)
    async with client(env) as c:
        r = await c.get(URL)
        same = await c.get(URL, headers={"If-None-Match": r.headers["etag"]})
    assert r.status_code == 200 and np.isnan(np.frombuffer(r.content, "<f4")).all()
    assert same.status_code == 304


@pytest.mark.parametrize(
    "of, lift, why",
    [
        ("rms", True, "'rms' is no wavefront map"),
        ("lift_rms", True, "'lift_rms' is no wavefront map"),
        ("lift_phase_map", False, "the module names no lift_phase_map, lift_map_x"),
    ],
)
async def test_what_is_no_map_of_this_sensor_is_a_404(of: str, lift: bool, why: str) -> None:  # fmt: skip
    env = sensor(lift)
    async with client(env) as c:
        r = await c.get(URL, params={"of": of})
    assert r.status_code == 404 and why in r.json()["detail"] and not env.ca.calls


async def test_a_silent_ioc_or_a_map_that_does_not_fill_its_grid_is_a_503() -> None:
    env = sensor()
    env.ca.scalars[P + "MapX_RBV"] = 4
    async with client(env) as c:
        odd = await c.get(URL)
        del env.ca.scalars[P + "UniqueId_RBV"]
        silent = await c.get(URL)
    assert odd.status_code == silent.status_code == 503
    assert odd.json()["detail"] == "shape disagrees: 6 values for 4 × 2 points"
    assert silent.json()["detail"].startswith("the map's frame could not be read")
