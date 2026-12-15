"""The arrays route over fake transports: no CA library, no IOC, the module stubbed."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from geecs_control_room.images import ARRAYS_EVERY_S, ROUTE_TTL_S, Images, router
from geecs_control_room.module_client import ModuleClient

IMAGE_PV = "bench:cam:MJPG1:JPG_URL_RBV"
IMAGE_COUNTER = "bench:cam:MJPG1:ArrayCounter_RBV"
ROLES = [
    {"role": "image", "pv": IMAGE_PV, "read": "once", "type": "image"},
    {
        "role": "profile_x",
        "pv": "bench:cam:STAT:ProfileAverageX_RBV",
        "read": "on_request",
        "type": "array",
    },
    {
        "role": "histogram",
        "pv": "bench:cam:STAT:Histogram_RBV",
        "read": "on_request",
        "type": "array",
    },  # fmt: skip
    {
        "role": "exposure",
        "pv": "bench:cam:cam1:AcquireTime_RBV",
        "read": "monitor",
        "type": "setpoint",
    },  # fmt: skip
    # the raw frame's source: never JSON, and its on-request scalars are not arrays of the page's
    {
        "role": "raw_frame",
        "pv": "bench:cam:ARR:ArrayData",
        "read": "never",
        "type": "array",
    },  # fmt: skip
    {
        "role": "raw_width",
        "pv": "bench:cam:ARR:ArraySize0_RBV",
        "read": "on_request",
        "type": "readback",
    },  # fmt: skip
    {
        "role": "raw_height",
        "pv": "bench:cam:ARR:ArraySize1_RBV",
        "read": "on_request",
        "type": "readback",
    },  # fmt: skip
    {
        "role": "raw_counter",
        "pv": "bench:cam:ARR:ArrayCounter_RBV",
        "read": "on_request",
        "type": "counter",
    },  # fmt: skip
    {
        "role": "full_scale",
        "pv": "bench:cam:FullScale",
        "read": "once",
        "type": "readback",
    },  # fmt: skip
    {
        "role": "image_counter",
        "pv": IMAGE_COUNTER,
        "read": "monitor",
        "type": "counter",
    },  # fmt: skip
]


class FakeCa:
    """Record the CA reads used by plots, traces, and analysis samples."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.fail = self.counter_fails = False
        self.gate: asyncio.Event | None = None
        self.counters: list[float] = [7.0]
        self.floats_by: dict[str, np.ndarray] = {}
        self.scalars: dict[str, float] = {}
        self.stamped_by: dict[str, tuple[list[float], float | None]] = {}
        self.texts: dict[str, str] = {}

    async def text(self, pv: str) -> str:
        self.calls.append(("text", pv))
        return self.texts[pv]

    async def arrays(self, pvs: list[str]) -> list[list[float]]:
        self.calls.append(("arrays", tuple(pvs)))
        if self.gate:
            await self.gate.wait()
        if self.fail:
            raise TimeoutError("no answer from the IOC")
        return [[1.0, float("nan")], [3.0, float("inf"), 4.0]]

    async def scalar(self, pv: str) -> float:
        self.calls.append(("scalar", pv))
        if pv in self.scalars:
            return self.scalars[pv]
        if pv.endswith("ArrayCounter_RBV"):
            if self.counter_fails:
                raise TimeoutError("no answer from the IOC")
            return self.counters.pop(0) if len(self.counters) > 1 else self.counters[0]
        raise TimeoutError(f"no answer from {pv}")

    async def floats(self, pvs: list[str], count: int | None = None) -> list[np.ndarray]:  # fmt: skip
        self.calls.append(
            ("floats", tuple(pvs)) if count is None else ("head", tuple(pvs))
        )
        if self.gate:
            await self.gate.wait()
        missing = [pv for pv in pvs if pv not in self.floats_by]
        if missing:
            raise TimeoutError(f"no answer from {missing[0]}")
        return [self.floats_by[pv][:count] for pv in pvs]

    async def stamped(self, pv: str) -> tuple[list[float], float | None]:
        self.calls.append(("stamped", pv))
        if self.gate:
            await self.gate.wait()
        if pv not in self.stamped_by:
            raise TimeoutError(f"no answer from {pv}")
        return self.stamped_by[pv]


class Env:
    def __init__(self, roles: list[dict[str, Any]] | None = ROLES, status: int = 200) -> None:  # fmt: skip
        self.ca, self.reads, self.clock = FakeCa(), 0, [0.0]
        self.status, self.roles = status, roles
        self.family: str | None = (
            None  # the device route's family (the trace route reads it)
        )
        self.source: str | None = (
            None  # the device route's source ("gateway": a DB device)
        )

        def answer(request: httpx.Request) -> httpx.Response:
            self.reads += 1
            if self.status == 0:
                raise httpx.ConnectError("refused", request=request)
            body = {"name": "Cam", "roles": self.roles}
            body |= {"family": self.family} if self.family else {}
            return httpx.Response(self.status, json=body | ({"source": self.source} if self.source else {}))  # fmt: skip

        self.module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(answer))  # fmt: skip
        self.images = Images(self.ca, clock=lambda: self.clock[0])

    def client(self) -> httpx.AsyncClient:
        from fastapi import FastAPI

        app = FastAPI()
        app.state.settings = SimpleNamespace(
            frame_relays={"Cam": "http://relay.test/frame/Cam"}
        )
        app.state.module = self.module
        app.include_router(router(self.images))
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://room.test")  # fmt: skip


async def test_frame_relay_lookup_is_by_camera_name_and_never_reads_ca() -> None:
    env = Env()
    async with env.client() as c:
        registered = await c.get("/api/devices/Cam/frame-relay")
        missing = await c.get("/api/devices/Other/frame-relay")
    assert registered.json() == {"url": "http://relay.test/frame/Cam"}
    assert missing.status_code == 404
    assert env.ca.calls == []


async def test_the_arrays_are_the_on_request_roles_by_name_finite_only() -> None:
    env = Env()
    async with env.client() as c:
        body = (await c.get("/api/devices/Cam/arrays")).json()
    assert body["arrays"] == {"profile_x": [1.0, None], "histogram": [3.0, None, 4.0]}
    assert (
        "raw_frame" not in body["pvs"] and "raw_width" not in body["pvs"]
    )  # never JSON; a scalar is no array
    assert body["pvs"]["profile_x"] == "bench:cam:STAT:ProfileAverageX_RBV"
    assert env.ca.calls == [("arrays", ("bench:cam:STAT:ProfileAverageX_RBV", "bench:cam:STAT:Histogram_RBV"))]  # fmt: skip


async def test_the_arrays_are_shared_and_read_at_most_every_half_second() -> None:
    env = Env()
    env.ca.gate = asyncio.Event()
    async with env.client() as c:
        pending = [
            asyncio.create_task(c.get("/api/devices/Cam/arrays")) for _ in range(4)
        ]
        await asyncio.sleep(0.05)
        env.ca.gate.set()
        assert [(await t).status_code for t in pending] == [200] * 4
        env.clock[0] += ARRAYS_EVERY_S / 2
        await c.get("/api/devices/Cam/arrays")
        assert len(env.ca.calls) == 1
        env.clock[0] += ARRAYS_EVERY_S
        await c.get("/api/devices/Cam/arrays")
    assert len(env.ca.calls) == 2


async def test_unreadable_arrays_are_a_503_and_none_named_a_404() -> None:
    env = Env()
    env.ca.fail = True
    async with env.client() as c:
        r = await c.get("/api/devices/Cam/arrays")
    assert r.status_code == 503 and "could not be read" in r.json()["detail"]
    bare = Env([ROLES[0], ROLES[3]])
    async with bare.client() as c:
        r = await c.get("/api/devices/Cam/arrays")
    assert r.status_code == 404 and "no on-request array" in r.json()["detail"]
    assert bare.ca.calls == []


async def test_a_module_failure_before_any_good_route_is_an_unavailable_array() -> None:
    env = Env(status=503)
    async with env.client() as c:
        response = await c.get("/api/devices/Cam/arrays")
    assert response.status_code == 503
    assert "the module answered 503 for Cam" in response.json()["detail"]
    assert env.ca.calls == []


async def test_the_module_route_is_reread_after_its_ttl() -> None:
    env = Env()
    async with env.client() as c:
        await c.get("/api/devices/Cam/arrays")
        env.clock[0] += ROUTE_TTL_S + 1
        await c.get("/api/devices/Cam/arrays")
    assert env.reads == 2


async def test_a_silent_module_serves_the_last_good_route_and_is_asked_once_per_ttl() -> None:  # fmt: skip
    env = Env()
    async with env.client() as c:
        assert (await c.get("/api/devices/Cam/arrays")).status_code == 200
        env.status = 0  # the module stops answering
        env.clock[0] += ROUTE_TTL_S + 1
        assert (await c.get("/api/devices/Cam/arrays")).status_code == 200
        assert (await c.get("/api/devices/Cam/arrays")).status_code == 200
        assert env.reads == 2  # the failed refresh, then the held roles for another TTL
        env.status = 503
        env.clock[0] += ROUTE_TTL_S + 1
        assert (await c.get("/api/devices/Cam/arrays")).status_code == 200
        env.status = 404  # off the roster: forgotten, never served from memory
        env.clock[0] += ROUTE_TTL_S + 1
        r = await c.get("/api/devices/Cam/arrays")
    assert r.status_code == 404 and "not on the module's roster" in r.json()["detail"]


async def test_waiters_share_one_route_read_even_when_it_fails() -> None:
    env = Env(status=0)
    gate = asyncio.Event()
    device = env.module.device

    async def slow(name: str) -> Any:
        await gate.wait()
        return await device(name)

    env.module.device = slow  # type: ignore[method-assign]
    async with env.client() as c:
        pending = [asyncio.create_task(c.get("/api/devices/Cam/arrays")) for _ in range(6)]  # fmt: skip
        await asyncio.sleep(0.05)
        gate.set()
        codes = [(await t).status_code for t in pending]
    assert codes == [503] * 6 and env.reads == 1


@pytest.mark.parametrize("refusal", [401, 403])
async def test_a_refused_key_forgets_the_held_route(refusal) -> None:
    env = Env()
    async with env.client() as c:
        assert (await c.get("/api/devices/Cam/arrays")).status_code == 200
        env.status = refusal
        env.clock[0] += ROUTE_TTL_S + 1
        r = await c.get("/api/devices/Cam/arrays")
        assert r.status_code == 503 and f"answered {refusal}" in r.json()["detail"]
        env.status = 0  # then silent: nothing held to serve
        env.clock[0] += ROUTE_TTL_S + 1
        assert (await c.get("/api/devices/Cam/arrays")).status_code == 503
