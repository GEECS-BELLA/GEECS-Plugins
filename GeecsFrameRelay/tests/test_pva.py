"""End to end on loopback: a real p4p server as the camera, the real context."""

from __future__ import annotations

import asyncio
import socket

import numpy as np
import pytest
from p4p.server import Server
from p4p.server.thread import SharedPV

from geecs_frame_relay.relay import GUARD_REQUEST, RELAY_KEY, _pva_context, make_app
from tests.conftest import frame, make_settings, settled, tick


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def camera():
    port = _free_port()
    pv = SharedPV(
        initial=frame(np.zeros((6, 8), dtype=np.uint16), number=0, stamp=1000.0 + 0)
    )
    server = Server(
        providers=[{"test:cam:PVA:OUTPUT": pv}],
        useenv=False,
        conf={
            "EPICS_PVAS_INTF_ADDR_LIST": "127.0.0.1",
            "EPICS_PVAS_SERVER_PORT": str(port),
            "EPICS_PVAS_BROADCAST_PORT": str(_free_port()),
        },
    )
    yield pv, f"127.0.0.1:{port}"
    server.stop()


async def test_a_real_monitor_through_the_name_server(aiohttp_client, camera) -> None:
    """The camera is found by its PVA server alone, and its pixels arrive intact."""
    pv, address = camera
    client = await aiohttp_client(
        make_app(make_settings(pva_server=address), _pva_context)
    )
    pixels = np.arange(48, dtype=np.uint16).reshape(6, 8)
    for _ in range(50):
        resp = await client.get("/frame/CAM", params={"viewer": "a", "form": "full"})
        if resp.status == 200 and resp.headers["X-Frame-Number"] == "9":
            break
        pv.post(frame(pixels, number=9))
        await asyncio.sleep(0.1)
    assert resp.status == 200, await resp.text()
    body = np.frombuffer(await resp.read(), "<u2").reshape(6, 8)
    np.testing.assert_array_equal(body, pixels)


async def test_the_guard_reads_geometry_alone_and_holds_on_a_larger_crop(
    aiohttp_client, camera
) -> None:
    """p4p's asyncio get takes the pvRequest: geometry and counter, never the pixels."""
    pv, address = camera
    settings = make_settings(pva_server=address)
    app = make_app(settings, _pva_context)
    await aiohttp_client(app)
    r = app[RELAY_KEY]
    await settled(r)
    value = await asyncio.wait_for(
        r.context.get("test:cam:PVA:OUTPUT", request=GUARD_REQUEST), 5
    )
    assert {f.split(".")[0] for f in value.changedSet()} == {
        "dimension",
        "uncompressedSize",
        "uniqueId",
        "timeStamp",
    }
    assert value["value"] is None  # the pixels never cross
    pv.post(frame(np.zeros((6, 8), dtype=np.uint16), number=1, stamp=1000.0 + 1))
    await tick(r)
    assert not r.holds and not r.unreachable
    pv.post(
        frame(np.zeros((6, 10), dtype=np.uint16), number=2, stamp=1000.0 + 2)
    )  # wider than 8
    await tick(r)
    assert "CAM" in r.holds
    await tick(r)  # no new frame: stopped on its oversized frame
    assert not r.holds
    pv.post(frame(np.zeros((6, 10), dtype=np.uint16), number=3, stamp=1000.0 + 3))
    await tick(r)
    assert "CAM" in r.holds
    pv.post(frame(np.zeros((6, 8), dtype=np.uint16), number=4, stamp=1000.0 + 4))
    await tick(r)
    assert not r.holds


async def test_a_source_nothing_saves_is_found_served_and_never_held(
    aiohttp_client, camera
) -> None:
    """``saved: false`` through the real context: found by its server, served, seen reachable, no hold."""
    pv, address = camera
    app = make_app(make_settings(pva_server=address, saved=False), _pva_context)
    client = await aiohttp_client(app)
    r = app[RELAY_KEY]
    await settled(r)  # the startup tick saw it: it is in neither table otherwise
    assert not r.unreachable
    pixels = np.arange(48, dtype=np.uint16).reshape(6, 8)
    for _ in range(50):
        resp = await client.get("/frame/CAM", params={"viewer": "a", "form": "full"})
        if resp.status == 200 and resp.headers["X-Frame-Number"] == "9":
            break
        pv.post(frame(pixels, number=9, stamp=1000.0 + 1))
        await asyncio.sleep(0.1)
    assert resp.status == 200, await resp.text()
    body = np.frombuffer(await resp.read(), "<u2").reshape(6, 8)
    np.testing.assert_array_equal(body, pixels)
    await tick(r)
    # wider than its geometry, and hundreds of hertz by its stamps: a saved writer holds on either
    pv.post(frame(np.zeros((6, 10), dtype=np.uint16), number=500, stamp=1000.0 + 2))
    await tick(r)
    assert not r.holds and not r.unreachable
    status = await (await client.get("/status")).json()
    writer = status["writers"]["CAM"]
    assert writer["saved"] is False and writer["held"] is False
    assert writer["unreachable"] is None and writer["rate_source"] is None


async def test_a_writer_with_no_server_is_unreachable(aiohttp_client) -> None:
    settings = make_settings(
        pva_server=f"127.0.0.1:{_free_port()}", relay={"guard_period_s": 0.5}
    )
    app = make_app(settings, _pva_context)
    await aiohttp_client(app)
    r = app[RELAY_KEY]
    await r.guard()
    assert "CAM" in r.unreachable and not r.holds
