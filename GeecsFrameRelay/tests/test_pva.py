"""End to end on loopback: a real p4p server as the camera, the real context."""

from __future__ import annotations

import asyncio
import socket

import numpy as np
import pytest
from p4p.server import Server
from p4p.server.thread import SharedPV

from geecs_frame_relay.relay import _pva_context, make_app
from tests.conftest import frame, make_settings


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def camera():
    port = _free_port()
    pv = SharedPV(initial=frame(np.zeros((6, 8), dtype=np.uint16), number=0))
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
