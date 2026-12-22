"""A fake PVA context and settings shared by the tests."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from p4p.nt import NTNDArray

from geecs_frame_relay.settings import Settings


class FakeMonitor:
    """What a p4p monitor returns: something to close."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeContext:
    """Records each monitor and lets a test post values to it."""

    def __init__(self, _settings: Settings | None = None) -> None:
        self.monitors: dict[str, list[tuple[object, FakeMonitor]]] = {}
        # The guard's gets: pv -> (dimension sizes, uncompressedSize, uniqueId[,
        # the frame's stamp, seconds; default 0: no rate measured]) or an error.
        self.geometry: dict[str, tuple | Exception] = {}
        self.requests: list[tuple[str, object]] = []

    async def get(self, pv, request=None):
        self.requests.append((pv, request))
        found = self.geometry.get(pv, TimeoutError("no such PV"))
        if isinstance(found, Exception):
            raise found
        sizes, n, uid, *rest = found
        stamp = rest[0] if rest else 0.0
        return {
            "dimension": [{"size": d} for d in sizes],
            "uncompressedSize": n,
            "uniqueId": uid,
            "timeStamp": {
                "secondsPastEpoch": int(stamp),
                "nanoseconds": round((stamp % 1) * 1e9),
            },
        }

    def monitor(self, pv, callback, notify_disconnect=False):
        sub = FakeMonitor()
        self.monitors.setdefault(pv, []).append((callback, sub))
        return sub

    def open_monitors(self, pv: str) -> int:
        return sum(not m.closed for _, m in self.monitors.get(pv, []))

    async def post(self, pv: str, value) -> None:
        callback, _ = self.monitors[pv][-1]
        await callback(value)

    def close(self) -> None:
        pass


def frame(pixels: np.ndarray, number: int = 1, stamp: float | None = None):
    """An NTNDArray value as a camera's PVA:OUTPUT posts it."""
    value = NTNDArray().wrap(pixels)
    value["uniqueId"] = number
    t = time.time() if stamp is None else stamp
    value["timeStamp.secondsPastEpoch"] = int(t)
    value["timeStamp.nanoseconds"] = int((t % 1) * 1e9)
    return value


#: The keys of make_settings' one camera that are its writer's (the scan facts).
WRITER_KEYS = {
    "pv",
    "pva_server",
    "max_width",
    "max_height",
    "bytes_per_pixel",
    "channels",
    "acquisition_hz",
    "mjpeg_mbps_per_client",
    "mjpeg_clients",
    "saved",
}


async def settled(relay, timeout: float = 5.0) -> None:
    """Wait for the relay's startup guard tick to have seen every writer."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while any(
        n not in relay.seen and n not in relay.unreachable
        for n in relay.settings.writers
    ):
        assert loop.time() < end, "the startup guard tick never finished"
        await asyncio.sleep(0.01)


async def tick(relay, wall_s: float = 0.0) -> None:
    """One guard tick, ``wall_s`` of wall time after the last.

    Each writer's last sight is moved back by ``wall_s``; frame stamps are
    the fake's (0 when unset: the rate then falls back to wall time).
    """
    for name, (uid, stamp, wall) in list(relay.seen.items()):
        relay.seen[name] = (uid, stamp, wall - wall_s)
    await relay.guard()


def make_settings(
    writers: dict | None = None, relay: dict | None = None, **camera
) -> Settings:
    """One camera CAM served from its writer CAM; ``width``/``height`` are the writer's."""
    if "width" in camera:
        camera["max_width"] = camera.pop("width")
    if "height" in camera:
        camera["max_height"] = camera.pop("height")
    writer = {
        "pv": "test:cam:PVA:OUTPUT",
        "pva_server": "127.0.0.1:5517",
        "max_width": 8,
        "max_height": 6,
        "acquisition_hz": 5,
    }
    writer.update({k: v for k, v in camera.items() if k in WRITER_KEYS})
    cam = {
        "full_scale": 4095,
        "max_display_hz": 2,
        "forms": ["overview", "region", "full"],
        "min_bin": 2,
    }
    cam.update({k: v for k, v in camera.items() if k not in WRITER_KEYS})
    return Settings.model_validate(
        {
            "relay": {
                "lab_nic": "eno1",
                "link_mbps": 1000,
                "release_after_s": 5,
                **(relay or {}),
            },
            "writers": {"CAM": writer, **(writers or {})},
            "cameras": {"CAM": cam},
        }
    )


@pytest.fixture
def settings() -> Settings:
    return make_settings()
