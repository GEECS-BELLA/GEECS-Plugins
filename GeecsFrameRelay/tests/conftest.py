"""A fake PVA context and settings shared by the tests."""

from __future__ import annotations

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


def make_settings(**camera) -> Settings:
    cam = {
        "pv": "test:cam:PVA:OUTPUT",
        "pva_server": "127.0.0.1:5517",
        "width": 8,
        "height": 6,
        "full_scale": 4095,
        "acquisition_hz": 5,
        "max_display_hz": 2,
        "forms": ["overview", "region", "full"],
        "min_bin": 2,
    }
    cam.update(camera)
    return Settings.model_validate(
        {
            "relay": {"lab_nic": "eno1", "link_mbps": 1000, "release_after_s": 5},
            "cameras": {"CAM": cam},
        }
    )


@pytest.fixture
def settings() -> Settings:
    return make_settings()
