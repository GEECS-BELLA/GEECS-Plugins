"""The newest-frame slot and the NTNDArray unpacking."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from p4p.client.thread import Disconnected
from p4p.nt import NTNDArray

from geecs_live_analysis.analysis import RawFrame
from geecs_live_analysis.source import (
    FrameRefused,
    LatestSlot,
    PvaSource,
    frame_from_ntndarray,
)


def frame(n: int) -> RawFrame:
    return RawFrame(np.zeros((2, 2)), n, float(n))


def test_newest_wins_and_the_rest_are_counted():
    slot = LatestSlot()
    for n in range(1, 4):
        slot.put(frame(n))
    assert slot.take(0).unique_id == 3
    assert (slot.received, slot.dropped) == (3, 2)
    assert slot.take(0) is None


def test_take_waits_for_a_frame():
    slot = LatestSlot()
    threading.Timer(0.05, slot.put, args=(frame(9),)).start()
    assert slot.take(2.0).unique_id == 9


def test_close_wakes_a_waiter():
    slot = LatestSlot()
    threading.Timer(0.05, slot.close).start()
    assert slot.take(2.0) is None


def ntndarray(
    pixels: np.ndarray, unique_id: int = 1234, stamp=(1700000000, 500_000_000)
):
    value = NTNDArray().wrap(pixels)
    value["uniqueId"] = unique_id
    value["timeStamp.secondsPastEpoch"] = stamp[0]
    value["timeStamp.nanoseconds"] = stamp[1]
    return value


def test_ntndarray_id_stamp_and_copy():
    pixels = np.arange(12, dtype=np.uint16).reshape(3, 4)
    value = ntndarray(pixels)
    raw = frame_from_ntndarray(value)
    assert raw.unique_id == 1234
    assert raw.timestamp == 1700000000.5
    assert raw.data.shape == (3, 4) and raw.data.dtype == np.uint16
    assert np.array_equal(raw.data, pixels)
    assert not np.shares_memory(raw.data, value["value"])


def compressed() -> object:
    """A frame as a codec plugin sends it: 3x4 dimensions over 5 compressed bytes."""
    value = ntndarray(np.arange(12, dtype=np.uint16).reshape(3, 4))
    value["value"] = np.arange(5, dtype=np.uint8)
    value["codec.name"] = "lz4"
    return value


def test_a_compressed_frame_is_refused_by_name():
    with pytest.raises(FrameRefused, match="compressed \\(lz4\\)"):
        frame_from_ntndarray(compressed())


def test_a_payload_that_disagrees_with_its_dimensions_is_refused():
    value = ntndarray(np.arange(12, dtype=np.uint16).reshape(3, 4))
    value["value"] = np.arange(5, dtype=np.uint16)
    with pytest.raises(FrameRefused, match="5 pixels"):
        frame_from_ntndarray(value)


def source() -> tuple[PvaSource, LatestSlot, list]:
    slot = LatestSlot()
    events: list = []
    return (
        PvaSource("t:PVA:OUTPUT", slot, on_status=lambda *e: events.append(e)),
        slot,
        events,
    )


def test_a_refused_frame_does_not_end_the_stream():
    src, slot, events = source()
    src._on_update(compressed())
    assert slot.received == 0 and events[-1][1] is False
    assert "compressed" in events[-1][0]
    src._on_update(ntndarray(np.ones((2, 2), np.uint16), 7))
    assert slot.take(0).unique_id == 7
    assert events[-1] == ("t:PVA:OUTPUT: connected", True)


def test_the_held_frame_again_on_a_reconnect_is_not_a_new_frame():
    src, slot, _ = source()
    held = ntndarray(np.ones((2, 2), np.uint16), 7)
    src._on_update(held)
    src._on_update(Disconnected())
    src._on_update(held)  # the server's current value, sent on reconnect
    assert slot.received == 1
    src._on_update(ntndarray(np.ones((2, 2), np.uint16), 8))
    assert slot.received == 2


def test_a_lost_subscription_ends_the_process():
    lost = threading.Event()
    src = PvaSource("t:PVA:OUTPUT", LatestSlot(), on_lost=lost.set)
    src.WATCH_PERIOD = 0.01
    src._monitor = SimpleNamespace(_S=object())
    watcher = threading.Thread(target=src._watch, daemon=True)
    watcher.start()
    assert not lost.wait(0.1)
    src._monitor._S = None  # what p4p does when its handler raises
    assert lost.wait(2.0)
