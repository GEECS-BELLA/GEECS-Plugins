"""The newest-frame slot and the NTNDArray unpacking."""

from __future__ import annotations

import threading

import numpy as np
from p4p.nt import NTNDArray

from geecs_live_analysis.analysis import RawFrame
from geecs_live_analysis.source import LatestSlot, frame_from_ntndarray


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


def test_ntndarray_id_stamp_and_copy():
    nt = NTNDArray()
    pixels = np.arange(12, dtype=np.uint16).reshape(3, 4)
    value = nt.wrap(pixels)
    value["uniqueId"] = 1234
    value["timeStamp.secondsPastEpoch"] = 1700000000
    value["timeStamp.nanoseconds"] = 500_000_000
    unwrapped = nt.unwrap(value)
    raw = frame_from_ntndarray(unwrapped)
    assert raw.unique_id == 1234
    assert raw.timestamp == 1700000000.5
    assert raw.data.shape == (3, 4) and raw.data.dtype == np.uint16
    assert np.array_equal(raw.data, pixels)
    assert not np.shares_memory(raw.data, unwrapped)
