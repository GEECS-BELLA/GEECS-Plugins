"""What must never stop the IOC quietly: long text, a dying worker, a bad callback."""

from __future__ import annotations

import numpy as np
import pytest

from geecs_live_analysis.__main__ import _work
from geecs_live_analysis.analysis import RawFrame
from geecs_live_analysis.ioc import TEXT, fit_text
from geecs_live_analysis.source import LatestSlot, PvaSource


def test_fit_text_counts_bytes_not_characters():
    """An en-dash is three bytes: 255 characters of them would overflow the record."""
    text = "ValueError: edges – " + "–" * 300
    fitted = fit_text(text)
    assert len(fitted.encode("utf-8")) + 1 <= TEXT
    assert text.startswith(fitted)
    assert fit_text("short") == "short"


class _Analyzer:
    def analyze(self, frame):
        return type("R", (), {"error": "", "unique_id": frame.unique_id})()


class _Records:
    def post(self, result):
        raise AssertionError("Value too long for waveform")


def test_a_worker_failure_is_fatal_not_silent():
    slot = LatestSlot()
    slot.put(RawFrame(np.zeros((2, 2)), 1, 0.0))
    died = []
    _work(_Analyzer(), slot, _Records(), on_fatal=lambda: died.append(True))
    assert died == [True]


class _NoId(np.ndarray):
    """An unwrapped value whose raw Value lacks ``uniqueId``."""

    def __new__(cls):
        obj = np.zeros((2, 2)).view(cls)
        obj.raw = {}
        return obj


def test_the_monitor_callback_never_raises_and_reports_reconnects():
    statuses: list[str] = []
    slot = LatestSlot()
    source = PvaSource("t:img", slot, on_status=statuses.append)
    source._on_update(RuntimeError("Disconnected"))  # p4p's first event
    source._on_update(_NoId())  # no uniqueId: refused, never raised
    assert statuses[0].endswith("RuntimeError Disconnected")
    assert "frame refused" in statuses[-1]

    from p4p.nt import NTNDArray

    nt = NTNDArray()
    source._on_update(nt.unwrap(nt.wrap(np.ones((2, 2), np.uint16))))
    assert statuses[-1].endswith(": connected")  # a refusal does not stick
    assert slot.take(0) is not None


def test_a_failing_status_callback_does_not_end_the_stream():
    def broken(message: str) -> None:
        raise UnicodeError(message)

    slot = LatestSlot()
    source = PvaSource("t:img", slot, on_status=broken)
    source._on_update(RuntimeError("Disconnected"))
    from p4p.nt import NTNDArray

    nt = NTNDArray()
    source._on_update(nt.unwrap(nt.wrap(np.ones((2, 2), np.uint16))))
    assert slot.take(0) is not None


@pytest.mark.parametrize("text", ["", "ascii only", "é" * 400])
def test_fit_text_is_a_prefix(text):
    assert text.startswith(fit_text(text))
