"""The frame source: the newest frame of one PVA monitor, and a count of the rest.

The analysis always takes the newest frame. A frame that arrives while an
earlier one still waits replaces it and counts as dropped, so a slow recipe
shows as a rising count rather than as results lagging behind the camera.
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np

from geecs_live_analysis.analysis import RawFrame


class LatestSlot:
    """A one-frame slot: put replaces, take waits; thread-safe."""

    def __init__(self) -> None:
        self._frame: RawFrame | None = None
        self._condition = threading.Condition()
        self._closed = False
        self.received = 0
        self.dropped = 0

    def put(self, frame: RawFrame) -> None:
        """Offer a frame; one still waiting is replaced and counted as dropped."""
        with self._condition:
            self.received += 1
            if self._frame is not None:
                self.dropped += 1
            self._frame = frame
            self._condition.notify_all()

    def take(self, timeout: float | None = None) -> RawFrame | None:
        """The waiting frame, or ``None`` after *timeout* or once closed."""
        with self._condition:
            self._condition.wait_for(
                lambda: self._frame is not None or self._closed, timeout
            )
            frame, self._frame = self._frame, None
            return frame

    def close(self) -> None:
        """Wake every waiter; later takes return what is left, then ``None``."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()


def frame_from_ntndarray(value: object) -> RawFrame:
    """A raw frame from p4p's unwrapped NTNDArray (an ``ntndarray``).

    The array is copied (p4p may reuse the buffer); the id is the
    NTNDArray's ``uniqueId`` (areaDetector's ``UniqueId``), the stamp its
    ``timeStamp``, the driver's frame time.
    """
    data = np.array(value, copy=True)
    raw = getattr(value, "raw", None)
    unique_id = int(raw["uniqueId"]) if raw is not None else 0
    return RawFrame(data, unique_id, float(getattr(value, "timestamp", 0.0)))


class PvaSource:
    """One monitor on the device's raw NTNDArray, feeding a :class:`LatestSlot`."""

    def __init__(
        self,
        pv: str,
        slot: LatestSlot,
        *,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.pv = pv
        self.slot = slot
        self._on_error = on_error
        self._context = None
        self._monitor = None

    def open(self) -> None:
        """Subscribe (p4p is imported here, so the pure modules import without it)."""
        from p4p.client.thread import Context

        self._context = Context("pva")
        self._monitor = self._context.monitor(
            self.pv, self._on_update, notify_disconnect=True
        )

    def _on_update(self, value: object) -> None:
        if isinstance(value, Exception):
            if self._on_error is not None:
                self._on_error(f"{self.pv}: {type(value).__name__} {value}")
            return
        self.slot.put(frame_from_ntndarray(value))

    def close(self) -> None:
        """Release the monitor and the context."""
        if self._monitor is not None:
            self._monitor.close()
        if self._context is not None:
            self._context.close()
