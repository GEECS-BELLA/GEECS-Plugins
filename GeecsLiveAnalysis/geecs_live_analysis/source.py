"""The frame source: the newest frame of one PVA monitor, and a count of the rest.

The analysis always takes the newest frame. A frame that arrives while an
earlier one still waits replaces it and counts as dropped, so a slow recipe
shows as a rising count rather than as results lagging behind the camera.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

import numpy as np

from geecs_live_analysis.analysis import RawFrame

log = logging.getLogger(__name__)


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


class FrameRefused(ValueError):
    """An NTNDArray this host does not analyse (compressed, or inconsistent)."""


def frame_from_ntndarray(value: object) -> RawFrame:
    """A raw frame from one NTNDArray structure, as p4p delivers it with ``nt=False``.

    Decoded here rather than by p4p's automatic unwrap: p4p unwraps before
    calling the callback, and an unwrap that raises closes the subscription
    for good. A compressed array (a codec plugin upstream: ``codec.name``
    set) is refused by name, and a payload whose length disagrees with
    ``dimension[]`` is refused, so a bad frame is one refused frame.

    The array is copied (p4p may reuse the buffer); the id is the
    NTNDArray's ``uniqueId`` (areaDetector's ``UniqueId``), the stamp its
    ``timeStamp``, the driver's frame time. Its numeric ``attribute``
    entries are kept by name (a scope's time axis and channel states are
    there); a text one is left out.
    """
    codec = value["codec.name"]
    if codec:
        raise FrameRefused(
            f"compressed ({codec}): the stream must be the driver's raw array"
        )
    payload = value["value"]
    pixels = np.zeros(0, np.uint8) if payload is None else np.asarray(payload)
    shape = [int(dim["size"]) for dim in value["dimension"]][::-1]
    if not shape or int(np.prod(shape)) != pixels.size:
        raise FrameRefused(f"{pixels.size} pixels under dimensions {shape[::-1]}")
    data = np.array(pixels.reshape(shape), copy=True)
    stamp = value["timeStamp"]
    return RawFrame(
        data,
        int(value["uniqueId"]),
        float(stamp["secondsPastEpoch"]) + float(stamp["nanoseconds"]) * 1e-9,
        _numeric_attributes(value["attribute"]),
    )


def _numeric_attributes(entries: object) -> dict[str, float]:
    """The NTNDArray's numeric attributes by name; text and unset values left out."""
    found: dict[str, float] = {}
    for entry in entries or ():
        item = entry["value"]
        if isinstance(item, (bool, int, float, np.number)):
            found[str(entry["name"])] = float(item)
    return found


class PvaSource:
    """One monitor on the device's raw NTNDArray, feeding a :class:`LatestSlot`.

    A frame equal to the last one put (same ``uniqueId`` and stamp) is not
    a new frame: a PVA monitor delivers the server's held value again on
    every reconnect, and a loop must not see one frame twice.
    """

    #: Seconds between the watchdog's looks at the subscription.
    WATCH_PERIOD = 2.0

    def __init__(
        self,
        pv: str,
        slot: LatestSlot,
        *,
        on_status: Callable[[str, bool], None] | None = None,
        on_lost: Callable[[], None] | None = None,
    ) -> None:
        self.pv = pv
        self.slot = slot
        self._on_status = on_status
        self._on_lost = on_lost
        self._connected = False
        self._last: tuple[int, float] | None = None
        self._context = None
        self._monitor = None
        self._closed = threading.Event()

    def open(self) -> None:
        """Subscribe, and watch the subscription (p4p is imported here, so the pure modules import without it)."""
        from p4p.client.thread import Context

        self._context = Context("pva", nt=False)
        self._monitor = self._context.monitor(
            self.pv, self._on_update, notify_disconnect=True
        )
        threading.Thread(
            target=self._watch, name="stream-watchdog", daemon=True
        ).start()

    def _on_update(self, value: object) -> None:
        """p4p's callback. It must never raise: p4p closes a subscription for good when it does.

        p4p reports a disconnect (always once, before the first value) but no
        reconnect: values simply resume, so the first value after an
        exception is the reconnect.
        """
        try:
            if isinstance(value, Exception):
                self._connected = False
                self._status(f"{self.pv}: {type(value).__name__} {value}", False)
                return
            frame = frame_from_ntndarray(value)
            if not self._connected:
                self._connected = True
                self._status(f"{self.pv}: connected", True)
            key = (frame.unique_id, frame.timestamp)
            if key == self._last:
                return  # the held frame again, on a reconnect
            self._last = key
            self.slot.put(frame)
        except Exception as exc:
            # The next good frame shows "connected" again, not this message.
            self._connected = False
            log.exception("frame from %s refused", self.pv)
            self._status(f"{self.pv}: frame refused: {type(exc).__name__} {exc}", False)

    def subscribed(self) -> bool:
        """Whether p4p still holds the subscription (it drops one for good on an error it cannot hand to the callback)."""
        return (
            self._monitor is not None and getattr(self._monitor, "_S", None) is not None
        )

    def _watch(self) -> None:
        while not self._closed.wait(self.WATCH_PERIOD):
            if not self.subscribed():
                log.error("the subscription to %s is gone", self.pv)
                self._status(f"{self.pv}: subscription lost", False)
                if self._on_lost is not None:
                    self._on_lost()
                return

    def _status(self, message: str, connected: bool) -> None:
        if self._on_status is None:
            return
        try:
            self._on_status(message, connected)
        except Exception:
            log.exception("stream status not shown")

    def close(self) -> None:
        """Stop watching; release the monitor and the context."""
        self._closed.set()
        if self._monitor is not None:
            self._monitor.close()
        if self._context is not None:
            self._context.close()
