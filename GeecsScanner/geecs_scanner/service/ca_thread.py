"""The one persistent CA loop for the service's blocking code (the routes on the threadpool).

aioca keeps its channels per loop, so there is one loop for the process,
never a per-call ``asyncio.run`` (which would open and tear down every
channel each time). The app's own loop is separate: only the readback
route, the service's one async path, uses it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Coroutine, Sequence
from concurrent.futures import CancelledError
from typing import Any, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: One CA budget for every metadata read of a request, all axes at once.
META_TIMEOUT_S = 1.0


class CaThread:
    """A persistent asyncio loop on a daemon thread, for a blocking caller's CA work."""

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()

    def _ensure(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                threading.Thread(
                    target=loop.run_forever, name="scanner-ca", daemon=True
                ).start()
                self._loop = loop
            return self._loop

    def run(self, coro: Coroutine[Any, Any, T], timeout: float) -> T:
        """Run *coro* on the loop and wait for it; past *timeout* seconds it is cancelled and ``TimeoutError`` raised."""
        future = asyncio.run_coroutine_threadsafe(coro, self._ensure())
        try:
            return future.result(timeout)
        except TimeoutError:
            future.cancel()
            raise

    def read_ctrl(self, pvs: Sequence[str]) -> list[Any]:
        """Each PV's value with its control metadata (``FORMAT_CTRL``), or ``None``.

        Fail-open: a PV that does not answer, and a read that fails as a
        whole, are ``None``.
        """
        names = list(pvs)
        try:
            from aioca import FORMAT_CTRL, caget
        except ImportError as exc:  # the ca extra missing: no units, no limits
            logger.warning("native settables: no CA reads: %s", exc)
            return [None] * len(names)

        async def read_all() -> list[Any]:
            results = await caget(
                names, format=FORMAT_CTRL, timeout=META_TIMEOUT_S, throw=False
            )
            return [r if getattr(r, "ok", False) else None for r in results]

        try:
            return self.run(read_all(), META_TIMEOUT_S + 1.0)
        except (TimeoutError, CancelledError, OSError, RuntimeError) as exc:
            logger.warning("native settables: CA read failed: %r", exc)
            return [None] * len(names)


#: The process's one instance.
CA_THREAD = CaThread()
