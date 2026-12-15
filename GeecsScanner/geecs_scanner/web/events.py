"""``GET /api/events`` — the Server-Sent-Events stream the page lives on.

One stream, three event types, each a JSON object:

- ``status``   — the manager poll (:class:`~geecs_scanner.service.models.StatusOut`),
  sent every round so the page can show how long ago the manager answered;
- ``progress`` — the latest-run picture from the document stream, sent
  when it changes;
- ``log``      — the run's ``scan.log`` lines (:mod:`geecs_scanner.service.scanlog`),
  one frame per chunk, from the folder the start document names; a new
  run replays its file from the top, and a folder this host cannot read
  is said once (``available: false``);
- ``heartbeat`` — sent every ``HEARTBEAT_S`` while a round waits on the
  manager or the share, so a slow manager never reads as a lost connection;
- ``console``  — one manager console-output line each, carrying
  ``id: <epoch>:<seq>`` so the browser's own reconnect resumes where it
  left off (``Last-Event-ID``); ``?since=<seq>`` is the manual form. A new
  epoch (the scanner restarted) replays from the start and the page clears
  its tail.

SSE, not WebSocket: one direction, plain HTTP, survives every reverse
proxy with one "no buffering" line, and the browser reconnects on its own
— except after a non-200 answer or a connection that died silently, which
the page's ``event-stream.js`` covers by opening a new stream (no
``Last-Event-ID``: the manager's output lines replay, and the page clears its tail).
The generator polls the service (each poll a bounded manager round trip on
the route's own threads, heartbeats while it waits) and sleeps between rounds; a comment line every fifteen
seconds keeps idle connections open.  ``?once=1`` sends one round and
closes — for tests and for ``curl``.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
import time
from collections.abc import AsyncIterator, Callable

import anyio
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from geecs_scanner.service.scanner import ScannerService

#: Seconds between polls of the manager while a page is connected.
POLL_S = 1.0
#: Seconds between keepalive comments on an otherwise quiet stream.
KEEPALIVE_S = 15.0
#: Seconds between ``heartbeat`` frames while a round waits on the manager or
#: the share: the page's watchdog (``event-stream.js``, 15 s) measures the
#: connection, never how slow the manager is.
HEARTBEAT_S = 5.0
#: The events route's own threads for its blocking calls (the manager poll,
#: the scan.log read): a stalled share fills these, never the loop's default
#: executor (the readback and setup-diff routes) or anyio's threadpool (the
#: sync routes, Stop among them). Full, the pages' rounds queue and their
#: manager age goes stale; heartbeats still flow, so no page reconnects.
_EXECUTOR = ThreadPoolExecutor(max_workers=16, thread_name_prefix="geecs-events")
#: How often a round waiting on its call looks at the client and the heartbeat clock.
_WAIT_TICK_S = 0.25

_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",  # nginx: never buffer this response
    "Connection": "keep-alive",
}


def _frame(event: str, payload: object, event_id: str | None = None) -> str:
    head = f"id: {event_id}\n" if event_id else ""
    return f"{head}event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


async def _blocking(
    request: Request, box: list, fn: Callable[..., object], *args: object
) -> AsyncIterator[str]:
    """Run ``fn(*args)`` on a thread; yield a ``heartbeat`` frame every ``HEARTBEAT_S``.

    The result lands in *box* (empty if the client left first). The call
    runs on ``_EXECUTOR`` and is never cancelled: a client that leaves ends
    the wait and the thread finishes on its own. The heartbeats keep a live
    page from reconnecting while it waits, so a stall costs a thread per
    open page plus one per reload or real drop, bounded by ``_EXECUTOR``.
    """
    future = asyncio.get_running_loop().run_in_executor(_EXECUTOR, fn, *args)
    beat = time.monotonic()
    while not future.done():
        if time.monotonic() - beat >= HEARTBEAT_S:
            beat = time.monotonic()
            yield _frame("heartbeat", {"waiting": True})
        if await request.is_disconnected():
            return
        # Wakes the moment the call is done, else after a tick.
        await asyncio.wait({future}, timeout=_WAIT_TICK_S)
    box.append(future.result())


class _LogFollower:
    """One connection's place in the run's ``scan.log``.

    A new run (another folder) replays its file from the top; a folder this
    host cannot read is said once.
    """

    def __init__(self) -> None:
        self.folder: str | None = None
        self.offset = 0
        self.said_missing = False

    async def frames(
        self, request: Request, service: ScannerService, folder: str | None, box: list
    ) -> AsyncIterator[str]:
        """Yield this round's ``log`` frame (if any); *box* gets True once read."""
        if folder and folder != self.folder:
            self.folder, self.offset, self.said_missing = folder, 0, False
        if not self.folder:
            box.append(True)
            return
        got: list = []
        async for beat in _blocking(
            request, got, service.scan_log, self.offset, self.folder
        ):
            yield beat
        if not got:
            return
        box.append(True)
        chunk = got[0]
        if chunk.available:
            self.offset = chunk.offset
            if chunk.lines:
                yield _frame("log", chunk.model_dump())
        elif not self.said_missing:
            self.said_missing = True
            yield _frame("log", chunk.model_dump())


def _resume_from(request: Request, since: int, epoch: str) -> int:
    """Where to resume the event-stream cursor after a browser reconnect.

    ``EventSource`` reconnects by itself and sends ``Last-Event-ID`` — the
    ``<epoch>:<seq>`` the SSE frames carry — so a blip resumes where it
    left off. A different epoch means this process restarted and its ``seq``
    started over: replay from the start (the page clears its tail on the
    epoch change). The ``?since=`` query is the manual form of the same.
    """
    last = request.headers.get("last-event-id", "")
    if last:
        got_epoch, _, seq = last.rpartition(":")
        if got_epoch == epoch and seq.isdigit():
            return int(seq)
        return 0
    return since


def register(router: APIRouter, service: ScannerService) -> None:  # noqa: C901
    """Attach the events route to *router*."""

    @router.get("/api/events")
    async def events(  # noqa: C901
        request: Request, since: int = 0, once: int = 0
    ) -> StreamingResponse:
        """Status, progress and console lines as Server-Sent Events."""

        async def gen() -> AsyncIterator[str]:  # noqa: C901
            last_progress: str | None = None
            last_optimization: str | None = None
            epoch = service.streams.epoch
            cursor = _resume_from(request, since, epoch)
            log = _LogFollower()
            last_sent = time.monotonic()
            while True:
                # Every round, changed or not: the page shows how long ago the
                # manager last answered, and a quiet manager must read as
                # "answered, unchanged", never as "unheard-from".
                got: list = []
                async for frame in _blocking(request, got, service.status):
                    yield frame
                if not got:
                    return
                last_sent = time.monotonic()
                yield _frame("status", got[0].model_dump())
                progress = service.progress()
                p = progress.model_dump_json()
                if p != last_progress:
                    last_progress = p
                    last_sent = time.monotonic()
                    yield _frame("progress", progress.model_dump())
                optimization = service.optimization()
                encoded = optimization.model_dump_json()
                if encoded != last_optimization:
                    last_optimization = encoded
                    yield _frame("optimization", optimization.model_dump())
                read: list = []
                async for frame in log.frames(
                    request, service, progress.scan_folder, read
                ):
                    last_sent = time.monotonic()
                    yield frame
                if not read:
                    return
                for line in service.console_since(cursor):
                    cursor = line.seq
                    last_sent = time.monotonic()
                    payload = line.model_dump()
                    payload["epoch"] = epoch
                    yield _frame("console", payload, f"{epoch}:{line.seq}")
                if once:
                    return
                if time.monotonic() - last_sent > KEEPALIVE_S:
                    last_sent = time.monotonic()
                    yield ": keepalive\n\n"
                if await request.is_disconnected():
                    return
                await anyio.sleep(POLL_S)

        return StreamingResponse(
            gen(), media_type="text/event-stream", headers=_HEADERS
        )
