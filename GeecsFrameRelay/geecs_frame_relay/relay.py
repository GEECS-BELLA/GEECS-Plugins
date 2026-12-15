"""The relay: watched cameras' frames, by form, to viewers on the lab network.

One process per camera host. It subscribes to a camera's local
``PVA:OUTPUT`` only while at least one stream is open on it, keeps only the
newest frame, renders each form at most once per period for all its
viewers, and enforces the camera's stream cap, rate cap and forms (#1592,
rules 2, 4, 5, 6, 8). ``FRAME_CONTRACT.md`` is what it serves.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import resource
import sys
import time
import uuid
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from collections.abc import Awaitable, Callable
from typing import Any

from aiohttp import web

from geecs_frame_relay.budget import budget
from geecs_frame_relay.contract import (
    BIN_MODES,
    DTYPE,
    HEADERS,
    MAX_RATE_HZ,
    VERSION,
)
from geecs_frame_relay.frames import (
    MAX_MEAN_BIN,
    Encoded,
    Form,
    Source,
    render,
    source_from_value,
)
from geecs_frame_relay.settings import Camera as CameraSettings
from geecs_frame_relay.settings import Settings, Writer

#: A stream may take its next frame this fraction of its own period after
#: its last: polls jitter, and a frame missed by a hair would wait a whole
#: period. The slack applies to the stream's requested rate only, never to
#: the ceiling (:func:`interval`).
RATE_SLACK = 0.95

#: The guard's get: the geometry and the frame counter, never the pixels.
GUARD_REQUEST = "field(dimension,uncompressedSize,uniqueId,timeStamp)"
#: A writer measured this much above its acquisition_hz is beyond its reservation.
RATE_TOLERANCE = 0.1

log = logging.getLogger("geecs_frame_relay")

_VIEWER = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class Refused(Exception):
    """A stream cap is full."""

    def __init__(self, body: dict[str, Any]) -> None:
        super().__init__(body["refused"])
        self.body = body


def interval(rate: float) -> float:
    """The least time between two deliveries on a stream granted ``rate``.

    The slack shortens the stream's own period, and the result is never
    below one period of the ceiling, whatever the form.
    """
    return max(RATE_SLACK / rate, 1.0 / MAX_RATE_HZ)


def accepted_encodings(header: str | None) -> tuple[bool, bool]:
    """Whether a viewer accepts gzip and identity, by RFC 9110's ``Accept-Encoding``.

    A coding is accepted when it is named with a q-value above 0, or, when
    not named, when ``*`` is (q above 0). Identity is accepted unless it, or
    an unnamed-identity ``*``, carries ``q=0``. No header: identity only (the
    relay's choice; RFC 9110 lets it send no coding).
    """
    if header is None:
        return False, True
    q: dict[str, float] = {}
    for part in header.split(","):
        name, *params = (p.strip() for p in part.split(";"))
        if not name:
            continue
        weight = 1.0
        for param in params:
            key, _, val = param.partition("=")
            if key.strip().lower() == "q":
                try:
                    weight = float(val)
                except ValueError:
                    weight = 0.0
        q[name.lower()] = weight
    star = q.get("*")
    gzip_q = q.get("gzip", q.get("x-gzip", star if star is not None else 0.0))
    identity_q = q.get("identity", star if star is not None else 1.0)
    return gzip_q > 0, identity_q > 0


@dataclass
class Stream:
    """One viewer receiving one form of one camera.

    ``pending`` numbers the stream's requests: only the newest may deliver,
    and a release, a reap or a form change advances it (:meth:`supersede`),
    so an older request still rendering gets no frame. ``void`` is resolved
    when the newest request is superseded, so a request still waiting for a
    render leaves the queue at once, holding nothing.
    """

    viewer: str
    who: str
    address: str
    form: Form
    opened: float
    touched: float
    last_sent: float = float("-inf")
    pending: int = 0
    void: asyncio.Future | None = None

    def supersede(self) -> None:
        """Void the newest request: it delivers nothing and stops waiting."""
        self.pending += 1
        if self.void is not None and not self.void.done():
            self.void.set_result(None)
        self.void = None

    def ticket(self) -> tuple[int, asyncio.Future]:
        """A new request: supersede the last, and number this one."""
        self.supersede()
        self.void = asyncio.get_running_loop().create_future()
        return self.pending, self.void


@dataclass
class Output:
    """One form's newest encoded frame, shared by its viewers."""

    encoded: Encoded | None = None
    token: str | None = None
    key: tuple | None = None
    error: str | None = None  # why the last render failed, until one succeeds
    epoch: int = -1  # the camera's epoch the frame was rendered in
    ratio: float | None = None  # gzip bytes / raw bytes of the last render
    next_render: float = 0.0
    # Resolved when the render of this form in progress ends; None when idle.
    rendering: asyncio.Future | None = None
    # The voids of the requests waiting on this form, the renderer's included.
    interest: set[asyncio.Future] = field(default_factory=set)
    # Resolved once every request in ``interest`` is void: the queued render
    # is the form's, and leaves the encoder queue only when no one wants it.
    unwanted: asyncio.Future | None = None

    def check(self, _: object = None) -> None:
        """Resolve ``unwanted`` when no request still wants this render."""
        u = self.unwanted
        if u is not None and not u.done() and all(v.done() for v in self.interest):
            u.set_result(None)


async def _first(*futures: asyncio.Future) -> None:
    """Wait until any of ``futures`` is done; cancels none of them."""
    await asyncio.wait(futures, return_when=asyncio.FIRST_COMPLETED)


class Encoders:
    """The host's encoder slots, whose queue a superseded request leaves.

    A request waits for a slot with its stream's ``void``; once voided it
    leaves the queue before taking a slot. A slot is released when the
    encoding thread ends, not when its request does, so ``busy`` counts the
    thread work really executing.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.free = n
        self.waiting: deque[asyncio.Future] = deque()

    @property
    def busy(self) -> int:
        """Slots taken by work executing now."""
        return self.n - self.free

    async def acquire(self, void: asyncio.Future) -> bool:
        """Take a slot, or False when ``void`` resolves first (no slot taken)."""
        if void.done():
            return False
        if self.free > 0 and not self.waiting:
            self.free -= 1
            return True
        grant = asyncio.get_running_loop().create_future()
        self.waiting.append(grant)
        try:
            await _first(grant, void)
        except asyncio.CancelledError:
            if grant.done() and not grant.cancelled():
                self.release()  # granted, then cancelled before it was used
            raise
        finally:
            if not grant.done():
                self.waiting.remove(grant)
                grant.cancel()
        if void.done():  # voided, granted or not
            if not grant.cancelled():
                self.release()
            return False
        return True

    def release(self) -> None:
        """Give a slot back, to the queue's first live waiter if any."""
        self.free += 1
        while self.free > 0 and self.waiting:
            grant = self.waiting.popleft()
            if not grant.done():
                self.free -= 1
                grant.set_result(None)


class Camera:
    """One camera: its monitor (while watched), newest value and outputs."""

    def __init__(self, name: str, settings: CameraSettings) -> None:
        self.name = name
        self.settings = settings
        self.period = 1.0 / settings.max_display_hz
        self.streams: dict[str, Stream] = {}
        self.outputs: dict[Form, Output] = {}
        self.monitor: Any = None
        self.value: Any = None
        self.status = "waiting for the camera"
        # The data epoch: advanced on subscribe, stop and disconnect. A frame
        # rendered in an older epoch is never served.
        self.epoch = 0
        self._subscription = 0  # which monitor's callbacks are current
        self.renders = 0
        self.updates = 0
        # The newest value's owned copy, shared by every form's render.
        self.source: tuple[tuple, Source] | None = None

    # -- the monitor ---------------------------------------------------
    def start(self, context: Any) -> None:
        """Subscribe, once, while any stream is open."""
        if self.monitor is not None:
            return
        self.epoch += 1
        self._subscription += 1
        subscription = self._subscription

        async def updated(value: Any) -> None:
            if subscription != self._subscription:
                return  # a late callback of a closed subscription
            if isinstance(value, Exception):
                self.epoch += 1  # a render in flight now commits nothing
                self.value = self.source = None
                self.outputs.clear()  # never serve a frame from before it
                self.status = f"camera disconnected ({type(value).__name__})"
                if type(value).__name__ == "Finished":
                    self.monitor = None
                return
            self.value = value  # the owning p4p Value: newest only
            self.updates += 1
            self.status = "live"

        self.monitor = context.monitor(
            self.settings.pv, updated, notify_disconnect=True
        )

    def stop(self) -> None:
        """Drop the monitor and everything held."""
        self.epoch += 1
        self._subscription += 1
        if self.monitor is not None:
            with suppress(Exception):
                self.monitor.close()
        self.monitor = self.value = self.source = None
        self.outputs.clear()
        self.status = "not watched"

    # -- frames ----------------------------------------------------------
    async def frame(
        self, form: Form, encoders: Encoders, void: asyncio.Future
    ) -> Output:
        """The form's newest frame, rendered at most once per period.

        One render of a form at a time, for all its viewers. A request waits
        holding no camera value, and leaves at once when ``void`` resolves
        (its stream superseded it). The queued render is the form's: it keeps
        its place in the encoder queue while any request on the form still
        wants it, and leaves before taking a slot when none does. The value
        encoded is the newest when its slot is taken. (A render orphaned by a
        disconnect or a release finishes on its old ``Output`` and commits
        nothing: its epoch or its form is gone.)
        """
        out = self.outputs.setdefault(form, Output())
        out.interest.add(void)
        void.add_done_callback(out.check)
        try:
            while out.rendering is not None and not void.done():
                await _first(out.rendering, void)  # another request renders it
            if void.done() or not self._due(out):
                return out
            return await self._render(out, form, encoders)
        finally:
            out.interest.discard(void)
            out.check()

    async def _render(self, out: Output, form: Form, encoders: Encoders) -> Output:
        """Queue, then encode the newest value into ``out`` (see :meth:`frame`)."""
        loop = asyncio.get_running_loop()
        rendering = out.rendering = loop.create_future()
        unwanted = out.unwanted = loop.create_future()
        out.check()
        try:
            if not await encoders.acquire(unwanted):
                return out
            work: asyncio.Future | None = None
            try:
                now, value, epoch = time.monotonic(), self.value, self.epoch
                if value is None:
                    return out
                key = _key(value)
                if key == out.key:
                    return out
                work = asyncio.ensure_future(self.encode(value, key, form))
                del value  # the thread holds it while it runs, nothing after
                # The slot is the thread's until it ends, whatever this request does.
                work.add_done_callback(lambda done: _finished(done, encoders))
                encoded = await asyncio.shield(work)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                if epoch == self.epoch:
                    self.status = out.error = str(exc)
                    out.encoded = out.token = out.key = None
                    out.next_render = now + self.period
                return out
            finally:
                if work is None:
                    encoders.release()
            if epoch == self.epoch:
                out.encoded, out.key, out.error = encoded, key, None
                out.epoch = epoch
                out.ratio = len(encoded.packed) / max(1, len(encoded.raw))
                out.token = uuid.uuid4().hex[:16]
                out.next_render = now + self.period
                self.renders += 1
            return out
        finally:
            out.rendering = out.unwanted = None
            rendering.set_result(None)

    def _due(self, out: Output) -> bool:
        """Whether a render of ``out`` may start: a newer frame, past its period."""
        if self.value is None or time.monotonic() < out.next_render:
            return False
        try:
            return _key(self.value) != out.key
        except (ValueError, TypeError, KeyError, OverflowError):
            return True  # the render reports it

    async def encode(self, value: Any, key: tuple, form: Form) -> Encoded:
        """Render off the event loop (the tests pause here)."""
        return await asyncio.to_thread(_render_value, value, key, form, self)


def _finished(work: asyncio.Future, encoders: Encoders) -> None:
    """An encode ended: its slot is free, and its outcome read if no one will."""
    encoders.release()
    if not work.cancelled():
        work.exception()  # read here: its request may have been cancelled


def _key(value: Any) -> tuple:
    """A frame's identity: its uniqueId and its stamp."""
    return (
        int(value["uniqueId"]),
        int(value["timeStamp.secondsPastEpoch"]),
        int(value["timeStamp.nanoseconds"]),
    )


#: A guard tick's sight of a writer: uniqueId, the frame's stamp, wall time.
Seen = tuple[int, float, float]


def _rate(delta: int, now: Seen, previous: Seen) -> tuple[float | None, str]:
    """A writer's rate between two ticks, and its source (``stamps`` or ``wall``).

    From the frames' stamps the measure is exact: Δ uniqueId / Δ stamp. When
    the stamps are unset (0) or do not move, from the wall time between the
    guard's gets, less one frame of slack for where the two ticks fell in the
    train: (Δ − 1) / Δ wall, and none under two frames.
    """
    dt = now[1] - previous[1]
    if now[1] > 0 and previous[1] > 0 and dt > 0:
        return delta / dt, "stamps"
    dwall = now[2] - previous[2]
    if delta < 2 or dwall <= 0:
        return None, "wall"
    return (delta - 1) / dwall, "wall"


def _verdict(
    name: str,
    w: Writer,
    sizes: list[int],
    nbytes: int,
    now: Seen,
    previous: Seen | None,
) -> tuple[str | None, str | None]:
    """Why a writer holds the relay at this tick, or None; and the rate's source.

    ``now`` and ``previous`` are this tick's and the last tick's sight of the
    writer (see ``Relay.guard``).
    """
    if previous is None or now[0] < previous[0]:
        return None, None  # a first tick, or a counter that went back (a restart)
    delta = now[0] - previous[0]
    if delta == 0:
        return None, None  # stopped: its last frame writes nothing
    if not w.within(sizes, nbytes):
        return (
            f"relay on hold (rule 7): writer {name} wrote a "
            f"{'x'.join(map(str, sizes))} frame of {nbytes} bytes since the last "
            f"check, beyond its reservation of {w.max_width}x{w.max_height}, "
            f"{w.channels} channel(s) at {w.bytes_per_pixel} bytes"
        ), None
    rate, source = _rate(delta, now, previous)
    if rate is not None and rate > w.acquisition_hz * (1 + RATE_TOLERANCE):
        return (
            f"relay on hold (rule 7): writer {name} is writing at {rate:.1f} Hz "
            f"(from its {source}), above its reserved acquisition_hz "
            f"{w.acquisition_hz:g} Hz"
        ), source
    return None, source


def _region(cam: Camera, q: dict[str, str]) -> Form:
    """A full-resolution region within the sensor, or 400."""
    s = cam.settings
    try:
        x, y, w, h = (int(v) for v in q["region"].split(","))
    except (KeyError, ValueError):
        raise web.HTTPBadRequest(text="region must be x,y,w,h") from None
    if w < 1 or h < 1 or x < 0 or y < 0 or x >= s.width or y >= s.height:
        raise web.HTTPBadRequest(text="region outside the sensor")
    # Clipped to the sensor, so equivalent regions share one rendered form.
    return Form("region", region=(x, y, min(w, s.width - x), min(h, s.height - y)))


def _overview(cam: Camera, q: dict[str, str], clamped: list[str]) -> Form:
    """A binned overview, its bin clamped to the camera's minimum and the frame.

    The largest bin here is the settings' longer side, and for a mean
    :data:`~geecs_frame_relay.frames.MAX_MEAN_BIN`; either clamp is said. A
    real frame smaller than its settings is clamped again, to its own side,
    at delivery (:func:`_served_bin`).
    """
    s = cam.settings
    mode = q.get("bin_mode", s.bin_mode)
    if mode not in BIN_MODES:
        raise web.HTTPBadRequest(text="bin_mode must be peak or mean")
    try:
        step = int(q.get("bin", s.min_bin))
    except ValueError:
        raise web.HTTPBadRequest(text="bin must be an integer") from None
    upper = max(s.width, s.height)
    if mode == "mean":
        upper = min(upper, MAX_MEAN_BIN)
    if s.min_bin > upper:
        raise web.HTTPBadRequest(
            text=f"{cam.name}'s min_bin {s.min_bin} is above the largest "
            f"{mode} bin {upper}: ask for another bin_mode"
        )
    if step < s.min_bin or step > upper:
        step = min(max(step, s.min_bin), upper)
        clamped.append("bin")
    return Form("overview", bin=step, bin_mode=mode if step > 1 else "none")


def _served_bin(form: Form, enc: Encoded, clamped: list[str]) -> Form:
    """The overview as served: a bin above the rendered frame's longer side is that.

    A bin past the frame's side bins the same single cell, so the pixels are
    the same; the headers say the bin that the frame allowed, and the clamp.
    """
    side = max(enc.sensor)
    if form.form != "overview" or form.bin <= side:
        return form
    if "bin" not in clamped:
        clamped.append("bin")
    return replace(form, bin=side, bin_mode=form.bin_mode if side > 1 else "none")


def _render_value(value: Any, key: tuple, form: Form, cam: Camera) -> Encoded:
    cached = cam.source
    if cached is not None and cached[0] == key:
        src = cached[1]
    else:
        src = source_from_value(value)
        cam.source = (key, src)
    h, w = src.pixels.shape
    if w > cam.settings.width or h > cam.settings.height:
        raise ValueError(
            f"frame {w}x{h} is larger than the settings' "
            f"{cam.settings.width}x{cam.settings.height}: settings do not fit (rule 7)"
        )
    if src.pixels.itemsize > cam.settings.bytes_per_pixel:
        raise ValueError(
            f"{src.pixels.dtype} pixels are wider than the writer's "
            f"{cam.settings.bytes_per_pixel} bytes per pixel: settings do not fit "
            "(rule 7)"
        )
    return render(src, form)


def _frame_headers(
    cam: Camera,
    enc: Encoded,
    form: Form,
    rate: float,
    clamped: list[str],
    encoding: str,
    token: str,
) -> dict[str, str]:
    """A frame's headers, as FRAME_CONTRACT.md lists them."""
    out = {
        "X-Frame-Contract": VERSION,
        "X-Frame-Source": cam.name,
        "X-Frame-Number": str(enc.number),
        "X-Frame-Timestamp": f"{enc.timestamp:.6f}",
        "X-Frame-Age": f"{time.time() - enc.timestamp:.3f}",
        "X-Frame-Form": form.form,
        "X-Frame-Width": str(enc.width),
        "X-Frame-Height": str(enc.height),
        "X-Frame-Dtype": DTYPE,
        "X-Frame-Full-Scale": str(cam.settings.full_scale),
        "X-Frame-Sensor": f"{enc.sensor[0]},{enc.sensor[1]}",
        "X-Frame-Origin": f"{enc.origin[0]},{enc.origin[1]}",
        "X-Frame-Bin": str(form.bin),
        "X-Frame-Bin-Mode": form.bin_mode,
        "X-Frame-Rate": f"{rate:g}",
        "X-Frame-Encoding": encoding,
        "X-Frame-Token": token,
        "X-Frame-Streams": f"{len(cam.streams)}/{cam.settings.stream_cap}",
    }
    if clamped:
        out["X-Frame-Clamped"] = ",".join(clamped)
    return out


class Relay:
    """The host's cameras, their streams and the HTTP routes."""

    def __init__(
        self,
        settings: Settings,
        context_factory: Any = None,
        link_mbps: float | None = None,
    ) -> None:
        self.settings = settings
        self.cameras = {n: Camera(n, c) for n, c in settings.cameras.items()}
        self.encoders = Encoders(settings.relay.encoder_slots)
        self._context_factory = context_factory or _pva_context
        self.context: Any = None
        self.started = time.time()
        self.sent_bytes = 0
        self.sent_frames = 0
        self.refusals = 0
        self.transfers = 0  # bodies being written now
        self.transfers_high = 0
        self.aborted = 0  # writes past the deadline or lost to the client
        # The guard (rule 7): writers whose frame exceeds their reservation
        # hold the whole relay; unreachable writers write nothing, and are shown.
        self.holds: dict[str, str] = {}
        self.unreachable: dict[str, str] = {}
        self.seen: dict[str, Seen] = {}
        self.rate_source: dict[str, str] = {}  # stamps or wall, once measured
        self.wall_logged: set[str] = set()  # writers whose wall fallback is logged
        self.budget = budget(settings, link_mbps)

    # -- streams -----------------------------------------------------------
    def held(self) -> int:
        """Streams open on the whole host."""
        return sum(len(c.streams) for c in self.cameras.values())

    def _holders(self, streams: list[Stream], now: float) -> list[dict[str, Any]]:
        return [
            {
                "who": s.who,
                "address": s.address,
                "form": s.form.form,
                "since": round(now - s.opened, 1),
            }
            for s in streams
        ]

    def open(
        self, cam: Camera, viewer: str, who: str, address: str, form: Form
    ) -> Stream:
        """The viewer's stream on ``cam``, opened if the caps allow."""
        now = time.monotonic()
        stream = cam.streams.get(viewer)
        if stream is not None:
            stream.touched = now
            if stream.form != form:
                stream.supersede()  # the old form's delivery is replaced
                old, stream.form = stream.form, form
                if all(s.form != old for s in cam.streams.values()):
                    cam.outputs.pop(old, None)  # forms held = forms watched
            return stream
        release = self.settings.relay.release_after_s
        if len(cam.streams) >= cam.settings.stream_cap:
            oldest = min(s.touched for s in cam.streams.values())
            raise Refused(
                {
                    "refused": "camera stream cap",
                    "camera": cam.name,
                    "cap": cam.settings.stream_cap,
                    "holders": self._holders(list(cam.streams.values()), now),
                    "retry_after_s": round(max(0.0, oldest + release - now), 1),
                }
            )
        host_cap = self.settings.relay.host_stream_cap
        if host_cap is not None and self.held() >= host_cap:
            every = [s for c in self.cameras.values() for s in c.streams.values()]
            oldest = min(s.touched for s in every)
            raise Refused(
                {
                    "refused": "host stream cap",
                    "camera": cam.name,
                    "cap": host_cap,
                    "holders": self._holders(every, now),
                    "retry_after_s": round(max(0.0, oldest + release - now), 1),
                }
            )
        stream = Stream(viewer, who, address, form, opened=now, touched=now)
        cam.streams[viewer] = stream
        cam.start(self.context)
        return stream

    def reap(self, now: float) -> None:
        """Release idle streams, and a camera's monitor with its last stream."""
        release = self.settings.relay.release_after_s
        for cam in self.cameras.values():
            for viewer, s in list(cam.streams.items()):
                if now - s.touched > release:
                    s.supersede()  # an outstanding delivery is void
                    del cam.streams[viewer]
            live = {s.form for s in cam.streams.values()}
            for form in list(cam.outputs):
                if form not in live:
                    del cam.outputs[form]
            if not cam.streams and cam.monitor is not None:
                cam.stop()

    def release(self, viewer: str) -> int:
        """Release every stream of ``viewer`` now."""
        n = 0
        for cam in self.cameras.values():
            stream = cam.streams.pop(viewer, None)
            if stream is not None:
                stream.supersede()  # an outstanding delivery is void
                n += 1
        self.reap(time.monotonic())
        return n

    # -- the guard ---------------------------------------------------------
    async def guard(self) -> None:
        """Check every writer against its reservation, once, concurrently (rule 7).

        A cheap get of the geometry and ``uniqueId`` only; one tick takes at
        most one timeout however many writers are down. A writer holds the
        whole relay while it writes new frames beyond its reservation (its
        ``uniqueId`` moved since the last tick), or faster than its
        ``acquisition_hz`` by more than ``RATE_TOLERANCE``. A stopped writer
        writes nothing, whatever its last frame, and an unreachable writer
        writes nothing we can see: neither is a hold. A source nothing saves
        (``saved: false``) has no reservation to exceed: it is read for
        ``/status`` (reachable or not) and never holds.
        """
        await asyncio.gather(
            *(self._guard_one(n, w) for n, w in self.settings.writers.items())
        )

    async def _guard_one(self, name: str, w: Writer) -> None:
        timeout = min(5.0, self.settings.relay.guard_period_s)
        try:
            value = await asyncio.wait_for(
                self.context.get(w.pv, request=GUARD_REQUEST), timeout
            )
            sizes = [int(d["size"]) for d in value["dimension"]]
            nbytes = int(value["uncompressedSize"])
            uid = int(value["uniqueId"])
            ts = value["timeStamp"]
            stamp = int(ts["secondsPastEpoch"]) + int(ts["nanoseconds"]) / 1e9
        except (
            TimeoutError,
            RuntimeError,
            OSError,
            LookupError,
            ValueError,
            TypeError,
        ) as exc:
            self._mark(self.unreachable, name, f"{type(exc).__name__}: {exc}"[:200])
            self._mark(self.holds, name, None)
            self.seen.pop(name, None)  # back from a restart: a first tick
            return
        self._mark(self.unreachable, name, None)
        if not w.saved:
            return  # no scan reservation: its camera refuses a larger frame itself
        now: Seen = (uid, stamp, time.monotonic())
        previous, self.seen[name] = self.seen.get(name), now
        if not sizes:
            self._mark(self.holds, name, None)  # no frame yet (a new IOC)
            return
        if nbytes == 0:  # unset: the frame's own dimensions at the writer's width
            nbytes = math.prod(sizes) * w.bytes_per_pixel
        verdict, source = _verdict(name, w, sizes, nbytes, now, previous)
        if source is not None:
            if source == "wall" and name not in self.wall_logged:
                self.wall_logged.add(name)
                log.warning(
                    "writer %s: its frame stamps are unset or do not move; its "
                    "rate is measured by the guard's wall time",
                    name,
                )
            self.rate_source[name] = source
        self._mark(self.holds, name, verdict)

    def _mark(self, table: dict[str, str], name: str, reason: str | None) -> None:
        """Set or clear ``name`` in the holds or the unreachable, logging a change."""
        kind = "hold" if table is self.holds else "unreachable"
        if reason is None:
            if table.pop(name, None) is not None:
                log.warning("writer %s: %s cleared", name, kind)
            return
        if name not in table:
            log.warning("writer %s: %s: %s", name, kind, reason)
        table[name] = reason

    def _hold_text(self) -> str:
        """Every writer beyond its reservation, by name ("" when no hold)."""
        return "; ".join(self.holds[n] for n in sorted(self.holds))

    def _not_held(self, headers: dict[str, str]) -> None:
        """Raise 503 naming every writer beyond its reservation, if any."""
        if self.holds:
            raise web.HTTPServiceUnavailable(text=self._hold_text(), headers=headers)

    # -- the request -------------------------------------------------------
    def clamp(self, cam: Camera, q: dict[str, str]) -> tuple[Form, float, list[str]]:
        """The form and rate served for a request, and what was clamped.

        Raises ``web.HTTPForbidden`` for a form the camera does not allow and
        ``web.HTTPBadRequest`` for a malformed value.
        """
        s = cam.settings
        clamped: list[str] = []
        name = q.get("form", "overview")
        if name not in s.forms:
            raise web.HTTPForbidden(
                text=f"{cam.name} allows {', '.join(s.forms)}, not {name}"
            )
        try:
            rate = float(q.get("rate", s.max_display_hz))
            if not rate > 0:
                raise ValueError
        except ValueError:
            raise web.HTTPBadRequest(text="rate must be a number above 0") from None
        if rate > s.max_display_hz:
            rate = s.max_display_hz
            clamped.append("rate")
        if name == "full":
            return Form("full"), rate, clamped
        if name == "region":
            return _region(cam, q), rate, clamped
        return _overview(cam, q, clamped), rate, clamped

    def _cors(self, request: web.Request) -> dict[str, str]:
        headers = {"Cache-Control": "no-store", "Vary": "Origin, Accept-Encoding"}
        origin = request.headers.get("Origin")
        if origin is None:
            return headers
        own = f"{request.scheme}://{request.host}"
        if origin != own and origin not in self.settings.relay.origins:
            raise web.HTTPForbidden(
                text=f"origin {origin} is not allowed", headers=headers
            )
        headers["Access-Control-Allow-Origin"] = origin
        headers["Access-Control-Expose-Headers"] = ", ".join(HEADERS)
        return headers

    def preflight(
        self, method: str
    ) -> Callable[[web.Request], Awaitable[web.Response]]:
        """An ``OPTIONS`` handler: the CORS preflight of a route served by ``method``.

        Browsers send none for the contract's own requests (a plain GET, a
        bodyless POST, no custom headers), but a page that adds a header or
        a body type gets an answer rather than a 405. An origin not allowed is
        403 (as on the route); the answer allows ``method`` and no request
        headers beyond the CORS-safelisted ones, without credentials.
        """

        async def handler(request: web.Request) -> web.Response:
            headers = self._cors(request)
            headers["Allow"] = f"{method}, OPTIONS"
            if "Access-Control-Allow-Origin" in headers:
                headers["Access-Control-Allow-Methods"] = method
                headers["Access-Control-Max-Age"] = "600"
            return web.Response(status=204, headers=headers)

        return handler

    async def get_frame(self, request: web.Request) -> web.StreamResponse:
        """``GET /frame/<camera>``: FRAME_CONTRACT.md."""
        headers = self._cors(request)
        cam = self.cameras.get(request.match_info["name"])
        if cam is None:
            raise web.HTTPNotFound(text="no such camera on this relay", headers=headers)
        self._not_held(headers)  # before open(): a held relay opens nothing
        q = request.query
        viewer = q.get("viewer", "")
        if not _VIEWER.match(viewer):
            raise web.HTTPBadRequest(
                text="viewer must be 1-64 of [A-Za-z0-9_.-]", headers=headers
            )
        who = "".join(ch for ch in q.get("who", "") if ch.isprintable())[:64]
        try:
            form, rate, clamped = self.clamp(cam, dict(q))
        except web.HTTPException as exc:
            exc.headers.update(headers)
            raise
        gzip_ok, identity_ok = accepted_encodings(
            request.headers.get("Accept-Encoding")
        )
        try:
            stream = self.open(cam, viewer, who, request.remote or "", form)
        except Refused as refusal:
            self.refusals += 1
            return web.json_response(refusal.body, status=429, headers=headers)
        cam.start(self.context)  # again, after a monitor that finished
        ticket, void = stream.ticket()  # supersedes any older request of it
        least = interval(rate)
        # The stream's own rate first: inside its period nothing is rendered.
        if time.monotonic() - stream.last_sent < least:
            return web.Response(status=204, headers=headers)
        out = await cam.frame(form, self.encoders, void)
        refused = self._undeliverable(cam, stream, ticket, out, q.get("since"), least)
        if refused is not None:
            status, text = refused
            return web.Response(status=status, text=text, headers=headers)
        enc, token = out.encoded, out.token
        assert enc is not None and token is not None  # _undeliverable said so
        now = time.monotonic()
        body, encoding = enc.raw, "identity"
        if gzip_ok and (len(enc.packed) < len(enc.raw) or not identity_ok):
            body, encoding = enc.packed, "gzip"
            headers["Content-Encoding"] = "gzip"
        served = _served_bin(form, enc, clamped)
        headers.update(_frame_headers(cam, enc, served, rate, clamped, encoding, token))
        response = web.Response(
            body=body, content_type="application/octet-stream", headers=headers
        )
        previous, stream.last_sent = stream.last_sent, now  # held while writing
        if await self._send(request, response, stream, now, previous):
            self.sent_bytes += len(body)
            self.sent_frames += 1
        return response

    def _undeliverable(
        self,
        cam: Camera,
        stream: Stream,
        ticket: int,
        out: Output,
        since: str | None,
        least: float,
    ) -> tuple[int, str | None] | None:
        """Why a rendered frame is not delivered now (status, text), or None.

        Checked after the render's await, at delivery time: the request must
        still be its stream's newest, the stream still held, the frame of the
        camera's current epoch and newer than ``since``, the stream's interval
        met, the host's transfer bound not full, and the relay not on hold (a
        hold that began during the render withholds its frame).
        """
        if cam.streams.get(stream.viewer) is not stream or stream.pending != ticket:
            return 204, None  # superseded, or released, reaped or replaced
        if self.holds:
            return 503, self._hold_text()
        if out.encoded is None or out.token is None:
            return 503, out.error or cam.status
        if out.epoch != cam.epoch:
            return 503, f"the camera disconnected during the render ({cam.status})"
        if since == out.token:
            return 204, None
        if time.monotonic() - stream.last_sent < least:
            return 204, None
        if self.transfers >= self.settings.relay.max_transfers:
            return (
                503,
                f"relay busy: {self.transfers} frames being sent, the host's bound",
            )
        return None

    async def _send(
        self,
        request: web.Request,
        response: web.Response,
        stream: Stream,
        sent: float,
        previous: float,
    ) -> bool:
        """Write a body within the host's transfer bound and the write deadline.

        True when the body was written. A write past the deadline, or lost to
        the client, aborts the connection, frees its slot and is not a
        delivery: the stream's last delivery goes back to what it was.
        """
        self.transfers += 1
        self.transfers_high = max(self.transfers_high, self.transfers)
        written = False
        try:
            async with asyncio.timeout(self.settings.relay.write_deadline_s):
                await response.prepare(request)
                await response.write_eof()
            written = True
        except (TimeoutError, ConnectionError):
            if request.transport is not None:
                request.transport.abort()  # aiohttp's own finish then fails quietly
        finally:
            self.transfers -= 1
            if not written:  # cancelled, timed out or lost: not a delivery
                self.aborted += 1
                if stream.last_sent == sent:
                    stream.last_sent = previous
        return written

    async def post_release(self, request: web.Request) -> web.Response:
        """``POST /release?viewer=<id>``: release a viewer's streams now."""
        headers = self._cors(request)
        n = self.release(request.query.get("viewer", ""))
        return web.json_response({"released": n}, headers=headers)

    async def get_status(self, request: web.Request) -> web.Response:
        """``GET /status``: what the relay holds, for the load test and a page."""
        headers = self._cors(request)
        now = time.monotonic()
        body = {
            "contract": VERSION,
            "uptime_s": round(time.time() - self.started, 1),
            "sent_bytes": self.sent_bytes,
            "sent_frames": self.sent_frames,
            "refusals": self.refusals,
            "host_stream_cap": self.settings.relay.host_stream_cap,
            "transfers": {
                "current": self.transfers,
                "high_water": self.transfers_high,
                "max": self.settings.relay.max_transfers,
                "aborted": self.aborted,
            },
            "encoders": {
                "busy": self.encoders.busy,
                "queued": len(self.encoders.waiting),
                "slots": self.encoders.n,
            },
            "peak_rss_bytes": peak_rss_bytes(),
            "hold": [self.holds[n] for n in sorted(self.holds)],
            "budget": self.budget.as_dict(),
            "writers": {
                n: {
                    "reservation": [
                        w.max_width,
                        w.max_height,
                        w.channels,
                        w.bytes_per_pixel,
                    ],
                    "saved": w.saved,
                    "held": n in self.holds,
                    "unreachable": self.unreachable.get(n),
                    "rate_source": self.rate_source.get(n),
                }
                for n, w in self.settings.writers.items()
            },
            "cameras": {
                c.name: {
                    "streams": self._holders(list(c.streams.values()), now),
                    "stream_cap": c.settings.stream_cap,
                    "forms": c.settings.forms,
                    "min_bin": c.settings.min_bin,
                    "max_display_hz": c.settings.max_display_hz,
                    "watched": c.monitor is not None,
                    "updates": c.updates,
                    "renders": c.renders,
                    "status": c.status,
                    "width": c.settings.width,
                    "height": c.settings.height,
                    "full_scale": c.settings.full_scale,
                    # Measured, never admission: rule 7 admits at 1.0.
                    "telemetry": {
                        "encoded_ratio": {
                            _form_label(f): round(o.ratio, 4)
                            for f, o in c.outputs.items()
                            if o.ratio is not None
                        }
                    },
                }
                for c in self.cameras.values()
            },
        }
        return web.json_response(body, headers=headers)

    async def get_page(self, request: web.Request) -> web.Response:
        """``GET /``: the minimal viewer page."""
        page = resources.files("geecs_frame_relay").joinpath("static/viewer.html")
        return web.Response(
            text=page.read_text(),
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    # -- the process -------------------------------------------------------
    async def lifespan(self, _app: web.Application):
        """Open the PVA context, reap idle streams, close everything at exit."""
        self.context = self._context_factory(self.settings)

        async def reaper() -> None:
            while True:
                await asyncio.sleep(1)
                self.reap(time.monotonic())

        async def guard() -> None:
            while True:
                await self.guard()
                await asyncio.sleep(self.settings.relay.guard_period_s)

        tasks = [asyncio.create_task(reaper()), asyncio.create_task(guard())]
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for cam in self.cameras.values():
                cam.stop()
            with suppress(Exception):
                self.context.close()


def peak_rss_bytes() -> int:
    """The process's peak resident set, bytes (Linux reports KiB, macOS bytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _form_label(form: Form) -> str:
    """A form as ``/status`` names it."""
    if form.form == "overview":
        return f"overview bin {form.bin} {form.bin_mode}"
    if form.form == "region" and form.region is not None:
        return "region " + ",".join(str(v) for v in form.region)
    return form.form


def _pva_context(settings: Settings) -> Any:
    """A PVA client that finds only this host's writers, by TCP, no broadcast."""
    from p4p.client.asyncio import Context

    servers = " ".join(sorted({w.pva_server for w in settings.writers.values()}))
    return Context(
        "pva",
        nt=False,
        useenv=False,
        conf={
            "EPICS_PVA_AUTO_ADDR_LIST": "NO",
            "EPICS_PVA_ADDR_LIST": "",
            "EPICS_PVA_NAME_SERVERS": servers,
        },
    )


#: The relay an application serves.
RELAY_KEY: web.AppKey[Relay] = web.AppKey("relay", Relay)


def make_app(
    settings: Settings, context_factory: Any = None, link_mbps: float | None = None
) -> web.Application:
    """Build the relay's application; ``link_mbps`` is the link rule 7 used."""
    relay = Relay(settings, context_factory, link_mbps)
    app = web.Application()
    app[RELAY_KEY] = relay
    app.cleanup_ctx.append(relay.lifespan)
    app.router.add_get("/", relay.get_page)
    app.router.add_get("/status", relay.get_status)
    app.router.add_get("/frame/{name}", relay.get_frame, allow_head=False)
    app.router.add_post("/release", relay.post_release)
    app.router.add_route("OPTIONS", "/status", relay.preflight("GET"))
    app.router.add_route("OPTIONS", "/frame/{name}", relay.preflight("GET"))
    app.router.add_route("OPTIONS", "/release", relay.preflight("POST"))
    return app


def read_link_mbps(nic: str, root: Path = Path("/sys/class/net")) -> float | None:
    """The NIC's negotiated speed from sysfs, or None when unknown."""
    try:
        speed = int((root / nic / "speed").read_text().strip())
    except (OSError, ValueError):
        return None
    return float(speed) if speed > 0 else None


def dumps(obj: Any) -> str:
    """JSON for the CLI."""
    return json.dumps(obj, indent=2)
