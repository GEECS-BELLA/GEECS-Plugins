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
import re
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from aiohttp import web

from geecs_frame_relay.contract import (
    BIN_MODES,
    DTYPE,
    HEADERS,
    MAX_RATE_HZ,
    VERSION,
)
from geecs_frame_relay.frames import (
    Encoded,
    Form,
    Source,
    render,
    source_from_value,
)
from geecs_frame_relay.settings import Camera as CameraSettings
from geecs_frame_relay.settings import Settings

#: A stream may take its next frame this fraction of its period after the
#: last: polls jitter, and a frame missed by a hair would wait a whole period.
RATE_SLACK = 0.95

_VIEWER = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class Refused(Exception):
    """A stream cap is full."""

    def __init__(self, body: dict[str, Any]) -> None:
        super().__init__(body["refused"])
        self.body = body


@dataclass
class Stream:
    """One viewer receiving one form of one camera."""

    viewer: str
    who: str
    address: str
    form: Form
    opened: float
    touched: float
    last_token: str | None = None
    last_sent: float = 0.0


@dataclass
class Output:
    """One form's newest encoded frame, shared by its viewers."""

    encoded: Encoded | None = None
    token: str | None = None
    key: tuple | None = None
    error: str | None = None  # why the last render failed, until one succeeds
    next_render: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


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
        self.epoch = 0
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
        epoch = self.epoch

        async def updated(value: Any) -> None:
            if epoch != self.epoch:
                return  # a late callback of a closed subscription
            if isinstance(value, Exception):
                self.value = None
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
        if self.monitor is not None:
            with suppress(Exception):
                self.monitor.close()
        self.monitor = self.value = self.source = None
        self.outputs.clear()
        self.status = "not watched"

    # -- frames ----------------------------------------------------------
    async def frame(self, form: Form, slots: asyncio.Semaphore) -> Output:
        """The form's newest frame, rendered at most once per period."""
        out = self.outputs.setdefault(form, Output())
        async with out.lock:
            value = self.value
            now = time.monotonic()
            if value is None or now < out.next_render:
                return out
            epoch = self.epoch
            try:
                key = (
                    int(value["uniqueId"]),
                    int(value["timeStamp.secondsPastEpoch"]),
                    int(value["timeStamp.nanoseconds"]),
                )
                if key == out.key:
                    return out
                async with slots:
                    encoded = await asyncio.to_thread(
                        _render_value, value, key, form, self
                    )
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                self.status = out.error = str(exc)
                out.encoded = out.token = out.key = None
                out.next_render = now + self.period
                return out
            if epoch == self.epoch:
                out.encoded, out.key, out.error = encoded, key, None
                out.token = uuid.uuid4().hex[:16]
                out.next_render = now + self.period
                self.renders += 1
        return out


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
    """A binned overview, its bin clamped to the camera's minimum."""
    s = cam.settings
    try:
        step = int(q.get("bin", s.min_bin))
    except ValueError:
        raise web.HTTPBadRequest(text="bin must be an integer") from None
    if step < s.min_bin:
        step = s.min_bin
        clamped.append("bin")
    step = min(step, max(s.width, s.height))
    mode = q.get("bin_mode", s.bin_mode)
    if mode not in BIN_MODES:
        raise web.HTTPBadRequest(text="bin_mode must be peak or mean")
    return Form("overview", bin=step, bin_mode=mode if step > 1 else "none")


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

    def __init__(self, settings: Settings, context_factory: Any = None) -> None:
        self.settings = settings
        self.cameras = {n: Camera(n, c) for n, c in settings.cameras.items()}
        self.slots = asyncio.Semaphore(settings.relay.encoder_slots)
        self._context_factory = context_factory or _pva_context
        self.context: Any = None
        self.started = time.time()
        self.sent_bytes = 0
        self.sent_frames = 0
        self.refusals = 0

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
            if cam.streams.pop(viewer, None) is not None:
                n += 1
        self.reap(time.monotonic())
        return n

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
            raise web.HTTPForbidden(text=f"origin {origin} is not allowed")
        headers["Access-Control-Allow-Origin"] = origin
        headers["Access-Control-Expose-Headers"] = ", ".join(HEADERS)
        return headers

    async def get_frame(self, request: web.Request) -> web.StreamResponse:
        """``GET /frame/<camera>``: FRAME_CONTRACT.md."""
        headers = self._cors(request)
        cam = self.cameras.get(request.match_info["name"])
        if cam is None:
            raise web.HTTPNotFound(text="no such camera on this relay", headers=headers)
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
        accepts = [
            p.split(";")[0].strip()
            for p in request.headers.get("Accept-Encoding", "").split(",")
        ]
        must_gzip = cam.settings.compression_ratio < 1.0
        if must_gzip and "gzip" not in accepts:
            # Rule 7 counted this camera's streams at its declared ratio. Before
            # open(): a refused viewer holds no stream and opens no monitor.
            return web.Response(
                status=406, text=f"{cam.name} is served gzip only", headers=headers
            )
        try:
            stream = self.open(cam, viewer, who, request.remote or "", form)
        except Refused as refusal:
            self.refusals += 1
            return web.json_response(refusal.body, status=429, headers=headers)
        cam.start(self.context)  # again, after a monitor that finished
        now = time.monotonic()
        # The stream's own rate first: inside its period nothing is rendered.
        # The slack never takes a stream past the ceiling, even across forms.
        if now - stream.last_sent < max(RATE_SLACK / rate, 1 / MAX_RATE_HZ):
            return web.Response(status=204, headers=headers)
        out = await cam.frame(form, self.slots)
        enc, token = out.encoded, out.token
        if enc is None or token is None:
            reason = out.error or cam.status
            return web.Response(status=503, text=reason, headers=headers)
        if token in (q.get("since"), stream.last_token):
            return web.Response(status=204, headers=headers)
        stream.last_token, stream.last_sent = token, now
        body, encoding = enc.raw, "identity"
        if must_gzip or ("gzip" in accepts and len(enc.packed) < len(enc.raw)):
            body, encoding = enc.packed, "gzip"
            headers["Content-Encoding"] = "gzip"
        headers.update(_frame_headers(cam, enc, form, rate, clamped, encoding, token))
        self.sent_bytes += len(body)
        self.sent_frames += 1
        return web.Response(
            body=body, content_type="application/octet-stream", headers=headers
        )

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

        task = asyncio.create_task(reaper())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            for cam in self.cameras.values():
                cam.stop()
            with suppress(Exception):
                self.context.close()


def _pva_context(settings: Settings) -> Any:
    """A PVA client that finds only this host's cameras, by TCP, no broadcast."""
    from p4p.client.asyncio import Context

    servers = " ".join(sorted({c.pva_server for c in settings.cameras.values()}))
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


def make_app(settings: Settings, context_factory: Any = None) -> web.Application:
    """Build the relay's application."""
    relay = Relay(settings, context_factory)
    app = web.Application()
    app[RELAY_KEY] = relay
    app.cleanup_ctx.append(relay.lifespan)
    app.router.add_get("/", relay.get_page)
    app.router.add_get("/status", relay.get_status)
    app.router.add_get("/frame/{name}", relay.get_frame, allow_head=False)
    app.router.add_post("/release", relay.post_release)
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
