"""The relay over HTTP: caps, refusals, rate, forms, watched-only monitors."""

from __future__ import annotations

import asyncio
import gzip
import time
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from geecs_frame_relay import relay as relay_module
from geecs_frame_relay.contract import HEADERS, REFUSAL_KEYS
from geecs_frame_relay.frames import Form
from geecs_frame_relay.relay import (
    RELAY_KEY,
    Camera,
    Encoders,
    accepted_encodings,
    make_app,
)
from tests.conftest import FakeContext, frame, make_settings, settled, tick

PV = "test:cam:PVA:OUTPUT"
PIXELS = np.arange(48, dtype=np.uint16).reshape(6, 8)


@pytest.fixture
async def relay(aiohttp_client):
    contexts: list[FakeContext] = []

    def factory(settings):
        contexts.append(FakeContext(settings))
        return contexts[-1]

    async def build(**camera):
        app = make_app(make_settings(**camera), factory)
        client = await aiohttp_client(app)
        await settled(app[RELAY_KEY])  # the startup tick, before the test's own
        return client, contexts[-1], app[RELAY_KEY]

    return build


async def _get(client, viewer, **q):
    q = {"viewer": viewer, **q}
    return await client.get(
        "/frame/CAM", params=q, headers={"Accept-Encoding": "identity"}
    )


async def test_no_monitor_until_watched_and_none_after(relay) -> None:
    client, ctx, r = await relay()
    assert ctx.open_monitors(PV) == 0
    resp = await _get(client, "a", form="full")
    assert resp.status == 503  # watched now, no frame yet
    assert ctx.open_monitors(PV) == 1
    r.release("a")
    assert ctx.open_monitors(PV) == 0


async def test_a_frame_carries_every_header_and_its_pixels(relay) -> None:
    client, ctx, _ = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS, number=42))
    resp = await _get(client, "a", form="full")
    assert resp.status == 200
    for h in HEADERS:
        if h != "X-Frame-Clamped":
            assert h in resp.headers, h
    assert resp.headers["X-Frame-Number"] == "42"
    assert resp.headers["X-Frame-Form"] == "full"
    assert resp.headers["X-Frame-Streams"] == "1/3"
    body = await resp.read()
    np.testing.assert_array_equal(np.frombuffer(body, "<u2").reshape(6, 8), PIXELS)


async def test_gzip_when_accepted(relay) -> None:
    client, ctx, _ = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(np.zeros((6, 8), dtype=np.uint16)))
    resp = await client.get(
        "/frame/CAM",
        params={"viewer": "a", "form": "full"},
        headers={"Accept-Encoding": "gzip"},
        auto_decompress=False,
    )
    assert resp.headers["X-Frame-Encoding"] == "gzip"
    assert resp.headers["Content-Encoding"] == "gzip"
    assert len(gzip.decompress(await resp.read())) == 96


async def test_a_fourth_stream_is_refused_naming_the_holders(relay) -> None:
    client, _, r = await relay()
    for v in ("a", "b", "c"):
        await client.get("/frame/CAM", params={"viewer": v, "who": f"op-{v}"})
    resp = await client.get("/frame/CAM", params={"viewer": "d"})
    assert resp.status == 429
    body = await resp.json()
    assert tuple(body) == REFUSAL_KEYS
    assert body["refused"] == "camera stream cap" and body["cap"] == 3
    assert sorted(h["who"] for h in body["holders"]) == ["op-a", "op-b", "op-c"]
    # The same viewer asking again is not a new stream.
    assert (await client.get("/frame/CAM", params={"viewer": "a"})).status != 429
    r.release("a")
    assert (await client.get("/frame/CAM", params={"viewer": "d"})).status != 429


async def test_a_host_cap_refuses_across_cameras(relay) -> None:
    client, _, r = await relay()
    r.settings.relay.host_stream_cap = 1
    await client.get("/frame/CAM", params={"viewer": "a"})
    resp = await client.get("/frame/CAM", params={"viewer": "b"})
    assert resp.status == 429
    assert (await resp.json())["refused"] == "host stream cap"


async def test_idle_streams_are_released(relay) -> None:
    client, ctx, r = await relay()
    await client.get("/frame/CAM", params={"viewer": "a"})
    r.reap(r.cameras["CAM"].streams["a"].touched + 6)
    assert not r.cameras["CAM"].streams
    assert ctx.open_monitors(PV) == 0


async def test_rate_and_bin_are_clamped_and_said(relay) -> None:
    client, ctx, _ = await relay()
    await _get(client, "a")
    await ctx.post(PV, frame(PIXELS))
    resp = await _get(client, "a", form="overview", bin="1", rate="30")
    assert resp.status == 200
    assert resp.headers["X-Frame-Rate"] == "2"
    assert resp.headers["X-Frame-Bin"] == "2"
    assert set(resp.headers["X-Frame-Clamped"].split(",")) == {"rate", "bin"}
    assert (resp.headers["X-Frame-Width"], resp.headers["X-Frame-Height"]) == ("4", "3")


async def test_a_form_the_camera_does_not_allow_is_403(relay) -> None:
    client, _, _ = await relay(forms=["overview"])
    assert (await _get(client, "a", form="full")).status == 403
    status = await (await client.get("/status")).json()
    assert status["cameras"]["CAM"]["forms"] == ["overview"]


async def test_no_second_frame_within_a_period(relay) -> None:
    client, ctx, _ = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS, number=1))
    first = await _get(client, "a", form="full")
    assert first.status == 200
    await ctx.post(PV, frame(PIXELS, number=2))
    # Newer frame posted, but within the 0.5 s period: nothing new.
    assert (await _get(client, "a", form="full")).status == 204


async def test_since_alone_decides_a_held_frame(relay) -> None:
    """204 for a held frame is the viewer's own since: a lost body is re-sent."""
    client, ctx, r = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS, number=1))
    first = await _get(client, "a", form="full")
    token = first.headers["X-Frame-Token"]
    stream = r.cameras["CAM"].streams["a"]
    stream.last_sent -= 1  # a period later, the camera's exposure held
    assert (await _get(client, "a", form="full", since=token)).status == 204
    # A viewer whose body was lost still holds the older token, or none.
    again = await _get(client, "a", form="full", since="lost")
    assert again.status == 200
    assert again.headers["X-Frame-Token"] == token


async def test_one_render_per_form_for_every_viewer(relay) -> None:
    client, ctx, r = await relay()
    for v in ("a", "b", "c"):
        await _get(client, v)
    await ctx.post(PV, frame(PIXELS))
    tokens = {(await _get(client, v)).headers["X-Frame-Token"] for v in ("a", "b", "c")}
    assert len(tokens) == 1
    assert r.cameras["CAM"].renders == 1


async def test_a_frame_larger_than_its_settings_is_503(relay) -> None:
    client, ctx, _ = await relay(width=4, height=4, min_bin=1)
    await _get(client, "a")
    await ctx.post(PV, frame(PIXELS))
    resp = await _get(client, "a")
    assert resp.status == 503
    assert "settings do not fit" in await resp.text()
    # A later frame keeps the reason, not the monitor's "live".
    await asyncio.sleep(0.6)
    await ctx.post(PV, frame(PIXELS, number=2))
    resp = await _get(client, "a")
    assert resp.status == 503
    assert "settings do not fit" in await resp.text()


async def test_an_origin_not_allowed_is_403(relay) -> None:
    client, _, _ = await relay()
    resp = await client.get(
        "/frame/CAM",
        params={"viewer": "a"},
        headers={"Origin": "http://elsewhere.example"},
    )
    assert resp.status == 403


async def test_the_page_and_status_are_served(relay) -> None:
    client, _, _ = await relay()
    assert "Frame relay" in await (await client.get("/")).text()
    status = await (await client.get("/status")).json()
    assert status["cameras"]["CAM"]["stream_cap"] == 3


async def test_a_viewer_s_lower_rate_is_kept_per_stream(relay) -> None:
    """A viewer at 0.5 Hz gets no frame a 2 Hz render later; a 2 Hz viewer does."""
    client, ctx, _ = await relay()
    await _get(client, "slow", form="full", rate="0.5")
    await _get(client, "fast", form="full")
    await ctx.post(PV, frame(PIXELS, number=1))
    assert (await _get(client, "slow", form="full", rate="0.5")).status == 200
    assert (await _get(client, "fast", form="full")).status == 200
    await asyncio.sleep(0.6)  # past the camera's 2 Hz period
    await ctx.post(PV, frame(PIXELS, number=2))
    assert (await _get(client, "fast", form="full")).status == 200
    assert (await _get(client, "slow", form="full", rate="0.5")).status == 204


async def test_a_disconnect_serves_503_never_the_old_frame(relay) -> None:
    client, ctx, r = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS))
    assert (await _get(client, "a", form="full")).status == 200
    await ctx.post(PV, RuntimeError("Disconnected"))
    resp = await _get(client, "b", form="full")
    assert resp.status == 503
    assert "disconnected" in await resp.text()
    await ctx.post(PV, frame(PIXELS, number=3))
    assert r.cameras["CAM"].status == "live"
    assert (await _get(client, "b", form="full")).status == 200


async def test_inside_its_period_a_stream_renders_nothing(relay) -> None:
    """Changing the form on every request costs no render (rule 8)."""
    client, ctx, r = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS))
    assert (await _get(client, "a", form="region", region="0,0,2,2")).status == 200
    for i in range(10):
        resp = await _get(client, "a", form="region", region=f"0,0,{3 + i},3")
        assert resp.status == 204
    assert r.cameras["CAM"].renders == 1
    assert len(r.cameras["CAM"].outputs) <= 1


async def test_an_unbinned_overview_says_none(relay) -> None:
    client, ctx, _ = await relay(min_bin=1)
    await _get(client, "a", bin="1")
    await ctx.post(PV, frame(PIXELS))
    resp = await _get(client, "a", bin="1")
    assert resp.headers["X-Frame-Bin-Mode"] == "none"


async def test_switching_forms_never_beats_the_5_hz_ceiling(relay, monkeypatch) -> None:
    """Inside 1/5 s of its last frame a stream gets nothing, even on a new form."""
    client, ctx, r = await relay(acquisition_hz=30, max_display_hz=5)
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS))
    assert (await _get(client, "a", form="full", rate="30")).status == 200
    stream = r.cameras["CAM"].streams["a"]
    now = time.monotonic()  # the relay's clock, frozen: the margin is 5 ms
    monkeypatch.setattr(
        relay_module, "time", SimpleNamespace(monotonic=lambda: now, time=time.time)
    )
    stream.last_sent = now - 0.195  # past the 0.95 slack of a 5 Hz period, inside 1/5 s
    resp = await _get(client, "a", form="region", region="0,0,2,2", rate="30")
    assert resp.status == 204


# -- one delivery per stream: a render paused on an asyncio.Event -----------


class Gate:
    """Pauses the first render until ``go`` is set, saying when it entered."""

    def __init__(self, monkeypatch) -> None:
        self.entered = asyncio.Event()
        self.go = asyncio.Event()
        self.calls = 0
        original = Camera.encode

        async def encode(cam, value, key, form):
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                await self.go.wait()
            return await original(cam, value, key, form)

        monkeypatch.setattr(Camera, "encode", encode)


async def _paused(client, ctx, gate, viewer="a", **q):
    """A request whose render is paused, and the frame it is rendering posted."""
    await _get(client, viewer, form="full")  # watched: the monitor opens
    await ctx.post(PV, frame(PIXELS, number=7))
    task = asyncio.create_task(_get(client, viewer, **{"form": "full", **q}))
    await gate.entered.wait()
    return task


async def test_a_newer_request_supersedes_a_pending_one(relay, monkeypatch) -> None:
    """The older request gets no frame; the newer one, behind it, gets it."""
    client, ctx, r = await relay()
    gate = Gate(monkeypatch)
    older = await _paused(client, ctx, gate)
    stream = r.cameras["CAM"].streams["a"]
    ticket = stream.pending
    newer = asyncio.create_task(_get(client, "a", form="full"))
    while stream.pending == ticket:  # the newer request has superseded it
        await asyncio.sleep(0)
    gate.go.set()
    assert (await older).status == 204
    assert (await newer).status == 200
    assert r.sent_frames == 1 and r.cameras["CAM"].renders == 1


async def test_a_release_voids_a_pending_delivery(relay, monkeypatch) -> None:
    client, ctx, r = await relay()
    gate = Gate(monkeypatch)
    pending = await _paused(client, ctx, gate)
    r.release("a")
    gate.go.set()
    assert (await pending).status == 204
    assert r.sent_frames == 0


async def test_an_idle_reap_voids_a_pending_delivery(relay, monkeypatch) -> None:
    client, ctx, r = await relay()
    gate = Gate(monkeypatch)
    pending = await _paused(client, ctx, gate)
    r.reap(r.cameras["CAM"].streams["a"].touched + 6)
    gate.go.set()
    assert (await pending).status == 204
    assert r.sent_frames == 0


async def test_a_form_change_voids_a_pending_delivery(relay, monkeypatch) -> None:
    client, ctx, r = await relay()
    gate = Gate(monkeypatch)
    pending = await _paused(client, ctx, gate)
    r.open(r.cameras["CAM"], "a", "", "", Form("overview", 2, "peak"))
    gate.go.set()
    assert (await pending).status == 204


async def test_the_interval_is_checked_again_at_delivery(relay, monkeypatch) -> None:
    """A delivery committed while a render waited sets the next one's clock."""
    client, ctx, r = await relay()
    gate = Gate(monkeypatch)
    pending = await _paused(client, ctx, gate)
    stream = r.cameras["CAM"].streams["a"]
    stream.last_sent = time.monotonic()  # another delivery, during the render
    gate.go.set()
    assert (await pending).status == 204


async def test_a_disconnect_during_a_render_is_503(relay, monkeypatch) -> None:
    client, ctx, r = await relay()
    gate = Gate(monkeypatch)
    pending = await _paused(client, ctx, gate)
    await ctx.post(PV, RuntimeError("Disconnected"))
    gate.go.set()
    resp = await pending
    assert resp.status == 503
    assert "disconnected" in await resp.text()
    assert r.sent_frames == 0


# -- the encoder queue: superseded work leaves it before taking a slot -------


class HeldEncoder:
    """Every encode waits on ``go``; counts entries and the values it was given."""

    def __init__(self, monkeypatch) -> None:
        self.go = asyncio.Event()
        self.entered: list[tuple] = []
        original = Camera.encode

        async def encode(cam, value, key, form):
            self.entered.append((key, form))
            await self.go.wait()
            return await original(cam, value, key, form)

        monkeypatch.setattr(Camera, "encode", encode)


async def test_form_changes_on_one_stream_queue_no_superseded_encode(
    relay, monkeypatch
) -> None:
    """The outside review's case: 20 alternating regions behind a held encoder.

    Every superseded request leaves the queue with 204 at once, holding no
    camera value; only the newest request encodes, and it encodes the newest
    frame, not the one posted when it queued.
    """
    client, ctx, r = await relay()
    r.encoders = Encoders(1)  # the review's case: one slot
    cam = r.cameras["CAM"]
    await _get(client, "a", form="full")  # watched
    held = HeldEncoder(monkeypatch)
    await ctx.post(PV, frame(PIXELS, number=1))
    # Another viewer's render holds the only encoder slot.
    blocker = asyncio.create_task(_get(client, "b", form="full"))
    while not held.entered:
        await asyncio.sleep(0)
    assert r.encoders.busy == 1
    tasks = []
    for i in range(20):
        await ctx.post(PV, frame(PIXELS, number=100 + i))
        region = "0,0,4,4" if i % 2 == 0 else "1,0,4,4"
        tasks.append(
            asyncio.create_task(_get(client, "a", form="region", region=region))
        )
        while cam.streams["a"].pending < 2 * (i + 1) + 1:
            await asyncio.sleep(0)  # this request has its ticket
        for _ in range(5):
            await asyncio.sleep(0)
        # Bounded: one queued request (the newest), one output per watched form.
        assert len(r.encoders.waiting) <= 1
        assert len(cam.outputs) <= 2
    superseded = await asyncio.gather(*tasks[:-1])
    assert [resp.status for resp in superseded] == [204] * 19  # before any encode
    assert len(held.entered) == 1  # only the blocker's
    await ctx.post(PV, frame(PIXELS, number=500))
    held.go.set()
    assert (await blocker).status == 200
    newest = await tasks[-1]
    assert newest.status == 200
    assert newest.headers["X-Frame-Number"] == "500"  # read when its slot was taken
    assert [k[0] for k, f in held.entered] == [1, 500]  # no superseded frame encoded
    assert r.encoders.busy == 0 and not r.encoders.waiting


async def test_a_slot_is_held_until_its_thread_ends(relay, monkeypatch) -> None:
    """A render cancelled while its encode runs keeps the slot until the thread ends."""
    client, ctx, r = await relay()
    gate = Gate(monkeypatch)
    await _get(client, "a", form="full")  # watched
    await ctx.post(PV, frame(PIXELS, number=7))
    cam = r.cameras["CAM"]
    void = asyncio.get_running_loop().create_future()
    render = asyncio.create_task(cam.frame(Form("full"), r.encoders, void))
    await gate.entered.wait()
    render.cancel()
    with pytest.raises(asyncio.CancelledError):
        await render
    assert r.encoders.busy == 1  # the encode still runs
    assert cam.outputs[Form("full")].rendering is None  # another may queue
    gate.go.set()
    while r.encoders.busy:
        await asyncio.sleep(0)
    assert r.encoders.free == r.encoders.n


async def _queued(r, client, ctx, held, viewer, **q):
    """A request of ``viewer`` waiting at the encoder (its ticket taken)."""
    cam = r.cameras["CAM"]
    before = len(r.encoders.waiting)
    task = asyncio.create_task(_get(client, viewer, **q))
    while len(r.encoders.waiting) == before and not task.done():
        await asyncio.sleep(0)
    for _ in range(5):
        await asyncio.sleep(0)
    assert cam.streams.get(viewer) is not None
    return task


async def _blocked(relay, monkeypatch, **camera):
    """One encoder slot, held by viewer ``b``'s render of frame 1."""
    client, ctx, r = await relay(**camera)
    r.encoders = Encoders(1)
    await _get(client, "b", form="full")  # watched
    held = HeldEncoder(monkeypatch)
    await ctx.post(PV, frame(PIXELS, number=1))
    blocker = asyncio.create_task(_get(client, "b", form="full"))
    while not held.entered:
        await asyncio.sleep(0)
    return client, ctx, r, held, blocker


@pytest.mark.parametrize("how", ["release", "reap"])
async def test_a_released_or_reaped_request_leaves_the_queue(
    relay, monkeypatch, how
) -> None:
    client, ctx, r, held, blocker = await _blocked(relay, monkeypatch)
    queued = await _queued(r, client, ctx, held, "a", form="region", region="0,0,4,4")
    assert len(r.encoders.waiting) == 1
    if how == "release":
        r.release("a")
    else:
        stream_a = r.cameras["CAM"].streams["a"]
        r.cameras["CAM"].streams["b"].touched = stream_a.touched + 6  # b stays
        r.reap(stream_a.touched + 6)
    resp = await asyncio.wait_for(queued, 2)  # before any encode is released
    assert resp.status == 204
    assert not r.encoders.waiting and len(held.entered) == 1
    held.go.set()
    assert (await blocker).status == 200


async def test_a_shared_form_keeps_its_place_when_its_renderer_leaves(
    relay, monkeypatch
) -> None:
    """Viewer a changing form leaves c's render of the shared form where it was."""
    client, ctx, r, held, blocker = await _blocked(relay, monkeypatch, stream_cap=4)
    region = {"form": "region", "region": "0,0,4,4"}
    cam = r.cameras["CAM"]
    r.open(cam, "c", "", "", Form("region", region=(0, 0, 4, 4)))  # c opens on it
    a = await _queued(r, client, ctx, held, "a", **region)  # a renders it, queued
    c = asyncio.create_task(_get(client, "c", **region))  # c waits on a's render
    for _ in range(10):
        await asyncio.sleep(0)
    d = await _queued(r, client, ctx, held, "d", form="overview", bin="2")
    r.open(cam, "a", "", "", Form("full"))  # a leaves the region
    for _ in range(10):
        await asyncio.sleep(0)
    held.go.set()
    assert (await blocker).status == 200
    assert (await a).status == 204
    assert (await c).status == 200
    assert (await d).status == 200
    forms = [f.form for _, f in held.entered]
    assert forms == ["full", "region", "overview"]  # c's render kept its place


async def test_no_second_render_within_a_period_across_viewers(relay) -> None:
    """The camera's period holds for a form, whichever viewer asks."""
    client, ctx, r = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS, number=1))
    assert (await _get(client, "a", form="full")).status == 200
    await ctx.post(PV, frame(PIXELS, number=2))
    resp = await _get(client, "b", form="full")  # inside the 0.5 s period
    assert resp.status == 200 and resp.headers["X-Frame-Number"] == "1"
    assert r.cameras["CAM"].renders == 1


# -- Encoders alone -----------------------------------------------------------


async def test_a_voided_waiter_passes_the_slot_to_the_next() -> None:
    enc = Encoders(1)
    loop = asyncio.get_running_loop()
    live, gone, other = (loop.create_future() for _ in range(3))
    assert await enc.acquire(live)
    first = asyncio.create_task(enc.acquire(gone))
    second = asyncio.create_task(enc.acquire(other))
    await asyncio.sleep(0)
    gone.set_result(None)
    assert await first is False
    assert len(enc.waiting) == 1
    enc.release()
    assert await second is True
    assert enc.busy == 1 and not enc.waiting


async def test_a_waiter_voided_as_it_is_granted_gives_the_slot_back() -> None:
    enc = Encoders(1)
    loop = asyncio.get_running_loop()
    live, gone = loop.create_future(), loop.create_future()
    assert await enc.acquire(live)
    waiter = asyncio.create_task(enc.acquire(gone))
    await asyncio.sleep(0)
    enc.release()  # granted ...
    gone.set_result(None)  # ... and voided, before it runs
    assert await waiter is False
    assert enc.free == 1


async def test_a_waiter_cancelled_in_the_queue_leaves_it() -> None:
    enc = Encoders(1)
    loop = asyncio.get_running_loop()
    live, mine = loop.create_future(), loop.create_future()
    assert await enc.acquire(live)
    waiter = asyncio.create_task(enc.acquire(mine))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not enc.waiting
    enc.release()
    assert enc.free == 1


async def test_a_waiter_cancelled_after_its_grant_gives_the_slot_back() -> None:
    enc = Encoders(1)
    loop = asyncio.get_running_loop()
    live, mine = loop.create_future(), loop.create_future()
    assert await enc.acquire(live)
    waiter = asyncio.create_task(enc.acquire(mine))
    await asyncio.sleep(0)
    enc.release()  # granted ...
    waiter.cancel()  # ... and cancelled, before it runs
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert enc.free == 1 and not enc.waiting


# -- bounded transfers --------------------------------------------------------


async def test_a_write_past_its_deadline_is_aborted_and_not_delivered(
    relay, monkeypatch
) -> None:
    client, ctx, r = await relay()
    r.settings.relay.write_deadline_s = 0.01
    never = asyncio.Event()

    async def stuck(self, *args, **kwargs):
        await never.wait()

    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS))
    monkeypatch.setattr(web.Response, "write_eof", stuck)
    with pytest.raises(aiohttp.ClientError):
        await (await _get(client, "a", form="full")).read()
    assert r.transfers == 0 and r.transfers_high == 1 and r.aborted == 1
    assert r.sent_frames == 0
    assert r.cameras["CAM"].streams["a"].last_sent == float("-inf")


async def test_one_transfer_more_than_the_bound_is_503(relay, monkeypatch) -> None:
    client, ctx, r = await relay()
    r.settings.relay.max_transfers = 1
    entered, go = asyncio.Event(), asyncio.Event()
    original = web.Response.write_eof

    async def slow(self, *args, **kwargs):
        entered.set()
        await go.wait()
        return await original(self, *args, **kwargs)

    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS))
    monkeypatch.setattr(web.Response, "write_eof", slow)
    first = asyncio.create_task(_get(client, "a", form="full"))
    await entered.wait()
    monkeypatch.setattr(web.Response, "write_eof", original)
    busy = await _get(client, "b", form="full")
    assert busy.status == 503 and "busy" in await busy.text()
    go.set()
    assert (await first).status == 200
    status = await (await client.get("/status")).json()
    assert status["transfers"] == {
        "current": 0,
        "high_water": 1,
        "max": 1,
        "aborted": 0,
    }


# -- the contract's details ---------------------------------------------------


@pytest.mark.parametrize(
    ("header", "gzip_ok", "identity_ok"),
    [
        (None, False, True),
        ("", False, True),
        ("gzip", True, True),
        ("gzip;q=0", False, True),
        ("gzip; q=0.0, identity", False, True),
        ("GZIP;q=0.5", True, True),
        ("*", True, True),
        ("*;q=0", False, False),
        ("*;q=0, identity", False, True),
        ("gzip;q=0, *", False, True),
        ("identity;q=0, gzip", True, False),
        ("br, deflate", False, True),
    ],
)
def test_accept_encoding_by_rfc_9110(header, gzip_ok, identity_ok) -> None:
    assert accepted_encodings(header) == (gzip_ok, identity_ok)


async def _encoding(client, accept):
    resp = await client.get(
        "/frame/CAM",
        params={"viewer": "a", "form": "full"},
        headers={"Accept-Encoding": accept},
        auto_decompress=False,
    )
    return resp.status, resp.headers.get("X-Frame-Encoding")


async def test_gzip_q_0_is_served_identity(relay) -> None:
    client, ctx, r = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(np.zeros((6, 8), dtype=np.uint16)))
    assert await _encoding(client, "gzip;q=0") == (200, "identity")
    r.cameras["CAM"].streams["a"].last_sent -= 1
    assert await _encoding(client, "*") == (200, "gzip")


async def test_a_bin_above_the_frame_is_clamped_and_said(relay) -> None:
    client, ctx, _ = await relay()
    await _get(client, "a")
    await ctx.post(PV, frame(PIXELS))
    resp = await _get(client, "a", form="overview", bin="100")
    assert resp.status == 200
    assert resp.headers["X-Frame-Bin"] == "8"  # the 8x6 frame's longer side
    assert resp.headers["X-Frame-Clamped"] == "bin"
    assert (resp.headers["X-Frame-Width"], resp.headers["X-Frame-Height"]) == ("1", "1")


async def test_a_mean_bin_is_clamped_to_256(relay) -> None:
    client, _, r = await relay(width=4000, height=3000)
    form, _, clamped = r.clamp(r.cameras["CAM"], {"bin": "1000", "bin_mode": "mean"})
    assert form.bin == 256 and clamped == ["bin"]
    form, _, clamped = r.clamp(r.cameras["CAM"], {"bin": "1000", "bin_mode": "peak"})
    assert form.bin == 1000 and clamped == []


async def test_status_reports_memory_transfers_and_measured_ratios(relay) -> None:
    client, ctx, _ = await relay()
    await _get(client, "a")
    await ctx.post(PV, frame(np.zeros((6, 8), dtype=np.uint16)))
    assert (await _get(client, "a")).status == 200
    status = await (await client.get("/status")).json()
    assert status["peak_rss_bytes"] > 1_000_000
    assert status["transfers"]["high_water"] == 1
    ratios = status["cameras"]["CAM"]["telemetry"]["encoded_ratio"]
    assert list(ratios) == ["overview bin 2 peak"]
    assert 0 < ratios["overview bin 2 peak"]


async def test_a_bin_above_a_smaller_real_frame_is_clamped_and_said(relay) -> None:
    """Declared 8x6, the camera sends 4x3: a bin of 6 is served as 4."""
    client, ctx, _ = await relay()
    await _get(client, "a")
    await ctx.post(PV, frame(PIXELS[:3, :4]))
    resp = await _get(client, "a", form="overview", bin="6")
    assert resp.status == 200
    assert resp.headers["X-Frame-Sensor"] == "4,3"
    assert resp.headers["X-Frame-Bin"] == "4"
    assert resp.headers["X-Frame-Clamped"] == "bin"
    assert (resp.headers["X-Frame-Width"], resp.headers["X-Frame-Height"]) == ("1", "1")


async def test_a_rerender_overtaken_by_a_disconnect_is_503(relay, monkeypatch) -> None:
    """An output holds frame 1, frame 2's render is in flight, the camera drops.

    The answer is 503, never 200 with frame 1, and the overtaken render
    commits nothing to the output.
    """
    client, ctx, r = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS, number=1))
    first = await _get(client, "a", form="full")
    assert first.status == 200  # the output holds frame 1
    cam = r.cameras["CAM"]
    held = cam.outputs[Form("full")]
    gate = Gate(monkeypatch)
    held.next_render = 0
    cam.streams["a"].last_sent -= 1
    await ctx.post(PV, frame(PIXELS, number=2))
    task = asyncio.create_task(_get(client, "a", form="full"))
    await gate.entered.wait()
    await ctx.post(PV, RuntimeError("Disconnected"))
    gate.go.set()
    resp = await task
    assert resp.status == 503
    assert "disconnected during the render" in await resp.text()
    assert held.token == first.headers["X-Frame-Token"]  # nothing committed
    assert cam.renders == 1


async def test_a_source_wider_than_its_writer_s_bytes_per_pixel_is_refused(
    relay,
) -> None:
    client, ctx, _ = await relay(bytes_per_pixel=1)
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS))  # uint16 against a 1-byte writer
    resp = await _get(client, "a", form="full")
    assert resp.status == 503
    assert "bytes per pixel" in await resp.text()
    await asyncio.sleep(0.6)
    await ctx.post(PV, frame(PIXELS.astype(np.uint8), number=2))
    assert (await _get(client, "a", form="full")).status == 200


OTHER = "test:other:PVA:OUTPUT"
OTHER_WRITER = {
    "OTHER": {
        "pv": OTHER,
        "pva_server": "127.0.0.1:5518",
        "max_width": 10,
        "max_height": 10,
        "acquisition_hz": 5,
    }
}


async def test_a_writer_beyond_its_reservation_holds_the_whole_relay(relay) -> None:
    """Rule 7: one writer's larger crop puts every camera on hold until it is back."""
    client, ctx, r = await relay(writers=OTHER_WRITER)
    ctx.geometry[PV] = ([8, 6], 96, 1)
    ctx.geometry[OTHER] = ([12, 10], 240, 1)  # the unserved writer
    await tick(r)  # the first sight of a frame: not known to be new
    assert not r.holds
    ctx.geometry[OTHER] = ([12, 10], 240, 2)
    await tick(r)
    assert (PV, "field(dimension,uncompressedSize,uniqueId,timeStamp)") in ctx.requests
    resp = await _get(client, "a", form="full")
    assert resp.status == 503
    text = await resp.text()
    assert "OTHER" in text and "rule 7" in text and "wrote a 12x10 frame" in text
    assert ctx.open_monitors(PV) == 0  # a held relay opens nothing
    status = await (await client.get("/status")).json()
    assert status["hold"] and status["writers"]["OTHER"]["held"]
    ctx.geometry[OTHER] = ([10, 10], 200, 3)
    await tick(r)
    assert not r.holds
    assert (await _get(client, "a", form="full")).status == 503  # no frame yet
    assert ctx.open_monitors(PV) == 1


@pytest.mark.parametrize(
    ("sizes", "nbytes"),
    [
        ([16, 6], 192),  # too wide
        ([4, 12], 96),  # too tall, the same bytes: only the height check sees it
        ([8, 6], 192),  # the reserved geometry, wider elements
        ([3, 4, 2], 48),  # colour on a mono writer, within its bytes
        ([2, 2, 2, 2], 32),  # four dimensions, small: never a camera frame
    ],
)
async def test_a_new_frame_beyond_the_reservation_is_a_hold(
    relay, sizes, nbytes
) -> None:
    _, ctx, r = await relay()
    ctx.geometry[PV] = ([8, 6], 96, 1)
    await tick(r)
    ctx.geometry[PV] = (sizes, nbytes, 2)
    await tick(r)
    assert "CAM" in r.holds


async def test_a_source_nothing_saves_never_holds(relay) -> None:
    """``saved: false``: no reservation to exceed, at any size or rate; still shown."""
    sensor = {**OTHER_WRITER["OTHER"], "saved": False}
    client, ctx, r = await relay(writers={"OTHER": sensor})
    ctx.geometry[PV] = ([8, 6], 96, 1, 1_700_000_000.0)
    ctx.geometry[OTHER] = ([12, 10], 240, 1, 1_700_000_000.0)
    await tick(r)
    # larger than its geometry, and 30 Hz against its 5: either holds a saved writer
    ctx.geometry[OTHER] = ([12, 10], 240, 301, 1_700_000_010.0)
    ctx.geometry[PV] = ([8, 6], 96, 2, 1_700_000_010.0)
    await tick(r)
    assert not r.holds
    status = await (await client.get("/status")).json()
    assert status["hold"] == []
    assert status["writers"]["OTHER"]["unreachable"] is None  # read, and seen reachable
    assert status["writers"]["OTHER"]["rate_source"] is None  # no rate is measured
    assert status["writers"]["OTHER"]["saved"] is False
    assert status["writers"]["OTHER"]["held"] is False
    assert status["writers"]["CAM"]["saved"] is True
    assert "OTHER" not in status["budget"]["burst"]["periods_s"]
    ctx.geometry[OTHER] = TimeoutError()
    await tick(r)
    status = await (await client.get("/status")).json()
    assert status["writers"]["OTHER"]["unreachable"].startswith("TimeoutError")
    assert not r.holds
    # the same frames from a saved writer do hold: the flag is the difference
    client, ctx, r = await relay(writers=OTHER_WRITER)
    ctx.geometry[OTHER] = ([10, 10], 200, 1, 1_700_000_000.0)
    await tick(r)
    ctx.geometry[OTHER] = ([10, 10], 200, 301, 1_700_000_010.0)
    await tick(r)
    assert "OTHER" in r.holds


async def test_a_served_source_nothing_saves_refuses_its_own_larger_frame(
    relay,
) -> None:
    """Its geometry still bounds what its camera serves: 503 for it alone, no hold."""
    client, ctx, r = await relay(saved=False)
    ctx.geometry[PV] = ([16, 6], 192, 1)
    await tick(r)
    ctx.geometry[PV] = ([16, 6], 192, 2)
    await tick(r)
    assert not r.holds
    await _get(client, "a", form="full")  # opens the monitor
    await ctx.post(PV, frame(np.arange(96, dtype=np.uint16).reshape(6, 16), 3))
    resp = await _get(client, "a", form="full")
    assert resp.status == 503
    assert "larger than the settings" in await resp.text()


async def test_a_stopped_writer_is_no_hold_whatever_its_last_frame(relay) -> None:
    _, ctx, r = await relay()
    ctx.geometry[PV] = ([16, 6], 192, 1)
    await tick(r)
    ctx.geometry[PV] = ([16, 6], 192, 2)
    await tick(r)
    assert "CAM" in r.holds
    await tick(r)  # uniqueId still 2: stopped on its oversized frame
    assert not r.holds


@pytest.mark.parametrize(
    ("hz", "delta", "dt", "held"),
    [
        (0.5, 5, 10.0, False),  # 0.5 Hz: exact from the stamps
        (1, 2, 2.0, False),
        (1, 10, 10.0, False),
        (5, 55, 10.0, False),  # 5.5 Hz: at 10 %, not beyond
        (5, 56, 10.0, True),  # 5.6 Hz: no slack with stamps
        (5, 120, 10.0, True),  # a scan run at 12 Hz
    ],
)
async def test_the_rate_from_stamps_is_exact(relay, hz, delta, dt, held) -> None:
    """Delta uniqueId over the frames' stamps, against acquisition_hz x 1.1."""
    _, ctx, r = await relay(acquisition_hz=hz, max_display_hz=None)
    ctx.geometry[PV] = ([8, 6], 96, 100, 1_700_000_000.25)
    await tick(r)
    ctx.geometry[PV] = ([8, 6], 96, 100 + delta, 1_700_000_000.25 + dt)
    await tick(r, wall_s=1000)  # wall time that would say otherwise is unused
    assert ("CAM" in r.holds) is held
    assert r.rate_source["CAM"] == "stamps"


@pytest.mark.parametrize(
    ("hz", "delta", "wall", "stamps", "held"),
    [
        (0.5, 6, 10.0, (0.0, 0.0), False),  # 0.5 Hz, a 10 s tick that caught 6
        (1, 3, 2.0, (0.0, 0.0), False),  # 1 Hz, a 2 s tick that caught 3
        (1, 11, 10.0, (0.0, 0.0), False),  # 1 Hz, a 10 s tick that caught 11
        (1, 30, 10.0, (0.0, 0.0), True),  # a 1 Hz writer at 3 Hz, stamps unset
        (1, 30, 10.0, (5.0, 5.0), True),  # ... stamps set but not moving
    ],
)
async def test_unset_stamps_fall_back_to_wall_time(
    relay, caplog, hz, delta, wall, stamps, held
) -> None:
    """(Delta - 1) over the wall time between the gets; logged once per writer."""
    client, ctx, r = await relay(acquisition_hz=hz, max_display_hz=None)
    ctx.geometry[PV] = ([8, 6], 96, 100, stamps[0])
    await tick(r)
    ctx.geometry[PV] = ([8, 6], 96, 100 + delta, stamps[1])
    with caplog.at_level("WARNING", logger="geecs_frame_relay"):
        await tick(r, wall_s=wall)
        ctx.geometry[PV] = ([8, 6], 96, 100 + delta, stamps[1])
        await tick(r, wall_s=wall)  # stopped
        ctx.geometry[PV] = ([8, 6], 96, 100 + 2 * delta, stamps[1])
        await tick(r, wall_s=wall)
    assert ("CAM" in r.holds) is held
    assert caplog.text.count("measured by the guard's wall time") == 1
    status = await (await client.get("/status")).json()
    assert status["writers"]["CAM"]["rate_source"] == "wall"


async def test_a_frame_with_no_size_is_checked_on_its_dimensions(relay) -> None:
    """uncompressedSize 0 is unset: the frame is still checked, w x h x bpp."""
    _, ctx, r = await relay(bytes_per_pixel=1)
    ctx.geometry[PV] = ([8, 6], 0, 1)
    await tick(r)
    ctx.geometry[PV] = ([8, 6], 0, 2)
    await tick(r)
    assert not r.holds
    ctx.geometry[PV] = ([16, 6], 0, 3)
    await tick(r)
    assert "96 bytes" in r.holds["CAM"]  # 16 x 6 x 1 byte, beyond 8 x 6


async def test_an_ioc_restart_is_a_first_tick(relay) -> None:
    """Down, back with no frame, then frames past the reservation: one hold, later."""
    _, ctx, r = await relay()
    ctx.geometry[PV] = ([8, 6], 96, 12345, 100.0)
    await tick(r)
    ctx.geometry[PV] = TimeoutError()
    await tick(r)
    assert "CAM" not in r.seen
    ctx.geometry[PV] = ([], 0, 0, 0.0)  # back, no frame yet
    await tick(r)
    assert not r.holds
    ctx.geometry[PV] = ([16, 6], 192, 1, 200.0)  # a new frame past the reservation
    await tick(r)
    assert "CAM" in r.holds


async def test_an_empty_frame_is_no_frame_whatever_its_counter(relay) -> None:
    _, ctx, r = await relay()
    ctx.geometry[PV] = ([8, 6], 96, 3, 1.0)
    await tick(r)
    ctx.geometry[PV] = ([], 96, 5, 2.0)  # no dimension, a moved counter
    await tick(r)
    assert not r.holds


async def test_a_counter_that_went_back_is_a_first_tick(relay) -> None:
    _, ctx, r = await relay()
    ctx.geometry[PV] = ([16, 6], 192, 12345, 100.0)
    await tick(r)
    ctx.geometry[PV] = ([16, 6], 192, 3, 0.5)  # restarted between two ticks
    await tick(r)
    assert not r.holds
    ctx.geometry[PV] = ([16, 6], 192, 4, 0.7)
    await tick(r)
    assert "CAM" in r.holds


async def test_a_held_writer_that_becomes_unreachable_is_no_hold(relay) -> None:
    """Unreachable writes nothing the relay can see: it clears a hold."""
    _, ctx, r = await relay()
    ctx.geometry[PV] = ([16, 6], 192, 1)
    await tick(r)
    ctx.geometry[PV] = ([16, 6], 192, 2)
    await tick(r)
    assert "CAM" in r.holds
    ctx.geometry[PV] = TimeoutError()
    await tick(r)
    assert not r.holds and "CAM" in r.unreachable


async def test_the_guard_waits_one_timeout_for_any_number_of_down_writers(
    relay,
) -> None:
    _, ctx, r = await relay(writers=OTHER_WRITER, relay={"guard_period_s": 0.2})

    async def hang(pv, request=None):
        await asyncio.sleep(60)

    ctx.get = hang
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await r.guard()
    assert loop.time() - t0 < 0.35  # one 0.2 s timeout, not two
    assert set(r.unreachable) == {"CAM", "OTHER"}


async def test_transitions_are_logged(relay, caplog) -> None:
    _, ctx, r = await relay()
    ctx.geometry[PV] = TimeoutError()
    with caplog.at_level("WARNING", logger="geecs_frame_relay"):
        await tick(r)
        ctx.geometry[PV] = ([16, 6], 192, 1)
        await tick(r)
        ctx.geometry[PV] = ([16, 6], 192, 2)
        await tick(r)
        await tick(r)
    text = caplog.text
    assert "unreachable: TimeoutError" in text and "unreachable cleared" in text
    assert "hold: relay on hold" in text and "hold cleared" in text


async def test_an_unreachable_writer_is_shown_not_held(relay) -> None:
    client, ctx, r = await relay()
    ctx.geometry[PV] = TimeoutError()
    await tick(r)
    assert not r.holds
    status = await (await client.get("/status")).json()
    assert status["hold"] == []
    assert status["writers"]["CAM"]["unreachable"].startswith("TimeoutError")
    assert status["budget"]["fits"] and "burst" in status["budget"]
    ctx.geometry[PV] = ([8, 6], 96, 1)
    await tick(r)
    status = await (await client.get("/status")).json()
    assert status["writers"]["CAM"]["unreachable"] is None


async def test_a_hold_that_begins_during_a_render_withholds_its_frame(
    relay, monkeypatch
) -> None:
    client, ctx, r = await relay()
    gate = Gate(monkeypatch)
    pending = await _paused(client, ctx, gate)
    ctx.geometry[PV] = ([16, 6], 192, 1)  # wider than the 8x6 reservation
    await tick(r)
    ctx.geometry[PV] = ([16, 6], 192, 2)
    await tick(r)
    gate.go.set()
    resp = await pending
    assert resp.status == 503 and "rule 7" in await resp.text()
    assert r.sent_frames == 0
