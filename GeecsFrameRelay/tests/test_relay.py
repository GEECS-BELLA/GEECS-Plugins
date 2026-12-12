"""The relay over HTTP: caps, refusals, rate, forms, watched-only monitors."""

from __future__ import annotations

import asyncio
import gzip

import numpy as np
import pytest

from geecs_frame_relay.contract import HEADERS, REFUSAL_KEYS
from geecs_frame_relay.relay import RELAY_KEY, make_app
from tests.conftest import FakeContext, frame, make_settings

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


async def test_no_second_frame_within_a_period(relay) -> None:
    client, ctx, _ = await relay()
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS, number=1))
    first = await _get(client, "a", form="full")
    assert first.status == 200
    await ctx.post(PV, frame(PIXELS, number=2))
    # Newer frame posted, but within the 0.5 s period: nothing new.
    assert (await _get(client, "a", form="full")).status == 204
    # And the frame already sent is never re-sent, with or without since.
    assert (
        await _get(client, "a", form="full", since=first.headers["X-Frame-Token"])
    ).status == 204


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


async def test_a_camera_with_a_declared_ratio_is_gzip_only(relay) -> None:
    client, ctx, r = await relay(compression_ratio=0.3)
    resp = await _get(client, "a", form="full")  # identity only
    assert resp.status == 406
    assert not r.cameras["CAM"].streams  # a 406 holds no stream
    assert ctx.open_monitors(PV) == 0
    resp = await client.get(
        "/frame/CAM",
        params={"viewer": "a", "form": "full"},
        headers={"Accept-Encoding": "gzip"},
    )
    assert resp.status == 503  # watched now, no frame yet
    await ctx.post(PV, frame(PIXELS))
    resp = await client.get(
        "/frame/CAM",
        params={"viewer": "a", "form": "full"},
        headers={"Accept-Encoding": "gzip"},
        auto_decompress=False,
    )
    assert resp.headers["X-Frame-Encoding"] == "gzip"


async def test_an_unbinned_overview_says_none(relay) -> None:
    client, ctx, _ = await relay(min_bin=1)
    await _get(client, "a", bin="1")
    await ctx.post(PV, frame(PIXELS))
    resp = await _get(client, "a", bin="1")
    assert resp.headers["X-Frame-Bin-Mode"] == "none"


async def test_switching_forms_never_beats_the_5_hz_ceiling(relay) -> None:
    """Inside 1/5 s of its last frame a stream gets nothing, even on a new form."""
    client, ctx, r = await relay(acquisition_hz=30, max_display_hz=5)
    await _get(client, "a", form="full")
    await ctx.post(PV, frame(PIXELS))
    assert (await _get(client, "a", form="full", rate="30")).status == 200
    stream = r.cameras["CAM"].streams["a"]
    stream.last_sent -= 0.195  # past the 0.95 slack of a 5 Hz period, inside 1/5 s
    resp = await _get(client, "a", form="region", region="0,0,2,2", rate="30")
    assert resp.status == 204
