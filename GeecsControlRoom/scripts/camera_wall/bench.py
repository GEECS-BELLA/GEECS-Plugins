# /// script
# requires-python = ">=3.11"
# dependencies = ["aiohttp", "numpy", "p4p", "playwright", "psutil"]
# ///
"""Run four simulated PVA cameras, the host service, the Control Room, and Chromium."""

import argparse
import asyncio
import json
import os
import socket
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from subprocess import Popen

import aiohttp
import numpy as np
import psutil
from p4p.nt import NTNDArray
from p4p.server import Server
from p4p.server.thread import SharedPV
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent


def port():
    """Choose an available loopback TCP port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def frame(data, seq):
    """Wrap counts with the acquisition time and source ID."""
    value = NTNDArray().wrap(data)
    value["uniqueId"] = seq
    stamp = time.time_ns()
    value["timeStamp.secondsPastEpoch"], value["timeStamp.nanoseconds"] = divmod(
        stamp, 10**9
    )
    return value


def _start_services(args, stack):
    host_url, wall_url = [f"http://127.0.0.1:{port()}" for _ in range(2)]
    host = json.loads((HERE / "host.example.json").read_text())
    tiles = json.loads((HERE / "wall.example.json").read_text())
    temp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    host["origins"] = [wall_url]
    for tile in tiles:
        tile["url"] = host_url + "/frame/" + tile["name"]
    (temp / "wall.json").write_text(json.dumps(tiles))
    y, x = np.ogrid[-1:1:1024j, -1:1:1024j]
    rng = np.random.default_rng(42)
    spots = [
        (
            3400 * np.exp(-((x - i * 0.1) ** 2 + y * y) * 13)
            + rng.integers(0, 30, (1024, 1024))
        ).astype(np.uint16)
        for i in range(4)
    ]
    pvs = {
        spec["pv"]: SharedPV(initial=frame(img, 1))
        for spec, img in zip(host["cameras"].values(), spots, strict=False)
    }
    server = Server(
        providers=[pvs],
        conf={
            "EPICS_PVAS_INTF_ADDR_LIST": "127.0.0.1",
            "EPICS_PVAS_SERVER_PORT": "0",
            "EPICS_PVAS_BROADCAST_PORT": "0",
        },
        useenv=False,
    )
    stack.callback(server.stop)
    env = dict(
        os.environ,
        EPICS_PVA_AUTO_ADDR_LIST="NO",
        EPICS_PVA_ADDR_LIST=f"127.0.0.1:{server.conf()['EPICS_PVAS_BROADCAST_PORT']}",
    )
    host["localDiscovery"] = env["EPICS_PVA_ADDR_LIST"]
    (temp / "host.json").write_text(json.dumps(host))

    def start(cmd, env):
        proc = Popen(cmd, env=env, stdout=args.log, stderr=args.log)
        stack.callback(proc.wait, 10)
        stack.callback(proc.terminate)
        return proc

    worker = start(
        [
            sys.executable,
            str(HERE / "host.py"),
            str(temp / "host.json"),
            "--port",
            host_url.split(":")[-1],
        ],
        env,
    )
    env.update(
        GEECS_CONTROL_ROOM_EXPERIMENT="bench",
        GEECS_CONTROL_ROOM_CONFIGS_ROOT=str(temp),
        GEECS_CONTROL_ROOM_READ_KEY="bench",
        GEECS_CONTROL_ROOM_CANOPY_URL=wall_url,
        GEECS_CONTROL_ROOM_CAMERA_WALL=str(temp / "wall.json"),
        GEECS_CONTROL_ROOM_PORT=wall_url.split(":")[-1],
    )
    start([args.room_python, "-m", "geecs_control_room"], env)
    return host_url, wall_url, tiles, spots, pvs, worker


async def _wait_ready(client, wall_url):
    for _ in range(150):
        try:
            async with client.get(wall_url + "/healthz") as response:
                if response.ok:
                    break
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.1)
    else:
        raise RuntimeError("Control Room did not start")


async def _acquire(pvs, spots):
    seq = 1
    while True:
        seq += 1
        for i, pv in enumerate(pvs.values()):
            pv.post(frame(spots[(seq + i) % 4], seq))
        await asyncio.sleep(0.1)


async def _measure(args, browser, worker, host_url, wall_url):
    counts = Counter()

    def response_seen(response):
        if response.url.startswith(host_url) and response.status == 200:
            counts["host_bytes"] += int(response.headers["content-length"])
            counts["frames"] += 1
        elif response.url.startswith(wall_url):
            counts["room_requests"] += 1

    pages = []
    process = psutil.Process(worker.pid)
    for viewers in (1, 2):
        page = await browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("response", response_seen)
        await page.goto(wall_url + "/camera-wall")
        await page.wait_for_function(
            "document.querySelectorAll('canvas:not([hidden])').length === 4"
        )
        geometry = await page.locator("canvas").evaluate_all(
            "(tiles) => tiles.map(t => [t.offsetTop, t.getBoundingClientRect().width])"
        )
        assert len({top for top, _ in geometry}) == 1
        assert sum(width for _, width in geometry) >= 0.98 * page.viewport_size["width"]
        assert await page.locator("html[data-theme=bella][data-mode=dark]").count() == 1
        pages.append(page)
        if args.screenshot and viewers == 1:
            await page.locator(".camera-wall").screenshot(path=args.screenshot)
        counts.clear()
        process.cpu_percent()
        start_time = time.monotonic()
        await asyncio.sleep(args.seconds)
        elapsed = time.monotonic() - start_time
        measured = dict(
            viewers=viewers,
            seconds=round(elapsed, 2),
            **counts,
            host_Mbps=round(8 * counts["host_bytes"] / elapsed / 1e6, 2),
            host_cpu_pct=process.cpu_percent(),
            host_rss_MiB=round(process.memory_info().rss / 2**20, 1),
        )
        print(json.dumps(measured), flush=True)
        assert counts["frames"] >= 4 * viewers and counts["room_requests"] == 0
    return pages


async def _check_pixels(client, tiles, spots, page):
    for i, tile in enumerate(tiles):
        async with client.get(
            tile["url"], headers={"Accept-Encoding": "identity"}
        ) as res:
            raw = await res.read()
            meta = json.loads(res.headers["X-Frame"])
            assert "Content-Encoding" not in res.headers
        expected = (
            spots[(meta["frame"] + i) % 4].reshape(512, 2, 512, 2).max(axis=(1, 3))
        )
        assert np.array_equal(np.frombuffer(raw, "<u2").reshape(512, 512), expected)
        async with client.get(tile["url"], headers={"Accept-Encoding": "gzip"}) as res:
            assert (
                res.headers.get("Content-Encoding") == "gzip"
                and await res.read() == raw
            )
        y, x = np.unravel_index(expected.argmax(), expected.shape)
        drawn = (
            await page.locator("canvas")
            .nth(i)
            .evaluate(
                "(canvas, [x,y]) => Array.from(canvas.getContext('2d').getImageData(x,y,1,1).data)",
                [int(x), int(y)],
            )
        )
        level = round(int(expected[y, x]) * 255 / 4095)
        assert drawn == [level, level, level, 255]


async def run(args, stack):
    """Measure browser egress and compare decoded camera pixels end to end."""
    host_url, wall_url, tiles, spots, pvs, worker = _start_services(args, stack)
    async with aiohttp.ClientSession() as client, async_playwright() as pw:
        await _wait_ready(client, wall_url)
        publisher = asyncio.create_task(_acquire(pvs, spots))
        try:
            browser = await pw.chromium.launch(executable_path=args.chromium)
            pages = await _measure(args, browser, worker, host_url, wall_url)
            publisher.cancel()
            await asyncio.sleep(4)
            for page in pages:
                assert await page.get_by_text("Held frame", exact=True).count() == 4
            await _check_pixels(client, tiles, spots, pages[0])
            first = next(iter(pvs.values()))
            first.close()
            chip = pages[0].locator(".camera-wall .chip").first
            await chip.get_by_text("Camera disconnected").wait_for(timeout=10000)
            first.open(frame(spots[0], 99999))
            await (
                pages[0]
                .locator(".camera-wall footer")
                .first.get_by_text("Frame 99999")
                .wait_for(timeout=10000)
            )
            await browser.close()
            print(
                "All four images, browser levels, held state and PVA reconnect verified."
            )
        finally:
            publisher.cancel()
            await asyncio.gather(publisher, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room-python", required=True)
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--screenshot")
    parser.add_argument("--log", type=argparse.FileType("w"), default=sys.stderr)
    with ExitStack() as stack:
        asyncio.run(run(parser.parse_args(), stack))
