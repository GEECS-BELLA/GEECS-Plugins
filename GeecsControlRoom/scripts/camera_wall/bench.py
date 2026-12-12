# /// script
# requires-python = ">=3.11"
# dependencies = ["aiohttp", "numpy", "p4p", "playwright", "pillow"]
# ///
"""Run four simulated PVA cameras, the host service, the Control Room, and Chromium."""

import argparse
import asyncio
import json
import io
import os
import socket
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from subprocess import Popen

import aiohttp
import numpy as np
from aiohttp import web
from PIL import Image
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
    mjpg_port = port()
    for tile in tiles:
        tile["mjpg_url"] = f"http://127.0.0.1:{mjpg_port}/mjpg/{tile['name']}"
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

    start(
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
    return host_url, wall_url, tiles, spots, pvs, mjpg_port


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


async def _preview_server(tiles, spots, port):
    """Stream actual multipart JPEG parts from a separate loopback origin."""
    images = {}
    for tile, spot in zip(tiles, spots, strict=True):
        output = io.BytesIO()
        Image.fromarray((spot >> 4).astype(np.uint8)).resize((512, 512)).save(
            output, "JPEG"
        )
        images[tile["name"]] = output.getvalue()

    async def serve(request):
        jpeg = images[request.match_info["name"]]
        response = web.StreamResponse(
            headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"}
        )
        await response.prepare(request)
        part = (
            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
            + str(len(jpeg)).encode()
            + b"\r\n\r\n"
            + jpeg
            + b"\r\n"
        )
        try:
            while True:
                await response.write(part)
                await asyncio.sleep(0.2)
        except ConnectionResetError:
            return response

    app = web.Application()
    app.router.add_get("/mjpg/{name}", serve)
    runner = web.AppRunner(app, shutdown_timeout=1)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return runner


async def _panel(page):
    await page.wait_for_function(
        "document.images.length === 4 && Array.from(document.images).every(img => img.naturalWidth > 0)"
    )
    geometry = await page.locator(".camera-tile").evaluate_all(
        "(tiles) => tiles.map(t => [t.offsetTop, t.getBoundingClientRect().width])"
    )
    assert len({top for top, _ in geometry}) == 1
    assert sum(width for _, width in geometry) >= 0.98 * page.viewport_size["width"]


async def _check_pixels(client, tile, spot, page, index):
    url = tile["url"] + "?size=native"
    async with client.get(url, headers={"Accept-Encoding": "identity"}) as res:
        raw = await res.read()
        meta = json.loads(res.headers["X-Frame"])
        assert "Content-Encoding" not in res.headers and meta["step"] == 1
    expected = spot[(meta["frame"] + index) % 4]
    assert np.array_equal(np.frombuffer(raw, "<u2").reshape(expected.shape), expected)
    async with client.get(url, headers={"Accept-Encoding": "gzip"}) as res:
        assert await res.read() == raw
    y, x = np.unravel_index(expected.argmax(), expected.shape)
    canvas = page.locator("canvas")
    drawn = await canvas.evaluate(
        "(c, [x,y]) => c.getContext('2d').getImageData(x,y,1,1).data[0]",
        [int(x), int(y)],
    )
    assert drawn == round(int(expected[y, x]) * 255 / 4095)
    await page.get_by_role("slider").fill("1000")
    assert (
        await canvas.evaluate(
            "(c, [x,y]) => c.getContext('2d').getImageData(x,y,1,1).data[0]",
            [int(x), int(y)],
        )
        == 255
    )


async def _target_readbacks(page):
    """Stub only the registry and scalar Hare feed in the loopback bench."""
    values = dict(
        width=1024,
        height=1024,
        transform="None",
        crosshair1_use=1,
        crosshair1_x=260,
        crosshair1_y=300,
        crosshair1_sx=100,
        crosshair1_sy=80,
        crosshair1_r=255,
        crosshair1_g=0,
        crosshair1_b=0,
    )

    async def roles(route):
        camera = route.request.url.split("/")[-1]
        await route.fulfill(
            json={"roles": [{"role": key, "pv": camera + ":" + key} for key in values]}
        )

    def socket(ws):
        def receive(message):
            pvs = json.loads(message)["pvNames"]
            ws.send(
                json.dumps(
                    {
                        "type": "initial",
                        "data": {
                            pv: {"connected": True, "value": values[pv.split(":")[-1]]}
                            for pv in pvs
                        },
                    }
                )
            )

        ws.on_message(receive)

    await page.route("**/api/devices/*", roles)
    await page.route_web_socket("**/ws/pvs*", socket)


async def _exercise(
    args, browser, client, host_url, wall_url, tiles, spots, pvs, publisher
):
    page = await browser.new_page(viewport={"width": 1440, "height": 900})
    await _target_readbacks(page)
    requests = []
    page.on("request", lambda req: requests.append(req.url))
    await page.goto(wall_url + "/camera-wall", wait_until="domcontentloaded")
    await _panel(page)
    await page.wait_for_function(
        "document.querySelectorAll('.aim path[d]').length === 4"
    )
    marker = page.locator(".aim path").first
    assert await marker.get_attribute("d") == "M210.5 300.5h100 M260.5 260.5v80"
    await page.get_by_label("Color map").select_option("viridis")
    screenshot = Image.open(
        io.BytesIO(await page.locator(".wall-image").first.screenshot())
    ).convert("RGB")
    r, g, b = screenshot.getpixel((10, 10))
    assert b > g and r > g, (r, g, b)
    if args.screenshot:
        await page.locator(".camera-wall").screenshot(path=args.screenshot)
    await asyncio.sleep(args.seconds)
    assert not any(url.startswith(host_url) for url in requests)
    assert all(tile["mjpg_url"] in requests for tile in tiles)
    publisher.cancel()
    await asyncio.gather(publisher, return_exceptions=True)
    for i, tile in enumerate(tiles):
        requests.clear()
        await page.get_by_role(
            "link", name="Inspect " + tile["label"] + " in 16-bit"
        ).click()
        await page.locator("canvas").wait_for(state="visible")
        assert all(
            url.startswith(tile["url"] + "?size=native")
            for url in requests
            if url.startswith(host_url)
        )
        assert any(url.startswith(tile["url"] + "?size=native") for url in requests)
        await page.locator(".aim path[d]").wait_for(state="attached")
        if i == 0:
            assert await page.get_by_label("Color map").input_value() == "viridis"
            await page.get_by_label("Color map").select_option("grey")
        await _check_pixels(client, tile, spots, page, i)
        if i == 0:
            await page.get_by_text("Held frame", exact=True).wait_for()
            first = next(iter(pvs.values()))
            first.close()
            await page.get_by_text("Camera disconnected", exact=True).wait_for()
            first.open(frame(spots[0], 99999))
            await page.locator("footer").get_by_text("Frame 99999").wait_for()
        await page.get_by_role("link", name="Camera panel").click()
        await _panel(page)
    requests.clear()
    await asyncio.sleep(1.2)
    assert not any(url.startswith(host_url) for url in requests)
    print(
        "Four direct MJPG1 previews; zero relay requests on the panel; all four native inspector arrays, levels, return navigation and reconnect verified."
    )


async def run(args, stack):
    """Exercise MJPG1 previews and compare native inspector pixels end to end."""
    host_url, wall_url, tiles, spots, pvs, mjpg_port = _start_services(args, stack)
    async with aiohttp.ClientSession() as client, async_playwright() as pw:
        await _wait_ready(client, wall_url)
        publisher = asyncio.create_task(_acquire(pvs, spots))
        try:
            browser = await pw.chromium.launch(executable_path=args.chromium)
            preview = await _preview_server(tiles, spots, mjpg_port)
            try:
                await _exercise(
                    args,
                    browser,
                    client,
                    host_url,
                    wall_url,
                    tiles,
                    spots,
                    pvs,
                    publisher,
                )
            finally:
                await browser.close()
                await preview.cleanup()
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
