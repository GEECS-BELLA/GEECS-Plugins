# /// script
# requires-python = ">=3.11"
# dependencies = ["aiohttp", "numpy", "p4p", "playwright"]
# ///
"""Run four simulated PVA cameras, the host service, the Control Room, and Chromium."""

import argparse
import asyncio
import json
import os
import socket
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from subprocess import Popen

import aiohttp
import numpy as np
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


async def _target_readbacks(page):
    """Stub only the registry and scalar Hare feed in the loopback bench."""
    values = dict(
        width=401,
        height=601,
        transform="Rot90",
        crosshair1_use=1,
        crosshair1_x=0,
        crosshair1_y=600,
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


def _services(args, stack):
    folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    room_port, relay_port = port(), port()
    host = f"http://127.0.0.1:{relay_port}"
    room = f"http://127.0.0.1:{room_port}"
    tiles = json.loads((HERE / "wall.example.json").read_text())
    writers, cameras, sources = {}, {}, {}
    for i, tile in enumerate(tiles):
        pva_port = port()
        name = tile["name"]
        pv = f"test:{name}:PVA:OUTPUT"
        tile["url"] = f"{host}/frame/{name}"
        writers[name] = dict(
            pv=pv,
            pva_server=f"127.0.0.1:{pva_port}",
            max_width=601,
            max_height=401,
            acquisition_hz=5,
        )
        cameras[name] = dict(full_scale=4095, forms=["overview", "full"], stream_cap=1)
        pixels = np.zeros((401, 601), dtype=np.uint16)
        pixels[-1, -1] = 1000 - i
        sources[pv] = (SharedPV(initial=frame(pixels, 1)), pixels)
        server = Server(
            providers=[{pv: sources[pv][0]}],
            useenv=False,
            conf={
                "EPICS_PVAS_INTF_ADDR_LIST": "127.0.0.1",
                "EPICS_PVAS_SERVER_PORT": str(pva_port),
                "EPICS_PVAS_BROADCAST_PORT": str(port()),
            },
        )
        stack.callback(server.stop)
    relay_settings = dict(
        relay=dict(
            bind="127.0.0.1",
            port=relay_port,
            origins=[room],
            lab_nic="lo",
            link_mbps=1000,
        ),
        writers=writers,
        cameras=cameras,
    )
    (folder / "relay.json").write_text(json.dumps(relay_settings))
    manifest = folder / "wall.json"
    manifest.write_text(json.dumps(tiles))
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            str(HERE.parents[2] / p)
            for p in (
                "GeecsFrameRelay",
                "GeecsControlRoom",
                "GeecsWebTheme",
                "GEECS-Schemas",
            )
        ),
        GEECS_CONTROL_ROOM_EXPERIMENT="bench",
        GEECS_CONTROL_ROOM_CONFIGS_ROOT=str(folder),
        GEECS_CONTROL_ROOM_READ_KEY="bench",
        GEECS_CONTROL_ROOM_CANOPY_URL=room,
        GEECS_CONTROL_ROOM_CAMERA_WALL=str(manifest),
        GEECS_CONTROL_ROOM_PORT=str(room_port),
    )
    for command in (
        [
            args.relay_python,
            "-m",
            "geecs_frame_relay",
            "serve",
            str(folder / "relay.json"),
            "--dev-assume-link",
        ],
        [args.room_python, "-m", "geecs_control_room"],
    ):
        proc = Popen(command, env=env)
        stack.callback(proc.wait, 10)
        stack.callback(proc.terminate)
    return room, host, tiles, sources


async def _ready(client, url):
    for _ in range(100):
        try:
            async with client.get(url) as response:
                if response.ok:
                    return
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.1)
    raise RuntimeError(f"Service unavailable at {url}")


async def run(args, stack):
    """Drive all four cameras through the production relay HTTP/PVA stack."""
    room, host, tiles, sources = _services(args, stack)

    async def acquire():
        sequence = 1
        while True:
            await asyncio.sleep(0.5)
            sequence += 1
            for pv, pixels in sources.values():
                pv.post(frame(pixels, sequence))

    publisher = asyncio.create_task(acquire())
    stack.callback(publisher.cancel)
    async with aiohttp.ClientSession() as client, async_playwright() as pw:
        await _ready(client, room + "/healthz")
        await _ready(client, host + "/status")
        browser = await pw.chromium.launch(executable_path=args.chromium)
        page = await browser.new_page(viewport={"width": 1440, "height": 900})
        await _target_readbacks(page)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        seen = []
        page.on("request", lambda r: seen.append(r.url))
        await page.goto(room + "/camera-wall")
        await page.wait_for_function(
            "document.querySelectorAll('.aim path[d]').length === 4"
        )
        assert all(
            "bin 2" in s for s in await page.locator(".form").all_text_contents()
        )
        assert all(
            parse_qs(urlsplit(u).query)["form"] == ["overview"]
            for u in seen
            if "/frame/" in u
        )
        assert not any("/frame/" in u and u.startswith(room) for u in seen)
        await page.get_by_label("Color map").select_option("viridis")
        if args.screenshot:
            await page.locator(".camera-wall").screenshot(path=args.screenshot)
        await _check_overview(page, browser, room, tiles[0])
        await _inspect_each(page, client, tiles, seen)
        await page.goto("about:blank")
        await asyncio.sleep(0.5)
        async with client.get(host + "/status") as response:
            cams = (await response.json())["cameras"]
            assert all(not cam["streams"] for cam in cams.values())
        assert not errors, errors
        await browser.close()
    print(
        "Four relay overview/full switches, edge-bin overlay, cap, hold and release passed."
    )


async def _check_overview(page, browser, room, tile):
    """Check the edge-bin target and an independent viewer refused at the cap."""
    path = page.locator(".aim path").first
    points = await path.evaluate("""p => {
        const numbers = p.getAttribute('d').match(/-?[0-9]+(?:\\.[0-9]+)?/g).map(Number);
        return [numbers[3], numbers[1]];
    }""")
    # Rot90 places the bottom-right sensor pixel in the first column and
    # last row of the displayed image, each a one-source-pixel edge bin.
    assert abs(points[0] - 0.5 * 401 / 201) < 0.001
    assert abs(points[1] - 300.5 * 601 / 301) < 0.001
    other = await browser.new_page()
    await _target_readbacks(other)
    await other.goto(room + "/camera-wall")
    await other.locator("footer").first.get_by_text("camera stream cap").wait_for()
    assert "Alignment panel" in await other.locator("footer").first.inner_text()
    await other.close()

    # Inject one reported hold, then allow the real relay to answer again.
    async def hold(route):
        await route.fulfill(
            status=503,
            body="rule 7: writer over reservation",
            headers={"Access-Control-Allow-Origin": room},
        )

    await page.route(tile["url"] + "?**", hold)
    await page.locator("footer").first.get_by_text("writer over reservation").wait_for()
    await page.unroute(tile["url"] + "?**", hold)
    await page.wait_for_function(
        "!document.querySelector('footer').textContent.includes('reservation')"
    )


async def _inspect_each(page, client, tiles, seen):
    """Switch a saturated camera in place and verify the native corner count."""
    sliders = page.get_by_role("slider")
    assert await sliders.count() == len(tiles)
    await page.get_by_label("Color map").select_option("grey")
    expected = ["4095"] * len(tiles)
    for index, tile in enumerate(tiles):
        url = tile["url"]
        overview = next(u for u in reversed(seen) if u.startswith(url + "?"))
        overview_canvas = page.locator(".camera-tile canvas").nth(index)
        corner = "(c) => c.getContext('2d').getImageData(0,c.height-1,1,1).data[0]"
        assert 0 < await overview_canvas.evaluate(corner) < 128
        await sliders.nth(index).fill("900")
        assert await overview_canvas.evaluate(corner) == 255
        await page.get_by_role(
            "link", name="Inspect " + tile["label"] + " in 16-bit"
        ).click()
        await page.wait_for_function(
            "document.querySelector('.camera-tile:not([hidden]) canvas').width === 401"
        )
        full = next(u for u in reversed(seen) if u.startswith(url + "?"))
        q = parse_qs(urlsplit(full).query)
        assert (
            q["form"] == ["full"]
            and q["viewer"] == parse_qs(urlsplit(overview).query)["viewer"]
        )
        async with client.get(
            url, params={"viewer": "bench-other", "form": "full"}
        ) as response:
            assert response.status == 429
        await page.get_by_label("Color map").select_option("grey")
        assert await page.get_by_role("slider").input_value() == "900"
        await page.get_by_role("slider").fill("800")
        tile_canvas = page.locator(".camera-tile:visible canvas")
        assert (
            await tile_canvas.evaluate(
                "(c) => c.getContext('2d').getImageData(0,600,1,1).data[0]"
            )
            == 255
        )
        await page.get_by_role("link", name="Camera panel").click()
        await page.wait_for_function(
            "Array.from(document.querySelectorAll('.camera-tile canvas')).every(c=>!c.hidden && c.width===201)"
        )
        expected[index] = "800"
        assert (
            await sliders.evaluate_all("(inputs) => inputs.map(i => i.value)")
            == expected
        )
        assert await overview_canvas.evaluate(corner) == 255


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room-python", required=True)
    parser.add_argument("--relay-python", required=True)
    parser.add_argument("--chromium")
    parser.add_argument("--screenshot")
    with ExitStack() as stack:
        asyncio.run(run(parser.parse_args(), stack))
