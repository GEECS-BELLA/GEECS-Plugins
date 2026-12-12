# /// script
# requires-python = ">=3.11"
# dependencies = ["aiohttp>=3.10,<4", "numpy>=1.24", "p4p>=4.2,<5"]
# ///
"""Serve watched local camera PVs as bounded, shared uint16 overviews."""

import argparse
import asyncio
import gzip
import json
import math
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aiohttp import web
from p4p.client.asyncio import Context
from p4p.client.raw import Finished


def encode(value, edge, full):
    """Encode a raw mono frame and return its overview geometry and counts."""
    dims = value["dimension"]
    pixels = np.asarray(value["value"])
    if (
        value["codec.name"]
        or len(dims) != 2
        or pixels.dtype not in (np.uint8, np.uint16)
    ):
        raise ValueError("Expected an uncompressed unsigned mono image")
    w, h = (int(d["size"]) for d in dims)
    if min(w, h) < 1 or w * h != pixels.size or pixels.size > 32_000_000:
        raise ValueError("Invalid or oversized camera geometry")
    data = pixels.reshape(h, w)
    # Peak pooling preserves a single saturated pixel, including partial edge bins.
    step = max(1, math.ceil(max(w, h) / edge)) if edge else 1
    if step > 1:
        data = np.maximum.reduceat(data, np.arange(0, w, step), axis=1)
        data = np.maximum.reduceat(data, np.arange(0, h, step), axis=0)
    raw = data.astype("<u2", copy=False).tobytes()
    packed = gzip.compress(raw, compresslevel=1, mtime=0)
    stamp = value["timeStamp"]
    meta = {
        "width": data.shape[1],
        "height": data.shape[0],
        "fullScale": full,
        "sourceShape": [w, h],
        "step": step,
        "frame": int(value["uniqueId"]),
        "dimensions": [
            {k: int(d[k]) for k in ("offset", "binning", "reverse")} for d in dims
        ],
        "stamp": stamp["secondsPastEpoch"] + stamp["nanoseconds"] / 1e9,
    }
    return meta, raw, packed if len(packed) < len(raw) else None


@dataclass
class Representation:
    """Cached output and rate cap for one requested size."""

    packet: tuple | None = None
    key: tuple | None = None
    next_encode: float = 0.0
    touched: float = 0.0


class Camera:
    """Own a watched source and share its latest encoded overview."""

    def __init__(self, pv, edge, hz, full, encoder_slots):
        self.encoder_slots = encoder_slots
        self.pv, self.edge, self.period, self.full = pv, edge, 1 / hz, full
        self.monitor = self.value = None
        self.outputs = {}
        self.status = "Waiting for camera"
        self.touched = 0
        self.epoch = self.encodes = 0
        self.lock = asyncio.Lock()

    def stop(self):
        """Drop the monitor, held value and encoded frame."""
        self.epoch += 1
        if self.monitor:
            self.monitor.close()
        self.monitor = self.value = None
        self.outputs = {}
        self.status = "Waiting for camera"

    def expire(self, now):
        """Release idle representation buffers, and the monitor when all viewers leave."""
        if now - self.touched > 5:
            self.stop()
        else:
            for edge, output in list(self.outputs.items()):
                if now - output.touched > 5:
                    del self.outputs[edge]

    def watch(self, context):
        """Start one monitor and renew its idle lease."""
        self.touched = time.monotonic()
        if self.monitor is not None:
            return

        async def updated(value):
            if self.monitor is not subscription:
                return
            if isinstance(value, Finished):
                self.stop()
                self.status = "Camera monitor ended; reconnecting"
            elif isinstance(value, Exception):
                self.epoch += 1
                self.value = None
                self.outputs.clear()
                self.status = "Camera disconnected"
            else:
                # Hold the owning p4p Value, never a borrowed numpy view on its own.
                self.value = value

        subscription = context.monitor(self.pv, updated, notify_disconnect=True)
        self.monitor = subscription

    async def latest(self, *, native=False):
        """Encode at most once per period across all viewers."""
        async with self.lock:
            edge = None if native else self.edge
            output = self.outputs.setdefault(edge, Representation())
            v = self.value
            now = time.monotonic()
            output.touched = now
            if v is not None and now >= output.next_encode:
                output.next_encode = now + self.period
                epoch = self.epoch
                try:
                    key = (
                        v["uniqueId"],
                        v["timeStamp.secondsPastEpoch"],
                        v["timeStamp.nanoseconds"],
                    )
                    if key != output.key:
                        async with self.encoder_slots:
                            meta, raw, packed = await asyncio.to_thread(
                                encode, v, edge, self.full
                            )
                        if epoch == self.epoch:
                            output.packet = (
                                uuid.uuid4().hex,
                                json.dumps(meta),
                                raw,
                                packed,
                            )
                            output.key = key
                            self.encodes += 1
                except (ValueError, TypeError, KeyError, OverflowError) as exc:
                    output.packet = output.key = None
                    self.status = str(exc)
            return self.outputs[edge].packet if edge in self.outputs else None


class CameraHost:
    """One host process and its finite set of local image sources."""

    def __init__(self, config):
        self.config = config
        self.context = None
        self.cameras = {}
        encoder_slots = asyncio.Semaphore(2)
        self.transfers = asyncio.Semaphore(32)
        for name, spec in config["cameras"].items():
            edge, hz, full = spec["edge"], spec["hz"], spec["fullScale"]
            if not (1 <= edge <= 4096 and 0 < hz <= 30 and 0 < full <= 65535):
                raise ValueError(f"Invalid overview settings for {name}")
            self.cameras[name] = Camera(spec["pv"], edge, hz, full, encoder_slots)

    async def lifespan(self, _):
        """Open one local client context and release unwatched cameras."""
        self.context = Context(
            "pva",
            nt=False,
            useenv=False,
            conf={
                "EPICS_PVA_AUTO_ADDR_LIST": "NO",
                "EPICS_PVA_ADDR_LIST": self.config["localDiscovery"],
            },
        )

        async def reap():
            while True:
                await asyncio.sleep(1)
                for cam in self.cameras.values():
                    if cam.monitor:
                        cam.expire(time.monotonic())

        task = asyncio.create_task(reap())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            for cam in self.cameras.values():
                cam.stop()
            self.context.close()

    def _response_headers(self, request):
        headers = {"Cache-Control": "no-store", "Vary": "Origin, Accept-Encoding"}
        origin = request.headers.get("Origin")
        if origin and origin not in self.config["origins"]:
            raise web.HTTPForbidden()
        if origin:
            headers.update(
                {
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Expose-Headers": "X-Frame, X-Token",
                }
            )
        return headers

    async def _frame(self, request, headers):
        cam = self.cameras.get(request.match_info["name"])
        if cam is None:
            raise web.HTTPNotFound(headers=headers)
        cam.watch(self.context)
        packet = await cam.latest(native=request.query.get("size") == "native")
        if packet is None:
            return web.Response(status=503, text=cam.status, headers=headers)
        token, meta, raw, packed = packet
        if request.query.get("since") == token:
            return web.Response(status=204, headers=headers)
        headers.update({"X-Token": token, "X-Frame": meta})
        # Browsers send gzip; clients can request identity for direct pixel comparison.
        encodings = [
            part.strip()
            for part in request.headers.get("Accept-Encoding", "").split(",")
        ]
        if packed is not None and "gzip" in encodings:
            headers["Content-Encoding"] = "gzip"
            raw = packed
        return web.Response(
            body=raw, content_type="application/octet-stream", headers=headers
        )

    async def transfer(self, request):
        """Serve one response within the process transfer budget."""
        # Hold a slot until the socket drains. A slow wall cannot retain an
        # unbounded sequence of old frame buffers while newer frames arrive.
        headers = self._response_headers(request)
        if self.transfers.locked():
            raise web.HTTPServiceUnavailable(text="Host busy", headers=headers)
        async with self.transfers:
            response = await self._frame(request, headers)
            try:
                async with asyncio.timeout(4):
                    await response.prepare(request)
                    await response.write_eof()
            except TimeoutError as exc:
                if request.transport is not None:
                    request.transport.abort()
                raise ConnectionResetError("Frame transfer timed out") from exc
            return response


def app(config):
    """Build the read-only camera host application."""
    host = CameraHost(config)
    service = web.Application()
    service.cleanup_ctx.append(host.lifespan)
    service.router.add_get("/frame/{name}", host.transfer, allow_head=False)
    return service


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8891)
    args = parser.parse_args()
    web.run_app(
        app(json.loads(args.config.read_text())), host=args.bind, port=args.port
    )
