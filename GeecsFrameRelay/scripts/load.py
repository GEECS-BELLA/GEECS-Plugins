"""Open N streams per camera on a relay and measure what arrives.

Run from a lab host other than the camera host under test (its NIC is the
one measured). Per camera: frames, body bytes (not headers, not the 204
polls), the compression ratio (body / raw bytes), frame age at arrival by
this host's clock (so it includes the offset between this host's clock and
the camera host's: record the offset beside the result), the relay's own
age at send, and how a stream past the cap is answered. Beside the totals:
the worst single frame's ratio and the largest body, every error counted by
status, and the failures beside the age percentiles (which cover delivered
frames only). JSON on stdout.

    python load.py http://<relay>:8890 --streams 3 --seconds 60 [--identity]
        [--cameras A,B] [--form overview|full|region] [--bin 2] [--probe-extra]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import aiohttp


async def _error(stats: dict, key: str, text: str) -> None:
    """Count one failure under its status (or exception), keeping the last text."""
    entry = stats["errors"].setdefault(key, {"count": 0, "last": ""})
    entry["count"] += 1
    entry["last"] = text[:200]
    stats["failures"] += 1


async def stream(session, base, cam, viewer, args, stats, stop):
    """One viewer polling one camera at its granted rate until ``stop``."""
    token = ""
    params = {"viewer": viewer, "form": args.form, "who": f"load-test {viewer}"}
    if args.form == "overview":
        params["bin"] = str(args.bin)
    if args.form == "region":
        params["region"] = args.region
    if args.rate:
        params["rate"] = str(args.rate)
    headers = {"Accept-Encoding": "identity" if args.identity else "gzip"}
    period = 0.5
    while not stop.is_set():
        q = dict(params, since=token) if token else params
        t = time.monotonic()
        stats["requests"] += 1
        try:
            async with session.get(
                f"{base}/frame/{cam}", params=q, headers=headers, auto_decompress=False
            ) as r:
                body = await r.read()
                if r.status == 200:
                    h = r.headers
                    token = h["X-Frame-Token"]
                    period = 1 / float(h["X-Frame-Rate"])
                    raw = int(h["X-Frame-Width"]) * int(h["X-Frame-Height"]) * 2
                    stats["frames"] += 1
                    stats["wire_bytes"] += len(body)
                    stats["raw_bytes"] += raw
                    stats["largest_body"] = max(stats["largest_body"], len(body))
                    stats["worst_ratio"] = max(stats["worst_ratio"], len(body) / raw)
                    stats["ages"].append(time.time() - float(h["X-Frame-Timestamp"]))
                    stats["send_ages"].append(float(h["X-Frame-Age"]))
                    stats["encoding"] = h["X-Frame-Encoding"]
                    stats["form"] = (
                        f"{h['X-Frame-Form']} {h['X-Frame-Width']}x{h['X-Frame-Height']} bin {h['X-Frame-Bin']}"
                    )
                elif r.status == 429:
                    stats["refused"] += 1
                    stats["refusal"] = json.loads(body)
                    return
                elif r.status != 204:
                    _error(stats, str(r.status), body.decode(errors="replace"))
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            _error(stats, type(exc).__name__, str(exc))
        # Poll at twice the granted rate; the relay answers 204 in between.
        await asyncio.sleep(max(0.0, period / 2 - (time.monotonic() - t)))
    async with session.post(f"{base}/release", params={"viewer": viewer}):
        pass


def _summary(stats: dict, seconds: float) -> dict:
    ages = stats.pop("ages")
    send_ages = stats.pop("send_ages")
    out = dict(stats)
    out["mbps"] = round(8 * stats["wire_bytes"] / seconds / 1e6, 3)
    out["ratio"] = (
        round(stats["wire_bytes"] / stats["raw_bytes"], 4)
        if stats["raw_bytes"]
        else None
    )
    out["fps"] = round(stats["frames"] / seconds, 3)
    out["worst_ratio"] = round(stats["worst_ratio"], 4) if stats["frames"] else None
    # The percentiles cover delivered frames only: the failures sit beside them.
    out["failed_fraction"] = (
        round(stats["failures"] / stats["requests"], 4) if stats["requests"] else None
    )
    for name, xs in (("age", ages), ("send_age", send_ages)):
        if xs:
            xs = sorted(xs)
            out[f"{name}_median_s"] = round(statistics.median(xs), 3)
            out[f"{name}_p95_s"] = round(xs[int(0.95 * (len(xs) - 1))], 3)
    return out


async def main() -> None:
    """Run the streams for ``--seconds`` and print the summary."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("base")
    p.add_argument("--streams", type=int, default=1)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--cameras", default="")
    p.add_argument("--form", default="full")
    p.add_argument("--bin", type=int, default=2)
    p.add_argument("--region", default="0,0,256,256")
    p.add_argument("--rate", type=float, default=0)
    p.add_argument("--identity", action="store_true", help="ask for no compression")
    p.add_argument(
        "--probe-extra",
        action="store_true",
        help="after the streams open, ask for one more per camera",
    )
    p.add_argument("--tag", default="load")
    args = p.parse_args()
    timeout = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(timeout=timeout, auto_decompress=False) as session:
        async with session.get(f"{args.base}/status") as r:
            status = await r.json()
        cams = args.cameras.split(",") if args.cameras else list(status["cameras"])
        stop = asyncio.Event()
        t0 = time.time()  # the streams count from their start
        stats = {c: [] for c in cams}
        tasks = []
        for cam in cams:
            for i in range(args.streams):
                s = {
                    "frames": 0,
                    "requests": 0,
                    "failures": 0,
                    "wire_bytes": 0,
                    "raw_bytes": 0,
                    "largest_body": 0,
                    "worst_ratio": 0.0,
                    "ages": [],
                    "send_ages": [],
                    "refused": 0,
                    "errors": {},
                    "encoding": None,
                    "form": None,
                }
                stats[cam].append(s)
                tasks.append(
                    asyncio.create_task(
                        stream(
                            session, args.base, cam, f"{args.tag}-{i}", args, s, stop
                        )
                    )
                )
        extra = {}
        if args.probe_extra:
            await asyncio.sleep(3)
            for cam in cams:
                async with session.get(
                    f"{args.base}/frame/{cam}",
                    params={
                        "viewer": f"{args.tag}-extra",
                        "form": args.form,
                        "bin": str(args.bin),
                        "region": args.region,
                        "who": "load-test extra",
                    },
                ) as r:
                    extra[cam] = {
                        "status": r.status,
                        "body": (await r.json()) if r.status == 429 else None,
                    }
                if r.status != 429:
                    async with session.post(
                        f"{args.base}/release", params={"viewer": f"{args.tag}-extra"}
                    ):
                        pass
        await asyncio.sleep(max(0.0, args.seconds - (time.time() - t0)))
        stop.set()
        await asyncio.gather(*tasks)
        seconds = time.time() - t0
    result = {
        "tag": args.tag,
        "base": args.base,
        "streams": args.streams,
        "form": args.form,
        "identity": args.identity,
        "seconds": round(seconds, 1),
        "start": t0,
        "cameras": {c: [_summary(s, seconds) for s in v] for c, v in stats.items()},
        "extra": extra,
    }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
