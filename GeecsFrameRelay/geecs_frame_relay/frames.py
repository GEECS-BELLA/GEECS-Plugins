"""One NTNDArray in, one encoded frame of a form out.

Pure functions: the relay calls :func:`render` off the event loop, once per
form per period, for every viewer of that form.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass

import numpy as np

#: The largest source frame accepted, pixels (a 5 MP camera is 5.3 M).
MAX_PIXELS = 32_000_000

#: The largest mean bin: a uint32 sum of 256 x 256 uint16 pixels is exact
#: (65536 * 65535 < 2**32). Both passes (columns, then rows) accumulate in
#: uint32 (and the counts and the division), never a uint64 copy of the frame.
MAX_MEAN_BIN = 256


@dataclass(frozen=True)
class Source:
    """A camera frame, owned (copied out of the PVA value)."""

    pixels: np.ndarray  # (height, width), uint8 or uint16
    number: int
    timestamp: float


@dataclass(frozen=True)
class Form:
    """What a viewer asked for, after clamping: a hashable key."""

    form: str  # full, region, overview
    bin: int = 1
    bin_mode: str = "none"
    region: tuple[int, int, int, int] | None = None  # x, y, w, h


@dataclass(frozen=True)
class Encoded:
    """A frame ready to send to every viewer of its form."""

    raw: bytes
    packed: bytes  # gzip level 1
    width: int
    height: int
    origin: tuple[int, int]
    sensor: tuple[int, int]
    number: int
    timestamp: float


def source_from_value(value) -> Source:
    """Copy a raw mono NTNDArray out of its p4p value; refuse anything else.

    The relay's source is a camera's ``PVA:OUTPUT``, uncompressed, never a
    chain plugin's output (#1592, rule 2).
    """
    dims = value["dimension"]
    codec = value["codec.name"]
    if codec:
        raise ValueError(f"compressed frame ({codec}); the relay reads raw frames")
    if len(dims) != 2:
        raise ValueError("not a mono image")
    pixels = np.asarray(value["value"])
    if pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"unsupported pixel type {pixels.dtype}")
    w, h = (int(d["size"]) for d in dims)
    if min(w, h) < 1 or w * h != pixels.size or pixels.size > MAX_PIXELS:
        raise ValueError("invalid or oversized frame geometry")
    stamp = value["timeStamp"]
    return Source(
        pixels=pixels.reshape(h, w).copy(),
        number=int(value["uniqueId"]),
        timestamp=stamp["secondsPastEpoch"] + stamp["nanoseconds"] / 1e9,
    )


def _reduce(data: np.ndarray, step: int, mode: str) -> np.ndarray:
    """Bin by ``step`` along both axes, partial edge bins included."""
    if step == 1:
        return data
    h, w = data.shape
    cols, rows = np.arange(0, w, step), np.arange(0, h, step)
    if mode == "peak":
        out = np.maximum.reduceat(data, cols, axis=1)
        return np.maximum.reduceat(out, rows, axis=0)
    if step > MAX_MEAN_BIN:
        raise ValueError(f"a mean bin is at most {MAX_MEAN_BIN}, not {step}")
    sums = np.add.reduceat(data, cols, axis=1, dtype=np.uint32)
    sums = np.add.reduceat(sums, rows, axis=0, dtype=np.uint32)
    counts = np.outer(
        np.diff(np.append(rows, h)).astype(np.uint32),
        np.diff(np.append(cols, w)).astype(np.uint32),
    )
    return (sums // counts).astype(np.uint16)


def render(src: Source, form: Form, gzip_level: int = 1) -> Encoded:
    """Cut or bin the source to the form and encode it as LE uint16 (and gzip)."""
    h, w = src.pixels.shape
    x0 = y0 = 0
    data = src.pixels
    if form.form == "region":
        if form.region is None:
            raise ValueError("a region form needs its region")
        x, y, rw, rh = form.region
        x0, y0 = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        data = data[y0 : min(y0 + rh, h), x0 : min(x0 + rw, w)]
    elif form.form == "overview":
        data = _reduce(data, form.bin, form.bin_mode)
    raw = np.ascontiguousarray(data, dtype="<u2").tobytes()
    packed = gzip.compress(raw, compresslevel=gzip_level, mtime=0)
    return Encoded(
        raw=raw,
        packed=packed,
        width=data.shape[1],
        height=data.shape[0],
        origin=(x0, y0),
        sensor=(w, h),
        number=src.number,
        timestamp=src.timestamp,
    )
