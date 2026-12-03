"""The shot gate's frame (protocol v1): what an interlock server sends, what the worker reads.

A trigger profile's ``shot_gate {host, port}`` names a server that streams
its interlocks' verdict one way over TCP, a frame on connect and then every
~0.1 s. The scan worker holds every strict fire until a frame says safe
(GeecsBluesky's ``ShotGate``); GEECS-Interlocks serves it on its gate port.
Both sides build and read the frame's body here, so it cannot drift apart.

A frame is a 4-byte big-endian length (:data:`LENGTH`), then a UTF-8 JSON
body. A reader refuses a body over :data:`MAX_FRAME` (dropping the
connection); GEECS-Interlocks prefixes its bodies with its own Master
Control framing, the same ``>I``, and does not check that cap::

    {"v": 1, "ok": true, "reason": "",
     "interlocks": {"<name>": {"unsafe": false, "diagnostic": "",
                               "data_stamp": 1795562899.04}}}

- **Safe** only when ``ok`` is true and the interlocks (at least one) all
  say ``unsafe: false``. Anything else is not safe: another ``v``, a body
  that is not this shape, an empty ``interlocks``.
- ``data_stamp`` (Unix seconds, the server's clock, or null) is when the
  data an interlock's verdict rests on was taken. After a fire the reader
  counts a verdict only once every stamp is later than the fire, so the
  server's clock and the reader's must agree. A frame with no stamps is
  judged by when it arrives instead.
- Any change to the frame is a change here and bumps :data:`PROTOCOL_VERSION`.

Standard library only.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass

#: The protocol version every frame carries as ``v``.
PROTOCOL_VERSION = 1
#: Largest frame body a reader accepts; a larger one is a protocol error.
MAX_FRAME = 64 * 1024
#: The length prefix: 4 bytes, big-endian.
LENGTH = struct.Struct(">I")


@dataclass(frozen=True)
class InterlockVerdict:
    """One interlock's entry in a frame."""

    unsafe: bool
    diagnostic: str = ""
    #: Unix seconds, or ``None`` for a verdict resting on no timed data.
    data_stamp: float | None = None


@dataclass(frozen=True)
class GateMessage:
    """One verdict as read: safe or not, why not, and the data stamps it rests on."""

    safe: bool
    reason: str = ""
    #: The interlocks' non-null ``data_stamp`` values (Unix seconds).
    data_stamps: tuple[float, ...] = ()


def render_frame(
    ok: bool, reason: str, interlocks: Mapping[str, InterlockVerdict]
) -> str:
    """The JSON body of one frame (the caller adds the length prefix).

    Raises :class:`ValueError` for a ``data_stamp`` that is not finite.
    """
    body = {
        "v": PROTOCOL_VERSION,
        "ok": ok,
        "reason": reason,
        "interlocks": {
            name: {
                "unsafe": verdict.unsafe,
                "diagnostic": verdict.diagnostic,
                "data_stamp": verdict.data_stamp,
            }
            for name, verdict in interlocks.items()
        },
    }
    return json.dumps(body, allow_nan=False)


def _not_understood(why: str) -> GateMessage:
    return GateMessage(False, f"frame not understood: {why}")


def _read_interlocks(interlocks: dict) -> tuple[list[str], list[float]]:
    """The unsafe interlocks' diagnostics and every non-null data stamp.

    Raises :class:`ValueError` for an interlock without a boolean
    ``unsafe`` or with a ``data_stamp`` that is not a finite number.
    """
    unsafe: list[str] = []
    stamps: list[float] = []
    for name, state in interlocks.items():
        if not isinstance(state, dict) or not isinstance(state.get("unsafe"), bool):
            raise ValueError(f"interlock {name!r} has no unsafe flag")
        if state["unsafe"]:
            unsafe.append(f"{name}: {state.get('diagnostic') or 'unsafe'}")
        stamp = state.get("data_stamp")
        if stamp is None:
            continue
        if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
            raise ValueError(f"interlock {name!r} data_stamp {stamp!r}")
        try:
            value = float(stamp)
        except OverflowError:  # an integer too large for a float
            value = math.inf
        if not math.isfinite(value):
            raise ValueError(f"interlock {name!r} data_stamp is not finite")
        stamps.append(value)
    return unsafe, stamps


def parse_frame(body: bytes) -> GateMessage:
    """One frame's JSON body → a verdict; anything not understood is not safe."""
    try:
        frame = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError) as exc:  # bad UTF-8 or JSON; nesting
        return _not_understood(f"{type(exc).__name__}: {exc}"[:200])
    if not isinstance(frame, dict):
        return _not_understood("not a JSON object")
    if frame.get("v") != PROTOCOL_VERSION:
        return GateMessage(False, f"protocol version {frame.get('v')!r} not understood")
    interlocks = frame.get("interlocks")
    if not isinstance(interlocks, dict):
        return _not_understood("no interlocks")
    if not interlocks:
        return GateMessage(False, "no interlocks registered")
    try:
        unsafe, stamps = _read_interlocks(interlocks)
    except ValueError as exc:
        return _not_understood(str(exc))
    if unsafe or frame.get("ok") is not True:
        reason = str(frame.get("reason") or "") or "; ".join(unsafe) or "not ok"
        return GateMessage(False, reason, tuple(stamps))
    return GateMessage(True, "", tuple(stamps))


__all__ = [
    "LENGTH",
    "MAX_FRAME",
    "PROTOCOL_VERSION",
    "GateMessage",
    "InterlockVerdict",
    "parse_frame",
    "render_frame",
]
