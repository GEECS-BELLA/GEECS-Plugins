"""The shot gate: the snapshot as the frame GeecsBluesky's ``ShotGate`` reads.

A trigger profile's ``shot_gate: {host, port}`` names this server's gate
port; the scan worker then holds every strict single-shot fire until a
frame says safe. The frame itself (protocol v1: the length prefix, the
JSON body, what makes it safe) is :mod:`geecs_core.shot_gate`, which the
worker reads with; this module only decides what this server puts in it:

- ``ok`` is the snapshot's verdict: at least one interlock armed and every
  armed one OK. ``reason`` says why not.
- ``interlocks`` lists the armed interlocks only (an ``off`` one is not in
  the verdict). None armed, or no interlocks file, sends an empty object,
  which the reader takes as not safe.
- ``data_stamp`` (Unix seconds, this server's clock) is when the oldest
  device reading the interlock's verdict rests on arrived here. After a
  fire the worker counts a verdict only once every stamp is later than the
  fire (+ its ``holdoff_s``), so a shot never fires on readings taken
  before the last one. External (UDP) signals carry no stamp: a sender
  reports on a change, so its last packet may rightly predate the fire.
  An interlock reading no device (external signals only) is stamped with
  the evaluation's own time, so a frame computed before a fire and re-sent
  after it never counts.
  A stamp is an arrival time, not the device's acquisition time: a reading
  delayed in transit past the fire counts as fresh, which the profile's
  ``holdoff_s`` covers. A device whose frames permanently leave out a
  watched variable keeps that variable's last value under a fresh stamp
  (GEECS frames normally carry every subscribed variable). The worker
  compares stamps with its own clock, so the two hosts' clocks must agree
  (the same host on a services box).
- A stalled evaluation sends ``ok: false`` with one unsafe entry naming
  the server, never the last verdict again.

Nothing here imports the web stack.
"""

from __future__ import annotations

from geecs_core.shot_gate import InterlockVerdict, render_frame

from geecs_interlocks.monitor import Snapshot
from geecs_interlocks.wire import STALLED_NAME


def _reason(snapshot: Snapshot) -> str:
    armed = [s for s in snapshot.statuses if s.armed]
    if not snapshot.statuses:
        return (
            f"no interlocks ({snapshot.source})" if snapshot.source else "no interlocks"
        )
    if not armed:
        return "no interlock armed"
    return "; ".join(f"{s.name}: {s.diagnostic or s.state}" for s in armed if s.unsafe)


def render_gate(snapshot: Snapshot) -> str:
    """The JSON body one gate frame carries for *snapshot*."""
    safe = snapshot.safe
    return render_frame(
        safe,
        "" if safe else _reason(snapshot),
        {
            s.name: InterlockVerdict(s.unsafe, s.diagnostic, s.data_stamp)
            for s in snapshot.statuses
            if s.armed
        },
    )


def render_gate_stalled(age_s: float) -> str:
    """The gate frame sent while no snapshot has replaced the last for *age_s*: not safe."""
    why = f"evaluation stopped {age_s:.0f} s ago"
    return render_frame(False, why, {STALLED_NAME: InterlockVerdict(True, why)})


__all__ = ["render_gate", "render_gate_stalled"]
