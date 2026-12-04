"""Which GEECS devices are paused in scan mode right now.

A device in GEECS scan mode sends its values once per announced shot
(CLAUDE.md, "Scan mode"), so its readbacks are still between shots.  A move
that confirms by readback — :class:`CaMotor` — cannot confirm on such a
device: no shot fires while the move waits.  It takes the device's own
executed reply as the verdict instead (the device has already run its
check-values against the DB tolerance before answering ``no error``).

:class:`~geecs_bluesky.devices.scan_mode.ScanModeControl` is the one writer:
while a run is in scan mode it marks every device in it — the run devices
that acknowledged ``ScanStart`` and every other enabled device whose
``scanmode_lock`` is not ``disabled`` (the multicast reaches them all) —
and clears them on every exit.  One worker drives one run at a time, so a process-wide set is
the run's state.  Names compare case-insensitively, as GEECS names do.
"""

from __future__ import annotations

from collections.abc import Iterable

_paused: frozenset[str] = frozenset()


def mark_paused(devices: Iterable[str]) -> None:
    """Replace the paused set with *devices* (empty clears it)."""
    global _paused
    _paused = frozenset(d.casefold() for d in devices)


def is_paused(device: str) -> bool:
    """Whether *device* is in scan mode with its acquisition paused."""
    return device.casefold() in _paused


__all__ = ["is_paused", "mark_paused"]
