"""A native EPICS detector's run-shape scope, worded once — import-light on purpose.

A native detector (a camera or a scope: the configs repo's
``native_devices.yaml``, its kinds in ``geecs_schemas.DETECTOR_KINDS``)
runs as a per-shot device of a strict or fly ``count`` / ``sweep`` only for
now (``NATIVE_DEVICES.md``, "Scope of the first build"), and a
free-running scope in a fly run only.  Two sides refuse the other shapes
and must say the same thing: the worker at bind
(:func:`~geecs_bluesky.devices.native.refuse_native_detectors` and
:func:`~geecs_bluesky.devices.native.refuse_free_running`, over device
objects) and the client's preset expansion
(:func:`~geecs_bluesky.qs_client.presets.expand_preset`, over registry
names) — which must name the true reason before the client's generic
device rules read a native detector as an unstamped device.

This module may depend on nothing heavier than the standard library (the
same rule as :mod:`geecs_bluesky.plan_names`).
"""

from __future__ import annotations

from collections.abc import Iterable

#: Why each refused shape is refused — the tail of :func:`native_refusal`.
NOT_SCAN_MODE = (
    "not under a scan-mode profile (the IOC never acknowledges "
    "ScanStart, and a box-less profile fires no edge)"
)
NOT_OPTIMIZE = "not in optimize (its live frames are matched on gateway PVs)"
NOT_CALIBRATION = "not in a shot-offset calibration (it reads GEECS stamps)"


def native_refusal(names: Iterable[str], why: str) -> str:
    """The refusal sentence naming the native detector(s) *names* and *why*."""
    return (
        f"{', '.join(names)}: native EPICS detectors run in strict and fly "
        f"scans only for now — {why}"
    )


def free_run_refusal(names: Iterable[str]) -> str:
    """The refusal of free-running array detector(s) *names* in a strict run."""
    return (
        f"{', '.join(names)}: trigger_source free_run captures on the device's "
        "own clock, and a strict run is trigger-gated only (each row a fire of "
        "the trigger box) — run it with acquisition='fly', or wire its trigger "
        "input to the box and set trigger_source: external"
    )


__all__ = [
    "NOT_CALIBRATION",
    "NOT_OPTIMIZE",
    "NOT_SCAN_MODE",
    "free_run_refusal",
    "native_refusal",
]
