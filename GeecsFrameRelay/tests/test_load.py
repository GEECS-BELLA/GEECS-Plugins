"""scripts/load.py's counting: every error, by status, beside the percentiles."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "load", Path(__file__).parent.parent / "scripts" / "load.py"
)
load = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(load)


def _stats() -> dict:
    return {
        "frames": 1,
        "requests": 4,
        "failures": 0,
        "wire_bytes": 50,
        "raw_bytes": 100,
        "largest_body": 50,
        "worst_ratio": 0.5,
        "ages": [0.1],
        "send_ages": [0.05],
        "refused": 0,
        "errors": {},
        "encoding": "gzip",
        "form": None,
    }


def test_every_error_is_counted_by_status_and_beside_the_ages() -> None:
    stats = _stats()
    load._error(stats, "503", "no frame yet")
    load._error(stats, "503", "relay busy")
    load._error(stats, "ClientOSError", "reset")
    assert stats["errors"]["503"] == {"count": 2, "last": "relay busy"}
    assert stats["errors"]["ClientOSError"]["count"] == 1
    out = load._summary(stats, 1.0)
    assert out["failures"] == 3 and out["failed_fraction"] == 0.75
    assert out["worst_ratio"] == 0.5 and out["largest_body"] == 50
    assert out["age_median_s"] == 0.1
