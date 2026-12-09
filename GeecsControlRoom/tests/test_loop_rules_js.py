"""loop_rules.js under node: each row one rule of the loop page's frame (skipped without node)."""

from __future__ import annotations

from typing import Any

import pytest

from tests._node import call_all, needs_node

pytestmark = needs_node


def f(value: Any, connected: bool = True) -> dict[str, Any]:
    """A Hare frame carrying ``value``."""
    return {"value": value, "connected": connected}


ON = {"valueX": f(326.2), "valueY": f(264.0), "targetX": f(326.0), "targetY": f(265.0)}
MARKS_ON = {"measured": [326.7, 264.5], "target": [326.5, 265.5], "measuredOn": True, "targetOn": True}  # fmt: skip
NO_BEAM = ON | {"valueX": f(None), "valueY": f(None)}
OFF = ON | {"valueX": f(900.0)}

ROWS: list[tuple[str, str, list[Any], Any]] = [
    ("number: a finite value", "number", [f(3.5)], 3.5),
    ("number: unread", "number", [None], None),
    ("number: disconnected", "number", [f(3.5, connected=False)], None),
    ("number: a word, a boolean and no value are no number", "number", [f("Off")], None),
    ("number: true is no number", "number", [f(True)], None),
    ("point: a value is its pixel's centre", "point", [f(10), f(20.5)], [10.5, 21.0]),
    ("point: one axis missing, no point", "point", [f(10), f(None)], None),
    ("marks: both on the frame", "marks", [ON, 700, 524], MARKS_ON),
    ("marks: no beam, the target alone", "marks", [NO_BEAM, 700, 524], {"measured": None, "target": [326.5, 265.5], "measuredOn": False, "targetOn": True}),
    ("marks: a position past the frame is kept and said to be off it", "marks", [OFF, 700, 524], {"measured": [900.5, 264.5], "target": [326.5, 265.5], "measuredOn": False, "targetOn": True}),
    ("marks: no frame yet, nothing is on it", "marks", [ON, 0, 0], MARKS_ON | {"measuredOn": False, "targetOn": False}),
    ("note: the spot against the target, per axis, signed", "note", [MARKS_ON, "x", "y"], "x +0.2 px, y -1.0 px from the target"),
    ("note: no measured position", "note", [{"measured": None, "target": [1, 1], "measuredOn": False, "targetOn": True}, "x", "y"], "no measured position (no beam, or the loop has no frame)"),
    ("note: no target", "note", [{"measured": [1, 1], "target": None, "measuredOn": True, "targetOn": False}, "x", "y"], "no target read"),
    ("note: a mark off the frame is said", "note", [{"measured": [900.5, 264.5], "target": [326.5, 265.5], "measuredOn": False, "targetOn": True}, "x", "y"], "x +574.0 px, y -1.0 px from the target (measured off the frame)"),
    ("chip: no frame yet", "chip", [False, 0, None], {"text": "frame unknown", "state": "unknown"}),
    ("chip: a new frame lately", "chip", [True, 1.2, None], {"text": "frame live", "state": "ok"}),
    ("chip: the same frame held", "chip", [True, 42.4, None], {"text": "frame 42 s old", "state": "degraded"}),
    ("chip: the route refused", "chip", [True, 1.0, "the raw frame could not be read"], {"text": "no frame", "state": "error"}),
]  # fmt: skip


@pytest.fixture(scope="module")
def answers() -> list[Any]:
    return call_all("loop_rules.js", [(fn, args) for _, fn, args, _ in ROWS])


@pytest.mark.parametrize("i", range(len(ROWS)), ids=[r[0] for r in ROWS])
def test_rule(answers: list[Any], i: int) -> None:
    got, want = answers[i], ROWS[i][3]
    if isinstance(want, list) and want and isinstance(want[0], float):
        assert got == pytest.approx(want)
    elif isinstance(want, dict) and "measured" in want:
        for key in ("measured", "target"):
            assert got[key] == (pytest.approx(want[key]) if want[key] else None), key
        assert (got["measuredOn"], got["targetOn"]) == (want["measuredOn"], want["targetOn"])  # fmt: skip
    else:
        assert got == want
