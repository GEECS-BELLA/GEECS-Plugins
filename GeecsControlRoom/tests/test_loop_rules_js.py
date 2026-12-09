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
OFF = ON | {"valueX": f(900.0)}
REASONS = {"enumChoices": ["None", "NoBeam", "NoFrames", "Invalid", "Jump"]}


def m(measured: Any, target: Any, on: tuple[bool, bool], sized: bool = True, why: Any = None) -> dict[str, Any]:  # fmt: skip
    return {"measured": measured, "target": target, "measuredOn": on[0], "targetOn": on[1], "sized": sized, "why": why}  # fmt: skip


BOTH = m([326.7, 264.5], [326.5, 265.5], (True, True))

ROWS: list[tuple[str, str, list[Any], Any]] = [
    ("number: a finite value", "number", [f(3.5)], 3.5),
    ("number: unread", "number", [None], None),
    ("number: disconnected", "number", [f(3.5, connected=False)], None),
    ("number: a word is no number", "number", [f("Off")], None),
    ("number: true is no number", "number", [f(True)], None),
    ("point: a value is its pixel's centre", "point", [f(10), f(20.5)], [10.5, 21.0]),
    ("point: one axis missing, no point", "point", [f(10), f(None)], None),
    ("reason: the enum's word", "reasonWord", [f(1), REASONS], "NoBeam"),
    ("reason: unread", "reasonWord", [None, REASONS], None),
    ("reason: no choices read yet", "reasonWord", [f(1), {}], None),
    ("unusable: no beam", "unusable", ["NoBeam"], "NoBeam"),
    ("unusable: no frames", "unusable", ["NoFrames"], "NoFrames"),
    ("unusable: invalid", "unusable", ["Invalid"], "Invalid"),
    ("unusable: a jump is still a position", "unusable", ["Jump"], None),
    ("unusable: an unread reason withholds nothing", "unusable", [None], None),
    ("marks: both on the frame", "marks", [ON, 700, 524, None], BOTH),
    ("marks: the loop says no beam: the value is no position, the target alone", "marks", [ON, 700, 524, "NoBeam"], m(None, [326.5, 265.5], (False, True), why="NoBeam")),
    ("marks: no value read, the target alone", "marks", [ON | {"valueX": f(None)}, 700, 524, None], m(None, [326.5, 265.5], (False, True))),
    ("marks: a position past the frame is kept and said to be off it", "marks", [OFF, 700, 524, None], m([900.5, 264.5], [326.5, 265.5], (False, True))),
    ("marks: a target past the frame", "marks", [ON | {"targetY": f(600.0)}, 700, 524, None], m([326.7, 264.5], [326.5, 600.5], (True, False))),
    ("marks: no frame yet, nothing is on it or off it", "marks", [ON, 0, 0, None], BOTH | {"measuredOn": False, "targetOn": False, "sized": False}),
    ("note: the spot against the target, per axis, signed", "note", [BOTH, "x", "y"], "x +0.2 px, y -1.0 px from the target"),
    ("note: a small negative offset is zero, not minus zero", "note", [m([10.46, 5.0], [10.5, 5.0], (True, True)), "x", "y"], "x +0.0 px, y +0.0 px from the target"),
    ("note: the loop's reason", "note", [m(None, [1, 1], (False, True), why="NoBeam"), "x", "y"], "no position: the loop says NoBeam"),
    ("note: no measured position read", "note", [m(None, [1, 1], (False, True)), "x", "y"], "no measured position read"),
    ("note: no target", "note", [m([1, 1], None, (True, False)), "x", "y"], "no target read"),
    ("note: a mark off the frame is said", "note", [m([900.5, 264.5], [326.5, 265.5], (False, True)), "x", "y"], "x +574.0 px, y -1.0 px from the target (measured off the frame)"),
    ("note: both off the frame", "note", [m([900.5, 264.5], [326.5, 600.5], (False, False)), "x", "y"], "x +574.0 px, y -336.0 px from the target (measured off the frame, target off the frame)"),
    ("note: before a frame, nothing is said to be off it", "note", [BOTH | {"measuredOn": False, "targetOn": False, "sized": False}, "x", "y"], "x +0.2 px, y -1.0 px from the target"),
    ("moved: another tag", "moved", ["12", "11"], True),
    ("moved: the same tag (a full answer after an error) is no new frame", "moved", ["12", "12"], False),
    ("moved: no tag, always", "moved", [None, "12"], True),
    ("chip: no frame yet", "chip", [False, None, None], {"text": "frame unknown", "state": "unknown"}),
    ("chip: a frame held, no change seen by this page", "chip", [True, None, None], {"text": "frame held", "state": "degraded"}),
    ("chip: a new frame lately", "chip", [True, 1.2, None], {"text": "frame live", "state": "ok"}),
    ("chip: live to five seconds", "chip", [True, 5.0, None], {"text": "frame live", "state": "ok"}),
    ("chip: past five", "chip", [True, 5.6, None], {"text": "no new frame for 6 s", "state": "degraded"}),
    ("chip: the route refused", "chip", [True, 1.0, "the raw frame could not be read"], {"text": "no frame", "state": "error"}),
    ("unit: pixels", "notPixels", ["px"], None),
    ("unit: none read", "notPixels", [None], None),
    ("unit: a calibrated signal", "notPixels", ["mm"], "mm"),
]  # fmt: skip


@pytest.fixture(scope="module")
def answers() -> list[Any]:
    return call_all("loop_rules.js", [(fn, args) for _, fn, args, _ in ROWS])


@pytest.mark.parametrize("i", range(len(ROWS)), ids=[r[0] for r in ROWS])
def test_rule(answers: list[Any], i: int) -> None:
    got, want = answers[i], ROWS[i][3]
    if isinstance(want, list):
        assert got == pytest.approx(want)
    elif isinstance(want, dict) and "measured" in want:
        for key in ("measured", "target"):
            assert got[key] == (pytest.approx(want[key]) if want[key] else None), key
        assert {k: got[k] for k in ("measuredOn", "targetOn", "sized", "why")} == {k: want[k] for k in ("measuredOn", "targetOn", "sized", "why")}  # fmt: skip
    else:
        assert got == want
