"""loop_rules.js under node: each row one rule of the loop page's frame (skipped without node)."""

from __future__ import annotations

from typing import Any

import pytest

from tests._node import call_all, needs_node, run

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
    ("note: an Off loop's value is not judged", "note", [BOTH, "x", "y", True], "x +0.2 px, y -1.0 px from the target · loop Off: the value is not judged"),
    ("note: an Off loop with no value read says only that", "note", [m(None, [1, 1], (False, True)), "x", "y", True], "no measured position read"),
    ("unjudged: Off", "unjudged", ["Off"], True),
    ("unjudged: Shadow judges", "unjudged", ["Shadow"], False),
    ("unjudged: unread", "unjudged", [None], False),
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
    ("roi: the first roi step, rows then columns", "roi", ['[{"level":10,"step":"background_constant"},{"bounds":[[200,300],[150,400]],"step":"roi"}]'], {"x0": 150, "x1": 400, "y0": 200, "y1": 300}),
    ("roi: an open side is null", "roi", ['[{"bounds":[[null,300],[150,null]],"step":"roi"}]'], {"x0": 150, "x1": None, "y0": None, "y1": 300}),
    ("roi: a second crop is inside the first", "roi", ['[{"bounds":[[100,500],[200,600]],"step":"roi"},{"bounds":[[0,50],[10,null]],"step":"roi"}]'], {"x0": 210, "x1": 600, "y0": 100, "y1": 150}),
    ("roi: a second crop is cut to the first", "roi", ['[{"bounds":[[100,120],[200,220]],"step":"roi"},{"bounds":[[0,50],[5,50]],"step":"roi"}]'], {"x0": 205, "x1": 220, "y0": 100, "y1": 120}),
    ("roi: a second crop of an open first", "roi", ['[{"bounds":[[null,null],[10,null]],"step":"roi"},{"bounds":[[5,9],[1,4]],"step":"roi"}]'], {"x0": 11, "x1": 14, "y0": 5, "y1": 9}),
    ("roi: a step this page does not know before the crop: no box", "roi", ['[{"step":"flip"},{"bounds":[[1,9],[2,8]],"step":"roi"}]'], None),
    ("roi: a second crop after a rotation: no box", "roi", ['[{"bounds":[[1,9],[2,8]],"step":"roi"},{"step":"rotate"},{"bounds":[[0,2],[0,2]],"step":"roi"}]'], None),
    ("roi: every step that keeps the geometry may come first", "roi", ['[{"step":"background_constant"},{"step":"background_frame"},{"step":"clip_above"},{"step":"clip_below"},{"step":"zero_below"},{"step":"median"},{"step":"gaussian"},{"step":"vignette"},{"step":"circular_mask"},{"step":"crosshair_mask"},{"step":"object_filter"},{"bounds":[[1,9],[2,8]],"step":"roi"}]'], {"x0": 2, "x1": 8, "y0": 1, "y1": 9}),
    ("cropOn: the stream's source is the frame's camera", "cropOn", [{"x0": 1}, "Cam1", "Cam1"], {"x0": 1}),
    ("cropOn: another device's stream: no box", "cropOn", [{"x0": 1}, "Cam2", "Cam1"], None),
    ("cropOn: the source unknown: the row's pairing is taken", "cropOn", [{"x0": 1}, None, "Cam1"], {"x0": 1}),
    ("roi: no roi step", "roi", ['[{"step":"median"}]'], None),
    ("roi: no steps", "roi", ["[]"], None),
    ("roi: physical bounds are not pixels", "roi", ['[{"bounds":[[1,9],[2,8]],"step":"roi","units":"axis"}]'], None),
    ("roi: a rotation before it: no rectangle of the raw frame", "roi", ['[{"step":"rotate"},{"bounds":[[1,9],[2,8]],"step":"roi"}]'], None),
    ("roi: a rotation after it does not matter", "roi", ['[{"bounds":[[1,9],[2,8]],"step":"roi"},{"step":"rotate"}]'], {"x0": 2, "x1": 8, "y0": 1, "y1": 9}),
    ("roi: a trace's one pair is no image crop", "roi", ['[{"bounds":[[1,9]],"step":"roi"}]'], None),
    ("roi: text cut at the record's length", "roi", ['[{"bounds":[[1,9],[2,'], None),
    ("roi: not a list", "roi", ['{"step":"roi"}'], None),
    ("roi: unread", "roi", [None], None),
    ("roiRect: inside the frame, in pixel edges", "roiRect", [{"x0": 150, "x1": 400, "y0": 200, "y1": 300}, 700, 524], {"x": 150, "y": 200, "w": 250, "h": 100}),
    ("roiRect: an open side is the frame's", "roiRect", [{"x0": 150, "x1": None, "y0": None, "y1": 300}, 700, 524], {"x": 150, "y": 0, "w": 550, "h": 300}),
    ("roiRect: a side past the frame is cut to it", "roiRect", [{"x0": 600, "x1": 900, "y0": 0, "y1": 1000}, 700, 524], {"x": 600, "y": 0, "w": 100, "h": 524}),
    ("roiRect: a crop wholly past the frame", "roiRect", [{"x0": 800, "x1": 900, "y0": 0, "y1": 10}, 700, 524], None),
    ("roiRect: no crop", "roiRect", [None, 700, 524], None),
    ("roiRect: no frame yet", "roiRect", [{"x0": 1, "x1": 2, "y0": 1, "y1": 2}, 0, 0], None),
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


_FETCH_RAW = """
const R = require(process.argv[1]);
const answer = (status, headers, body, json) => ({ status, headers: { get: (k) => (k in headers ? headers[k] : null) }, arrayBuffer: async () => body, json: async () => { if (json === undefined) throw new Error("not JSON"); return json; } });
const frame = new Uint16Array([1, 2, 3, 4, 5, 6]).buffer, H = { "X-Frame-Width": "3", "X-Frame-Height": "2", "X-Frame-Full-Scale": "4095", "X-Frame-Tag": "7", ETag: '"7;4095"' };
const asked = [];
const ask = (a) => async (url, init) => { asked.push([url, init.headers, init.cache]); return a; };
const tell = async (work) => { try { const got = await work; return got === null ? null : [got[0], got[1].width, got[1].height, got[1].tag, Array.from(got[1].data)]; } catch (e) { return "error: " + e.message; } };
(async () => console.log(JSON.stringify({
  frame: await tell(R.fetchRaw(ask(answer(200, H, frame)), "/f", null, null)),
  same: await tell(R.fetchRaw(ask(answer(304, {}, null)), "/f", '"7;4095"', null)),
  refused: await tell(R.fetchRaw(ask(answer(404, {}, null, { detail: "names no raw_frame role" })), "/f", null, null)),
  refusedBare: await tell(R.fetchRaw(ask(answer(502, {}, null)), "/f", null, null)),
  misfit: await tell(R.fetchRaw(ask(answer(200, { ...H, "X-Frame-Width": "4" }, frame)), "/f", null, null)),
  asked,
})))();
"""


def test_one_ask_of_a_raw_frame_route_is_the_camera_pages_and_the_loop_pages() -> None:
    """``fetchRaw`` (camera_rules.js): a frame decoded with its ETag, a 304 nothing new, a refusal the route's own detail, bytes that do not fit their geometry an error; the ask is conditional once an ETag is held."""
    got = run("camera_rules.js", _FETCH_RAW)
    assert got["frame"] == ['"7;4095"', 3, 2, "7", [1, 2, 3, 4, 5, 6]]
    assert got["same"] is None
    assert got["refused"] == "error: names no raw_frame role" and got["refusedBare"] == "error: answered 502"  # fmt: skip
    assert got["misfit"].startswith("error: ")
    assert got["asked"][0] == ["/f", {}, "no-store"] and got["asked"][1][1] == {"If-None-Match": '"7;4095"'}  # fmt: skip


def test_paint_puts_values_through_a_colour_table_and_clamps_at_the_full_scale() -> (
    None
):
    table = [0, 0, 0, 10, 20, 30, 250, 251, 252]  # three levels: full scale 2
    [px] = call_all("camera_rules.js", [("paint", [[1, 0, 9], 2, table, [0] * 12])])
    assert px == [10, 20, 30, 255, 0, 0, 0, 255, 250, 251, 252, 255]
