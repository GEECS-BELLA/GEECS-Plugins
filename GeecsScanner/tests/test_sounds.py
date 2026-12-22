"""The audible progress cues: which beeps and chimes a progress frame asks for."""

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

ROOT = Path(__file__).resolve().parents[1] / "geecs_scanner"
SCRIPT = ROOT / "static/scan-sounds.js"


def run(body: str) -> dict:
    """Run ``body`` against the module in node and return its printed JSON."""
    if not node_available():
        pytest.skip("Node is not installed")
    harness = (
        "var window = {};\n"
        + SCRIPT.read_text()
        + "\nconst S = window.GEECS_SOUNDS;\n"
        + body
    )
    result = subprocess.run(
        ["node", "-"], input=harness, text=True, capture_output=True, check=True
    )
    return json.loads(result.stdout)


def frame(n, done, state="running", total=10):
    return {
        "scan_number": n,
        "shots_done": done,
        "state": state,
        "planned_total": total,
    }


BOTH = {"shots": True, "end": True}


def test_pitch_climbs_from_low_to_high_over_the_planned_shots():
    out = run(
        "console.log(JSON.stringify({a: S.pitch(0, 10), m: S.pitch(5, 10), z: S.pitch(10, 10),"
        " over: S.pitch(12, 10), open: S.pitch(7, null), LOW: S.LOW, HIGH: S.HIGH}));"
    )
    assert out["a"] == out["LOW"] and out["open"] == out["LOW"]
    assert out["z"] == pytest.approx(out["HIGH"]) and out["over"] == out["z"]
    assert out["a"] < out["m"] < out["z"]
    assert out["m"] == pytest.approx((out["LOW"] * out["HIGH"]) ** 0.5)


def test_one_beep_per_new_shot_rising_and_capped_per_frame():
    out = run(
        f"""
const one = S.cues({json.dumps(frame(7, 2))}, {json.dumps(frame(7, 3))}, {json.dumps(BOTH)});
const three = S.cues({json.dumps(frame(7, 3))}, {json.dumps(frame(7, 6))}, {json.dumps(BOTH)});
const burst = S.cues({json.dumps(frame(7, 0, total=100))}, {json.dumps(frame(7, 50, total=100))}, {json.dumps(BOTH)});
const none = S.cues({json.dumps(frame(7, 3))}, {json.dumps(frame(7, 3))}, {json.dumps(BOTH)});
console.log(JSON.stringify({{one, three, burst, none, max: S.MAX_BEEPS, p6: S.pitch(6, 10)}}));
"""
    )
    assert len(out["one"]["beeps"]) == 1 and out["one"]["end"] is None
    beeps = out["three"]["beeps"]
    assert len(beeps) == 3 and beeps == sorted(beeps)
    assert beeps[-1] == pytest.approx(out["p6"])
    assert len(out["burst"]["beeps"]) == out["max"]
    assert out["none"]["beeps"] == []


def test_a_new_scan_or_the_first_frame_beeps_nothing():
    out = run(
        f"""
const first = S.cues(null, {json.dumps(frame(8, 4))}, {json.dumps(BOTH)});
const next = S.cues({json.dumps(frame(7, 90, "done"))}, {json.dumps(frame(8, 1))}, {json.dumps(BOTH)});
console.log(JSON.stringify({{first, next}}));
"""
    )
    assert out["first"] == {"beeps": [], "end": None, "refire": False, "pause": False}
    assert out["next"] == {"beeps": [], "end": None, "refire": False, "pause": False}


def test_the_end_chime_follows_the_documents_word_and_only_once():
    out = run(
        f"""
const want = {json.dumps(BOTH)};
const done = S.cues({json.dumps(frame(7, 10))}, {json.dumps(frame(7, 10, "done"))}, want);
const aborted = S.cues({json.dumps(frame(7, 4))}, {json.dumps(frame(7, 4, "aborted"))}, want);
const again = S.cues({json.dumps(frame(7, 10, "done"))}, {json.dumps(frame(7, 10, "done"))}, want);
const last = S.cues({json.dumps(frame(7, 9))}, {json.dumps(frame(7, 10, "done"))}, want);
console.log(JSON.stringify({{done, aborted, again, last}}));
"""
    )
    assert out["done"]["end"] == "done"
    assert out["aborted"]["end"] == "aborted"
    assert out["again"]["end"] is None
    assert out["last"]["end"] == "done" and len(out["last"]["beeps"]) == 1


def test_a_scan_ended_while_paused_or_between_polls_still_chimes():
    out = run(
        f"""
const want = {json.dumps(BOTH)};
const pausedStop = S.cues({json.dumps(frame(7, 4, "paused"))}, {json.dumps(frame(7, 4, "done"))}, want);
const pausedAbort = S.cues({json.dumps(frame(7, 4, "paused"))}, {json.dumps(frame(7, 4, "aborted"))}, want);
const short = S.cues({json.dumps(frame(7, 3, "done"))}, {json.dumps(frame(8, 1, "done"))}, want);
const freshProcess = S.cues({{scan_number: null, shots_done: 0, state: null}}, {json.dumps(frame(8, 1, "done"))}, want);
console.log(JSON.stringify({{pausedStop, pausedAbort, short, freshProcess}}));
"""
    )
    assert out["pausedStop"]["end"] == "done"
    assert out["pausedAbort"]["end"] == "aborted"
    assert out["short"] == {"beeps": [], "end": "done", "refire": False, "pause": False}
    assert out["freshProcess"]["end"] is None


def test_each_sound_is_its_own_opt_in():
    out = run(
        f"""
const quiet = S.cues({json.dumps(frame(7, 9))}, {json.dumps(frame(7, 10, "done"))}, {{shots: false, end: false}});
const chimeOnly = S.cues({json.dumps(frame(7, 9))}, {json.dumps(frame(7, 10, "done"))}, {{shots: false, end: true}});
const beepsOnly = S.cues({json.dumps(frame(7, 9))}, {json.dumps(frame(7, 10, "done"))}, {{shots: true, end: false}});
console.log(JSON.stringify({{quiet, chimeOnly, beepsOnly}}));
"""
    )
    assert out["quiet"] == {"beeps": [], "end": None, "refire": False, "pause": False}
    assert out["chimeOnly"] == {
        "beeps": [],
        "end": "done",
        "refire": False,
        "pause": False,
    }
    assert len(out["beepsOnly"]["beeps"]) == 1 and out["beepsOnly"]["end"] is None


def test_the_page_carries_the_toggles_and_loads_the_module_before_the_stream():
    page = (ROOT / "templates/console.html").read_text()
    assert 'id="sound-shots"' in page and 'id="sound-end"' in page
    assert 'id="sound-trouble"' in page
    assert page.index("scan-sounds.js") < page.index("path='scanner.js'")
    script = (ROOT / "static/scanner.js").read_text()
    assert "GEECS_SOUNDS.onProgress(S.progress, p)" in script


def trouble(n, done, refires=0, state="running", pauses=0):
    return {**frame(n, done, state), "refires": refires, "pauses": pauses}


ALL = {"shots": True, "end": True, "trouble": True}


def test_a_refire_buzzes_once_per_frame_that_adds_one():
    out = run(
        f"""
const one = S.cues({json.dumps(trouble(7, 3, 0))}, {json.dumps(trouble(7, 3, 1))}, {json.dumps(ALL)});
const more = S.cues({json.dumps(trouble(7, 3, 1))}, {json.dumps(trouble(7, 4, 3))}, {json.dumps(ALL)});
const none = S.cues({json.dumps(trouble(7, 3, 2))}, {json.dumps(trouble(7, 4, 2))}, {json.dumps(ALL)});
const newScan = S.cues({json.dumps(trouble(7, 9, 4, "done"))}, {json.dumps(trouble(8, 0, 0))}, {json.dumps(ALL)});
const oldServer = S.cues({json.dumps(frame(7, 3))}, {json.dumps(frame(7, 4))}, {json.dumps(ALL)});
console.log(JSON.stringify({{one, more, none, newScan, oldServer}}));
"""
    )
    assert out["one"]["refire"] and out["one"]["beeps"] == []
    assert out["more"]["refire"] and len(out["more"]["beeps"]) == 1
    assert not out["none"]["refire"]
    assert not out["newScan"]["refire"]
    assert not out["oldServer"]["refire"]


def test_a_pause_sounds_once_per_self_pause_even_one_after_another():
    out = run(
        f"""
const pause = S.cues({json.dumps(trouble(7, 3))}, {json.dumps(trouble(7, 3, 0, "paused", 1))}, {json.dumps(ALL)});
const still = S.cues({json.dumps(trouble(7, 3, 0, "paused", 1))}, {json.dumps(trouble(7, 3, 0, "paused", 1))}, {json.dumps(ALL)});
const again = S.cues({json.dumps(trouble(7, 3, 0, "paused", 1))}, {json.dumps(trouble(7, 3, 0, "paused", 2))}, {json.dumps(ALL)});
const resumed = S.cues({json.dumps(trouble(7, 3, 0, "paused", 1))}, {json.dumps(trouble(7, 4, 0, "running", 1))}, {json.dumps(ALL)});
const stopped = S.cues({json.dumps(trouble(7, 3))}, {json.dumps(trouble(7, 3, 0, "done"))}, {json.dumps(ALL)});
const newScan = S.cues({json.dumps(trouble(7, 3, 0, "done", 3))}, {json.dumps(trouble(8, 0, 0, "running", 0))}, {json.dumps(ALL)});
console.log(JSON.stringify({{pause, still, again, resumed, stopped, newScan}}));
"""
    )
    assert out["pause"]["pause"] and out["pause"]["end"] is None
    assert not out["still"]["pause"]
    assert out["again"]["pause"]
    assert not out["resumed"]["pause"]
    assert not out["stopped"]["pause"] and out["stopped"]["end"] == "done"
    assert not out["newScan"]["pause"]


def test_the_trouble_sounds_are_their_own_opt_in():
    out = run(
        f"""
const off = S.cues({json.dumps(trouble(7, 3))}, {json.dumps(trouble(7, 3, 1, "paused", 1))}, {{shots: true, end: true, trouble: false}});
const onAlone = S.cues({json.dumps(trouble(7, 3))}, {json.dumps(trouble(7, 4, 1, "paused", 1))}, {{shots: false, end: false, trouble: true}});
console.log(JSON.stringify({{off, onAlone}}));
"""
    )
    assert not out["off"]["refire"] and not out["off"]["pause"]
    assert out["onAlone"]["refire"] and out["onAlone"]["pause"]
    assert out["onAlone"]["beeps"] == []


def test_the_trouble_sounds_are_on_until_turned_off():
    out = run(
        """
var store = {};
window.localStorage = { getItem: k => store[k] || null, setItem: (k, v) => { store[k] = v; } };
const fresh = window.GEECS_SOUNDS.prefsForTest();
store["geecsScanner.sounds"] = JSON.stringify({ shots: true, end: false, trouble: false });
const off = window.GEECS_SOUNDS.prefsForTest();
console.log(JSON.stringify({fresh, off}));
"""
    )
    assert out["fresh"] == {"shots": False, "end": False, "trouble": True}
    assert out["off"] == {"shots": True, "end": False, "trouble": False}
