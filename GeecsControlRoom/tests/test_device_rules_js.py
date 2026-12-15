"""device_rules.js under node: each row one rule of the device pages' words (skipped without node)."""

from __future__ import annotations

from typing import Any

import pytest

from geecs_control_room.screens import KIT_STATE
from tests._node import call_all, needs_node

KIT = KIT_STATE  # the module's words → the kit's states, as the page reads them

UP = {"value": 1.0, "connected": True, "severity": "NO_ALARM", "alarmStatus": 0}
ENTRY = {
    "role": "exposure",
    "pv": "cam:AcquireTime_RBV",
    "read": "monitor",
    "verdict": "live",
}
VIEW = {"ok": True, "state": "live", "roles": {}}
ROWS_IN = [{"name": "b", "state": "live"}, {"name": "a"}]
CH = ["ch_a_enable", "ch_a_range", "ch_a_coupling", "ch_a_offset"]
KNOWN = CH + ["ch_a_present", "acquire"]
AXES = {"ok": True, "roles": {
    "hls|m1": {"role": "hls", "axis": "m1", "label": "high limit switch", "verdict": "error"},
    "hls|m2": {"role": "hls", "axis": "m2", "label": "high limit switch", "verdict": "live"},
    "fault|": {"role": "fault", "axis": None, "label": "fault", "verdict": "error"},
}}  # fmt: skip


#: A per-axis device with shared roles (a loop): its own record in error, and one axis's.
OWN = {"ok": True, "roles": {
    "state|": {"role": "state", "axis": None, "shared": True, "label": "state", "verdict": "error"},
    "actuator|x": {"role": "actuator", "axis": "x", "shared": False, "label": "actuator", "verdict": "error"},
    "actuator|y": {"role": "actuator", "axis": "y", "shared": False, "label": "actuator", "verdict": "live"},
}}  # fmt: skip


def tol(value: Any, **wire: Any) -> dict[str, Any]:
    """A tolerance role's Hare frame: connected and unalarmed unless ``wire`` says otherwise."""
    return {
        "value": value,
        "connected": True,
        "severity": "NO_ALARM",
        "alarmStatus": 0,
    } | wire


def row(**over: Any) -> dict[str, Any]:
    return {"hareUp": True, "frame": UP, "view": VIEW, "entry": ENTRY} | over


ROWS: list[tuple[str, str, list[Any], Any]] = [
    # the picker's options: by name, the roster's word, the current one selected
    ("picker: by name, unknown for no word", "pickerOptions", [ROWS_IN, "", "camera"],
     [{"value": "", "text": "choose a camera…", "selected": True},
      {"value": "a", "text": "a · unknown", "selected": False},
      {"value": "b", "text": "b · live", "selected": False}]),
    ("picker: the current device is selected", "pickerOptions", [ROWS_IN, "b", "motor"],
     [{"value": "", "text": "choose a motor…", "selected": False},
      {"value": "a", "text": "a · unknown", "selected": False},
      {"value": "b", "text": "b · live", "selected": True}]),
    ("picker: an empty registry says so", "pickerOptions", [[], "", "scope"],
     [{"value": "", "text": "no scope in the registry", "selected": True}]),
    ("picker: a typed name the registry lacks stays chosen", "pickerOptions", [[{"name": "a", "state": "live"}], "z", "camera"],
     [{"value": "", "text": "choose a camera…", "selected": False},
      {"value": "a", "text": "a · live", "selected": False},
      {"value": "z", "text": "z · typed", "selected": True}]),
    ("recovered: the device answered", "recovered", [200], True),
    ("recovered: the roster answered without it", "recovered", [404], True),
    ("recovered: a refusal keeps asking, never reloads", "recovered", [401], False),
    ("recovered: still silent", "recovered", [502], False),
    ("picker note: the listing's detail", "pickerNote", [{"detail": "the module did not answer"}], "the module did not answer"),
    ("picker note: none", "pickerNote", [{"detail": None}], ""),
    # which rows Hare reads
    ("watched: a monitored role", "watched", [ENTRY], True),
    ("watched: read once (the frame URL)", "watched", [ENTRY | {"read": "once"}], True),
    ("watched: never an array on request", "watched", [ENTRY | {"read": "on_request"}], False),
    ("watched: never a command", "watched", [ENTRY | {"read": "never"}], False),
    ("watched: never without a PV", "watched", [ENTRY | {"pv": None}], False),
    ("watched: never a role the module lacks", "watched", [None], False),
    # a row's word
    ("row: the module's verdict", "rowWord", [row()], "live"),
    ("row: an array is on request", "rowWord", [row(entry=ENTRY | {"read": "on_request"})], "on request"),
    ("row: the module silent is unknown", "rowWord", [row(view={"ok": False, "roles": {}})], "unknown"),
    ("row: Hare down is unknown", "rowWord", [row(hareUp=False)], "unknown"),
    ("row: a role the module lacks is unknown", "rowWord", [row(entry=None)], "unknown"),
    # a row's units
    ("units: the family's first", "units", ["bit", "A", {"units": "mm"}], "A"),
    ("units: else the record's for a value", "units", ["readback", None, {"units": "mm"}], "mm"),
    ("units: never the record's for a bit", "units", ["bit", None, {"units": "mm"}], ""),
    ("units: none known", "units", ["setpoint", None, {}], ""),
    # the device route as kept, and the header
    ("view: keeps the heartbeat", "deviceView", [True, {"state": "live", "heartbeat": "stale", "roles": []}],
     {"ok": True, "state": "live", "roles": {}, "heartbeat": "stale", "source": None}),
    ("view: keeps a DB device's source", "deviceView", [True, {"state": "live", "source": "gateway", "roles": []}],
     {"ok": True, "state": "live", "roles": {}, "heartbeat": None, "source": "gateway"}),
    ("view: a refusal is not ok", "deviceView", [False, {"code": "not_found"}], {"ok": False, "roles": {}}),
    ("header: the module's words", "header", [{"ok": True, "state": "error", "heartbeat": "live"}],
     {"state": "error", "heartbeat": "heartbeat live"}),
    ("header: no heartbeat is a dash", "header", [{"ok": True, "state": "live", "heartbeat": None}],
     {"state": "live", "heartbeat": "heartbeat —"}),
    ("header: silent is unknown", "header", [{"ok": False}], {"state": "unknown", "heartbeat": "heartbeat unknown"}),
    # the rail and the readings (device_rail.js)
    ("present: a channel's group, by its present role", "presentRole", [CH, KNOWN], "ch_a_present"),
    ("present: a channel's reading", "presentRole", [["ch_a_total"], KNOWN], "ch_a_present"),
    ("present: a mixed group is never hidden", "presentRole", [["acquire", "ch_a_range"], KNOWN], None),
    ("present: the device names no present role", "presentRole", [CH, CH], None),
    ("hidden: while present reads 0", "hidden", [{"value": 0}], True),
    ("hidden: present, or unknown, shows it", "hidden", [None], False),
    ("write: a checkbox is 1 or 0", "writeValue", [{"type": "checkbox", "tag": "INPUT", "checked": True, "raw": "on"}], 1),
    ("write: a select is its choice's index", "writeValue", [{"type": "select-one", "tag": "SELECT", "raw": "2"}], 2),
    ("write: an empty select sends nothing", "writeValue", [{"type": "select-one", "tag": "SELECT", "raw": ""}], None),
    ("write: a text setting is its text", "writeValue", [{"type": "text", "tag": "INPUT", "raw": "C:/data"}], "C:/data"),
    ("write: a whole-number field", "writeValue", [{"type": "number", "tag": "INPUT", "step": "1", "raw": "7"}], 7),
    ("write: a whole-number field rounds", "writeValue", [{"type": "number", "tag": "INPUT", "step": "1", "raw": "7.5"}], 8),
    ("write: a number", "writeValue", [{"type": "number", "tag": "INPUT", "step": "any", "raw": "0.25"}], 0.25),
    ("write: junk sends nothing", "writeValue", [{"type": "number", "tag": "INPUT", "step": "any", "raw": "x"}], None),
    ("commit: Enter writes a draft", "commitKey", ["Enter", True], "write"),
    ("commit: Escape drops a draft", "commitKey", ["Escape", True], "revert"),
    ("commit: an arrow key never writes", "commitKey", ["ArrowUp", True], None),
    ("commit: Enter without a draft sends nothing", "commitKey", ["Enter", False], None),
    ("tweak: no draft, the press alone", "tweakList", ["twf", "twv", False, 2.0], [["twf", 1]]),
    ("tweak: a draft step is written first, in the same list", "tweakList", ["twr", "twv", True, 0.5], [["twv", 0.5], ["twr", 1]]),
    ("tweak: a draft that is no number sends nothing", "tweakList", ["twf", "twv", True, None], None),
    # the setpoint control: what the field tracks and what stands beside it
    ("sources: areaDetector's X beside X_RBV: the field tracks X, both shown", "sources",
     [{"role": "exposure", "pv": "c:AcquireTime_RBV", "writePv": "c:AcquireTime"}, "exposure", False], {"field": "write", "set": True}),
    ("sources: a motor's .VAL with its .RBV: the field tracks .VAL, both shown", "sources",
     [{"role": "val", "pv": "m:m1.VAL", "writePv": "m:m1.VAL"}, "rbv", False], {"field": "self", "set": True}),
    ("sources: one record (a speed): one value", "sources",
     [{"role": "velo", "pv": "m:m1.VELO", "writePv": "m:m1.VELO"}, "velo", False], {"field": "self", "set": False}),
    ("sources: a DB device tracks its value, its :SP shown beside", "sources",
     [{"role": "Current", "pv": "u:ps:current", "writePv": "u:ps:current:SP"}, "Current", True], {"field": "self", "set": True}),
    ("sources: no entry, the role's own record", "sources", [None, "x", False], {"field": "self", "set": False}),
    ("field text: a number to six digits", "fieldText", [0.1 + 0.2], "0.3"),
    ("field text: a whole number", "fieldText", [12], "12"),
    ("field text: text as it is", "fieldText", ["Name 1"], "Name 1"),
    ("field text: a screen widget's own digits", "fieldText", [1.25, 5], "1.25000"),
    ("field text: nothing read leaves the field", "fieldText", [None], None),
    # the draft: kept until accepted
    ("accepted: the module's word", "accepted", [{"outcome": "accepted", "journalId": 3}], True),
    ("accepted: a refusal is not", "accepted", [{"outcome": "denied", "code": "not_permitted"}], False),
    ("accepted: no answer is not", "accepted", [None], False),
    ("draft: cleared on acceptance", "keepsDraft", [True], False),
    ("draft: kept on a refusal", "keepsDraft", [False], True),
    ("draft: kept when unsent (another write in flight)", "keepsDraft", [None], True),
    # the tolerance and the mark
    ("tolerance: the family's number first", "tolerance", [{"hint": 0.05, "by": tol(0.2), "precision": 3}], 0.05),
    ("tolerance: the module's number before the role (a family skewed between page and image)", "tolerance", [{"hint": 0.05, "by": tol(0.005), "precision": 4}], 0.05),
    ("tolerance: else its role's value (a motor's RDBD)", "tolerance", [{"by": tol(0.002), "precision": 3}], 0.002),
    ("tolerance: else its role's value (a supply's :TOL)", "tolerance", [{"by": tol(0.005), "precision": 2}], 0.005),
    ("tolerance: its role unread judges nothing", "tolerance", [{"by": None, "precision": 3}], None),
    ("tolerance: its role unserved (never connects) judges nothing, never the precision", "tolerance", [{"by": tol(None, connected=False), "precision": 3}], None),
    ("tolerance: its role disconnected, a stale value kept, judges nothing", "tolerance", [{"by": tol(0.005, connected=False), "precision": 3}], None),
    ("tolerance: its role INVALID (a load missing its value: 0 INVALID) judges nothing, never exact", "tolerance", [{"by": tol(0, severity="INVALID", alarmStatus=5), "precision": 3}], None),
    ("tolerance: its role INVALID with a positive value still judges nothing", "tolerance", [{"by": tol(0.005, severity="INVALID", alarmStatus=5), "precision": 3}], None),
    ("tolerance: its role at zero is no tolerance, never exact", "tolerance", [{"by": tol(0), "precision": 3}], None),
    ("tolerance: its role negative is no tolerance", "tolerance", [{"by": tol(-0.005), "precision": 3}], None),
    ("tolerance: its role MINOR still gives its value", "tolerance", [{"by": tol(0.005, severity="MINOR"), "precision": 3}], 0.005),
    ("tolerance: else one unit in the record's last digit", "tolerance", [{"precision": 2}], 0.01),
    ("tolerance: a whole number is exact", "tolerance", [{"precision": 2, "integer": True}], 0),
    ("tolerance: no precision is exact", "tolerance", [{}], 0),
    ("done: DMOV 1 is done", "done", [{"value": 1}], True),
    ("done: DMOV 0 is moving", "done", [{"value": 0}], False),
    ("done: unread is not done", "done", [None], False),
    ("mark: unarmed, none", "mark", [{"now": 5000, "sp": 1, "mv": 2, "tol": 0}], "none"),
    ("mark: before it settles, waiting", "mark", [{"armedAt": 5000, "now": 5500, "sp": 1, "mv": 2, "tol": 0}], "waiting"),
    ("mark: settled outside the tolerance, differs", "mark", [{"armedAt": 5000, "now": 6000, "sp": 1, "mv": 1.02, "tol": 0.01}], "differs"),
    ("mark: one unit in the last digit agrees (float error)", "mark", [{"armedAt": 5000, "now": 6000, "sp": 1.0, "mv": 1.1, "tol": 0.1}], "agrees"),
    ("mark: within it, agrees", "mark", [{"armedAt": 5000, "now": 6000, "sp": 10, "mv": 10.004, "tol": 0.01}], "agrees"),
    ("mark: a motor still moving waits", "mark", [{"armedAt": 5000, "now": 9000, "isDone": False, "sp": 3, "mv": 1, "tol": 0.001}], "waiting"),
    ("mark: a motor done outside its deadband differs", "mark", [{"armedAt": 5000, "now": 9000, "isDone": True, "sp": 3, "mv": 2.99, "tol": 0.001}], "differs"),
    ("mark: a value unread waits", "mark", [{"armedAt": 5000, "now": 9000, "sp": 3, "mv": None, "tol": 0}], "waiting"),
    ("mark: an unread tolerance waits", "mark", [{"armedAt": 5000, "now": 9000, "sp": 3, "mv": 2, "tol": None}], "waiting"),
    ("settle mark: unarmed, none", "settleMark", [{"known": True, "set": True, "now": 9000, "sp": 5, "mv": 3, "tol": 0.01}], "none"),
    ("settle mark: the module silent keeps waiting, never none", "settleMark", [{"known": False, "set": False, "armedAt": 5000, "now": 9000, "sp": None, "mv": None, "tol": 0.01}], "waiting"),
    ("settle mark: one record, nothing to judge", "settleMark", [{"known": True, "set": False, "armedAt": 5000, "now": 9000, "sp": 5, "mv": 3, "tol": 0.01}], "none"),
    ("settle mark: known and settled, mark()'s word", "settleMark", [{"known": True, "set": True, "armedAt": 5000, "now": 9000, "sp": 5, "mv": 3, "tol": 0.01}], "differs"),
    ("disarms: on agreement", "disarms", ["agrees"], True),
    ("disarms: nothing to judge", "disarms", ["none"], True),
    ("disarms: never while waiting (a silent module)", "disarms", ["waiting"], False),
    ("disarms: never while it differs", "disarms", ["differs"], False),
    ("alarms: one axis' error roles, by label", "alarmed", [AXES, "m1"], ["high limit switch"]),
    ("alarms: the other axis has none", "alarmed", [AXES, "m2"], []),
    ("alarms: a device without axes, every error role", "alarmed", [AXES, None], ["high limit switch", "fault"]),
    ("alarms: the module silent, none", "alarmed", [{"ok": False, "roles": {}}, None], []),
    ("alarms: a per-axis device's own records, in the block above its panes", "alarmed", [OWN, None, True], ["state"]),
    ("alarms: an axis pane leaves the device's own records out", "alarmed", [OWN, "x", False], ["actuator"]),
    ("alarms: the device's own block, the module silent", "alarmed", [{"ok": False, "roles": {}}, None, True], []),
    # the compact rail (the camera page, issue 1589): a label struck through on any value shown not worn `ok`
    ("dead: live is not struck", "deadField", [[["set", "live"], ["now", "live"]], KIT], {"dead": False, "why": ""}),
    ("dead: a stale now strikes, named", "deadField", [[["set", "live"], ["now", "stale"]], KIT], {"dead": True, "why": "now: stale"}),
    ("dead: an unnamed word alone", "deadField", [[["", "not answering"]], KIT], {"dead": True, "why": "not answering"}),
    ("dead: off is struck", "deadField", [[["", "off"]], KIT], {"dead": True, "why": "off"}),
    ("dead: no word is unknown", "deadField", [[["", None]], KIT], {"dead": True, "why": "unknown"}),
    # its set and now: shown only once they have disagreed for half a second
    ("apart: within the tolerance agrees", "disagree", [0.02, 0.02001, 0.001, True], False),
    ("apart: past the tolerance", "disagree", [1000000, 1000, 0, True], True),
    ("apart: float noise is no disagreement", "disagree", [0.1 + 0.2, 0.3, 0, True], False),
    ("apart: a tolerance not known judges nothing", "disagree", [1.0, 1.5, None, True], False),
    ("apart: no setpoint of its own never", "disagree", [5, 6, 0, False], False),
    ("apart: an unread value never", "disagree", [5, None, 0, True], False),
    ("apart: text by its words", "disagree", ["Overlay 1", "Overlay 2", 0, True], True),
    ("apart: same text agrees", "disagree", ["Overlay 1", "Overlay 1", 0, True], False),
    ("held: agreeing is nothing", "heldApart", [None, False, 1000], {"since": None, "show": False}),
    ("held: a new disagreement starts the hold", "heldApart", [None, True, 1000], {"since": 1000, "show": False}),
    ("held: not yet half a second", "heldApart", [1000, True, 1499], {"since": 1000, "show": False}),
    ("held: half a second shows it", "heldApart", [1000, True, 1500], {"since": 1000, "show": True}),
    ("held: agreeing again clears it", "heldApart", [1000, False, 3000], {"since": None, "show": False}),
]  # fmt: skip


@pytest.fixture(scope="module")
def answers() -> list[Any]:
    return call_all("device_rules.js", [(fn, args) for _, fn, args, _ in ROWS])


@needs_node
@pytest.mark.parametrize("i", range(len(ROWS)), ids=[r[0] for r in ROWS])
def test_rule(answers: list[Any], i: int) -> None:
    assert answers[i] == ROWS[i][3]


# The real device_rail.js in a VM over a fake page: one supply setpoint (current_sp, its readback current), the
# module's view and Hare's frames the harness's, the clock the harness's, the rules device_rules.js's own.
# An accepted write settles with set 5 and now 3 (`differs`); one device-route poll fails (the module silent);
# the route recovers with the same values: the mark must stand again, never lost until another write.
_RAIL = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const D = require(path.join(dir, "device_rules.js")), C = require(path.join(dir, "camera_rules.js")), S = require(path.join(dir, "screen_rules.js"));
const flush = async () => { for (let i = 0; i < 8; i++) await new Promise((r) => setImmediate(r)); };
let clock = 1000;
function el(props = {}) {
  const on = {}, kids = {};
  const self = Object.assign({ dataset: {}, hidden: false, textContent: "", value: "", disabled: false, title: "", tagName: "SPAN",
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev) { (on[t] || []).forEach((f) => f(ev)); },
    querySelector(sel) { return (kids[sel] = kids[sel] || el()); }, querySelectorAll() { return []; },
    closest() { return null; }, focus() {}, blur() {} }, props);
  return self;
}
const field = el();
const input = el({ tagName: "INPUT", type: "number", step: "any", dataset: { role: "current_sp", readback: "current" },
  closest: (sel) => (sel.startsWith(".field") ? field : null) });
const box = el({ querySelectorAll: (sel) => (sel === ".field [data-role]" ? [input] : []) });
const ENTRIES = {
  "current_sp|": { role: "current_sp", pv: "ps:current:SP", writePv: "ps:current:SP", writable: true, read: "monitor", verdict: "live" },
  "current|": { role: "current", pv: "ps:current", writePv: null, writable: false, read: "monitor", verdict: "live" },
};
let up = true;
const FRAMES = { current_sp: { value: 5, connected: true }, current: { value: 3, connected: true } };
const P = {
  view: () => (up ? { ok: true, state: "live", roles: ENTRIES, source: "native" } : { ok: false, roles: {} }),
  entry: (role) => (up ? ENTRIES[role + "|"] : undefined),
  frame: (role) => (up ? FRAMES[role] : undefined), target: () => null,
  meta: () => ({ precision: 2 }), word: () => (up ? "live" : "unknown"), on() {},
};
const writes = { write: async () => true, busy: () => false };
const ids = { "kit-state": el({ textContent: "{}" }), "write-out": el() };
const document = { getElementById: (id) => ids[id] || null, activeElement: null };
const ctx = vm.createContext({ window: { GeecsCameraRules: C, GeecsDeviceRules: D, GeecsScreenRules: S }, document, console, CSS: { escape: (s) => s },
  Date: { now: () => clock }, setTimeout: () => 0 });
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const rail = ctx.window.GeecsDeviceRail.make(P, box, writes);
const state = () => ({ differs: !field.querySelector(".differs").hidden, armed: input.dataset.armed !== undefined });
(async () => {
  const out = {};
  input.value = "5"; input.dataset.draft = "1";
  input.fire("keydown", { key: "Enter", preventDefault() {} });
  await flush();
  out.accepted = state();
  clock += 1500; rail.fill();
  out.settled = state();
  up = false; rail.fill();
  out.silent = state();
  up = true; rail.fill();
  out.recovered = state();
  FRAMES.current = { value: 5, connected: true }; rail.fill();
  out.agreed = state();
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_a_failed_poll_never_loses_the_differs_mark() -> None:
    from tests._node import run

    page = run("device_rail.js", _RAIL)
    assert page["accepted"] == {"differs": False, "armed": True}  # inside the settle
    assert page["settled"] == {"differs": True, "armed": True}  # set 5, now 3
    assert page["silent"][
        "armed"
    ]  # the module silent: the mark may hide, the arming stays
    assert page["recovered"] == {
        "differs": True,
        "armed": True,
    }  # the same mismatch: the mark again
    assert page["agreed"] == {
        "differs": False,
        "armed": False,
    }  # verified agreement disarms


# The same rail over a supply whose setpoint names its IOC's set-tolerance record (tolerance_by: current_tol,
# read once): an accepted write of 5 settles with the measured value and the :TOL frame each case's (stdin).
_TOL_RAIL = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const D = require(path.join(dir, "device_rules.js")), C = require(path.join(dir, "camera_rules.js")), S = require(path.join(dir, "screen_rules.js"));
const { mv, tol } = JSON.parse(fs.readFileSync(0, "utf8"));
const flush = async () => { for (let i = 0; i < 8; i++) await new Promise((r) => setImmediate(r)); };
let clock = 1000;
function el(props = {}) {
  const on = {}, kids = {};
  return Object.assign({ dataset: {}, hidden: false, textContent: "", value: "", disabled: false, title: "", tagName: "SPAN",
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev) { (on[t] || []).forEach((f) => f(ev)); },
    querySelector(sel) { return (kids[sel] = kids[sel] || el()); }, querySelectorAll() { return []; },
    closest() { return null; }, focus() {}, blur() {} }, props);
}
const field = el();
const input = el({ tagName: "INPUT", type: "number", step: "any", dataset: { role: "current_sp", readback: "current", tolBy: "current_tol" },
  closest: (sel) => (sel.startsWith(".field") ? field : null) });
const box = el({ querySelectorAll: (sel) => (sel === ".field [data-role]" ? [input] : []) });
const ENTRIES = {
  "current_sp|": { role: "current_sp", pv: "ps:current:SP", writePv: "ps:current:SP", writable: true, read: "monitor", verdict: "live", tolerance: null },
  "current|": { role: "current", pv: "ps:current", writePv: null, writable: false, read: "monitor", verdict: "live" },
  "current_tol|": { role: "current_tol", pv: "ps:current:TOL", writePv: null, writable: false, read: "once", verdict: null },
};
const FRAMES = { current_sp: { value: 5, connected: true }, current: { value: mv, connected: true }, current_tol: tol };
const P = {
  view: () => ({ ok: true, state: "live", roles: ENTRIES, source: "native" }),
  entry: (role) => ENTRIES[role + "|"],
  frame: (role) => (D.watched(ENTRIES[role + "|"]) ? FRAMES[role] : undefined), target: () => null,
  meta: () => ({ precision: 2 }), word: () => "live", on() {},
};
const writes = { write: async () => true, busy: () => false };
const ids = { "kit-state": el({ textContent: "{}" }), "write-out": el() };
const document = { getElementById: (id) => ids[id] || null, activeElement: null };
const ctx = vm.createContext({ window: { GeecsCameraRules: C, GeecsDeviceRules: D, GeecsScreenRules: S }, document, console, CSS: { escape: (s) => s },
  Date: { now: () => clock }, setTimeout: () => 0 });
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const rail = ctx.window.GeecsDeviceRail.make(P, box, writes);
(async () => {
  input.value = "5"; input.dataset.draft = "1";
  input.fire("keydown", { key: "Enter", preventDefault() {} });
  await flush();
  clock += 1500; rail.fill();
  console.log(JSON.stringify({ differs: !field.querySelector(".differs").hidden, armed: input.dataset.armed !== undefined }));
})();
"""


@needs_node
@pytest.mark.parametrize(
    "mv, frame, want",
    [
        # 4 mA off a 0.005 A tolerance: inside it, though the record shows 0.01 A (the old judge differed at 0.01)
        (5.004, tol(0.005), {"differs": False, "armed": False}),
        (4.99, tol(0.005), {"differs": True, "armed": True}),  # 10 mA off: outside it
        # no tolerance: the mark waits, judges nothing and keeps the arming; never exact, never the precision
        (4.99, tol(None, connected=False), {"differs": False, "armed": True}),  # unserved (not redeployed)
        (4.99, None, {"differs": False, "armed": True}),  # no frame yet
        (5.004, tol(0, severity="INVALID", alarmStatus=5), {"differs": False, "armed": True}),  # 0 INVALID
        (5.004, tol(0.005, severity="INVALID", alarmStatus=5), {"differs": False, "armed": True}),
        (5.004, tol(0), {"differs": False, "armed": True}),  # zero is no tolerance, never exact
        (5.004, tol(-0.005), {"differs": False, "armed": True}),
    ],
    ids=["inside", "outside", "unserved", "unread", "zero-invalid", "invalid", "zero", "negative"],
)  # fmt: skip
def test_a_supply_is_judged_by_its_iocs_set_tolerance(mv: float, frame: Any, want: dict) -> None:  # fmt: skip
    import json

    from tests._node import run

    assert (
        run("device_rail.js", _TOL_RAIL, json.dumps({"mv": mv, "tol": frame})) == want
    )
