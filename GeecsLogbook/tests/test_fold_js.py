"""``fold.js``: the day page renders shut and reopens what this viewer opened.

Run under node against a fake page: three sections' worth of folds (a day
section, two scans, three notes — one inside a scan — and a device list),
the Expand all button, and storage that is either a plain map or one that
throws (a private window). Each case loads the script fresh and reports
which folds are open, what the button says and what storage holds.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

_FOLD = Path(__file__).resolve().parents[1] / "geecs_logbook/static/fold.js"

_HARNESS = r"""
const vm = require("vm");
const fs = require("fs");
// `node -e` has no script path in argv, so the arguments are the LAST two.
const [src, caseJson] = process.argv.slice(-2);
const c = JSON.parse(caseJson);

const listeners = {};
function storage(init) {
  if (init === "throws") {
    const no = () => { throw new Error("SecurityError"); };
    return { getItem: no, setItem: no, removeItem: no, dump: () => "throws" };
  }
  const m = new Map(Object.entries(init || {}));
  return {
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => m.set(k, String(v)),
    removeItem: (k) => m.delete(k),
    dump: () => Object.fromEntries(m),
  };
}
const local = storage(c.local);
const session = storage(c.session);

const byId = {};
/* A selector list of `details.<class>` parts, each with optional
   `:not(.<class>)`, matched against an element's classes, so the page
   answers fold.js's SELECTOR as a browser would. */
const hits = (el, sel) => sel.split(",").some((part) => {
  const not = [...part.matchAll(/:not\(\.([\w-]+)\)/g)].map((m) => m[1]);
  const want = part.trim().replace(/:not\([^)]*\)/g, "").split(".").slice(1);
  return want.length > 0 && want.every((c) => el.cls.includes(c))
    && !not.some((c) => el.cls.includes(c));
});
function fold(id, parent, cls) {
  const el = {
    tagName: "DETAILS", id, parentElement: parent || null, _open: false, cls,
    matches: (sel) => hits(el, sel),
    get open() { return this._open; },
    set open(v) {
      const was = this._open; this._open = !!v;
      if (was !== this._open) (listeners.toggle || []).forEach((fn) => fn({ target: this }));
    },
  };
  if (id) byId[id] = el;
  return el;
}
const main = { tagName: "MAIN", id: "logbook", dataset: { day: "2026-09-11" }, parentElement: null };
byId.logbook = main;
const btn = {
  dataset: { expanded: "false" }, textContent: "Expand all", _click: null,
  addEventListener: (ev, fn) => { btn._click = fn; },
};
byId["toggle-all"] = btn;
const secDay = fold("section-day", main, ["daysec"]);
const scanA = fold("Scan001", main, ["panel", "scan"]);
const scanB = fold("Scan002", main, ["panel", "scan"]);
const e1 = fold("entry-1", main, ["entry"]);
const e2 = fold("entry-2", main, ["entry"]);
const e3 = fold("entry-3", scanB, ["entry"]);
const dev = fold("", scanA, ["devlist"]);  // a device list: no id
if (c.devOpen) dev._open = true;          // three or fewer devices: drawn open
const all = [secDay, scanA, scanB, e1, e2, e3, dev];
if (c.gap) {                              // an interscan operation: drawn open
  const gap = fold("entry-gap", main, ["entry", "entry-interscan"]);
  gap._open = true;
  all.push(gap);
}

const document = {
  getElementById: (id) => byId[id] || null,
  querySelectorAll: (sel) => all.filter((el) => hits(el, sel)),
  addEventListener: (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); },
};
vm.runInNewContext(fs.readFileSync(src, "utf8"),
  { document, localStorage: local, sessionStorage: session, JSON, Set, Array, Date });

/* A bare id is the viewer's toggle (a pointerdown first, as a click on a
   <summary> has); "script:<id>" is a toggle no gesture preceded — nav.js
   opening a permalink's target on arrival. */
for (const step of c.steps || []) {
  if (step === "click") btn._click();
  else if (step.startsWith("script:")) { const el = byId[step.slice(7)]; el.open = !el.open; }
  else {
    (listeners.pointerdown || []).forEach((fn) => fn({}));
    byId[step].open = !byId[step].open;
  }
}
console.log(JSON.stringify({
  open: all.filter((e) => e.open).map((e) => e.id || "devlist"),
  label: btn.textContent, expanded: btn.dataset.expanded,
  local: local.dump(), session: session.dump(),
}));
"""

KEY = "scanlog.open.2026-09-11"
IDS = ["section-day", "Scan001", "Scan002", "entry-1", "entry-2", "entry-3"]


def run(case: dict) -> dict:
    """Run fold.js once over the fake page and return what it left."""
    done = subprocess.run(
        ["node", "-e", _HARNESS, str(_FOLD), json.dumps(case)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


pytestmark = pytest.mark.skipif(not node_available(), reason="node not on PATH")


def test_a_first_visit_leaves_everything_shut() -> None:
    """No storage: nothing opens, and the button offers to expand."""
    out = run({})
    assert out["open"] == []
    assert out["label"] == "Expand all" and out["expanded"] == "false"
    assert KEY not in out["local"]


def test_what_this_viewer_opened_comes_back() -> None:
    """The stored ids reopen; the others stay shut."""
    out = run({"local": {KEY: json.dumps(["Scan001", "entry-2"])}})
    assert out["open"] == ["Scan001", "entry-2"]
    assert out["label"] == "Expand all"


def test_a_toggle_is_remembered() -> None:
    """Opening one note records it; shutting it again forgets it."""
    out = run({"steps": ["entry-1"]})
    assert json.loads(out["local"][KEY]) == ["entry-1"]
    out = run({"local": {KEY: json.dumps(["entry-1"])}, "steps": ["entry-1"]})
    assert out["open"] == [] and KEY not in out["local"]


def test_a_deleted_note_drops_out() -> None:
    """An id no longer on the page is not carried forward."""
    out = run({"local": {KEY: json.dumps(["entry-gone", "Scan002"])}})
    assert json.loads(out["local"][KEY]) == ["Scan002"]


def test_expand_all_then_collapse_all() -> None:
    """Expand all opens every fold but a scan's device list; Collapse all shuts them and clears the key."""
    out = run({"steps": ["click"]})
    assert sorted(out["open"]) == sorted(IDS)
    assert sorted(json.loads(out["local"][KEY])) == sorted(IDS)
    assert out["label"] == "Collapse all" and out["expanded"] == "true"
    out = run({"steps": ["click", "click"]})
    assert out["open"] == [] and KEY not in out["local"]
    assert out["label"] == "Expand all"


def test_a_device_list_drawn_open_survives_collapse_all() -> None:
    """A list of three or fewer devices is drawn open, and neither button changes it."""
    out = run({"devOpen": True, "steps": ["click"]})
    assert "devlist" in out["open"]
    out = run({"devOpen": True, "steps": ["click", "click"]})
    assert out["open"] == ["devlist"] and out["label"] == "Expand all"


def test_an_interscan_operation_stays_open_through_both_buttons() -> None:
    """Drawn open, it is neither shut by Collapse all nor counted by the label."""
    out = run({"gap": True})
    assert out["open"] == ["entry-gap"] and out["label"] == "Expand all"
    out = run({"gap": True, "steps": ["click"]})
    assert sorted(out["open"]) == sorted([*IDS, "entry-gap"])
    assert out["label"] == "Collapse all"
    assert "entry-gap" not in json.loads(out["local"][KEY])
    out = run({"gap": True, "steps": ["click", "click"]})
    assert out["open"] == ["entry-gap"] and out["label"] == "Expand all"


def test_a_saved_interscan_operation_is_not_remembered() -> None:
    """Its save hand-off opens it but stores nothing: nothing would ever forget the id."""
    out = run(
        {"gap": True, "session": {"scanlog.justSaved": json.dumps(["entry-gap"])}}
    )
    assert out["open"] == ["entry-gap"] and KEY not in out["local"]


def test_your_saved_note_opens_with_its_scan_once() -> None:
    """The note editor.js names opens, and the scan around it; the hand-off is consumed."""
    out = run({"session": {"scanlog.justSaved": json.dumps(["entry-3"])}})
    assert sorted(out["open"]) == ["Scan002", "entry-3"]
    assert out["session"] == {}
    assert sorted(json.loads(out["local"][KEY])) == ["Scan002", "entry-3"]


def test_the_ops_books_expand_all_is_not_read() -> None:
    """``scanlog.expandAll`` (the ops book's flag) never opens the day."""
    out = run({"local": {"scanlog.expandAll": "true"}})
    assert out["open"] == []
    assert out["local"]["scanlog.expandAll"] == "true"


def test_a_private_window_starts_shut_and_still_works() -> None:
    """Storage that throws: nothing restores, and Expand all still opens everything."""
    out = run({"local": "throws", "session": "throws", "steps": ["click"]})
    assert sorted(out["open"]) == sorted(IDS)
    assert out["label"] == "Collapse all"


def test_a_copy_opens_every_copied_note() -> None:
    """A section copy names several notes; each opens, and a bare id (the older form) still works."""
    out = run({"session": {"scanlog.justSaved": json.dumps(["entry-1", "entry-2"])}})
    assert sorted(out["open"]) == ["entry-1", "entry-2"]
    out = run({"session": {"scanlog.justSaved": "entry-1"}})
    assert out["open"] == ["entry-1"]


def test_an_arrival_is_shown_not_remembered() -> None:
    """What a script opens with no gesture (a permalink's reveal) is open but not stored."""
    out = run({"steps": ["script:Scan002", "script:entry-3"]})
    assert sorted(out["open"]) == ["Scan002", "entry-3"]
    assert KEY not in out["local"]
    # and the viewer's own toggle afterwards is still recorded, alone
    out = run({"steps": ["script:Scan002", "entry-1"]})
    assert json.loads(out["local"][KEY]) == ["entry-1"]
