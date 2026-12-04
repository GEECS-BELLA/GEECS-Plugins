"""``editor.js`` loads on a day page that holds a copy form.

The script wires the whole page in one pass, so a call to a name that does
not exist throws before the page-wide click handler is registered, and
every composer, Keep, Edit and Delete on the page goes dead. Run under node
against a stub page that holds one copy form and nothing else: the copy
form's branch is the one covered (it reads the remembered operator name at
load); a composer's own branches are not run here.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

_EDITOR = Path(__file__).resolve().parents[1] / "geecs_logbook/static/editor.js"

_HARNESS = r"""
const listeners = [];
const anything = new Proxy(function () {}, {
  get: (t, k) => (k === Symbol.toPrimitive ? () => "" : anything),
  apply: () => anything,
});
const who = { value: "" };
const form = {
  dataset: { copySection: "calibrations", from: "2026-01-01" },
  querySelector: (s) => (s === ".who" ? who : anything),
  addEventListener() {},
};
global.window = { GeecsOperator: { get: () => "ann", set() {} }, addEventListener() {} };
global.document = {
  getElementById: (id) =>
    id === "logbook" ? { dataset: { api: "/api", day: "2026-01-02" } } : null,
  querySelector: () => null,
  querySelectorAll: (s) => (s === "form.copyform" ? [form] : []),
  addEventListener: (kind) => listeners.push(kind),
};
global.localStorage = { getItem: () => null, setItem() {} };
global.fetch = () => new Promise(() => {});
"""


def _load() -> dict:
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available")
    script = (
        _HARNESS
        + _EDITOR.read_text()
        + "\nconsole.log(JSON.stringify({ listeners, who: who.value }));"
    )
    done = subprocess.run(
        ["node", "-"], input=script, text=True, capture_output=True, timeout=30
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_script_loads_and_wires_the_page() -> None:
    """Nothing throws at load, so the page-wide click handler is registered."""
    assert "click" in _load()["listeners"]


def test_the_copy_form_takes_the_remembered_name() -> None:
    """The copy form's name box is filled from the name every surface shares."""
    assert _load()["who"] == "ann"


# "+ conclusion": the click handler opens the scan's composer with the tag in
# it. A fuller stub than the one above: one composer host, its textarea, and
# the page-wide click listener captured so a click can be handed to it.
_OPEN = r"""
const G = globalThis;
const clicks = [];
function textarea(value) {
  return { value, caret: null, focus() {}, dispatchEvent() {},
    setSelectionRange(a) { this.caret = a; } };
}
const ta = textarea(START_VALUE);
const form = { dataset: SAVED ? { entry: "abc" } : {}, querySelector: () => null };
const host = { hidden: true, scrollIntoView() {},
  querySelector: (s) => (s === "form.composer" ? form : s === ".ta" ? ta : null) };
const row = { hidden: false };
G.window = { GeecsOperator: { get: () => "", set() {} }, addEventListener() {} };
G.Event = function (t) { this.type = t; };
G.CustomEvent = G.Event;
G.document = {
  getElementById: (id) => (id === "logbook" ? { dataset: { api: "/api", day: "2026-09-11" } } : null),
  querySelector: (s) => (s === '[data-compose-host="scan-0003"]' ? host
    : s === '[data-insert="scan-0003"]' ? row : null),
  querySelectorAll: () => [],
  addEventListener: (kind, fn) => { if (kind === "click") clicks.push(fn); },
};
G.localStorage = { getItem: () => null, setItem() {} };
G.sessionStorage = G.localStorage;
G.fetch = () => new Promise(() => {});
"""

_CLICK = r"""
const btn = { dataset: { openComposer: "scan-0003", composeTag: "conclusion" },
  closest: (s) => (s === "button" ? btn : null) };
const ev = { target: btn, preventDefault() {} };
for (let i = 0; i < PRESSES; i++) clicks.forEach((fn) => fn(ev));
const RESULT = JSON.stringify({ value: ta.value, caret: ta.caret, open: !host.hidden });
"""


def _press(start: str = "", saved: bool = False, presses: int = 1) -> dict:
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available")
    script = (
        _OPEN.replace("START_VALUE", json.dumps(start)).replace(
            "SAVED", json.dumps(saved)
        )
        + _EDITOR.read_text()
        + _CLICK.replace("PRESSES", str(presses))
        + "\nconsole.log(RESULT);"
    )
    done = subprocess.run(
        ["node", "-"], input=script, text=True, capture_output=True, timeout=30
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_add_conclusion_prefills_the_tag_once() -> None:
    """An empty composer opens with ``#conclusion `` and the caret after it; twice is still once."""
    assert _press(presses=2) == {
        "value": "#conclusion ",
        "caret": 12,
        "open": True,
    }


def test_add_conclusion_goes_in_front_of_text() -> None:
    """Text already typed is kept, behind the tag; a body with the tag is left alone."""
    assert _press("half a thought")["value"] == "#conclusion half a thought"
    assert _press("ends #Conclusion")["value"] == "ends #Conclusion"


def test_add_conclusion_never_touches_a_saved_entry() -> None:
    """An autosaved composer is an entry already: its text is not rewritten."""
    assert _press("saved text", saved=True)["value"] == "saved text"
