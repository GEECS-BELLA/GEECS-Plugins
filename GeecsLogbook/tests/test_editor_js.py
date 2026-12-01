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
