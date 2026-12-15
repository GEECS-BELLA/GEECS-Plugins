"""Apply's link to the Control Room asks first while the form holds an unsaved edit.

Under node, the page's ``setups.js`` with only the link on the page: a click
with no edit follows the link; with an edit it asks, and a No keeps the page
(the Control Room applies the setup as committed, never the edit shown here).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

_SETUPS = (
    Path(__file__).resolve().parents[1] / "geecs_configurator" / "static" / "setups.js"
)

_HARNESS = r"""
function el() {
  return { on: {}, dataset: {}, addEventListener(k, fn) { this.on[k] = fn; } };
}
const link = el();
const body = el(); body.dataset = { root: "", id: "low_power.yaml", experiment: "Bench" };
let dirty = false, answer = false, asked = 0;
global.document = { body, createElement: el, querySelector: (s) => (s === "#live-apply" ? link : null), querySelectorAll: () => [] };
global.window = { GeecsConfiguratorPage: { operator: () => "Ada", dirty: () => dirty }, confirm: () => { asked += 1; return answer; } };
global.location = { href: "" };
require(process.argv[1]);
const click = () => { let stopped = false; link.on.click({ preventDefault() { stopped = true; } }); return stopped; };
const out = {};
out.clean = { stopped: click(), asked };
dirty = true; answer = false;
out.declined = { stopped: click(), asked };
answer = true;
out.accepted = { stopped: click(), asked };
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def run() -> dict:
    if not node_available():
        pytest.skip("node is not installed")
    done = subprocess.run(["node", "-e", _HARNESS, str(_SETUPS)], capture_output=True, text=True, timeout=60)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_with_no_edit_the_link_opens_without_asking(run: dict) -> None:
    assert run["clean"] == {"stopped": False, "asked": 0}


def test_with_an_edit_the_link_asks_and_a_no_keeps_the_page(run: dict) -> None:
    assert run["declined"] == {"stopped": True, "asked": 1}
    assert run["accepted"] == {"stopped": False, "asked": 2}
