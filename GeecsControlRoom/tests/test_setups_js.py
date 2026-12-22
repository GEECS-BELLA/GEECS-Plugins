"""setups.js in a node vm with a minimal page and a fake module: the list, hazards unknown, the confirm sent (skipped without node)."""

from __future__ import annotations

from typing import Any

import pytest

from tests._node import needs_node, run

_HARNESS = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0)); };
function el(tag, props = {}) {
  const on = {};
  return Object.assign({ tagName: tag, dataset: {}, hidden: false, disabled: false, textContent: "", value: "", title: "", href: "", options: [],
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev = {}) { return Promise.all((on[t] || []).map((f) => f(ev))); },
    replaceChildren(...xs) { this.options = xs; if (!xs.some((o) => o.value === this.value)) this.value = xs.length ? xs[0].value : ""; },
    append() {}, focus() {} }, props);
}
const ids = {};
for (const id of ["setup", "apply", "stop", "edit", "out", "run-panel", "run-who", "steps", "about", "hazards", "problem", "word", "confirm-title", "confirm-what", "confirm-note"]) ids[id] = el("X");
ids.operator = el("INPUT");
const asked = [];
ids.confirm = el("DIALOG", { showModal() { asked.push(ids["confirm-note"].textContent); this.onclick({ target: { value: "write" } }); }, close() {} });
const dot = el("SPAN");
const main = el("MAIN", { dataset: { editTemplate: "http://cfg/?kind=setup&id=__SETUP__.yaml", nameSlot: "__SETUP__" } });
const document = { body: { dataset: { root: "" } }, getElementById: (id) => ids[id] || null,
  querySelector: (s) => (s === "main.setups" ? main : s === ".ws .dot" ? dot : null), createElement: (t) => el(t) };
const PLANS = [
  { name: "A", description: "unknown hazards", steps: 1, hazardSteps: null },
  { name: "B", description: "no hazards", steps: 2, hazardSteps: [], digest: "dB" },
  { name: "C", description: "one hazard", steps: 1, hazardSteps: [{ index: 1, device: "U_PLC", role: "do2", value: 1 }], digest: "dC" },
];
const posts = [];
const fetch = async (url, opts = {}) => {
  if (opts.method === "POST") { posts.push([url, JSON.parse(opts.body)]); return { ok: true, status: 202, json: async () => ({ id: "r" + posts.length, plan: url.split("/")[3], state: "running", steps: [] }) }; }
  if (url === "/api/actions") return { ok: true, status: 200, json: async () => ({ plans: PLANS }) };
  return { ok: true, status: 200, json: async () => ({ id: "x", state: "running", steps: [] }) };
};
const ctx = vm.createContext({ document, fetch, console, setTimeout, setInterval: () => 0,
  location: { hash: "#A", pathname: "/setups" }, history: { replaceState() {} },
  Option: function (text, value) { return { text, value }; },
  window: { GeecsOperator: { get: () => "ann", set() {} } } });
ctx.window.GeecsScreenRules = require(path.join(dir, "screen_rules.js"));
ctx.window.GeecsPoller = require(path.join(dir, "poller.js"));
ctx.window.GeecsSetupRuns = require(path.join(dir, "setup_runs.js"));
global.window = ctx.window; // setup_runs.js reads window's rules and poller
global.fetch = fetch;
global.setInterval = () => 0; // begin()'s polling, never ticked here
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
(async () => {
  const out = {};
  await flush();
  out.operator = ids.operator.value;
  out.list = ids.setup.options.map((o) => o.value);
  out.A = [ids.setup.value, ids.word.textContent, ids.apply.disabled, ids.hazards.hidden];
  ids.setup.value = "B"; await ids.setup.fire("change");
  out.edit = [ids.edit.hidden, ids.edit.href];
  await ids.apply.fire("click"); await flush();
  ids.setup.value = "C"; await ids.setup.fire("change");
  await ids.apply.fire("click"); await flush();
  out.asked = asked;
  out.posts = posts;
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.fixture(scope="module")
def out() -> dict[str, Any]:
    return run("setups.js", _HARNESS)


@needs_node
def test_the_page_takes_the_shared_operator_name(out) -> None:
    assert out["operator"] == "ann"


@needs_node
def test_the_list_is_the_modules_and_the_address_chooses(out) -> None:
    assert out["list"] == ["", "A", "B", "C"]
    assert out["A"][0] == "A"


@needs_node
def test_hazards_unknown_is_said_and_apply_waits(out) -> None:
    _, word, disabled, hidden = out["A"]
    assert word == "hazards unknown" and disabled is True and hidden is False


@needs_node
def test_the_edit_link_opens_the_chosen_setup(out) -> None:
    assert out["edit"] == [False, "http://cfg/?kind=setup&id=B.yaml"]


@needs_node
def test_apply_always_asks_and_names_the_setup_it_showed(out) -> None:
    """The list's digest goes with every run: the module refuses one whose setup or hazards changed since (409)."""
    assert out["asked"] == ["", "Hazard step 1: U_PLC · do2 ← 1"]  # asked for both
    assert out["posts"] == [
        ["/api/actions/B/run", {"operator": "ann", "confirm": False, "digest": "dB"}],
        ["/api/actions/C/run", {"operator": "ann", "confirm": True, "digest": "dC"}],
    ]
