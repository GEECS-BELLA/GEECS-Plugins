"""setup_runs.js under node with a fake fetch: the library, a run started once, a refusal, a stop (skipped without node)."""

from __future__ import annotations

from typing import Any

import pytest

from tests._node import STATIC, needs_node, run

_HARNESS = r"""
global.window = {
  GeecsScreenRules: require(process.argv[2]),
  GeecsPoller: require(process.argv[3]),
};
// begin()'s timers, ticked by hand
const timers = [];
global.setInterval = (f) => { timers.push(f); return timers.length; };
const { make } = require(process.argv[1]);
const sent = [];
let answers = {};
global.fetch = async (url, opts = {}) => {
  sent.push([opts.method || "GET", url, opts.body ? JSON.parse(opts.body) : null]);
  const [status, body] = answers[`${opts.method || "GET"} ${url}`] || [500, { detail: "no answer set" }];
  return { ok: status < 300, status, json: async () => body };
};

(async () => {
  const out = {};
  let changes = 0;
  const s = make({ root: "/room", pollMs: 2000, onChange: () => changes++ });

  // the module silent: the error says so, no names
  await s.readPlans();
  out.silent = [s.error, s.names];

  // the library: names in the module's order; a run started elsewhere is followed
  answers["GET /room/api/actions"] = [200, { plans: [
    { name: "b", description: "B", steps: 2, hazardSteps: [] },
    { name: "a", description: "A", steps: 1, hazardSteps: [], running: "r0" },
  ] }];
  const seen = changes;
  await s.readPlans();
  out.listed = [s.error, s.names, s.run("a") && s.run("a").state, changes > seen];

  // a run started once: the operator and confirm sent, the run tracked
  answers["POST /room/api/actions/b/run"] = [202, { id: "r1", plan: "b", state: "running", steps: [{ index: 1, state: "running" }] }];
  const started = await s.start("b", "ann", true, "d1");
  out.started = [started.status, s.run("b").id, sent[sent.length - 1]];

  // a refusal: the status and body back, nothing tracked
  answers["POST /room/api/actions/a%20b/run"] = [428, { code: "confirm_required", detail: "hazard" }];
  const refused = await s.start("a b", "ann", false);
  out.refused = [refused.status, refused.body.code, s.run("a b")];

  // a stop goes to the tracked run; a setup with no run sends nothing
  const before = sent.length;
  s.stop("b");
  s.stop("never");
  await new Promise((r) => setTimeout(r, 0));
  out.stops = sent.slice(before).map(([m, u]) => `${m} ${u}`);

  // the polling (begin): a run the module still holds is followed to its end; one it no longer holds is lost
  answers["GET /room/api/actions/runs/r1"] = [200, { id: "r1", plan: "b", state: "done", steps: [{ index: 1, state: "done" }] }];
  answers["GET /room/api/actions/runs/r0"] = [404, { code: "not_found" }];
  s.begin();
  timers[0]();
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
  out.polled = [s.run("b").state, s.run("a").state];

  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def out() -> dict[str, Any]:
    harness = _HARNESS.replace(
        "process.argv[2]", repr(str(STATIC / "screen_rules.js"))
    ).replace(  # fmt: skip
        "process.argv[3]", repr(str(STATIC / "poller.js"))
    )
    return run("setup_runs.js", harness)


@needs_node
def test_a_silent_module_lists_nothing_and_says_why(out) -> None:
    error, names = out["silent"]
    assert error.startswith("the module's actions:") and names == []


@needs_node
def test_the_library_is_the_modules_in_its_order_with_a_run_started_elsewhere(out) -> None:  # fmt: skip
    assert out["listed"] == [None, ["b", "a"], "running", True]


@needs_node
def test_a_run_is_sent_once_with_the_operator_and_tracked(out) -> None:
    status, run_id, request = out["started"]
    assert status == 202 and run_id == "r1"
    assert request == ["POST", "/room/api/actions/b/run", {"operator": "ann", "confirm": True, "digest": "d1"}]  # fmt: skip


@needs_node
def test_a_refusal_comes_back_and_nothing_is_tracked(out) -> None:
    assert out["refused"] == [428, "confirm_required", None]


@needs_node
def test_stop_goes_to_the_tracked_run_only(out) -> None:
    assert out["stops"] == ["POST /room/api/actions/runs/r1/stop"]


@needs_node
def test_a_run_is_followed_to_its_end_and_one_the_module_lost_is_lost(out) -> None:
    assert out["polled"] == ["done", "lost"]
