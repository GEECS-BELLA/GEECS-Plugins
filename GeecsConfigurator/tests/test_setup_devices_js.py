"""The setup and trigger profile editors' suggestions and Validate, under node, on the scanner's own demo device list.

``setup-devices.js`` is called as the form calls it, for each field of a
step; ``configurator.js`` is run as the page with a real ``form.js``, its
answers held until released, for what an operator sees of a Validate.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from geecs_schemas import ScanVariables, Setup, TriggerProfile
from geecs_web_theme import static_dir
from geecs_web_theme.testing import node_available

_STATIC = Path(__file__).resolve().parents[1] / "geecs_configurator" / "static"


def _node(harness: str, *scripts: Path) -> dict:
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available")
    from geecs_scanner.service.demo import demo_device_list

    stdin = json.dumps([demo_device_list().devices().model_dump(mode="json"), Setup.model_json_schema(), TriggerProfile.model_json_schema(), ScanVariables.model_json_schema()])  # fmt: skip
    done = subprocess.run(["node", "-e", harness, *map(str, scripts)], input=stdin, capture_output=True, text=True, timeout=60)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


_SUGGEST = r"""
const G = require(process.argv[1]);
const [L] = JSON.parse(require("fs").readFileSync(0, "utf8"));
const ask = (step, field) => G.suggest(L, ["steps", 0, field], { steps: [step] });
const names = (s) => s && s.options.map((o) => o.value);
const set = (device, variable) => ({ do: "set", device, variable }), check = (device, variable) => ({ do: "check", device, variable });
const put = (write, field) => G.suggest(L, ["states", "OFF", 0, field], { states: { OFF: [write] } });
const BIT = (reads, trigger) => ({ devices: [{ name: "D", variables: [{ name: "out", spellings: [], kind: "number", integer: true, min: 0, max: 1, options: [], reads, writable: true, trigger: trigger || "word" }] }] });
const label = (s, name) => s.options.filter((o) => o.value === name)[0].label;
const out = {
  devices: names(ask(set("", ""), "device")), stage: label(ask(set("", ""), "device"), "U_Stage"), unplugged: label(ask(set("", ""), "device"), "U_S2H"),
  supplySet: names(ask(set("U_S1H", ""), "variable")), supplyCheck: names(ask(check("U_S1H", ""), "variable")),
  stageSet: names(ask(set("U_Stage", ""), "variable")), axis: label(ask(set("U_Stage", ""), "variable"), "m1"), axisHint: ask(set("U_Stage", "m1.val"), "variable").hint,
  jet: label(ask(set("U_HP_Daq", ""), "variable"), "Jet pressure"),
  value: { current: ask(set("U_S1H", "current"), "value"), sp: ask(set("U_S1H", "current_sp"), "value").hint, pressure: ask(set("U_HP_Daq", "Jet pressure"), "value").hint,
    shutter: ask(set("U_148_PLC", "shutter1"), "value"), gas: ask(set("U_HP_Daq", "Gas"), "value").hint, output: ask(set("U_S1H", "output_sp"), "value").hint },
  expected: { pressure: ask(check("U_HP_Daq", "Jet pressure"), "expected").hint, shutter: names(ask(check("U_148_PLC", "shutter1"), "expected")), current: ask(check("U_S1H", "current"), "expected").hint,
    output: ask(check("U_S1H", "output"), "expected"), done: ask(check("U_Stage", "m1.dmov"), "expected").hint,
    silent: G.suggest({ devices: [{ name: "D", variables: [{ name: "fault", spellings: [], kind: "number", integer: true, min: 0, max: 1, options: [], reads: null }] }] }, ["steps", 0, "expected"], { steps: [check("D", "fault")] }) },
  write: {
    devices: names(put({}, "device")), supply: names(put({ device: "U_S1H" }, "variable")), jet: names(put({ device: "U_HP_Daq" }, "variable")), stage: names(put({ device: "U_Stage" }, "variable")),
    current: put({ device: "U_S1H", variable: "current_sp" }, "value").hint, reset: put({ device: "U_S1H", variable: "reset" }, "value"), shutter: put({ device: "U_148_PLC", variable: "shutter1" }, "value"),
    bit: [["off", "on"], null].map((reads) => G.suggest(BIT(reads), ["states", "OFF", 0, "value"], { states: { OFF: [{ device: "D", variable: "out" }] } })),
    press: G.suggest(BIT(["Idle", "Fire"], "command"), ["states", "OFF", 0, "value"], { states: { OFF: [{ device: "D", variable: "out" }] } }),
    long: ["OFF", "set", "check"].map((does) => {
      const row = { device: "D", variable: "src" }, list = { devices: [{ name: "D", variables: [{ name: "src", spellings: [], kind: "text", integer: false, min: null, max: null, options: ["Internal", "Single shot external rising edges"], reads: [], writable: true, readback_pv: "pv", trigger: "word" }] }] };
      return does === "OFF" ? G.suggest(list, ["states", "OFF", 0, "value"], { states: { OFF: [row] } }) : G.suggest(list, ["steps", 0, does === "set" ? "value" : "expected"], { steps: [{ do: does, ...row }] });
    }),
    nothing: [put({ device: "U_Stage", variable: "m1" }, "value"), put({ device: "U_Gone" }, "variable"), G.suggest(L, ["states", "OFF"], { states: {} }), G.suggest(L, ["states", "OFF", 0, "device"], {}), G.suggest(null, ["states", "OFF", 0, "device"], { states: { OFF: [{}] } })],
  },
  nothing: [ask(set("U_Gone", "x"), "variable"), ask(set("U_S1H", "gone"), "value"), ask({ do: "wait", seconds: 1 }, "seconds"), G.suggest(null, ["steps", 0, "device"], { steps: [set("", "")] }), G.suggest(L, ["name"], { steps: [] })],
  readOnly: ["set", "check"].map((does) => names(G.suggest({ devices: [{ name: "Gauge", variables: [{ name: "p", readback_pv: "pv", writable: false, set_as: null }] }] }, ["steps", 0, "device"], { steps: [{ do: does }] }))),
  capture: G.capturable(L).map((o) => o.value),
};
(async () => {
  let asks = 0, status = 502;
  const call = (method, path) => { asks += 1; return Promise.resolve({ status, body: status === 200 ? L : { detail: "the scanner did not answer" } }); };
  out.failed = await G.read(call, "?experiment=Bench");
  status = 200;
  const [a, b] = await Promise.all([G.read(call, ""), G.read(call, "")]);
  out.read = [asks, a.list === L, b.list === L, a.note];
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def offered() -> dict:
    return _node(_SUGGEST, _STATIC / "setup-devices.js")


def test_a_set_is_offered_what_a_set_may_name_once_each(offered: dict) -> None:
    assert offered["devices"] == ["U_148_PLC", "U_HP_Daq", "U_S1H", "U_S2H", "U_Stage"]
    # a settable by its readback's name alone; an output's request is no readback's stand-in
    assert offered["supplySet"] == ["current", "output_sp", "reset"]
    assert {"m1", "m1.velo", "m1.stop"} <= set(offered["stageSet"])
    assert not {"m1.val", "m1.rbv"} & set(offered["stageSet"])


def test_a_check_is_offered_what_can_be_read(offered: dict) -> None:
    assert {"current", "current_sp", "voltage"} <= set(offered["supplyCheck"])
    assert "reset" not in offered["supplyCheck"]


def test_a_device_with_nothing_to_write_is_offered_to_a_check_alone(offered: dict) -> None:  # fmt: skip
    assert offered["readOnly"] == [[], ["Gauge"]]


def test_an_alias_and_the_units_are_only_ever_a_label(offered: dict) -> None:
    assert offered["axis"].startswith("Jet_Z (mm)") and "Jet_Z" in offered["axisHint"]
    assert offered["jet"] == "psi" and "Jet stage." in offered["stage"]
    assert "disconnected" in offered["unplugged"]


def test_the_value_field_says_the_units_limits_and_words(offered: dict) -> None:
    value = offered["value"]
    assert value["current"] == {"options": [], "hint": "a number · -5 to 5"}
    assert value["sp"] == value["current"]["hint"]
    assert value["pressure"] == "a number · 0 to 100 psi"
    assert [o["value"] for o in value["shutter"]["options"]] == ["off", "on"]
    assert value["shutter"]["hint"] == "one of: off, on" and value["gas"] == "text"
    assert value["output"] == "a whole number · 0 to 1"
    # the limits are a write's: a check says the units alone
    expected = offered["expected"]
    assert (expected["pressure"], expected["current"]) == ("a number · psi", "a number")
    assert expected["shutter"] == ["off", "on"]


def test_a_check_on_a_bit_is_offered_the_words_it_reads_as(offered: dict) -> None:
    """A set of the same output takes 0 or 1; a bit whose record did not answer claims neither."""
    expected = offered["expected"]
    assert expected["output"] == {"options": [{"value": "off"}, {"value": "on"}], "hint": "one of: off, on"}  # fmt: skip
    assert expected["done"] == "a whole number"
    assert expected["silent"]["options"] == [] and "not known now" in expected["silent"]["hint"]  # fmt: skip


def test_a_profiles_write_is_offered_what_the_scan_worker_can_write(offered: dict) -> None:  # fmt: skip
    write = offered["write"]
    # the stage is a motor, which a profile cannot write
    assert write["devices"] == ["U_148_PLC", "U_HP_Daq", "U_S1H", "U_S2H"]
    assert write["supply"] == ["current_sp", "output_sp", "reset"]
    assert (write["jet"], write["stage"]) == (["Jet pressure", "Gas"], [])
    assert write["current"] == "a number · -5 to 5"
    assert write["reset"] == {"options": [], "hint": "a whole number · 0 to 1"}
    assert write["shutter"]["hint"] == "one of: off, on"
    # a bit by its state's name, where a setup's set gives 0 or 1
    known, silent = write["bit"]
    assert [o["value"] for o in known["options"]] == ["off", "on"]
    assert silent == {"options": [], "hint": "its state's name, not known now"}
    # a press is a whole number, whatever its record calls its states
    assert write["press"] == {"options": [], "hint": "a whole number · 0 to 1"}
    # a LabVIEW choice served as text for its long words, in a profile and a setup
    assert [[o["value"] for o in s["options"]] for s in write["long"]] == [["Internal", "Single shot external rising edges"]] * 3  # fmt: skip
    assert write["nothing"] == [None] * 5


def test_an_unknown_name_another_step_and_no_list_offer_nothing(offered: dict) -> None:
    assert offered["nothing"] == [None] * 5


def test_the_capture_is_offered_what_can_be_set_and_read(offered: dict) -> None:
    assert {"U_S1H:current", "U_Stage:m1", "U_148_PLC:shutter1", "U_HP_Daq:Gas"} <= set(offered["capture"])  # fmt: skip
    assert not {"U_S1H:current_sp", "U_S1H:reset", "U_HP_Daq:Gauge"} & set(offered["capture"])  # fmt: skip


def test_the_list_is_read_once_and_again_only_after_it_failed(offered: dict) -> None:
    assert offered["failed"]["list"] is None
    assert "the scanner did not answer" in offered["failed"]["note"]
    assert offered["read"] == [2, True, True, ""]


_DOM = r"""
function el(tag) {
  const n = { tagName: tag.toUpperCase(), children: [], attrs: {}, on: {}, value: "", parentNode: null, _t: "", hidden: false, disabled: false, dataset: {},
    setAttribute(k, v) { this.attrs[k] = String(v); if (k === "value") this.value = String(v); },
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    removeAttribute(k) { delete this.attrs[k]; },
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; },
    removeChild(c) { this.children = this.children.filter((x) => x !== c); },
    addEventListener(k, fn) { this.on[k] = fn; },
    get firstChild() { return this.children[0] || null; },
    get textContent() { return this._t + this.children.map((c) => c.textContent).join(""); },
    set textContent(v) { this._t = String(v); this.children = []; } };
  return n;
}
const walk = (n, f, out = []) => { if (f(n)) out.push(n); n.children.forEach((c) => walk(c, f, out)); return out; };
const [L, S, P, V] = JSON.parse(require("fs").readFileSync(0, "utf8"));
const nodes = {}, body = el("body"); body.dataset = { root: "", kind: "setup", id: "s.yaml", experiment: "Bench" };
const $ = (sel) => nodes[sel] || (nodes[sel] = el("div"));
global.document = { body, createElement: el, createTextNode: (t) => Object.assign(el("#text"), { _t: t }), getElementById: (i) => (i === "operator" ? $("#operator") : null), querySelector: (s) => (s === ".save-row" || s.includes("[aria-current]") ? null : $(s)) };
global.location = {};
global.window = { GeecsOperator: { get: () => "Ada", set() {} } };
global.GeecsForm = require(process.argv[1]); global.GeecsConfigurator = require(process.argv[2]); global.GeecsSetupDevices = require(process.argv[3]);
"""

_PAGE = (
    _DOM
    + r"""
const DOC = { name: "s", steps: [{ do: "set", device: "U_S1H", variable: "current", value: 9 }, { do: "wait", seconds: 1 }] };
const FIXED = { "/api/schema/setup": S, "/api/kinds": [{ kind: "setup", consumers: [], dry_run: "scanner", deletable: true }], "/api/documents/setup/s.yaml": { document: DOC, etag: "e", read_only: false, path: "p", errors: [] }, "/api/device-list": L };
const held = [], reads = [];
let yamlHeld = false;
const HELD = ["/api/validate/setup", "/api/dry-run/setup", "/api/diff/setup/s.yaml", "/api/delete-check/setup/s.yaml"];
global.fetch = (url, init) => {
  const path = url.split("?")[0], answer = (b) => ({ ok: true, status: 200, headers: { get: (k) => (k === "content-type" ? "application/json" : null) }, json: () => Promise.resolve(b), text: () => Promise.resolve(JSON.stringify(b)) });
  if (path === "/api/device-list") reads.push(url);
  if (HELD.includes(path) || (init && init.method === "PUT") || (path === "/api/yaml" && yamlHeld)) return new Promise((r, no) => held.push([url, (b) => (b instanceof Error ? no(b) : r(answer(b)))]));
  return Promise.resolve(answer(path in FIXED ? FIXED[path] : ""));
};
const settle = () => new Promise((r) => setTimeout(r, 5));
const field = (key) => walk($("#form"), (n) => n.attrs["data-path"] === key)[0];
const input = (key) => walk(field(key), (n) => n.tagName === "INPUT")[0];
const states = () => walk($("#result"), (n) => n.attrs.class === "banner").map((n) => n.attrs["data-state"] || "");
async function validate(answer, edit) {
  $("#validate").on.click(); await settle();
  const off = $("#validate").disabled, [url, release] = held.pop();
  if (edit) edit();
  release(answer); await settle();
  return { off, on: !$("#validate").disabled, url, says: $("#result").textContent, states: states(), at: walk(field("steps.0.value"), (n) => n.attrs.class === "err")[0].textContent };
}
const devices = (d) => ({ ok: true, errors: [], devices: Object.assign({ checked: true, problems: [], warnings: [], detail: "", judged: 1, applied: [] }, d) });
const problem = { loc: ["steps", 0, "value"], msg: "9 is past the limit" }, warning = { loc: ["steps", 0, "device"], msg: "U_S1H is disconnected now" };
require(process.argv[4]);
(async () => {
  await settle();
  walk(field("steps.0"), (n) => n.attrs["aria-expanded"] !== undefined)[0].on.click();
  const out = { hint: walk(field("steps.0.value"), (n) => n.attrs.class === "hint")[0].textContent, reads: reads.length, note: $("#devices-note").hidden };
  out.found = await validate(devices({ problems: [problem], warnings: [warning] }));
  out.edited = await validate(devices({}), () => { const c = input("steps.0.value"); c.value = "3"; c.on.input({ target: c }); });
  out.fine = await validate(devices({}));
  out.unchecked = await validate(devices({ checked: false, detail: "the scanner did not answer: refused" }));
  out.invalid = await validate({ ok: false, errors: [{ loc: ["name"], msg: "too short" }] });
  out.applied = await validate(devices({ applied: ["low", "high"] }));
  out.onlyApplied = await validate(devices({ judged: 0, applied: ["low"] }));
  out.readsAfter = reads.length;
  // Two actions asked in turn, the later answered first: what the panel then says, and after the older answer.
  yamlHeld = true;
  const unsaved = { ran: false, by: "scanner", detail: "no scanner here" };
  const ACTS = { validate: devices({ problems: [problem] }), diff: { changes: [] }, yaml: "name: s", save: unsaved, delete: { deletable: false, referrers: [], reason: "it is named" } };
  async function race(first, second) {
    form0(); $("#" + first).on.click(); await settle();
    const older = held.pop();
    $("#" + second).on.click(); await settle();
    held.pop()[1](ACTS[second]); await settle();
    const later = $("#result").textContent;
    older[1](ACTS[first]); await settle();
    return { later, same: $("#result").textContent === later, at: at(), free: !$("#validate").disabled && !$("#save").disabled };
  }
  const at = () => walk(field("steps.0.value"), (n) => n.attrs.class === "err")[0].textContent;
  const form0 = () => $("#reset").on.click();
  out.races = {};
  for (const [a, b] of [["validate", "save"], ["validate", "diff"], ["validate", "yaml"], ["validate", "delete"], ["diff", "validate"], ["yaml", "validate"], ["yaml", "diff"]]) out.races[a + ">" + b] = await race(a, b);
  // a write under way: every button of the panel waits, and what it asks or how it ended is said
  const ALL = ["validate", "diff", "yaml", "reset", "save", "copy", "delete"], off = () => ALL.filter((b) => $("#" + b).disabled).length;
  const press = async (b) => { if (!$("#" + b).disabled) $("#" + b).on.click(); await settle(); };  // as a browser: a disabled button does nothing
  async function write(first, answers, between) {
    form0(); $("#copy-name").value = "s2";
    await press("validate"); const check = held.pop();  // still out when the write is pressed
    await press(first);
    const said = [];
    for (const answer of answers) {
      const mine = held.pop(), waiting = off();
      if (said.length === 0) { check[1](devices({ problems: [problem] })); await settle(); }
      for (const b of ALL) await press(b);
      said.push([waiting, off(), held.length]);
      mine[1](answer); await settle();
      said.push([$("#result").textContent, off()]);
      const go = walk($("#result"), (n) => n.tagName === "BUTTON")[0]; if (go) { go.on.click(); await settle(); }
    }
    return said;
  }
  const done = { outcome: "committed", commit: "abcdef", author: "Ada", etag: "e2" };
  out.writes = {
    save: await write("save", [unsaved, done]), copy: await write("copy", [done]), delete: await write("delete", [ACTS.delete]),
    saveLost: await write("save", [new Error("gone")]), copyLost: await write("copy", [new Error("gone")]), deleteLost: await write("delete", [new Error("gone")]),
  };
  // a copy's page is not followed from under a save pressed since
  await write("copy", [done]); await press("save"); delete location.href;
  await new Promise((r) => setTimeout(r, 1300));
  out.left = [location.href || null, off()];
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""
)


@pytest.fixture(scope="module")
def page() -> dict:
    return _node(_PAGE, static_dir() / "form.js", _STATIC / "embed.js", _STATIC / "setup-devices.js", _STATIC / "configurator.js")  # fmt: skip


def test_the_page_reads_the_list_once_and_helps_the_form_when_it_arrives(page: dict) -> None:  # fmt: skip
    assert page["hint"] == "a number · -5 to 5" and page["note"] is True
    assert (page["reads"], page["readsAfter"]) == (1, 1)


def test_a_problem_is_plain_at_its_field_and_in_the_result(page: dict) -> None:
    found = page["found"]
    assert found["url"] == "/api/validate/setup?experiment=Bench"
    assert found["off"] and found["on"] and found["states"] == ["error", "stale"]
    assert "1 problem(s)" in found["says"] and "A save is not refused" in found["says"]
    assert "#1 device: U_S1H is disconnected now" in found["says"]
    assert found["at"] == "9 is past the limit"


def test_an_answer_to_an_earlier_draft_is_not_drawn(page: dict) -> None:
    assert page["edited"]["states"] == ["stale"]
    assert "Validate again" in page["edited"]["says"]


def test_a_pass_an_unchecked_setup_and_an_invalid_one_say_so(page: dict) -> None:
    assert page["fine"]["states"] == [""] and "the Control Room accepts its own 1" in page["fine"]["says"]  # fmt: skip
    assert page["fine"]["at"] == ""
    assert page["unchecked"]["states"] == ["stale"]
    assert "not checked: the scanner did not answer" in page["unchecked"]["says"]
    assert page["invalid"]["states"] == ["error"]
    assert "checked once these are fixed" in page["invalid"]["says"]


def test_the_setups_it_applies_are_said_to_be_unchecked(page: dict) -> None:
    assert "the 2 setup(s) it applies (low, high)" in page["applied"]["says"]
    alone = page["onlyApplied"]
    assert "accepts" not in alone["says"] and "no set or check step of its own" in alone["says"]  # fmt: skip
    assert alone["states"] == ["", "stale"] and "Not checked here" in alone["says"]


_SAYS = {"validate": "1 problem(s)", "diff": "No changes", "yaml": "name: s", "save": "Save without it", "delete": "it is named"}  # fmt: skip


def test_an_older_answer_never_replaces_a_later_actions(page: dict) -> None:
    for pair, raced in page["races"].items():
        later = pair.split(">")[1]
        assert _SAYS[later] in raced["later"], pair
        assert raced["same"] and raced["free"], pair
        # a dropped Validate marks no field either
        assert (raced["at"] != "") == (later == "validate"), pair


def test_a_write_runs_to_its_outcome_and_says_it(page: dict) -> None:
    """Nothing else can be pressed while it is under way (Discard included), and a read asked before it is dropped."""
    writes = page["writes"]
    assert all(step == [7, 7, 0] for steps in writes.values() for step in steps[::2])
    asked, saved = writes["save"][1::2]
    assert "Save without it" in asked[0] and "Committed abcdef to main as Ada." in saved[0]  # fmt: skip
    assert "Saved a copy as s2.yaml" in writes["copy"][1][0]
    assert "it is named" in writes["delete"][1][0]
    for lost in ("saveLost", "copyLost", "deleteLost"):
        assert "gone" in writes[lost][1][0], lost
    assert page["left"] == [None, 7]
    assert all(end[1] == 0 for steps in writes.values() for end in steps[1::2])


_PROFILE_PAGE = (
    _DOM
    + r"""
body.dataset.kind = "trigger_profile"; body.dataset.id = "p.yaml";
const DOC = { schema_version: 2, name: "p", states: { OFF: [{ device: "U_S1H", variable: "current_sp", value: "9" }] } };
let answer = null;
const sent = [];
global.fetch = (url, init) => {
  const path = url.split("?")[0];
  const FIXED = { "/api/schema/trigger_profile": P, "/api/kinds": [{ kind: "trigger_profile", consumers: [], dry_run: "scanner", deletable: true }], "/api/documents/trigger_profile/p.yaml": { document: DOC, etag: "e", read_only: false, path: "p", errors: [] }, "/api/device-list": L, "/api/validate/trigger_profile": answer };
  if (path === "/api/validate/trigger_profile") sent.push(JSON.parse(init.body).document);
  const b = path in FIXED ? FIXED[path] : "";
  return Promise.resolve({ ok: true, status: 200, headers: { get: (k) => (k === "content-type" ? "application/json" : null) }, json: () => Promise.resolve(b), text: () => Promise.resolve(JSON.stringify(b)) });
};
const settle = () => new Promise((r) => setTimeout(r, 5));
const field = (key) => walk($("#form"), (n) => n.attrs["data-path"] === key)[0];
const open = () => { for (let shut; (shut = walk($("#form"), (n) => n.attrs["aria-expanded"] === "false")[0]); ) shut.on.click(); };
const input = (key) => walk(field(key), (n) => n.tagName === "INPUT")[0];
const says = (key, cls) => walk(field(key), (n) => n.attrs.class === cls)[0].textContent;
async function validate(devices) {
  answer = { ok: true, errors: [], devices: Object.assign({ checked: true, problems: [], warnings: [], detail: "", judged: 1, applied: [] }, devices) };
  $("#validate").on.click(); await settle();
  return $("#result").textContent;
}
require(process.argv[4]);
(async () => {
  await settle();
  open();
  const V = "states.OFF.0.value", N = "states.OFF.0.variable", out = { hint: says(V, "hint") };
  input(N).on.focus();
  out.words = walk(field(N), (n) => n.tagName === "OPTION").map((n) => n.attrs.value);
  const loc = (f) => ["states", "OFF", 0, f];
  out.found = await validate({ problems: [{ loc: loc("value"), msg: "9 is past the limit" }], warnings: [{ loc: loc("device"), msg: "disconnected" }] });
  out.at = says(V, "err");
  const c = input(V); c.value = "3"; c.on.input({ target: c });
  out.fine = await validate({});
  out.empty = await validate({ judged: 0 });
  out.unchecked = await validate({ checked: false, detail: "no scanner configured for Bella" });
  out.sent = sent.pop().states;
  out.unjudged = await validate({ warnings: [{ loc: loc("value"), msg: "'x' was not judged" }] });
  out.note = $("#devices-note").textContent;
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""
)


def test_a_profiles_page_says_why_an_older_scanners_list_is_no_help() -> None:
    older = _PROFILE_PAGE.replace("const DOC =", "L.devices.forEach((d) => d.variables.forEach((v) => delete v.trigger));\nconst DOC =", 1)  # fmt: skip
    page = _node(older, static_dir() / "form.js", _STATIC / "embed.js", _STATIC / "setup-devices.js", _STATIC / "configurator.js")  # fmt: skip
    assert "The scanner is an older version" in page["note"]
    assert page["words"] == []


def test_a_trigger_profiles_page_offers_and_judges_its_writes() -> None:
    page = _node(_PROFILE_PAGE, static_dir() / "form.js", _STATIC / "embed.js", _STATIC / "setup-devices.js", _STATIC / "configurator.js")  # fmt: skip
    assert page["hint"] == "a number · -5 to 5"
    assert page["words"] == ["current_sp", "output_sp", "reset"]
    assert (
        "not every write fits the scanner's device list: 1 problem(s)" in page["found"]
    )
    assert "OFF #1 value: 9 is past the limit" in page["found"]
    assert "OFF #1 device: disconnected" in page["found"]
    assert page["at"] == "9 is past the limit"
    assert "its 1 write(s)" in page["fine"] and "Control Room" not in page["fine"]
    assert "no write to judge" in page["empty"]
    # a value nothing could judge is not vouched for
    assert "was not judged" in page["unjudged"] and "can make" not in page["unjudged"]
    assert page["note"] == ""
    assert "not checked: no scanner configured for Bella" in page["unchecked"]
    # what is sent is the text the worker writes, never a number
    assert page["sent"] == {"OFF": [{"device": "U_S1H", "variable": "current_sp", "value": "3"}]}  # fmt: skip


_VARIABLES_PAGE = (
    _DOM
    + r"""
body.dataset.kind = "scan_variables"; body.dataset.id = "scan_variables.yaml";
const DOC = { schema_version: 1, variables: { "Jet z": { target: "U_Stage:m1", kind: "motor" } } };
let answer = null;
const reads = [];
global.fetch = (url) => {
  const path = url.split("?")[0];
  const FIXED = { "/api/schema/scan_variables": V, "/api/kinds": [{ kind: "scan_variables", consumers: [], dry_run: "none", deletable: false }], "/api/documents/scan_variables/scan_variables.yaml": { document: DOC, etag: "e", read_only: false, path: "p", errors: [] }, "/api/device-list": L, "/api/validate/scan_variables": answer };
  if (path === "/api/device-list") reads.push(url);
  const b = path in FIXED ? FIXED[path] : "";
  return Promise.resolve({ ok: true, status: 200, headers: { get: (k) => (k === "content-type" ? "application/json" : null) }, json: () => Promise.resolve(b), text: () => Promise.resolve(JSON.stringify(b)) });
};
const settle = () => new Promise((r) => setTimeout(r, 5));
async function validate(devices) {
  answer = { ok: true, errors: [], devices: Object.assign({ checked: true, problems: [], warnings: [], detail: "", judged: 1, applied: [] }, devices) };
  $("#validate").on.click(); await settle();
  return $("#result").textContent;
}
require(process.argv[4]);
(async () => {
  await settle();
  for (let shut; (shut = walk($("#form"), (n) => n.attrs["aria-expanded"] === "false")[0]); ) shut.on.click();
  const field = walk($("#form"), (n) => n.attrs["data-path"] === "variables.Jet z.target")[0], input = walk(field, (n) => n.tagName === "INPUT")[0];
  input.on.focus();
  const out = { reads, note: $("#devices-note").textContent, hint: walk(field, (n) => n.attrs.class === "hint")[0].textContent };
  out.offered = walk(field, (n) => n.tagName === "OPTION").map((n) => [n.attrs.value, n.textContent]);
  out.found = await validate({ problems: [{ loc: ["variables", "Jet z", "target"], msg: "it cannot be scanned" }] });
  out.fine = await validate({});
  out.unchecked = await validate({ checked: false, detail: "no scanner configured for Bella" });
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""
)
_SCRIPTS = (static_dir() / "form.js", _STATIC / "embed.js", _STATIC / "setup-devices.js", _STATIC / "configurator.js")  # fmt: skip


def test_a_scan_variables_target_is_offered_what_can_be_scanned_and_judged() -> None:
    page = _node(_VARIABLES_PAGE, *_SCRIPTS)
    assert page["reads"] == ["/api/device-list?experiment=Bench&scannable=true"]
    # the whole list here: what cannot be scanned is left out by the page as well
    assert [name for name, _ in page["offered"]] == ["U_HP_Daq:Jet pressure", "U_S1H:current", "U_S2H:current", "U_Stage:m1"]  # fmt: skip
    assert dict(page["offered"])["U_Stage:m1"].startswith("Jet_Z (mm) · Jet stage.")
    assert page["hint"].startswith("Jet_Z (mm)") and page["note"] == ""
    assert "Jet z, target: it cannot be scanned" in page["found"]
    assert "A save is not refused" in page["found"] and "step" not in page["fine"]
    assert "each of the 1 scan variable(s)" in page["fine"]
    assert "not checked: no scanner configured for Bella" in page["unchecked"]


def test_an_older_scanners_list_offers_no_target_and_says_why() -> None:
    older = _VARIABLES_PAGE.replace("const DOC =", "L.devices.forEach((d) => d.variables.forEach((v) => delete v.scan_as));\nconst DOC =", 1)  # fmt: skip
    page = _node(older, *_SCRIPTS)
    assert "older version" in page["note"] and "what can be scanned" in page["note"]
    assert page["offered"] == []
