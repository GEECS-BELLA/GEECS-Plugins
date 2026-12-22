"""camera_panels.js under node, over a fake page and a stand-in configurator whose answers each test sends.

What the review found the page got wrong is pinned here: an answer applied to the panel it was asked for
(never one chosen since), the gate's refusal kept in view after the save redraws its status, a create that
meets a name another console took becoming that panel (no longer new), and saving offered only once the
configurator answers.
"""

from __future__ import annotations

from typing import Any

from tests._node import needs_node, run

# The fake page: every element by id (any other made on demand), each recording its children, value and
# listeners; `fire(id, type)` sends an event. The configurator's embed.js is a stand-in loaded when the page
# appends its <script>: its caller answers /api/kinds and each document read (etag "etag-<name>"), and
# saveFlow / deleteFlow keep the page's hooks (`flow.save`, `flow.del`) so a step can answer as the
# configurator would, whenever it likes.
_HARNESS = r"""
const vm = require("vm"), fs = require("fs");
const steps = JSON.parse(fs.readFileSync(0, "utf8"));
const ids = {}, scripts = [];
function el(tag) {
  const on = {};
  const n = { tagName: (tag || "div").toUpperCase(), children: [], attrs: {}, dataset: {}, style: {}, hidden: false, disabled: false, checked: false, value: "", _text: "",
    get textContent() { return this._text + this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join(""); },
    set textContent(v) { this._text = String(v); this.children = []; },
    get innerText() { return this.textContent; },
    setAttribute(k, v) { this.attrs[k] = String(v); if (k.startsWith("data-")) this.dataset[k.slice(5).replace(/-(\w)/g, (_, c) => c.toUpperCase())] = String(v); if (k === "id") ids[v] = this; if (k === "src") this.src = v; },
    append(...kids) { this.children.push(...kids); }, appendChild(k) { this.children.push(k); return k; },
    replaceChildren(...kids) { this._text = ""; this.children = kids; },
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t) { (on[t] || []).forEach((f) => f({ target: n })); },
    focus() { page.document.activeElement = n; }, querySelectorAll: () => [], querySelector: () => null };
  return n;
}
const byId = (id) => ids[id] || (ids[id] = el("div"));
const config = { api: "http://cfg.test", experiment: "Bench", max: 8, columns: 4,
  cameras: [{ name: "UC_A", relay: true }, { name: "UC_B", relay: true }, { name: "UC_C", relay: false }],
  panels: [{ name: "amps", schema_version: 1, title: "Amps", cameras: [{ camera: "UC_A" }] },
           { name: "other", schema_version: 1, title: "Other", cameras: [{ camera: "UC_B" }] }] };
byId("camera-panels-config").textContent = JSON.stringify(config);
const flow = { saves: [], sents: [] }, asked = [];
const docs = { amps: config.panels[0], other: config.panels[1] };
const stand_in = {
  caller: () => (method, path) => {
    asked.push(method + " " + path);
    if (path === "/api/kinds") return Promise.resolve({ status: 200, body: [] });
    const m = path.match(/camera_panel\/([^.]+)\.yaml/);
    return Promise.resolve({ status: 200, body: { document: docs[m[1]], etag: "etag-" + m[1], valid: true, read_only: false } });
  },
  saveFlow: (o) => () => { flow.saves.push(o); flow.save = o; flow.sent = { id: o.docId(), create: o.create(), etag: o.etag(), doc: o.value() }; flow.sents.push(flow.sent); },
  deleteFlow: (o) => () => { flow.del = o; return Promise.resolve(null); },
};
const page = { console, JSON, Promise, setTimeout, clearTimeout, CSS: { escape: (s) => s },
  GeecsOperator: { get: () => "Tester", set() {} }, GeecsCameraPanelRules: require(process.argv[1].replace("camera_panels.js", "camera_panels_rules.js")),
  document: { activeElement: null, body: { dataset: { root: "" } }, getElementById: byId, createElement: el, querySelector: () => null, head: { append(s) { scripts.push(s); } } } };
page.window = page;
const ctx = vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const flush = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r)); };
const view = () => ({ panel: byId("panel").value, title: byId("title").value, nameShown: !byId("name-field").hidden, saveOff: byId("save").disabled, openOff: byId("open").disabled,
  errors: byId("errors").textContent, options: byId("panel").children.map((o) => o.textContent) });
(async () => {
  const out = { before: view() };                       // embed.js not loaded yet: nothing may be saved
  page.GeecsConfigurator = stand_in; scripts[0].onload(); await flush();
  out.connected = view();
  for (const [what, ...args] of steps) {
    if (what === "choose") { byId("panel").value = args[0]; byId("panel").fire("change"); }
    else if (what === "type") { byId(args[0]).value = args[1]; byId(args[0]).fire("input"); }
    else if (what === "pick") { flow.picked = args[0]; ids["cameras"].children.map((li) => li.children[0].children[0]).find((b) => b.attrs.value === args[0]).fire("change"); }
    else if (what === "save") byId("save").fire("click");
    else if (what === "saved") flow.save.saved(args[0], flow.sent.doc);
    else if (what === "answer") flow.saves[args[0]].saved(args[1], flow.sents[args[0]].doc);  // the n-th press's answer
    else if (what === "reload") flow.save.reload(args[0]);
    else if (what === "refused") { flow.save.form().setErrors(args[0]); flow.save.status.replaceChildren(); }  // embed.js: errorsAt, then show() redraws the status
    else if (what === "look") out[args[0]] = { ...view(), sent: flow.sent };
    await flush();
  }
  console.log(JSON.stringify(out));
})();
"""


def _run(steps: list[list[Any]]) -> dict[str, Any]:
    import json

    return run("camera_panels.js", _HARNESS, json.dumps(steps))


@needs_node
def test_saving_waits_for_the_configurator_to_answer() -> None:
    page = _run([])
    assert (
        page["before"]["saveOff"] and page["before"]["title"] == "Amps"
    )  # drawn from the server's list at once
    assert page["connected"]["title"] == "Amps" and not page["connected"]["saveOff"]


@needs_node
def test_a_saves_answer_after_another_panel_is_chosen_touches_only_the_list() -> None:
    page = _run([
        ["type", "title", "Amps, renamed"], ["save"], ["look", "sent"],
        ["choose", "other"], ["saved", {"outcome": "committed", "etag": "etag-amps-2"}],
        ["save"], ["look", "after"],
    ])  # fmt: skip
    assert (
        page["sent"]["sent"]["id"] == "amps.yaml"
        and page["sent"]["sent"]["etag"] == "etag-amps"
    )
    after = page["after"]
    assert (
        after["panel"] == "other" and after["title"] == "Other"
    )  # the open panel is untouched
    assert (
        after["sent"]["id"] == "other.yaml" and after["sent"]["etag"] == "etag-other"
    )  # never amps' new etag
    assert "Amps, renamed (amps)" in after["options"]  # the list has the saved title


@needs_node
def test_the_gates_refusal_stays_in_view_after_the_save_redraws_its_status() -> None:
    why = "camera_panels/amps.yaml: not a camera of this experiment: UC_Gone"
    page = _run([["save"], ["refused", [{"loc": [], "msg": why}]], ["look", "refused"]])
    assert why in page["refused"]["errors"]


@needs_node
def test_a_create_that_meets_a_name_taken_elsewhere_becomes_that_panel() -> None:
    theirs = {"document": {"schema_version": 1, "title": "Theirs", "cameras": [{"camera": "UC_C"}]}, "etag": "etag-theirs"}  # fmt: skip
    page = _run([
        ["choose", ""], ["type", "name", "fresh"], ["type", "title", "Mine"], ["pick", "UC_A"], ["save"], ["look", "new"],
        ["reload", theirs], ["save"], ["look", "again"],
    ])  # fmt: skip
    assert page["new"]["sent"] == {"id": "fresh.yaml", "create": True, "etag": "", "doc": {"schema_version": 1, "title": "Mine", "cameras": [{"camera": "UC_A"}]}}  # fmt: skip
    again = page["again"]
    assert (
        again["panel"] == "fresh"
        and not again["nameShown"]
        and again["title"] == "Theirs"
    )
    assert again["sent"]["create"] is False and again["sent"]["etag"] == "etag-theirs"


@needs_node
def test_a_new_panel_once_created_is_saved_over_never_created_again() -> None:
    page = _run([
        ["choose", ""], ["type", "name", "fresh"], ["type", "title", "Mine"], ["pick", "UC_B"], ["save"],
        ["saved", {"outcome": "committed", "etag": "etag-fresh"}], ["type", "title", "Mine, again"], ["save"], ["look", "after"],
    ])  # fmt: skip
    after = page["after"]
    assert (
        after["panel"] == "fresh"
        and not after["nameShown"]
        and "Mine (fresh)" in after["options"]
    )
    assert after["sent"]["create"] is False and after["sent"]["etag"] == "etag-fresh"


@needs_node
def test_two_saves_in_flight_each_answer_is_its_own_presss() -> None:
    """Save on amps, choose other, save it too; amps' answer, arriving last-but-one, never lands on other."""
    page = _run([
        ["save"], ["choose", "other"], ["type", "title", "Other, renamed"], ["save"],
        ["answer", 0, {"outcome": "committed", "etag": "etag-amps-2"}], ["look", "after_amps"],
        ["answer", 1, {"outcome": "committed", "etag": "etag-other-2"}], ["save"], ["look", "after_other"],
    ])  # fmt: skip
    first = page["after_amps"]
    assert first["panel"] == "other" and first["title"] == "Other, renamed"
    assert (
        "Amps (amps)" in first["options"] and "Other (other)" in first["options"]
    )  # amps' doc never under other
    assert (
        page["after_other"]["sent"]["etag"] == "etag-other-2"
    )  # other's own answer, not amps'
    assert "Other, renamed (other)" in page["after_other"]["options"]


@needs_node
def test_open_is_offered_for_a_saved_panel_only() -> None:
    page = _run([["look", "saved"], ["choose", ""], ["look", "new"]])
    assert page["saved"]["openOff"] is False and page["new"]["openOff"] is True
