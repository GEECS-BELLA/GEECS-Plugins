"""Copy and delete in the browser: ``embed.js``'s ``copyFlow`` and ``deleteFlow`` under node, against this app's own answers.

What a host relies on: a delete asks the check first and opens no dialog for
a document another names (its referrers listed); the dialog's Delete waits
for the name typed and says the file stays in git's history; the DELETE
carries the etag served and the operator. A copy is a create at a new name
in the same folder, the stem-named field renamed, a recipe's ``output_name``
set to the new name.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

_EMBED = (
    Path(__file__).resolve().parents[1] / "geecs_configurator" / "static" / "embed.js"
)

_HARNESS = r"""
function el(tag) {
  const n = { tagName: tag.toUpperCase(), children: [], attrs: {}, on: {}, value: "", parentNode: null, _t: "", disabled: false,
    setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; },
    removeChild(c) { this.children = this.children.filter((x) => x !== c); },
    addEventListener(k, fn) { this.on[k] = fn; },
    get textContent() { return this._t + this.children.map((c) => c.textContent).join(""); },
    set textContent(v) { this._t = String(v); this.children = []; } };
  return n;
}
global.document = { createElement: el, createTextNode: (t) => Object.assign(el("#text"), { _t: t }), body: el("body") };
const walk = (n, f, out = []) => { if (f(n)) out.push(n); n.children.forEach((c) => walk(c, f, out)); return out; };
const G = require(process.argv[1]);
const settle = () => new Promise((r) => setTimeout(r, 5));
const sent = [];
let check = { path: "p/high.yaml", deletable: true, referrers: [], reason: "" };
const call = (method, path, body) => { sent.push([method, path, body]);
  if (method === "POST") return Promise.resolve({ status: 200, body: check });
  if (method === "DELETE") return Promise.resolve({ status: 200, body: { outcome: "committed", path: "p/high.yaml", author: "Ada via configurator", commit: "abc1234567", deleted: true } });
  return Promise.resolve({ status: 200, body: { outcome: "committed", author: "Ada via configurator" } }); };
(async () => {
  const out = {}, host = el("div"), status = el("div"), deleted = [], copied = [];
  const ctx = (kind, docId, value) => ({ call, kind, query: () => "?experiment=Bench", docId: () => docId, value: () => value, form: () => ({ invalid: () => [] }), etag: () => "e1", operator: () => "Ada", status });
  // refused: named by another, no dialog
  check = { path: "p/high.yaml", deletable: false, referrers: ["p/composite.yaml"], reason: "still named by p/composite.yaml" };
  await G.deleteFlow(Object.assign(ctx("setup", "high.yaml", {}), { host, deleted: (b) => deleted.push(b) }))();
  out.refused = [host.children.length, status.textContent.includes("p/composite.yaml"), sent.filter((s) => s[0] === "DELETE").length];
  // deletable: the dialog, its Delete held until the name is typed
  check = { path: "p/high.yaml", deletable: true, referrers: [], reason: "" };
  await G.deleteFlow(Object.assign(ctx("setup", "high.yaml", {}), { host, deleted: (b) => deleted.push(b) }))();
  const dlg = host.children[0];
  const go = walk(dlg, (n) => n.tagName === "BUTTON" && n.textContent === "Delete high")[0], typed = walk(dlg, (n) => n.tagName === "INPUT")[0];
  out.dialog = [dlg.tagName, go.disabled, dlg.textContent.includes("stays in git's history")];
  go.on.click(); await settle();
  out.heldUntilTyped = sent.filter((s) => s[0] === "DELETE").length;
  typed.value = "high"; typed.on.input(); out.enabled = !go.disabled;
  go.on.click(); await settle();
  out.deleteSent = sent.filter((s) => s[0] === "DELETE").map((s) => [s[1], s[2]]);
  out.deleted = [deleted.length, host.children.length, status.textContent.includes("stays in git's history")];
  // dismissed with Esc (the dialog's own close): it leaves the page, so a later one is the only one
  await G.deleteFlow(Object.assign(ctx("setup", "high.yaml", {}), { host, deleted: (b) => deleted.push(b) }))();
  (host.children[0].on.close || (() => {}))(); out.escaped = host.children.length;
  // copy: a create at the new name, the stem-named field renamed, a recipe's output_name set
  await G.copyFlow(Object.assign(ctx("setup", "high.yaml", { name: "high", steps: [] }), { copied: (id) => copied.push(id) }))("low");
  await G.copyFlow(Object.assign(ctx("analysis_recipe", "HTU/UC_Top.yaml", { device: "UC_Top", output_name: "UC_Top" }), { copied: (id) => copied.push(id) }))("UC_Top_roi");
  out.copies = sent.filter((s) => s[0] === "PUT").map((s) => [s[1], s[2]]);
  out.copied = copied;
  // a field that holds no value: not copied, and the field named
  const asked = sent.length;
  await G.copyFlow(Object.assign(ctx("setup", "high.yaml", { name: "high" }), { form: () => ({ invalid: () => ["nums.0"] }) }))("low");
  out.copyUnread = [sent.length - asked, status.textContent.includes("nums.0")];
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def ran() -> dict:
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available")
    done = subprocess.run(["node", "-e", _HARNESS, str(_EMBED)], text=True, capture_output=True, timeout=30)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_document_another_names_opens_no_dialog_and_lists_who(ran: dict) -> None:
    assert ran["refused"] == [0, True, 0]


def test_the_dialog_holds_delete_until_the_name_is_typed_and_says_history_keeps_it(ran: dict) -> None:  # fmt: skip
    assert ran["dialog"] == ["DIALOG", True, True]
    assert ran["heldUntilTyped"] == 0 and ran["enabled"] is True


def test_the_delete_sends_the_served_etag_and_the_operator(ran: dict) -> None:
    assert ran["deleteSent"] == [["/api/documents/setup/high.yaml?experiment=Bench", {"etag": "e1", "operator": "Ada"}]]  # fmt: skip
    assert ran["deleted"] == [
        1,
        0,
        True,
    ]  # the host told, the dialog gone, the answer shown
    assert ran["escaped"] == 0  # a dialog dismissed with Esc leaves the page too


def test_a_copy_is_a_create_at_the_new_name_renamed_as_its_kind_needs(
    ran: dict,
) -> None:
    (setup_url, setup), (recipe_url, recipe) = ran["copies"]
    assert setup_url == "/api/documents/setup/low.yaml?experiment=Bench" and setup["create"] is True and setup["etag"] == ""  # fmt: skip
    assert setup["document"]["name"] == "low"
    assert (
        recipe_url
        == "/api/documents/analysis_recipe/HTU/UC_Top_roi.yaml?experiment=Bench"
    )
    assert recipe["document"]["output_name"] == "UC_Top_roi" and recipe["document"]["device"] == "UC_Top"  # fmt: skip
    assert ran["copied"] == ["low.yaml", "HTU/UC_Top_roi.yaml"]


def test_a_copy_of_a_form_with_an_emptied_entry_is_refused(ran: dict) -> None:
    assert ran["copyUnread"] == [0, True]


_PAGE = r"""
const made = {}, sent = [];
const el = (tag) => ({ tagName: String(tag || "div").toUpperCase(), children: [], on: {}, dataset: {}, value: "", disabled: false, hidden: false, _t: "", setAttribute() {}, focus() {}, select() {}, closest() { return this; }, showModal() {}, close() {},
  appendChild(c) { this.children.push(c); return c; }, removeChild(c) { this.children = this.children.filter((x) => x !== c); }, addEventListener(k, fn) { this.on[k] = fn; },
  get textContent() { return this._t + this.children.map((c) => c.textContent).join(""); }, set textContent(v) { this._t = String(v); this.children = []; } });
const by = (s) => made[s] = made[s] || el();
global.document = { createElement: el, createTextNode: (t) => Object.assign(el(), { _t: t }), querySelector: by, querySelectorAll: () => [], getElementById: (id) => by("#" + id),
  body: Object.assign(el(), { dataset: { kind: "setup", id: "high.yaml", experiment: "Bench", operator: "Ada" } }) };
global.window = { GeecsOperator: { get: () => "Ada", set() {} } };
let bad = ["nums.0"], changed = null; const mounts = [];
global.GeecsForm = { tree: () => ({ path: [] }), diff: () => ({ changes: [], tier: null }), mount: (host, o) => (mounts.push([o.value, !!o.readOnly]), changed = o.onChange || changed, { value: () => ({ nums: [1] }), invalid: () => bad, setErrors: () => ({}), refresh() {} }) };
global.GeecsSetupDevices = { read: () => Promise.resolve({ list: null, note: "" }), suggest: () => null };
global.GeecsConfigurator = require(process.argv[1]);
global.fetch = (url, init) => { if (init && init.method) sent.push([init.method, url]);
  const body = url.endsWith("/api/kinds") ? [{ kind: "setup", dry_run: "none", consumers: [] }] : url.includes("/api/documents/") ? { document: { nums: [1] }, etag: "e", read_only: false, path: "p", errors: [] } : { ok: true, errors: [] };
  return Promise.resolve({ ok: true, status: 200, headers: { get: (k) => k === "content-type" ? "json" : null }, json: () => Promise.resolve(body), text: () => Promise.resolve(JSON.stringify(body)) }); };
const settle = () => new Promise((r) => setTimeout(r, 5));
const writes = () => sent.map((s) => s[1].split("?")[0].split("/")[2]);  // the route each press asked
(async () => {
  require(process.argv[2]); await settle();
  const out = {}, still = () => new Promise((r) => setTimeout(r, 300));
  by("#copy-name").value = "low";
  await still(); out.live = [writes(), by("#live-yaml").textContent.includes("nums.0")];
  const presses = ["validate", "diff", "yaml", "save", "copy"];
  for (const b of presses) { by("#result").textContent = ""; by("#" + b).on.click(); await settle(); out[b] = [writes(), by("#result").textContent.includes("nums.0")]; }
  bad = [];
  for (const b of presses) { by("#" + b).on.click(); await settle(); }
  out.then = writes();
  // a field emptied while a copy was out: the page stays (a leave is after 1.2 s), and says the edit is unsaved
  let go; const net = global.fetch; global.fetch = (u, i) => i && i.method === "PUT" ? new Promise((r) => { go = () => r({ ok: true, status: 200, text: () => Promise.resolve(JSON.stringify({ outcome: "committed", author: "Ada" })) }); }) : net(u, i);
  global.location = { href: "here" }; out.dirty = [window.GeecsConfiguratorPage.dirty()];
  by("#copy").on.click(); await settle(); bad = ["nums.0"]; go(); await settle();
  out.dirty.push(window.GeecsConfiguratorPage.dirty()); await new Promise((r) => setTimeout(r, 1300));
  out.stayed = [location.href, by("#result").textContent.includes("still in the form, unsaved")];
  bad = []; global.fetch = net;
  // Delete, confirmed: a field emptied meanwhile leaves the live form alone and YAML still refuses; with no edit the file's form is redrawn read-only
  const walk = (n, f, o = []) => { if (f(n)) o.push(n); n.children.forEach((c) => walk(c, f, o)); return o; };
  const base = net, erase = async (emptied) => {
    let done; global.fetch = (u, i) => u.includes("/api/delete-check/") ? Promise.resolve({ ok: true, status: 200, text: () => Promise.resolve(JSON.stringify({ path: "p/high.yaml", deletable: true, referrers: [], reason: "" })) })
      : i && i.method === "DELETE" ? new Promise((r) => { done = () => r({ ok: true, status: 200, text: () => Promise.resolve(JSON.stringify({ outcome: "committed", author: "Ada", deleted: true })) }); }) : base(u, i);
    const n = mounts.length; by("#delete").on.click(); await settle();
    const typed = walk(document.body, (x) => x.tagName === "INPUT").slice(-1)[0]; typed.value = "high"; typed.on.input();
    walk(document.body, (x) => x.tagName === "BUTTON" && x.textContent === "Delete high").slice(-1)[0].on.click(); await settle();
    if (emptied) bad = ["nums.0"];
    done(); await settle();
    const said = by("#result").textContent.includes("while it was deleted"); by("#yaml").on.click(); await settle();
    const refused = by("#result").textContent.includes("nums.0"); bad = []; global.fetch = net;
    return [mounts.slice(n).map((m) => m[1]), said, refused]; };
  out.deleted = [await erase(true), await erase(false)];
  // the YAML beside the form: asked, then a field emptied before the answer: the old number is never shown
  let answer; const was = global.fetch; global.fetch = (u, i) => new Promise((r) => { answer = () => r(was(u, i)); });
  changed(); await still(); bad = ["nums.0"]; changed(); answer(); await settle(); await still();
  out.late = by("#live-yaml").textContent.includes("nums.0");
  bad = []; global.fetch = was; changed(); await still(); out.liveAgain = by("#live-yaml").textContent.includes("nums.0");
  console.log(JSON.stringify(out)); process.exit(0);
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_page_checks_saves_and_copies_nothing_while_a_field_holds_no_value() -> None:  # fmt: skip
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available")
    done = subprocess.run(["node", "-e", _PAGE, str(_EMBED), str(_EMBED.with_name("configurator.js"))], text=True, capture_output=True, timeout=30)  # fmt: skip
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert [got[b] for b in ("live", "validate", "diff", "yaml", "save", "copy")] == [[[], True]] * 6  # fmt: skip
    # the same presses once it holds one
    assert got["then"] == ["validate", "diff", "yaml", "documents", "documents"]
    assert got["dirty"] == [False, True] and got["stayed"] == ["here", True]
    assert got["deleted"] == [[[], True, True], [[True], False, False]]
    assert got["late"] is True and got["liveAgain"] is False
