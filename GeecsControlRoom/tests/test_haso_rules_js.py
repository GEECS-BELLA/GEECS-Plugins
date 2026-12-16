"""haso_rules.js under node, each row one rule of the HASO page; then the real haso.js over a fake page (skipped without node)."""

from __future__ import annotations

from typing import Any

import pytest
from geecs_web_theme import static_dir

from tests._node import call_all, needs_node, run

BOX = {"left": 2.0, "right": 12.0, "top": 1.0, "bottom": 9.0}
SIZE = [13.821, 10.2438]
CAM = {"answers": "live", "detector": "Waiting", "frames": "live", "acquire": 1, "lock": "Free", "owner": ""}  # fmt: skip
WAVE = {"answers": "live", "connected": 1, "stream": "", "frames": "live", "light": "OK", "brightest": 200, "saturated": 0.1, "valid": 1, "error": "", "refused": ""}  # fmt: skip

ROWS: list[tuple[str, str, list[Any], Any]] = [
    ("role: the live map", "roleOf", ["phase_map", "live"], "phase_map"),
    ("role: LIFT's of the same name", "roleOf", ["slopes_x_map", "lift"], "lift_slopes_x_map"),
    ("role: the spots are no array", "roleOf", ["spots", "lift"], None),
    ("range: only the light starts at zero", "rangedAs", ["lift_phase_map"], "wavefront"),
    ("range: the light", "rangedAs", ["intensity_map"], "intensity"),
    # the pupil's box
    ("box: an edge unread is no box", "boxOf", [{**BOX, "left": None}], None),
    ("box: the larger of a pair is the far edge", "boxOf", [{**BOX, "left": 12.0, "right": 2.0}], BOX),
    ("drag: one edge, in hundredths", "dragBox", [BOX, "e", [12, 5], [10.1234, 5], SIZE], {**BOX, "right": 10.12}),
    ("drag: a corner", "dragBox", [BOX, "nw", [2, 1], [3.5, 2.25], SIZE], {**BOX, "left": 3.5, "top": 2.25}),
    ("drag: never past the sensor", "dragBox", [BOX, "se", [12, 9], [99, 99], SIZE], {**BOX, "right": 13.82, "bottom": 10.24}),
    ("drag: an edge stops at the other", "dragBox", [BOX, "w", [2, 5], [13, 5], SIZE], {**BOX, "left": 11.99}),
    ("drag: the box whole", "dragBox", [BOX, "move", [5, 5], [6, 5.5], SIZE], {"left": 3.0, "right": 13.0, "top": 1.5, "bottom": 9.5}),
    ("drag: the box whole, kept on the sensor", "dragBox", [BOX, "move", [5, 5], [-9, 99], SIZE], {"left": 0, "right": 10.0, "top": 2.24, "bottom": 10.24}),
    ("drag: it writes the edges it holds", "dragged", ["ne", BOX], ["right", "top"]),
    ("drag: the whole box is all four", "dragged", ["move", BOX], ["left", "right", "top", "bottom"]),
    ("drag: a pair the wrong way round is put right", "dragged", ["e", {**BOX, "left": 12.0, "right": 2.0}], ["left", "right"]),
    ("drag: the other edges are where the records have them", "dropped", [{**BOX, "right": 9.0}, ["right"], {**BOX, "left": 3.0}], {**BOX, "left": 3.0, "right": 9.0}),
    ("write: only the edges that moved", "boxWrites", [BOX, {**BOX, "right": 11.0, "top": 2.0}], [["pupil_right", 11.0], ["pupil_top", 2.0]]),
    ("write: nothing moved, nothing written", "boxWrites", [BOX, BOX], []),
    ("write: the whole sensor, the records' own limits", "boxWrites", [BOX, {"left": 0, "right": 13.821, "top": 0, "bottom": 10.2438}], [["pupil_left", 0], ["pupil_right", 13.821], ["pupil_top", 0], ["pupil_bottom", 10.2438]]),
    # the words in a map's place
    ("pane: no light", "noWavefront", ["Dark", "dark: the brightest pixel is 3 counts"], {"title": "No wavefront: no light", "detail": "dark: the brightest pixel is 3 counts. The raw spots show the light."}),
    ("pane: too much light", "noWavefront", ["Too bright", "Spot tracker failed."], {"title": "No wavefront: too much light", "detail": "Spot tracker failed. The raw spots show the light."}),
    ("pane: the IOC's reason", "noWavefront", ["OK", ""], {"title": "No wavefront on this frame", "detail": "The raw spots show the light."}),
    ("LIFT: none asked for", "noLift", ["Idle", ""], {"title": "No LIFT yet", "detail": "Compute LIFT takes the newest shot."}),
    ("LIFT: none could be taken", "noLift", ["Idle", "no frame yet"], {"title": "No LIFT yet", "detail": "no frame yet"}),
    ("LIFT: failed", "noLift", ["Failed", "Spot tracker failed"], {"title": "LIFT found no wavefront", "detail": "Spot tracker failed"}),
    ("LIFT: its choice names the shot", "liftLabel", [1, 1284, "Computing"], "LIFT, shot 1284"),
    ("LIFT: its choice before the first", "liftLabel", [0, 0, "Idle"], "LIFT, none yet"),
    ("LIFT: its choice while the first computes", "liftLabel", [0, 0, "Computing"], "LIFT, computing"),
    ("LIFT: how long so far, beside the last", "liftLine", ["Computing", 8.7, 6100, ""], "Computing, 8 s so far (the last took 6.1 s). The live map goes on."),
    ("LIFT: the first has no last", "liftLine", ["Computing", 0, None, ""], "Computing, 0 s so far. The live map goes on."),
    ("LIFT: done", "liftLine", ["Idle", 0, 6100, ""], "The last took 6.1 s."),
    ("point: a map's, in mm", "pointText", [[6.91, 5.1219], "mm", -0.00312, "um"], "6.91, 5.12 mm: -0.00312 um"),
    ("point: outside the pupil", "pointText", [[1, 1], "mm", None, "um"], "1.00, 1.00 mm: outside the pupil"),
    ("point: the spots', in pixels", "pointText", [[2048.6, 1500], "px", 77, "counts"], "2048, 1500 px: 77 counts"),
    ("settings: the map's are the ones now", "settingsWord", [4, 4], ""),
    ("settings: changed since the map", "settingsWord", [3, 4], ", with earlier settings"),
    ("settings: unread, nothing claimed", "settingsWord", [None, 4], ""),
    ("bar: lowest at the foot", "gradient", [[[0, "a"], [0.5, "b"], [1, "c"]]], "linear-gradient(to top, a 0%, b 50%, c 100%)"),
]  # fmt: skip


@needs_node
def test_each_rule() -> None:
    got = call_all("haso_rules.js", [(fn, args) for _, fn, args, _ in ROWS])
    for (name, _, _, want), answer in zip(ROWS, got):
        assert answer == want, name


#: What the page says in each state: the notices' titles, in order.
STATES: list[tuple[str, dict | None, dict, list[str]]] = [
    ("all is well", {}, {}, []),
    ("too bright, a wavefront still", {}, {"light": "Too bright", "saturated": 8.4}, ["Too bright: 8.4 % of the pixels are saturated"]),
    ("dark", {}, {"light": "Dark", "valid": 0, "brightest": 5}, ["No light on the sensor"]),
    ("no wavefront for another reason", {}, {"valid": 0, "error": "the background is on"}, ["No wavefront on this frame"]),
    ("the analysis down, the camera up", {}, {"answers": "unreachable", "frames": "unreachable"}, ["The wavefront analysis is not running"]),
    ("the analysis up and analysing nothing", {}, {"frames": "stale"}, ["No frame is being analysed"]),
    ("no stream", {}, {"connected": 0, "frames": "stale"}, ["The wavefront analysis gets no frames"]),
    ("the camera waiting", {"frames": "stale"}, {"frames": "stale"}, ["No new frame"]),
    ("the camera stopped", {"frames": "stale", "acquire": 0}, {"frames": "stale"}, ["The camera is stopped"]),
    ("the camera's IOC down: said once", {"answers": "unreachable", "frames": "unreachable"}, {"frames": "stale", "connected": 0}, ["The camera is not answering"]),
    ("its IOC up, the camera gone", {"detector": "Disconnected"}, {"frames": "stale"}, ["The camera is not answering"]),
    ("both down", {"answers": "unreachable"}, {"answers": "unreachable"}, ["The camera is not answering", "The wavefront analysis is not running"]),
    ("a scan holds it", {"lock": "Locked", "owner": "Scan014"}, {}, ["A scan is using this sensor"]),
    ("a scan, and no light", {"lock": "Locked"}, {"light": "Dark", "valid": 0}, ["No light on the sensor", "A scan is using this sensor"]),
    ("a put not taken", {}, {"refused": "left: not a number"}, ["The last setting was not taken"]),
    ("old light is not said of a stopped analysis", {"frames": "stale"}, {"frames": "stale", "light": "Dark", "valid": 0}, ["No new frame"]),
    ("no verdict yet: nothing claimed", {"answers": "unknown", "frames": "unknown"}, {"answers": "unknown", "frames": "unknown", "valid": 0}, []),
    ("no camera on the page", None, {"frames": "stale"}, ["No new frame"]),
]  # fmt: skip


@needs_node
def test_each_state_is_said_in_plain_words() -> None:
    calls = [("notices", [{"cam": None if cam is None else CAM | cam, "wave": WAVE | wave}]) for _, cam, wave, _ in STATES]  # fmt: skip
    got = call_all("haso_rules.js", calls)
    for (name, _, _, want), notices in zip(STATES, got):
        assert [n["title"] for n in notices] == want, name
        assert all(n["state"] in ("failed", "degraded", "running") for n in notices)
    said = {name: " ".join(n["text"] for n in notices) for (name, *_), notices in zip(STATES, got)}  # fmt: skip
    assert said["no wavefront for another reason"] == "the background is on"
    assert "Scan014 holds the camera" in said["a scan holds it"]
    assert "5 counts" in said["dark"]


_DECODE = """
const R = require(process.argv[1]);
const v = new Float32Array([0.5, NaN, -0.25, 0, 1.5, -2]);
const m = R.decode(v.buffer, "3", "2"), dark = R.decode(new Float32Array([NaN, NaN]).buffer, "2", "1");
console.log(JSON.stringify({ ok: [m.ok, m.nx, m.ny, m.blank], dark: [dark.ok, dark.blank],
  short: R.decode(v.buffer, "4", "2"), none: R.decode(v.buffer, null, null),
  lines: R.linesAt(m, [3, 2], [2.9, 1.1]), hole: R.linesAt(m, [3, 2], [1.5, 0.5]).value, edge: R.linesAt(m, [3, 2], [3, 2]).value }));
"""


@needs_node
def test_a_map_is_decoded_and_the_lines_through_a_point_are_its_own() -> None:
    got = run("haso_rules.js", _DECODE)
    assert got["ok"] == [True, 3, 2, False] and got["dark"] == [True, True]
    assert got["short"] == {"ok": False, "why": "the map is 24 bytes for 4 × 2 points"}
    assert got["none"] == {"ok": False, "why": "the map came without its grid"}
    # the cell under the point: its row across, its column down, a value the map has not a gap
    assert got["lines"]["across"] == {"at": [0.5, 1.5, 2.5], "values": [0, 1.5, -2]}
    assert got["lines"]["down"] == {"at": [0.5, 1.5], "values": [-0.25, -2]}
    assert got["lines"]["value"] == -2 and got["hole"] is None and got["edge"] == -2


# The real haso.js in a VM over a fake page: the pointer, the writes, fetch and the relay's form are the harness's;
# the rules and the theme's frame viewer are the real ones. The sensor is 10 × 8 mm in a 1032 × 832 box: 100 px a mm.
_PAGE = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]), theme = fs.readFileSync(0, "utf8").trim();
const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r)); };
const anything = () => new Proxy(function () {}, { get: (t, k) => (k === "data" ? new Uint8ClampedArray(4096) : k === Symbol.toPrimitive ? () => 0 : anything()), apply: () => anything() });
function el(props = {}) {
  const on = {}, classes = new Set();
  return Object.assign({ dataset: {}, style: {}, hidden: false, textContent: "", value: "", checked: false, disabled: false, attrs: {}, kids: [],
    classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c), contains: (c) => classes.has(c), toggle: (c, v) => (v ? classes.add(c) : classes.delete(c)) },
    setAttribute(k, v) { this.attrs[k] = v; }, addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev = {}) { (on[t] || []).forEach((f) => f({ type: t, button: 0, pointerId: 1, preventDefault() {}, ...ev })); },
    querySelector: () => null, querySelectorAll: () => [], closest: () => null, append() {}, replaceChildren(...k) { this.kids = k; }, setPointerCapture() {},
    getContext: () => anything(), getBoundingClientRect: () => ({ left: 0, top: 0, width: 1032, height: 832 }) }, props);
}
const views = ["phase_map", "intensity_map", "spots"].map((v) => el({ dataset: { view: v, units: "um" }, textContent: v }));
const sources = ["live", "lift"].map((s) => el({ dataset: { source: s } }));
const compute = el();
const box = el({ dataset: { mapUrl: "/map", camera: "U_Cam", relayUrl: "https://relay.test/frame/U_Cam" }, querySelector: (q) => (q.includes("lift_compute") ? compute : null) });
const ids = { camera: box, "kit-state": el({ textContent: "{}" }), views: el({ querySelectorAll: (q) => (q.includes("source") ? sources : views) }) };
const $ = (id) => ids[id] || (ids[id] = el());
let writable = true, clock = 0, accept = true, onFrame = null, onStatus = null; const outs = [];
const values = { width: 10, height: 8, pupil_enable: 1, pupil_left: 2, pupil_right: 8, pupil_top: 1, pupil_bottom: 7, unique_id: 5, lift_unique_id: 4, lift_valid: 1, lift_state: 0, revision: 1, lift_revision: 1, settings_revision: 1, lift_analysis_time: 6000, lift_rms: 0.5, lift_pv: 2 };
const meta = { lift_state: { enumChoices: ["Idle", "Computing", "Failed"] } };
const dev = (name, v) => ({ name, frame: (r) => (r in v ? { value: v[r], connected: true } : undefined), meta: (r) => meta[r] || {}, entry: () => ({ writable }), word: () => "live", view: () => ({ ok: true, roles: {} }) });
let changed = null; const puts = [], made = {}, asked = [], answers = [], forms = [], listeners = {}, timers = [];
const listen = (t, f) => { (listeners[t] = listeners[t] || []).push(f); };
const page = { console, TypeError, Float32Array, Number, performance: { now: () => clock }, devicePixelRatio: 1,
  document: { hidden: false, body: el(), activeElement: null, getElementById: $, createElement: () => el(), addEventListener: listen }, addEventListener: listen,
  ResizeObserver: class { constructor(f) { this.f = f; } observe() { this.f(); } }, getComputedStyle: () => ({ getPropertyValue: () => "x" }),
  requestAnimationFrame: (f) => f(), setTimeout: () => 0, clearTimeout() {}, setInterval: (f, ms) => { timers.push({ f, ms, on: true }); return timers.length; }, clearInterval: (i) => { if (i) timers[i - 1].on = false; },
  GeecsCameraRules: require(path.join(dir, "camera_rules.js")), GeecsWavefrontMapRules: require(path.join(dir, "wavefront_maps_rules.js")), GeecsHasoRules: require(path.join(dir, "haso_rules.js")),
  GeecsDeviceRules: require(path.join(dir, "device_rules.js")), GeecsFrameViewer: { ...globalThis.GeecsFrameViewer, create: () => anything() },
  GeecsPlot: { ...require(path.join(theme, "plot.js")), mapColours: () => ({}), layout: (o) => o, config: (o) => o, watch() {} }, Plotly: { react() {} },
  GeecsDevicePage: { ...dev("haso", values), on: (f) => { changed = f; }, other: (n) => dev(n, { lock: 0 }) },
  GeecsDeviceWrites: { make: (p) => (made[p.name] = { busy: () => false, write: async (pairs, confirmed, opts) => { puts.push([p.name, pairs]); outs.push(opts && opts.out ? opts.out : null); return accept; } }) },
  GeecsDeviceRail: { make: (p, b, w) => { const own = el(), cams = el({ closest: () => ({}) }); page.routed = [p.for(own).name, p.for(cams).name, w.for(own) !== w.for(cams)]; page.mine = w.for(own); page.cams = w.for(cams); return { fill() {} }; } },
  GeecsFrameRelayClient: { deviceView: (b, who, form, f, s) => { onFrame = f; onStatus = s; const u = () => { const f = form(); if (f !== forms[forms.length - 1]) forms.push(f); }; u(); return u; } },
  fetch: async (url, o) => { asked.push([url, o.headers["If-None-Match"] || null]); const a = answers.shift() || { status: 304 }; if (a.wait) await a.wait; return { ok: a.status === 200, status: a.status, json: async () => a.body || {}, arrayBuffer: async () => new Float32Array(a.map || []).buffer, headers: { get: (h) => a.h && a.h[h] } }; } };
page.window = page;
const map = (tag, shot, v = [1, 2, 3, 4], revision = 1) => ({ status: 200, map: v, h: { "X-Map-Columns": "2", "X-Map-Rows": "2", "X-Map-Shot": String(shot), "X-Map-Revision": String(revision), ETag: tag } });
const vp = $("viewport"), tick = async () => { timers.filter((t) => t.on && t.ms === 1000).forEach((t) => t.f()); await flush(); };
const px = (mm) => 16 + 100 * mm; // the fit's margin
const press = (a, b, end = "pointerup", meanwhile = () => {}) => { vp.fire("pointerdown", { clientX: px(a[0]), clientY: px(a[1]) }); const during = []; for (let k = 1; k <= 4; k++) { vp.fire("pointermove", { clientX: px(a[0] + ((b[0] - a[0]) * k) / 4), clientY: px(a[1] + ((b[1] - a[1]) * k) / 4) }); during.push(puts.length); } meanwhile(); vp.fire(end, { clientX: px(b[0]), clientY: px(b[1]) }); return during; };
const state = () => ({ pane: $("map-none").hidden ? null : $("map-none-title").textContent, of: $("map-of").textContent });
(async () => {
  const out = {};
  answers.push(map('"a"', 5));
  vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), vm.createContext(page));
  out.opening = state(); await flush();
  out.opened = { ...state(), asked: asked.slice(), forms: forms.slice(), routed: page.routed };
  await tick(); out.same = { ...state(), last: asked[asked.length - 1] };           // 304: the map stays
  // ---- the box: written on release, once, only what moved
  out.during = press([8, 4], [6.5, 4]); await flush(); out.edge = puts.splice(0);
  values.pupil_right = 6.5; changed();
  press([4, 4], [4.5, 4.25]); await flush(); out.moved = puts.splice(0);
  Object.assign(values, { pupil_left: 2.5, pupil_right: 7, pupil_top: 1.25, pupil_bottom: 7.25 }); changed();
  press([7, 4], [5, 4], "pointercancel"); await flush(); out.cancelled = puts.splice(0);
  press([4, 4], [4, 4]); out.click = { puts: puts.splice(0), point: $("map-point").textContent };
  $("pupil-whole").fire("click"); await flush(); out.whole = puts.splice(0);
  Object.assign(values, { pupil_left: 0, pupil_right: 10, pupil_top: 0, pupil_bottom: 8 }); changed(); // read back
  Object.assign(values, { pupil_left: 8, pupil_right: 2 }); changed();                 // typed the wrong way round
  press([8, 4], [7, 4]); await flush(); out.crossed = puts.splice(0);
  // another viewer moves the left edge while this one drags the right
  clock += 3000; // past the hold of the box just written
  Object.assign(values, { pupil_left: 2, pupil_right: 8, pupil_top: 1, pupil_bottom: 7 }); changed();
  press([8, 4], [6.5, 4], "pointerup", () => { values.pupil_left = 3; changed(); }); await flush(); out.shared = puts.splice(0);
  values.pupil_right = 6.5; changed();
  await page.cams.write([["exposure", 0.1]]); await page.mine.write([["pupil_left", 1]]); out.own = [puts.splice(0).map((p) => p[0]), outs.slice(-2).map((o) => o && o === $("camera-out"))];
  // the records unread at the release: still only the edge held; then a refusal puts the box back
  clock += 3000; changed(); const kept = { ...values };
  press([6.5, 4], [6, 4], "pointerup", () => { for (const e of ["left", "right", "top", "bottom"]) values[`pupil_${e}`] = undefined; changed(); }); await flush(); out.unread = puts.splice(0);
  Object.assign(values, kept); clock += 3000; changed();
  accept = false; press([6.5, 4], [5, 4]); await flush(); puts.splice(0); accept = true; changed(); press([6.5, 4], [6, 4]); await flush(); out.putBack = puts.splice(0); // dragged again from where the records have it
  clock += 3000; writable = false; changed(); press([6.5, 4], [5, 4]); await flush(); out.readOnly = puts.splice(0); writable = true; $("map-fit").fire("click"); changed();
  // ---- a frame with no wavefront is words, never the last map
  answers.push(map('"b"', 6, [NaN, NaN, NaN, NaN])); await tick(); out.blank = state();
  answers.push({ status: 503, body: { detail: "the map could not be read: silent" } }); await tick(); out.silent = { ...state(), why: $("map-none-text").textContent };
  // ---- LIFT: its own array, its shot; a view change drops the answer in flight
  let go; answers.push({ ...map('"c"', 7), wait: new Promise((r) => { go = r; }) }, map('"L"', 4));
  const t = tick(); sources[1].fire("click"); out.switching = state(); go(); await t; await flush(); out.lift = { ...state(), last: asked[asked.length - 1] };
  // ---- what a map says of itself is its own: its settings, its numbers
  values.settings_revision = 2; changed(); out.earlier = state().of;
  Object.assign(values, { lift_revision: 2, lift_rms: 0.05, lift_analysis_time: 6100 }); changed(); out.newer = state().of; // done again on the same shot; the old map still up
  answers.push(map('"L2"', 4, [1, 2, 3, 4], 2)); await tick(); out.redone = state().of;
  values.lift_unique_id = 5; changed(); out.nextShot = state().of; values.lift_unique_id = 4; // the next shot's numbers, this one's map
  answers.push(map('"d"', 9)); sources[0].fire("click"); await flush(); Object.assign(values, { unique_id: 10, revision: 2 }); changed(); out.liveEarlier = state().of; // the IOC is a frame ahead
  // ---- whose LIFT: only an accepted Compute's viewer is shown it, and only once it is done
  const on = () => sources[1].attrs["aria-pressed"] === "true", lift = (o) => { Object.assign(values, o); changed(); return on(); };
  const computeLift = async (ok) => { accept = ok; await page.mine.write([["lift_compute", 1]]); accept = true; };
  out.others = [lift({ lift_state: 1 }), lift({ lift_state: 0, lift_unique_id: 11 })];
  await computeLift(false); out.refused = [lift({ lift_state: 1 }), lift({ lift_state: 0, lift_unique_id: 12 })];
  await computeLift(true); clock += 6000; changed(); out.neverBegan = [lift({ lift_state: 1 }), lift({ lift_state: 0, lift_unique_id: 13 })];
  await computeLift(true); out.mine = [lift({ lift_state: 1 }), (clock += 6000, lift({ lift_state: undefined })), lift({ lift_state: 1 }), lift({ lift_state: 0, lift_unique_id: 14 })];
  sources[0].fire("click");
  // kept recomputing: the Idle between two runs is never seen, a new result ends one
  lift({ lift_state: 1 }); await computeLift(true); clock += 6000; changed(); const before = $("lift-line").textContent;
  out.following = [on(), before, lift({ lift_unique_id: 15 }), $("lift-line").textContent];
  sources[0].fire("click"); await flush();
  // ---- the spots: the relay's frames, no map asked; a hidden tab asks nothing
  const n = asked.length; views[2].fire("click"); await tick(); out.spots = { asked: asked.length - n, form: forms[forms.length - 1], sources: $("sources").hidden };
  const frame = { data: new Uint16Array(4), width: 2, height: 2, full: 255, sw: 4, sh: 4, step: 2, number: "77", receivedAt: clock };
  onFrame({ ...frame, age: 0.2 }); const chip = () => [$("map-of").textContent, $("map-state").textContent];
  out.frame = [state().pane, ...chip()]; clock += 5000; changed(); out.heldFrame = chip();
  onStatus("the relay is gone", 502); out.relay = state().pane;
  onFrame({ ...frame, receivedAt: clock, age: 0.2 }); page.document.hidden = true; listeners.visibilitychange.forEach((f) => f()); page.document.hidden = false; listeners.visibilitychange.forEach((f) => f()); out.returned = state().pane;
  views[0].fire("click"); out.mapBack = state().pane; await flush(); out.back = forms[forms.length - 1];
  page.document.hidden = true; listeners.visibilitychange.forEach((f) => f()); const m = asked.length; await tick(); out.hidden = asked.length - m;
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def page() -> dict[str, Any]:
    return run("haso.js", _PAGE, str(static_dir()))


@needs_node
def test_the_page_opens_on_the_processed_phase_and_asks_for_that_map_alone(page) -> None:  # fmt: skip
    assert page["opening"]["pane"] == "Reading the map"
    opened = page["opened"]
    assert opened["asked"] == [["/map?of=phase_map", None]] and opened["pane"] is None
    assert opened["of"] == "shot 5, 2 × 2"
    assert opened["forms"] == [None]  # no frame leased while a map shows
    # each control is its own device's: filled from it and written to it
    assert opened["routed"] == ["haso", "U_Cam", True]
    # two devices, two outcome lines: the camera's never covers a refused pupil edge's
    assert page["own"] == [["U_Cam", "haso"], [True, None]]
    # the next ask names the map held; 304 keeps it
    assert page["same"]["last"] == ["/map?of=phase_map", '"a"'] and page["same"]["pane"] is None  # fmt: skip


@needs_node
def test_the_box_is_written_once_on_release_and_never_while_dragged(page) -> None:
    assert page["during"] == [0, 0, 0, 0]
    assert page["edge"] == [["haso", [["pupil_right", 6.5]]]]
    assert page["moved"] == [["haso", [["pupil_left", 2.5], ["pupil_right", 7], ["pupil_top", 1.25], ["pupil_bottom", 7.25]]]]  # fmt: skip
    assert page["crossed"] == [
        ["haso", [["pupil_left", 2], ["pupil_right", 7]]]
    ]  # both, the right way round
    # the settings are shared: an edge another viewer moved during the drag is theirs
    assert page["shared"] == [["haso", [["pupil_right", 6.5]]]]
    assert page["unread"] == page["putBack"] == [["haso", [["pupil_right", 6]]]]
    assert page["readOnly"] == []  # an operator who may not write it cannot drag it
    assert page["cancelled"] == []  # a gesture the browser took away writes nothing
    assert page["click"]["puts"] == [] and page["click"]["point"].startswith("4.00, 4.00 mm")  # fmt: skip
    assert page["whole"] == [["haso", [["pupil_left", 0], ["pupil_right", 10], ["pupil_top", 0], ["pupil_bottom", 8]]]]  # fmt: skip


@needs_node
def test_what_is_no_map_is_said_and_never_drawn_as_the_last_one(page) -> None:
    assert page["blank"]["pane"] == "No wavefront on this frame" and page["blank"]["of"] == ""  # fmt: skip
    assert page["silent"]["pane"] == "No map" and "silent" in page["silent"]["why"]


@needs_node
def test_lift_is_another_array_labelled_with_its_shot(page) -> None:
    assert (
        page["switching"]["pane"] == "Reading the map"
    )  # nothing of the live map under LIFT's name
    assert page["lift"]["last"] == ["/map?of=lift_phase_map", None]
    assert page["lift"]["pane"] is None and page["lift"]["of"].startswith("LIFT, shot 4")  # fmt: skip


@needs_node
def test_the_spots_lease_the_relay_and_a_hidden_tab_asks_for_nothing(page) -> None:
    assert page["spots"] == {"asked": 0, "form": "overview", "sources": True}
    assert page["back"] is None and page["hidden"] == 0


@needs_node
def test_a_map_is_judged_by_its_own_settings_never_by_the_newest_result(page) -> None:
    assert page["earlier"].endswith(", with earlier settings, RMS 0.5, peak to valley 2 um")  # fmt: skip
    # LIFT done again about the same shot: until its map is here, the old one keeps its warning and takes no number
    assert page["newer"] == "LIFT, shot 4, 2 × 2, with earlier settings"
    assert page["redone"] == "LIFT, shot 4, 2 × 2, RMS 0.05, peak to valley 2 um"
    assert page["nextShot"] == "LIFT, shot 4, 2 × 2"
    assert page["liveEarlier"] == "shot 9, 2 × 2, with earlier settings"


@needs_node
def test_lift_is_shown_to_the_viewer_whose_compute_was_accepted_and_to_no_other(page) -> None:  # fmt: skip
    for whose in ("others", "refused", "neverBegan"):
        assert page[whose] == [False, False], whose
    assert page["mine"] == [False, False, False, True]  # an unread state is no end
    on, before, then, after = page["following"]
    assert (on, then) == (False, True)
    assert before.startswith("Computing, 6 s") and after.startswith("Computing, 0 s")


@needs_node
def test_the_spots_say_how_old_their_frame_is(page) -> None:
    assert page["frame"] == [None, "frame 77, 0.2 s old, brightest of each 2 × 2 pixels", "camera live"]  # fmt: skip
    assert page["heldFrame"] == ["frame 77, 5.2 s old, brightest of each 2 × 2 pixels", "held frame"]  # fmt: skip
    assert page["relay"] == "No frame"
    assert (
        page["returned"] == "Waiting for a frame"
    )  # nothing from before the tab was hidden
    assert page["mapBack"] == "Reading the map"
