"""camera_panel_view.js under node, over a fake page: its relay streams, Hare roles and canvas are stand-ins that record.

Pinned: a stream only for a camera with a relay that is a camera of the experiment, released when the window
goes; crosshair 1 drawn only at an orientation the viewer knows (an unknown word draws the frame as it comes
and says so, as the camera page); a resize redraws without recolouring, and a Hare diff that changes nothing
redraws nothing; Auto off keeps the level the frame was drawn at, remembered for the camera.
"""

from __future__ import annotations

import json
from typing import Any

from tests._node import needs_node, run

_HARNESS = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const steps = JSON.parse(fs.readFileSync(0, "utf8"));
const ids = {}, counts = {}, strokes = {}, forms = {}, watchers = {}, resizers = [], winOn = {}, docOn = {}, store = new Map();
function el(props = {}) {
  const on = {};
  return Object.assign({ dataset: {}, style: {}, hidden: false, disabled: false, checked: false, value: "", textContent: "", children: [], tabIndex: 0, attrs: {},
    classList: { toggle() {} }, setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k]; },
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev = {}) { (on[t] || []).forEach((f) => f({ preventDefault() {}, ...ev })); },
    replaceChildren(...k) { this.children = k; }, focus() {} }, props);
}
const C = { name: "amps", title: "Amps", bin: 2, tiles: [
  { camera: "UC_A", label: "A", relay: "https://relay.test/frame/UC_A", problem: null },
  { camera: "UC_B", label: "B", relay: "https://relay.test/frame/UC_B", problem: null },
  { camera: "UC_C", label: "C", relay: "", problem: null },
  { camera: "UC_D", label: "D", relay: "", problem: "not a camera of this experiment" } ] };
function tileEl(i) {
  const cam = C.tiles[i].camera; counts[cam] = { setFrame: 0, draw: 0 }; strokes[cam] = 0;
  const ctx = { beginPath() {}, moveTo() {}, lineTo() {}, stroke() { strokes[cam]++; }, set strokeStyle(v) {}, set lineWidth(v) {} };
  const parts = { canvas: el({ cam, getContext: () => ctx }), ".chip": el(), footer: el(), ".frame": el({ getBoundingClientRect: () => ({ width: 400, height: 300 }) }) };
  return el({ dataset: { index: String(i) }, querySelector: (s) => parts[s], parts });
}
const tiles = C.tiles.map((_, i) => tileEl(i));
ids["panel-view-config"] = el({ textContent: JSON.stringify(C) });
const byId = (id) => ids[id] || (ids[id] = el());
byId("rail-none").hidden = true; byId("rail-wrap").hidden = true;  // as the template draws them
const real = globalThis.GeecsFrameViewer;
const page = { console, JSON, Promise, Map, Uint16Array, AbortSignal, setTimeout, clearTimeout, setInterval() {}, performance,
  devicePixelRatio: 1, localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
  ResizeObserver: class { constructor(f) { resizers.push(f); } observe() {} },
  GeecsFrameViewer: { ...real, create: (canvas) => ({ setFrame() { counts[canvas.cam].setFrame++; }, draw() { counts[canvas.cam].draw++; } }) },
  GeecsCameraRules: require(path.join(dir, "camera_rules.js")),
  GeecsFrameRelayClient: (url, cam, bin, onFrame) => { forms[cam] = []; page.deliver = page.deliver || {}; page.deliver[cam] = onFrame; return (f) => forms[cam].push(f); },
  GeecsHare: { fromPage: () => ({ watch: ([pv], fn) => { watchers[pv] = fn; } }) },
  fetch: async (url) => { const cam = decodeURIComponent(url.split("/").pop());
    return { ok: true, json: async () => ({ roles: ["transform", "crosshair1_use", "crosshair1_x", "crosshair1_y", "crosshair1_sx", "crosshair1_sy", "crosshair1_r", "crosshair1_g", "crosshair1_b"].map((role) => ({ role, pv: `${cam}:${role}` })) }) }; },
  addEventListener: (t, f) => { (winOn[t] = winOn[t] || []).push(f); },
  document: { hidden: false, body: { dataset: { root: "" } }, getElementById: byId, createElement: () => el(),
    querySelectorAll: (s) => (s === "#tiles .tile" ? tiles : []), addEventListener: (t, f) => { (docOn[t] = docOn[t] || []).push(f); } } };
page.window = page;
const ctx = vm.createContext(page);
vm.runInContext(fs.readFileSync(path.join(dir, "camera_panel_view_rules.js"), "utf8"), ctx);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const flush = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r)); };
const live = (v) => ({ connected: true, severity: "NO_ALARM", value: v });
const frame = () => ({ data: new Uint16Array([0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 4095]), width: 4, height: 3, full: 4095, sw: 4, sh: 3, step: 1, age: 0.1, receivedAt: performance.now(), number: "7" });
const look = (cam) => ({ ...counts[cam], strokes: strokes[cam], footer: tiles[C.tiles.findIndex((t) => t.camera === cam)].parts.footer.textContent });
(async () => {
  await flush();
  const out = { streams: Object.keys(forms).sort(), formsAtStart: JSON.parse(JSON.stringify(forms)) };
  for (const [what, ...args] of steps) {
    if (what === "frame") page.deliver[args[0]](frame());
    else if (what === "role") watchers[`${args[0]}:${args[1]}`](null, live(args[2]), { enumChoices: [] });
    else if (what === "resize") resizers[args[0]]();
    else if (what === "status") { /* the 1 s status timer, once */ }
    else if (what === "pagehide") (winOn.pagehide || []).forEach((f) => f());
    else if (what === "auto") { byId("auto").checked = args[0]; byId("auto").fire("change"); }
    else if (what === "rail") byId("rail-toggle").fire("click");
    else if (what === "pick") tiles[args[0]].fire("click");
    else if (what === "railLoaded") byId("rail-frame").fire("load");
    else if (what === "railLook") out[args[0]] = { open: byId("rail").dataset.open, src: byId("rail-frame").attrs.src || null, note: byId("rail-none").hidden ? null : byId("rail-none").textContent, toggle: byId("rail-toggle").textContent, shown: !byId("rail-frame").hidden };
    else if (what === "look") out[args[0]] = { ...look(args[1]), forms: JSON.parse(JSON.stringify(forms)), stored: store.get(`geecs-control-room:camera-panel:${args[1]}:display`) || null, levelOut: byId("level-out").value };
    await flush();
  }
  console.log(JSON.stringify(out));
})();
"""

_CROSSHAIR = [["role", "UC_A", f"crosshair1_{k}", v] for k, v in {"use": 1, "x": 1, "y": 1, "sx": 2, "sy": 2, "r": 255, "g": 0, "b": 0}.items()]  # fmt: skip


def _run(steps: list[list[Any]]) -> dict[str, Any]:
    return run("camera_panel_view.js", _HARNESS, json.dumps(steps))


@needs_node
def test_a_stream_only_for_a_relayed_camera_of_the_experiment_released_when_the_window_goes() -> (
    None
):
    page = _run([["pagehide"], ["look", "gone", "UC_A"]])
    assert page["streams"] == [
        "UC_A",
        "UC_B",
    ]  # no relay, or no camera of the experiment: never asked
    assert page["formsAtStart"] == {"UC_A": ["overview"], "UC_B": ["overview"]}
    assert page["gone"]["forms"] == {
        "UC_A": ["overview", None],
        "UC_B": ["overview", None],
    }


@needs_node
def test_crosshair_one_only_at_a_known_orientation() -> None:
    page = _run([
        ["frame", "UC_A"], *_CROSSHAIR, ["role", "UC_A", "transform", "Rot90 Mirror"], ["look", "unknown", "UC_A"],
        ["role", "UC_A", "transform", "Rot90"], ["look", "known", "UC_A"],
    ])  # fmt: skip
    assert page["unknown"]["strokes"] == 0 and page["unknown"]["footer"].endswith(
        "orientation unknown"
    )  # as it comes, no crosshair
    assert (
        page["known"]["strokes"] > 0
        and "orientation unknown" not in page["known"]["footer"]
    )


@needs_node
def test_a_resize_redraws_without_recolouring_and_a_diff_that_changes_nothing_redraws_nothing() -> (
    None
):
    page = _run([
        ["frame", "UC_A"], ["role", "UC_A", "transform", "None"], ["look", "drawn", "UC_A"],
        ["resize", 0], ["look", "resized", "UC_A"],
        ["role", "UC_A", "transform", "None"], ["look", "same", "UC_A"],
    ])  # fmt: skip
    drawn, resized, same = page["drawn"], page["resized"], page["same"]
    assert (
        resized["setFrame"] == drawn["setFrame"]
        and resized["draw"] == drawn["draw"] + 1
    )
    assert same == resized


@needs_node
def test_auto_off_keeps_the_level_the_frame_was_drawn_at_remembered_for_the_camera() -> (
    None
):
    page = _run(
        [
            ["frame", "UC_A"],
            ["look", "auto", "UC_A"],
            ["auto", False],
            ["look", "manual", "UC_A"],
        ]
    )
    level = int(page["auto"]["levelOut"].split()[0])
    assert page["auto"]["stored"] is None
    assert json.loads(page["manual"]["stored"]) == {"cmap": None, "level": level}


@needs_node
def test_the_rail_frames_the_selected_cameras_controls_only_while_open() -> None:
    page = _run([
        ["railLook", "closed"], ["rail"], ["railLoaded"], ["railLook", "open"], ["pick", 1], ["railLook", "second"],
        ["pick", 3], ["railLook", "not_a_camera"], ["rail"], ["pick", 0], ["railLook", "closed_again"],
    ])  # fmt: skip
    closed = {
        "open": "false",
        "src": "about:blank",
        "note": None,
        "toggle": "Controls ›",
        "shown": False,
    }
    assert page["closed"] == closed  # nothing loaded while closed
    assert page["open"] == {
        "open": "true",
        "src": "/device/camera/UC_A?rail=1",
        "note": None,
        "toggle": "‹ Controls",
        "shown": True,
    }
    assert (
        page["second"]["src"] == "/device/camera/UC_B?rail=1"
    )  # the selected camera's
    assert (
        page["not_a_camera"]["note"]
        == "D: not a camera of this experiment, so it has no controls here."
    )
    assert (
        page["not_a_camera"]["src"] == "about:blank"
    )  # the previous camera's page unloaded, not left running hidden
    assert page["closed_again"] == closed  # closed: unloaded


@needs_node
def test_the_rail_hides_the_last_cameras_controls_until_the_next_cameras_page_loads() -> (
    None
):
    # selecting another camera must never leave the previous camera's controls clickable under the new selection
    page = _run([
        ["rail"], ["railLook", "loading_first"], ["railLoaded"], ["railLook", "first"],
        ["pick", 1], ["railLook", "loading_second"], ["pick", 0], ["pick", 1], ["railLook", "still_loading"],
        ["railLoaded"], ["railLook", "second"],
    ])  # fmt: skip
    assert page["loading_first"]["shown"] is False
    assert page["loading_first"]["note"] == "Loading A's controls…"
    assert page["first"]["shown"] is True and page["first"]["note"] is None
    assert page["loading_second"] == {
        "open": "true",
        "src": "/device/camera/UC_B?rail=1",
        "note": "Loading B's controls…",
        "toggle": "‹ Controls",
        "shown": False,
    }
    assert (
        page["still_loading"]["shown"] is False
    )  # quick picks: hidden until the page asked last loads
    assert page["second"]["shown"] is True and page["second"]["note"] is None
