"""camera_panel_view.js under node, over a fake page: its relay streams, Hare roles and canvas are stand-ins that record.

Pinned: a stream only for a camera with a relay that is a camera of the experiment, released when the window
goes; the crosshairs drawn only at an orientation the viewer knows (an unknown word draws the frame as it comes
and says so, as the camera page), each hideable here; a resize redraws without recolouring, and a Hare diff
that changes nothing redraws nothing; Auto off keeps the levels the frame was drawn at, remembered for the
camera; an enlarged tile asks its full frame and the others nothing, back to its overview if refused; the
readout, the mark (a shift-click; the viewer never looks for the beam); a snapshot's download; a changed panel said.
"""

from __future__ import annotations

import json
from typing import Any

from tests._node import needs_node, run

_HARNESS = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const steps = JSON.parse(fs.readFileSync(0, "utf8"));
const focused = [];
const ids = {}, counts = {}, strokes = {}, rects = {}, forms = {}, statuses = {}, watchers = {}, resizers = [], intervals = [], winOn = {}, docOn = {}, store = new Map(), downloads = [];
function el(props = {}) {
  const on = {};
  return Object.assign({ dataset: {}, style: {}, hidden: false, disabled: false, checked: false, value: "", textContent: "", children: [], tabIndex: 0, attrs: {},
    classList: { toggle() {} }, setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k]; },
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev = {}) { (on[t] || []).forEach((f) => f({ preventDefault() {}, ...ev })); },
    replaceChildren(...k) { this.children = k; }, focus() {} }, props);
}
const C = { name: "amps", title: "Amps", bin: 2, version: "v1", api: "https://cfg.test", experiment: "Bench", tiles: [
  { camera: "UC_A", label: "A", relay: "https://relay.test/frame/UC_A", problem: null, display: null },
  { camera: "UC_B", label: "B", relay: "https://relay.test/frame/UC_B", problem: null, display: { colormap: "inferno", scale: "log", white: 900 } },
  { camera: "UC_C", label: "C", relay: "", problem: null },
  { camera: "UC_D", label: "D", relay: "", problem: "not a camera of this experiment" } ] };
// a 2D context that ignores everything but counts its strokes and rectangles
const context = (cam) => new Proxy({}, { get: (o, k) => (k === "stroke" ? () => { if (cam) strokes[cam]++; } : k === "rect" ? () => { if (cam) rects[cam]++; } : k in o ? o[k] : () => {}),
  set: (o, k, v) => { o[k] = v; return true; } });
function tileEl(i) {
  const cam = C.tiles[i].camera; counts[cam] = { setFrame: 0, draw: 0 }; strokes[cam] = 0; rects[cam] = 0;
  const ctx = context(cam);
  const parts = { canvas: el({ cam, getContext: () => ctx }), ".chip": el(), "footer .age": el(), "footer .readout": el(),
    ".frame": el({ getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 300 }) }) };
  return el({ dataset: { index: String(i) }, querySelector: (s) => parts[s], parts, focus() { focused.push([i, byId("tiles").dataset.enlarged ?? null]); } });
}
const tiles = C.tiles.map((_, i) => tileEl(i));
ids["panel-view-config"] = el({ textContent: JSON.stringify(C) });
const byId = (id) => ids[id] || (ids[id] = el());
byId("rail-none").hidden = true; byId("rail-wrap").hidden = true;  // as the template draws them
const real = globalThis.GeecsFrameViewer;
const make = (tag) => tag === "canvas" ? el({ getContext: () => context(null), toBlob: (f) => f("png") })
  : tag === "a" ? el({ click() { downloads.push(this.download); } }) : el();
const scripts = [], flows = [];
// the configurator: embed.js's caller and saveFlow, recording what is asked and saved
const configurator = { caller: () => async (method, path) => (path === "/api/kinds" ? { status: 200, body: {} }
    : { status: 200, body: { valid: true, read_only: false, etag: "e1", document: { schema_version: 1, title: "Amps", cameras: C.tiles.map((t) => ({ camera: t.camera, ...(t.display ? { display: t.display } : {}) })) } } }),
  // as embed.js: its button disabled while it asks and enabled on every answer; `page.flowAnswer` "refuse" (a 422,
  // a 409, an error) calls nothing back
  saveFlow: (o) => () => {
    o.button.disabled = true; flows.push({ id: o.docId(), etag: o.etag(), value: o.value(), busy: o.button.disabled }); o.button.disabled = false;
    if (page.flowAnswer !== "refuse") o.saved({ outcome: "committed", etag: "e2" }, o.value());
  } };
const page = { console, JSON, Promise, Map, Set, Uint16Array, AbortSignal, setTimeout, clearTimeout, setInterval: (f) => intervals.push(f), performance,
  Element: class {}, Date, URL: { createObjectURL: () => "blob:x", revokeObjectURL() {} }, version: "v1",
  devicePixelRatio: 1, localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) },
  ResizeObserver: class { constructor(f) { resizers.push(f); } observe() {} },
  GeecsFrameViewer: { ...real, create: (canvas) => ({ setFrame() { counts[canvas.cam].setFrame++; }, draw() { counts[canvas.cam].draw++; } }) },
  GeecsCameraRules: require(path.join(dir, "camera_rules.js")),
  GeecsFrameRelayClient: (url, cam, bin, onFrame, onStatus) => { forms[cam] = []; page.deliver = page.deliver || {}; page.deliver[cam] = onFrame; statuses[cam] = onStatus; return (f) => forms[cam].push(f); },
  GeecsHare: { fromPage: () => ({ watch: ([pv], fn) => { watchers[pv] = fn; } }) },
  fetch: async (url) => {
    if (url.endsWith("/version") && page.version === "500") return { ok: false, status: 500 };
    if (url.endsWith("/version")) return page.version === null ? { ok: false, status: 404 } : { ok: true, status: 200, json: async () => ({ version: page.version, problem: null, panel: page.panel || null }) };
    const cam = decodeURIComponent(url.split("/").pop()), fields = ["use", "x", "y", "sx", "sy", "r", "g", "b", "name", "shape"];
    const roles = ["transform", ...[1, 2].flatMap((n) => fields.map((f) => `crosshair${n}_${f}`))];
    return { ok: true, json: async () => ({ roles: roles.map((role) => ({ role, pv: `${cam}:${role}`, choices: role.endsWith("_shape") ? ["Cross", "Rectangle"] : undefined })) }) }; },
  addEventListener: (t, f) => { (winOn[t] = winOn[t] || []).push(f); },
  document: { hidden: false, body: { dataset: { root: "" } }, head: { append: (s) => scripts.push(s) }, getElementById: byId, createElement: make,
    querySelectorAll: (s) => (s === "#tiles .tile" ? tiles : []), addEventListener: (t, f) => { (docOn[t] = docOn[t] || []).push(f); } } };
page.window = page;
const ctx = vm.createContext(page);
vm.runInContext(fs.readFileSync(path.join(dir, "camera_panel_view_rules.js"), "utf8"), ctx);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const flush = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r)); };
const live = (v) => ({ connected: true, severity: "NO_ALARM", value: v });
const frame = () => ({ data: new Uint16Array([0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 4095]), width: 4, height: 3, full: 4095, sw: 4, sh: 3, step: 1, age: 0.1, receivedAt: performance.now(), number: "7" });
const tileOf = (cam) => tiles[C.tiles.findIndex((t) => t.camera === cam)];
const look = (cam) => ({ ...counts[cam], strokes: strokes[cam], rects: rects[cam], footer: tileOf(cam).parts["footer .age"].textContent, readout: tileOf(cam).parts["footer .readout"].textContent });
(async () => {
  await flush();
  const out = { streams: Object.keys(forms).sort(), formsAtStart: JSON.parse(JSON.stringify(forms)) };
  for (const [what, ...args] of steps) {
    if (what === "frame") page.deliver[args[0]](frame());
    else if (what === "role") watchers[`${args[0]}:${args[1]}`](null, live(args[2]), { enumChoices: [] });
    else if (what === "refuse") statuses[args[0]](args[2], args[1]);
    else if (what === "key") (docOn.keydown || []).forEach((f) => f({ key: args[0], target: null, preventDefault() {} }));
    else if (what === "tileKey") tiles[args[0]].fire("keydown", { key: args[1] });
    else if (what === "dblclick") tiles[args[0]].fire("dblclick");
    else if (what === "move") tiles[args[0]].parts[".frame"].fire("pointermove", { clientX: args[1], clientY: args[2] });
    else if (what === "shiftClick") tiles[args[0]].parts[".frame"].fire("click", { clientX: args[1], clientY: args[2], shiftKey: true });
    else if (what === "press") byId(args[0]).fire("click");
    else if (what === "choose") { byId(args[0]).value = args[1]; byId(args[0]).fire(args[2] || "change"); }
    else if (what === "hideCrosshair") { const box = byId("crosshair-list").children.find((l) => l.children[0].dataset.crosshair === String(args[0])).children[0]; box.checked = false; box.fire("change"); }
    else if (what === "configurator") { page.GeecsConfigurator = configurator; scripts.forEach((s) => s.onload && s.onload()); }
    else if (what === "panelAnswer") page.panel = args[0];
    else if (what === "flowAnswer") page.flowAnswer = args[0];
    else if (what === "saves") out[args[0]] = flows.map((f) => JSON.parse(JSON.stringify(f)));
    else if (what === "buttons") out[args[0]] = { panel: byId("panel-display").hidden ? "hidden" : byId("panel-display").disabled ? "off" : "on",
      save: byId("save-display").hidden ? "hidden" : byId("save-display").disabled ? "off" : "on", cmap: byId("cmap").value, scale: byId("scale").value, levelOut: byId("level-out").value };
    else if (what === "stored") out[args[0]] = store.get(args[1]) ?? null;
    else if (what === "hide") { page.document.hidden = args[0]; (docOn.visibilitychange || []).forEach((f) => f()); }
    else if (what === "chip") out[args[0]] = tileOf(args[1]).parts[".chip"].textContent;
    else if (what === "focused") out[args[0]] = [...focused];
    else if (what === "version") { page.version = args[0]; intervals.forEach((f) => f()); }
    else if (what === "bar") out[args[0]] = { enlarged: byId("tiles").dataset.enlarged ?? null, enlarge: byId("enlarge").textContent, changed: byId("changed").hidden ? null : byId("changed-text").textContent,
      reload: !byId("reload").hidden, downloads: [...downloads], crosshairs: byId("crosshair-list").children.map((l) => l.children ? l.children.map((c) => c.textContent || c.checked) : l.textContent) };
    else if (what === "resize") resizers[args[0]]();
    else if (what === "status") { /* the 1 s status timer, once */ }
    else if (what === "pagehide") (winOn.pagehide || []).forEach((f) => f());
    else if (what === "auto") { byId("auto").checked = args[0]; byId("auto").fire("change"); }
    else if (what === "rail") byId("rail-toggle").fire("click");
    else if (what === "pick") tiles[args[0]].fire("click");
    else if (what === "railLoaded") byId("rail-frame").fire("load");
    else if (what === "railLook") out[args[0]] = { open: byId("rail").dataset.open, src: byId("rail-frame").attrs.src || null, note: byId("rail-none").hidden ? null : byId("rail-none").textContent, toggle: byId("rail-toggle").textContent, shown: !byId("rail-frame").hidden };
    else if (what === "look") out[args[0]] = { ...look(args[1]), forms: JSON.parse(JSON.stringify(forms)), stored: store.get(`geecs-control-room:camera-panel:${args[1]}:display`) || null,
      mark: store.get(`geecs-control-room:camera-panel:${args[1]}:mark`) || null, levelOut: byId("level-out").value, lowOut: byId("low-out").value };
    await flush();
  }
  console.log(JSON.stringify(out));
  process.exit(0);  // a page's timers (a snapshot's URL let go after 10 s) never hold the run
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
def test_the_crosshairs_only_at_a_known_orientation() -> None:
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
    level, black = (int(page["auto"][k].split()[0]) for k in ("levelOut", "lowOut"))
    assert page["auto"]["stored"] is None
    assert json.loads(page["manual"]["stored"]) == {
        "cmap": None,
        "level": level,
        "black": black,
        "scale": "linear",
        "hide": [],
    }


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
def test_an_enlarged_tile_asks_its_full_frame_and_the_others_nothing() -> None:
    page = _run([
        ["tileKey", 1, "Enter"], ["look", "enlarged", "UC_A"], ["bar", "enlarged_bar"],
        ["refuse", "UC_B", 403, "the host holds UC_B to its overview"], ["look", "refused", "UC_B"],
        ["key", "Escape"], ["look", "back", "UC_A"], ["bar", "back_bar"],
        ["dblclick", 0], ["bar", "double"], ["refuse", "UC_A", 429, "budget held by Camera page"], ["look", "budget", "UC_A"],
    ])  # fmt: skip
    assert page["enlarged"]["forms"] == {
        "UC_A": ["overview", None],
        "UC_B": ["overview", "full"],
    }
    assert (
        page["enlarged_bar"]["enlarged"] == "1"
        and page["enlarged_bar"]["enlarge"] == "‹ Grid"
    )
    # refused: its overview, said; never a failed tile
    assert page["refused"]["forms"]["UC_B"][-1] == "overview"
    assert (
        "full frame refused (the host holds UC_B to its overview): showing the overview"
        in page["refused"]["footer"]
    )
    assert page["back"]["forms"] == {
        "UC_A": ["overview", None, "overview"],
        "UC_B": ["overview", "full", "overview", "overview"],
    }
    assert (page["back_bar"]["enlarged"], page["back_bar"]["enlarge"]) == (
        None,
        "Enlarge",
    )
    assert page["double"]["enlarged"] == "0"
    assert (
        page["budget"]["forms"]["UC_A"][-1] == "overview"
        and "full frame refused (budget held by Camera page)"
        in page["budget"]["footer"]
    )


@needs_node
def test_every_crosshair_is_drawn_and_one_hidden_here_is_remembered_never_written() -> (
    None
):
    second = [["role", "UC_A", f"crosshair2_{k}", v] for k, v in {"use": 1, "x": 2, "y": 2, "sx": 1, "sy": 1, "r": 0, "g": 255, "b": 0, "name": "Laser", "shape": 1}.items()]  # fmt: skip
    page = _run([
        ["frame", "UC_A"], ["role", "UC_A", "transform", "None"], *_CROSSHAIR, *second, ["look", "both", "UC_A"], ["bar", "list"],
        ["resize", 0], ["look", "both_again", "UC_A"],
        ["hideCrosshair", 1], ["look", "one", "UC_A"], ["resize", 0], ["look", "one_again", "UC_A"],
    ])  # fmt: skip
    assert page["both"]["rects"] > 0  # crosshair 2's Shape is Rectangle: drawn as a box
    assert page["list"]["crosshairs"] == [[True, "crosshair 1"], [True, "Laser"]]
    # one repaint: two crosshairs, then the rectangle alone
    assert page["both_again"]["strokes"] - page["both"]["strokes"] == 2
    assert page["one_again"]["strokes"] - page["one"]["strokes"] == 1
    assert page["one_again"]["rects"] - page["one"]["rects"] == 1
    assert json.loads(page["one"]["stored"])["hide"] == [1]


@needs_node
def test_the_readout_and_a_mark_the_operator_sets() -> None:
    # the frame fits 400 x 300 at 89.33 px a pixel from (21.33, 16): (155, 60) is pixel x 1, y 0
    page = _run([
        ["frame", "UC_A"], ["role", "UC_A", "transform", "None"], ["move", 0, 155, 60], ["look", "read", "UC_A"],
        ["key", "m"], ["look", "no_beam_mark", "UC_A"],
        ["shiftClick", 0, 155, 60], ["look", "clicked", "UC_A"],
        ["press", "unmark"], ["look", "cleared", "UC_A"],
    ])  # fmt: skip
    assert page["read"]["readout"] == "x 1 y 0 · 100"
    # no mark of the viewer's own: a centroid over a live frame lands on a hot pixel or on noise
    assert page["no_beam_mark"]["mark"] is None
    assert json.loads(page["clicked"]["mark"]) == {
        "x": 1,
        "y": 0,
        "orientation": "None",
    }
    assert (
        "beam" not in page["clicked"]["footer"]
    )  # no offset claimed: the mark is drawn, the operator judges
    assert page["cleared"]["mark"] is None


@needs_node
def test_black_and_scale_are_remembered_and_a_snapshot_downloads_the_tile() -> None:
    page = _run([
        ["frame", "UC_A"], ["auto", False], ["choose", "scale", "log"], ["choose", "low", "50", "input"], ["look", "set", "UC_A"],
        ["press", "snapshot"], ["press", "snapshot-all"], ["bar", "saved"],
    ])  # fmt: skip
    stored = json.loads(page["set"]["stored"])
    assert (stored["scale"], stored["black"]) == ("log", 50) and page["set"][
        "lowOut"
    ] == "50 counts"
    first, every = page["saved"]["downloads"]
    assert (
        first.startswith("UC_A ")
        and every.startswith("Amps ")
        and every.endswith(".png")
    )


@needs_node
def test_a_changed_or_deleted_panel_is_said_and_offers_reload_only_when_changed() -> (
    None
):
    page = _run([["version", "v1"], ["bar", "same"], ["version", "v2"], ["bar", "changed"], ["version", None], ["bar", "deleted"]])  # fmt: skip
    assert page["same"]["changed"] is None
    assert (page["changed"]["changed"], page["changed"]["reload"]) == (
        "This panel was changed on the camera panels page.",
        True,
    )
    assert (page["deleted"]["changed"], page["deleted"]["reload"]) == (
        "This panel was deleted on the camera panels page.",
        False,
    )


@needs_node
def test_enlarged_the_arrows_move_the_enlargement_and_focus_follows_it() -> None:
    page = _run(
        [
            ["tileKey", 0, "Enter"],
            ["tileKey", 0, "ArrowRight"],
            ["focused", "focus"],
            ["bar", "after"],
        ]
    )
    assert page["after"]["enlarged"] == "1"
    assert page["focus"][-1] == [
        1,
        "1",
    ]  # focused once it is the one shown, never while out of sight


@needs_node
def test_a_tile_that_cannot_show_is_never_enlarged_and_choosing_one_goes_back_to_the_grid() -> (
    None
):
    page = _run([
        ["tileKey", 3, "Enter"], ["bar", "problem"],
        ["tileKey", 0, "Enter"], ["choose", "selected", "2"], ["bar", "no_relay"], ["look", "grid", "UC_A"],
    ])  # fmt: skip
    assert page["problem"]["enlarged"] is None
    assert (
        page["no_relay"]["enlarged"] is None
        and page["no_relay"]["enlarge"] == "Enlarge"
    )
    assert (
        page["grid"]["forms"]["UC_A"][-1] == "overview"
        and page["grid"]["forms"]["UC_B"][-1] == "overview"
    )


@needs_node
def test_enlarged_a_hidden_window_asks_nothing_and_shown_again_its_full_frame() -> None:
    page = _run([["tileKey", 1, "Enter"], ["hide", True], ["look", "hidden", "UC_B"], ["hide", False], ["look", "shown", "UC_B"]])  # fmt: skip
    assert (
        page["hidden"]["forms"]["UC_A"][-1] is None
        and page["hidden"]["forms"]["UC_B"][-1] is None
    )
    assert (
        page["shown"]["forms"]["UC_B"][-1] == "full"
        and page["shown"]["forms"]["UC_A"][-1] is None
    )


@needs_node
def test_an_overviews_refusal_hints_at_the_full_frame_only_where_one_can_be_asked() -> (
    None
):
    page = _run([
        ["refuse", "UC_A", 403, "held to full frames"], ["chip", "grid", "UC_A"],
        ["tileKey", 1, "Enter"], ["refuse", "UC_B", 403, "full refused"], ["refuse", "UC_B", 403, "overview refused"], ["chip", "fallen_back", "UC_B"],
    ])  # fmt: skip
    assert (
        page["grid"]
        == "no frame: held to full frames · enlarge it, or open its camera page, for the full frame"
    )
    assert (
        page["fallen_back"] == "no frame: overview refused"
    )  # enlarged and on its overview already: no hint


@needs_node
def test_no_mark_before_the_orientation_is_read_and_a_released_tile_resumes_rather_than_holds() -> (
    None
):
    page = _run([
        ["frame", "UC_A"], ["key", "m"], ["shiftClick", 0, 155, 60], ["look", "unread", "UC_A"],
        ["frame", "UC_B"], ["tileKey", 0, "Enter"], ["key", "Escape"], ["chip", "resuming", "UC_B"], ["frame", "UC_B"], ["chip", "live", "UC_B"],
    ])  # fmt: skip
    assert page["unread"]["mark"] is None
    assert page["resuming"] == "resuming" and page["live"] == "live"


@needs_node
def test_a_failed_version_check_keeps_what_was_said() -> None:
    page = _run([["version", "v2"], ["version", "500"], ["bar", "after"]])
    assert (
        page["after"]["changed"] == "This panel was changed on the camera panels page."
    )


_PANEL_KEY = "geecs-control-room:camera-panel:amps:UC_B:panel-display"


@needs_node
def test_a_tile_the_panel_saves_a_display_for_opens_with_it_and_panels_takes_it_back() -> (
    None
):
    page = _run([
        ["frame", "UC_B"], ["pick", 1], ["buttons", "opened"],
        ["choose", "cmap", "grey"], ["buttons", "changed"], ["stored", "panel_own", _PANEL_KEY],
        ["stored", "camera_own", "geecs-control-room:camera-panel:UC_B:display"],
        ["press", "panel-display"], ["buttons", "back"], ["stored", "forgotten", _PANEL_KEY],
    ])  # fmt: skip
    assert page["opened"] == {
        "panel": "off",
        "save": "hidden",
        "cmap": "inferno",
        "scale": "log",
        "levelOut": "900 counts",
    }
    assert (
        page["changed"]["panel"] == "on"
        and json.loads(page["panel_own"])["cmap"] == "grey"
    )
    assert (
        page["camera_own"] is None
    )  # kept for this panel, not for the camera everywhere
    assert (
        page["back"]["cmap"] == "inferno"
        and page["back"]["panel"] == "off"
        and page["forgotten"] is None
    )


@needs_node
def test_save_to_panel_writes_the_selected_cameras_display_and_its_own_save_is_not_news() -> (
    None
):
    saved = {"camera": "UC_A", "display": {"scale": "linear", "colormap": "inferno"}}
    after = {"title": "Amps", "cameras": [saved, {"camera": "UC_B", "display": {"colormap": "inferno", "scale": "log", "white": 900}}, {"camera": "UC_C"}, {"camera": "UC_D"}]}  # fmt: skip
    after = {
        **after,
        "cameras": [
            {**c, "label": t} for c, t in zip(after["cameras"], ["A", "B", "C", "D"])
        ],
    }
    page = _run([
        ["frame", "UC_A"], ["buttons", "before"], ["configurator"], ["choose", "cmap", "inferno"], ["buttons", "ready"],
        ["press", "save-display"], ["saves", "saves"], ["buttons", "after"],
        ["panelAnswer", after], ["version", "v2"], ["bar", "own_save"],
    ])  # fmt: skip
    assert page["before"]["save"] == "hidden" and page["ready"]["save"] == "on"
    (flow,) = page["saves"]
    assert (flow["id"], flow["etag"]) == ("amps.yaml", "e1")
    assert (
        flow["value"]["cameras"][0] == saved
        and flow["value"]["cameras"][1]["display"]["white"] == 900
    )  # only the selected camera's
    assert (
        page["after"]["panel"] == "off" and page["after"]["save"] == "off"
    )  # the panel's display is now the one shown
    assert (
        page["own_save"]["changed"] is None
    )  # this window's own save: the new version taken, nothing said


@needs_node
def test_a_refused_save_leaves_save_to_panel_ready_to_press_again() -> None:
    page = _run([
        ["frame", "UC_A"], ["configurator"], ["flowAnswer", "refuse"], ["choose", "cmap", "inferno"],
        ["press", "save-display"], ["saves", "saves"], ["frame", "UC_A"], ["buttons", "after"],
    ])  # fmt: skip
    assert (
        page["saves"][0]["busy"] is True
    )  # the bar's button disabled while the flow asked
    assert (
        page["after"]["save"] == "on" and page["after"]["panel"] == "hidden"
    )  # nothing saved, nothing stuck


@needs_node
def test_hiding_a_crosshair_on_a_tile_with_a_saved_display_is_the_cameras_never_the_panels() -> (
    None
):
    second = [
        ["role", "UC_B", f"crosshair1_{k}", v]
        for k, v in {"use": 1, "x": 1, "y": 1}.items()
    ]
    page = _run([
        ["frame", "UC_B"], ["role", "UC_B", "transform", "None"], *second, ["pick", 1], ["hideCrosshair", 1],
        ["stored", "panel_own", _PANEL_KEY], ["stored", "camera_own", "geecs-control-room:camera-panel:UC_B:display"],
        ["choose", "cmap", "grey"], ["press", "panel-display"], ["stored", "camera_after", "geecs-control-room:camera-panel:UC_B:display"],
    ])  # fmt: skip
    assert page["panel_own"] is None  # the panel's display not pinned by a crosshair
    assert json.loads(page["camera_own"])["hide"] == [1]
    assert json.loads(page["camera_after"])["hide"] == [
        1
    ]  # Panel's takes the display back, not the crosshairs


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
