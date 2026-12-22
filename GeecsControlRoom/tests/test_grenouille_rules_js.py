"""grenouille_rules.js under node, each row one rule of the GRENOUILLE page; then the real grenouille.js over a fake page (skipped without node)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from geecs_web_theme import static_dir

from tests._node import call_all, needs_node, run

LINE = {"name": "a", "unit": "", "shape": [2], "axes": [["time", "fs"]]}
MAP = {"name": "m", "unit": "", "shape": [2, 3], "axes": [["frequency", "1/fs"], ["delay", "fs"]]}  # fmt: skip
LAYOUT = json.dumps([LINE, MAP])
ARRAY = [7, 31, 0.5, None, -1, 1, *range(6), 0.75, 0.8, -10, 0, 10]
CAM = {"view": "temporal", "word": "Temporal", "answers": "live", "frames": "live", "acquire": 1, "lock": "Free", "owner": ""}  # fmt: skip
BEAM = {**CAM, "view": "spatial", "word": "Spatial"}
PULSE = {"answers": "live", "connected": 1, "stream": "", "frames": "live", "error": "", "note": "", "found": True, "saturated": 0}  # fmt: skip


@needs_node
def test_the_array_is_read_by_the_iocs_own_layout() -> None:
    got, short, none, unread = call_all(
        "grenouille_rules.js",
        [
            ("unpack", [LAYOUT, ARRAY]),
            ("unpack", [LAYOUT, ARRAY[:-1]]),
            ("unpack", ["", ARRAY]),
            ("unpack", [LAYOUT, None]),
        ],  # fmt: skip
    )
    assert (got["shot"], got["count"]) == (7, 31)
    assert got["curves"]["a"]["values"] == [0.5, None] and got["curves"]["a"]["axes"] == [[-1, 1]]  # fmt: skip
    assert got["curves"]["m"]["values"] == list(range(6)) and got["curves"]["m"]["axes"] == [[0.75, 0.8], [-10, 0, 10]]  # fmt: skip
    # an array the layout does not explain to its last value is nothing to draw
    assert short is none is unread is None


@needs_node
def test_what_is_drawn() -> None:
    curve = {"values": list(range(6)), "shape": [2, 3], "axes": [[0.75, 0.8], [-10, 0, 10]]}  # fmt: skip
    line = {"values": [0, 1], "axes": [[-1, 1]]}
    traced, pulse, wide, flat, blank, held = call_all(
        "grenouille_rules.js",
        [
            ("traceMap", [curve]),
            ("pulseTraces", [{"temporal_intensity": line, "temporal_phase": {**line, "values": [None, 2]}}, "temporal"]),
            ("span", [[0, 10, 20, 30, 40], [0.001, 0.5, 1, 0.5, None]]),
            ("span", [[0, 10], [0, 1]]),
            ("blank", [{"values": [None, None]}]),
            ("blank", [{"values": [None, 0]}]),
        ],
    )  # fmt: skip
    # as the camera sees it: a row per delay, a column per wavelength (nm, from 1/fs)
    assert traced["y"] == [-10, 0, 10] and traced["z"] == [[0, 3], [1, 4], [2, 5]]
    assert traced["x"] == pytest.approx([399.72, 374.74], abs=0.01)
    assert [t["name"] for t in pulse] == ["intensity", "phase, rad"]
    assert pulse[1]["y"] == [None, 2] and pulse[1]["yaxis"] == "y2" and not pulse[1]["connectgaps"]  # fmt: skip
    assert wide == [7, 33] and flat is None
    assert (blank, held) == (True, False)


#: What the page says in each state: the notices' titles, in order.
STATES: list[tuple[str, list[dict], dict, list[str]]] = [
    ("all well", [CAM, BEAM], PULSE, []),
    ("no cameras named", [], PULSE, []),
    ("no pulse", [CAM], {**PULSE, "found": False, "note": "no trace"}, ["No pulse in this frame"]),
    ("a pulse the measure doubts", [CAM], {**PULSE, "note": "do not trust this pulse: cut off"}, ["Look twice at this pulse"]),
    ("the analysis raised", [CAM], {**PULSE, "error": "ValueError", "note": "no trace"}, ["The last frame could not be analysed"]),
    ("too bright", [CAM], {**PULSE, "saturated": 12}, ["Too bright: pixels at full scale"]),
    ("a stale frame's light is not said", [CAM], {**PULSE, "frames": "stale", "saturated": 12}, ["No frame is being analysed"]),
    ("the camera stopped", [{**CAM, "acquire": 0, "frames": "stale"}], {**PULSE, "frames": "stale"}, ["The temporal camera is stopped"]),
    ("no trigger", [{**CAM, "frames": "stale"}], {**PULSE, "frames": "stale"}, ["No new frame"]),
    ("the stream down", [CAM], {**PULSE, "connected": 0}, ["The pulse retrieval gets no frames"]),
    ("the retrieval stopped", [CAM], {**PULSE, "answers": "unreachable"}, ["The pulse retrieval is not running"]),
    ("the trace's camera gone says it once", [{**CAM, "answers": "unreachable"}], {**PULSE, "connected": 0, "frames": "stale"}, ["The temporal camera is not answering"]),
    ("the beam's camera gone", [CAM, {**BEAM, "answers": "not answering"}], PULSE, ["The spatial camera is not answering"]),
    ("a scan on one", [CAM, {**BEAM, "lock": "Locked", "owner": "box:1"}], PULSE, ["A scan is using the spatial camera"]),
    ("settings not the recipe's", [CAM], {**PULSE, "edited": True}, ["The retrieval runs with changed settings"]),
    ("a stopped retrieval's settings are not said", [CAM], {**PULSE, "answers": "unreachable", "edited": True}, ["The pulse retrieval is not running"]),
    ("nothing claimed while unknown", [{**CAM, "answers": "unknown", "frames": "unknown"}], {**PULSE, "answers": "unknown", "frames": "unknown", "connected": None}, []),
]  # fmt: skip


@needs_node
def test_the_notices() -> None:
    got = call_all("grenouille_rules.js", [("notices", [{"cams": cams, "pulse": pulse}]) for _, cams, pulse, _ in STATES])  # fmt: skip
    for (name, _, _, want), answer in zip(STATES, got):
        assert [n["title"] for n in answer] == want, name


@needs_node
def test_what_differs_from_the_recipe() -> None:
    script = """
const R = require(process.argv[1]);
const e = R.edits('{"delt":0.9666,"iterations":30}');
console.log(JSON.stringify({ e, none: ["", undefined, "{}", "[1]", "{", '{"a":"x"}'].map(R.edits),
  words: [R.editWords('{"delt":0.9666,"iterations":30}', "", "live"), R.editWords("", "", "live"), R.editWords("", "iterations: too many", "live"), R.editWords("", "", "unreachable"), R.editWords(undefined, "", "live")],
  stems: ["U_FROG_Temporal_quick.yaml@0123456789ab", "a.b.yml@ff", "", undefined, "x.yaml"].map(R.recipeStem) }));
"""
    out = run("grenouille_rules.js", script)
    assert out["e"] == {"delt": 0.9666, "iterations": 30} and out["none"] == [None] * 6
    assert out["words"] == ["Not the recipe's: delay per pixel 0.9666, iterations 30.", "As the recipe the program started with.", "As the recipe the program started with. Refused: iterations: too many", "", ""]  # fmt: skip
    assert out["stems"] == ["U_FROG_Temporal_quick", "a.b", None, None, None]


# The real grenouille.js in a VM over a fake page: fetch, the relay and the records are the harness's, the rules the real ones.
_PAGE = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]), [theme, layout] = JSON.parse(fs.readFileSync(0, "utf8"));
const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r)); };
const anything = () => new Proxy(function () {}, { get: (t, k) => (k === Symbol.toPrimitive ? () => 0 : anything()), apply: () => anything() });
function el(props = {}) {
  const on = {};
  return Object.assign({ dataset: {}, style: {}, hidden: false, textContent: "", attrs: {}, kids: [], setAttribute(k, v) { this.attrs[k] = v; },
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t) { (on[t] || []).forEach((f) => f({})); }, append(...k) { this.kids.push(...k); }, replaceChildren(...k) { this.kids = k; },
    querySelectorAll: () => [], closest: () => null, getContext: () => anything(), getBoundingClientRect: () => ({ width: 768, height: 576 }) }, props);
}
const panels = {}, plot = (id) => el({ closest: () => (panels[id] = panels[id] || el()) });
const own = ["temporal", "spatial"].map((v) => el({ dataset: { of: v, camera: `U_${v}` } }));
const views = ["temporal", "spatial"].map((v) => el({ dataset: { view: v, camera: `U_${v}`, relayUrl: `https://relay.test/frame/U_${v}` } }));
const box = el({ dataset: { arraysUrl: "/arrays", sampleUrl: "/sample" }, querySelectorAll: () => own });
const ids = { camera: box, views: el({ querySelectorAll: () => views }) };
for (const id of ["plot-time", "plot-spectrum", "plot-measured", "plot-retrieved"]) ids[id] = plot(id);
const $ = (id) => ids[id] || (ids[id] = el());
const painted = [], store = {};
const values = { connected: 1, flags: 0, note: "", last_error: "an old one", saturated_pixels: 0, analysed: 1 }, asked = [], drawn = [], relays = {}, puts = [], timers = [], listeners = {};
let changed = null, curves = null, broken = null, noSample = false;
const dev = (name, v) => ({ name, frame: (r) => (r in v ? { value: v[r], connected: true } : undefined), meta: () => ({}), word: () => "live", view: () => ({ ok: true }) });
const page = { console, TypeError, Number, JSON, Promise, performance: { now: () => 0 }, devicePixelRatio: 1, addEventListener() {},
  localStorage: { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; } },
  document: { hidden: false, activeElement: null, getElementById: $, createElement: () => el(), addEventListener: (t, f) => { listeners[t] = f; } },
  ResizeObserver: class { constructor(f) { this.f = f; } observe() { this.f(); } }, requestAnimationFrame: (f) => f(), setInterval: (f) => timers.push(f),
  GeecsCameraRules: { ...require(path.join(dir, "camera_rules.js")), within: (_, f) => f() }, GeecsLiveAnalysisRules: require(path.join(dir, "live_analysis_rules.js")), GeecsGrenouilleRules: require(path.join(dir, "grenouille_rules.js")), GeecsDeviceRules: {},
  GeecsFrameViewer: { ...globalThis.GeecsFrameViewer, create: () => ({ setFrame: (f, table) => painted.push(table), draw() {} }) },
  GeecsPlot: { ...require(path.join(theme, "plot.js")), mapColours: () => ({}), layout: (o) => o, config: (o) => o, watch() {} }, Plotly: { react: (h, data) => drawn.push(data[0].type) },
  GeecsDevicePage: { ...dev("frog", values), on: (f) => { changed = f; }, other: (n) => dev(n, { lock: 0 }) },
  GeecsDeviceWrites: { make: (p) => ({ write: async (pairs, c, o) => { puts.push([p.name, o && o.out ? Object.keys(ids).find((k) => ids[k] === o.out) : null]); } }) },
  GeecsDeviceRail: { make: (p, b, w) => { page.route = (el) => [p.for(el).name, w.for(el)]; return { fill() {} }; } },
  GeecsFrameRelayClient: { deviceView: (b, who, form, frame, status) => { const r = relays[b.dataset.view] = { frame, status, form: form() }; return () => { r.form = form(); }; } },
  fetch: async (url) => { asked.push(url); if (broken || (noSample && url === "/sample")) return { ok: false, status: 503, json: async () => ({ detail: broken }) };
    return { ok: true, json: async () => (url === "/arrays" ? { arrays: { curves } } : { names: ["UniqueId", "Flags", "pulse_width_rms", "main_peak_fwhm"], values: [curves[0], 0, 100, 60], stamp: curves[0] }) }; } };
page.window = page;
const size = layout.reduce((n, c) => n + c.shape.reduce((a, b) => a * b, 1) + c.shape.reduce((a, b) => a + b, 0), 2);
const shot = (id, v, count = 1) => { curves = Array(size).fill(v); curves[0] = id; curves[1] = count; };
const tick = async () => { timers.forEach((f) => f()); await flush(); };
const state = () => ({ pane: $("pulse-none").hidden ? null : $("pulse-none-title").textContent, plots: !panels["plot-time"].hidden, of: $("pulse-of").textContent, asked: asked.splice(0), drawn: drawn.splice(0).length });
(async () => {
  const out = {};
  shot(5, 0.5);
  vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), vm.createContext(page));
  await flush(); out.opening = state();
  values.curves_layout = JSON.stringify(layout); values.unique_id = 5; await tick(); out.first = state();
  await tick(); out.same = state();
  values.unique_id = 6; shot(6, null); values.note = "no trace"; await tick(); out.dark = state(); out.darkWords = $("pulse-none-text").textContent;
  values.note = ""; changed(); values.unique_id = 7; changed(); out.kept = [$("pulse-none-title").textContent, $("pulse-none-text").textContent]; // the next frame's records are here, its curves not yet
  shot(7, 0.5); await tick(); out.light = state();
  // a camera faster than the page: the records are two frames on, every frame dark
  values.unique_id = 12; shot(10, null); values.note = "no trace"; await tick(); out.behind = [$("pulse-none-title").textContent, $("pulse-none-text").textContent];
  // the next frame cleared the note before it was seen: still no pulse, never "waiting"
  values.unique_id = 13; shot(13, null); values.note = ""; await tick(); out.unsaid = state();
  // the same id again, another frame
  values.unique_id = 14; shot(14, 0.5, 1); await tick(); state();
  values.analysed = 2; await tick(); out.again = state(); // the held array is still the first frame's
  shot(14, 0.8, 2); await tick(); out.againThen = state(); await tick(); out.againDone = state().asked; values.analysed = 1;
  // another viewer's read is still held: the last shot's array, asked again until it is this one's
  values.unique_id = 16; await tick(); out.held = state(); shot(16, 0.5); await tick(); out.heldThen = state(); await tick(); out.heldDone = state().asked;
  noSample = true; values.unique_id = 15; shot(15, 0.5); await tick(); out.noSample = state(); noSample = false;
  out.captions = $("shots").kids.map((f) => f.kids[0].textContent);
  broken = "the arrays could not be read: silent"; values.unique_id = 8; await tick(); out.silent = state(); out.silentWhy = $("pulse-none-text").textContent; broken = null; shot(8, 0.5); await tick(); out.back = state();
  // the cameras: one lease, the shown one's; each control its own device's, with its own outcome line
  out.forms = [relays.temporal.form, relays.spatial.form]; views[1].fire("click"); out.switched = [relays.temporal.form, relays.spatial.form, $("picture-none-title").textContent];
  const frame = { data: new Uint16Array(4), width: 2, height: 2, full: 255, sw: 4, sh: 4, step: 2, number: "77", age: 0.2, receivedAt: 0 };
  relays.temporal.frame(frame); out.other = $("picture-none").hidden; relays.spatial.frame(frame); out.shown = [$("picture-none").hidden, $("picture-of").textContent];
  relays.spatial.status("the relay is gone", 502); out.relay = [$("picture-none").hidden, $("picture-none-text").textContent];
  // how the picture is drawn: levels found in each frame until held, kept for each camera
  // what was drawn: the last count still black and the first one white, by the colour table (grey)
  const at = (t, v) => t.slice(3 * v, 3 * v + 3).join(), drawnAt = () => { const t = painted.pop(), n = t.length / 3; let lo = 0, hi = n - 1; while (at(t, lo + 1) === at(t, 0)) lo++; while (at(t, hi - 1) === at(t, n - 1)) hi--; return [lo, hi, n - 1, at(t, 50)]; };
  const look = () => ({ drawn: drawnAt(), typed: [$("level-lo").value, $("level-hi").value], auto: $("auto-live").checked }), set = (id, k, v) => { $(id)[k] = v; $(id).fire("change"); };
  const lit = (top, n, full = 255) => ({ ...frame, full, data: Uint16Array.from([10, 10, 10, top]), number: n }), show = (...a) => { relays.spatial.frame(lit(...a)); return look(); };
  const hand = (id) => { page.document.activeElement = id && $(id); };
  out.noFrame = [$("level-lo").disabled, $("level-hi").disabled];
  set("auto-live", "checked", false); out.early = show(90, "78"); // held before any frame: the first one's levels
  set("auto-live", "checked", true); out.auto = look(); out.follows = show(60, "79");
  hand("level-hi"); $("level-hi").value = "4"; out.typing = show(70, "80"); set("auto-live", "checked", false); out.unticked = look(); // a field in hand is not what was drawn
  $("level-hi").value = "15"; out.typingHeld = show(200, "81"); set("level-hi", "value", "40"); out.typed = look();
  set("level-hi", "value", "3"); out.crossed = look(); painted.splice(0); set("level-hi", "value", "x"); out.noNumber = [$("level-hi").value, painted.length]; hand(null);
  set("scale", "value", "log"); out.log = look(); set("cmap", "value", "viridis"); out.map = at(painted.pop(), 11);
  const now = () => [$("cmap").value, $("scale").value, $("auto-live").checked], turn = () => { views[0].fire("click"); const other = now(); views[1].fire("click"); return [other, now()]; };
  out.turn = turn(); out.keys = Object.keys(store);
  page.localStorage.getItem = page.localStorage.setItem = () => { throw new Error("blocked"); }; set("scale", "value", "sqrt"); out.blocked = turn(); set("cmap", "value", "grey"); set("scale", "value", "log"); painted.splice(0);
  set("auto-live", "checked", true); out.deep = show(4095, "82", 4095);
  out.written = puts.length;
  // the retrieval's settings: the pulse's own writes and line; Save opens the recipe's editor with what differs
  { const [name, w] = page.route(el({ closest: () => null })); await w.write([["iterations", 30]]); out.retrieval = [name, puts.pop()]; }
  const opened = []; page.GeecsForm = {}; page.document.head = { append: (s) => { out.script = s.src; page.GeecsConfigurator = { open: (o) => opened.push(o) }; s.onload(); } };
  box.dataset.editor = "/config"; $("operator").value = "ann"; values.recipe = "U_Quick.yaml@0123456789ab"; Object.assign(values, { iterations_taken: 60, starts_taken: 4, target_error_taken: 0, max_time_taken: 0, delay_per_pixel_taken: 0.9666, wavelength_per_pixel_taken: -0.085 }); changed(); out.save = [$("save-recipe").disabled];
  values.measure_edits = '{"delt":0.9666}'; values.edited = 1; changed(); out.save.push($("save-recipe").disabled); values.trace_center_taken = 400; changed(); out.save.push($("save-recipe").disabled, $("retrieval-line").textContent);
  $("save-recipe").fire("click"); await flush(); { const { onSaved, operator, ...rest } = opened[0]; out.open = [rest, operator()]; onSaved({ outcome: "proposed" }); out.proposed = $("pulse-out").textContent; onSaved({ outcome: "committed" }); out.committed = $("pulse-out").textContent; }
  for (const c of own) { const [name, w] = page.route(el({ closest: () => c })); await w.write([["gain", 1]]); out[c.dataset.of] = [name, puts.pop()]; }
  page.document.hidden = true; listeners.visibilitychange(); values.unique_id = 9; asked.splice(0); await tick(); out.hidden = asked.length;
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def page() -> dict[str, Any]:
    line, square = [8], [4, 4]
    layout = [{"name": n, "unit": "", "shape": line, "axes": [["x", "fs"]]} for n in ("temporal_intensity", "temporal_phase", "spectral_intensity", "spectral_phase")]  # fmt: skip
    layout += [{"name": n, "unit": "", "shape": square, "axes": [["frequency", "1/fs"], ["delay", "fs"]]} for n in ("measured_trace", "retrieved_trace")]  # fmt: skip
    return run("grenouille.js", _PAGE, json.dumps([str(static_dir()), layout]))


@needs_node
def test_the_curves_are_asked_once_a_shot_and_not_before_their_layout_is_read(page) -> None:  # fmt: skip
    opening = page["opening"]
    assert opening["pane"] == "Waiting for a pulse" and opening["asked"] == []
    first = page["first"]
    assert first["asked"] == ["/sample", "/arrays"] and first["pane"] is None
    assert first["plots"] and first["of"] == "shot 5" and first["drawn"] == 6
    assert page["same"]["asked"] == [] and page["same"]["drawn"] == 0
    assert page["hidden"] == 0


@needs_node
def test_a_shot_with_no_pulse_says_why_and_never_shows_the_last_one(page) -> None:
    assert page["dark"]["pane"] == "No pulse in this frame" and not page["dark"]["plots"]  # fmt: skip
    assert page["darkWords"] == "no trace"
    # its words stay with it until the next shot's curves are here
    assert page["kept"] == ["No pulse in this frame", "no trace"]
    assert page["behind"] == ["No pulse in this frame", "no trace"]
    assert page["unsaid"]["pane"] == "No pulse in this frame" and not page["unsaid"]["plots"]  # fmt: skip
    assert page["light"]["pane"] is None and page["light"]["of"] == "shot 7"
    assert page["silent"]["pane"] == "The pulse could not be read" and "silent" in page["silentWhy"]  # fmt: skip
    assert page["back"]["pane"] is None


@needs_node
def test_a_repeated_shot_id_is_read_again_and_a_missing_sample_hides_no_pulse(page) -> None:  # fmt: skip
    # count 2 of the same id, while the array held is count 1's: asked until the array itself is count 2's
    assert page["again"]["asked"] == ["/sample", "/arrays"]
    assert page["againThen"]["asked"] == ["/sample", "/arrays"] and page["againThen"]["drawn"] >= 4  # fmt: skip
    assert page["againDone"] == []
    assert page["held"]["of"] == "shot 14"
    assert page["heldThen"]["of"] == "shot 16" and page["heldDone"] == []
    assert page["noSample"]["pane"] is None and page["noSample"]["of"] == "shot 15"
    # a trend the instance's sample does not carry says so
    assert page["captions"] == ["Pulse width, rms, fs", "Main peak, fs", "Bandwidth, nm: not in this analysis's sample"]  # fmt: skip


@needs_node
def test_one_camera_is_leased_and_each_writes_for_itself(page) -> None:
    assert page["forms"] == ["overview", None]
    assert page["switched"] == [None, "overview", "Waiting for a frame"]
    assert (
        page["other"] is False
    )  # the other camera's late frame is not shown as this one's
    assert page["shown"] == [True, "frame 77, 0.2 s old"]
    assert page["relay"] == [False, "the relay is gone"]
    assert page["temporal"] == ["U_temporal", ["U_temporal", "temporal-out"]]
    assert page["spatial"] == ["U_spatial", ["U_spatial", "spatial-out"]]


@needs_node
def test_how_the_picture_is_drawn_is_this_browsers_and_kept_for_each_camera(page) -> None:  # fmt: skip
    assert page["noFrame"] == [True, True]
    assert page["early"]["drawn"][:3] == [10, 90, 255] and not page["early"]["auto"]
    # every frame's own levels until they are held
    assert page["auto"] == {"drawn": [10, 90, 255, "128,128,128"], "typed": [10, 90], "auto": True}  # fmt: skip
    assert page["follows"]["drawn"][:2] == [10, 60]
    # a level being typed is never written over, and only its own change takes it
    assert page["typing"]["drawn"][:2] == [10, 70] and page["typing"]["typed"] == [10, "4"]  # fmt: skip
    assert page["unticked"]["drawn"][:2] == [10, 70]
    assert page["typingHeld"]["drawn"][:2] == [10, 70] and page["typingHeld"]["typed"][1] == "15"  # fmt: skip
    assert page["typed"]["drawn"][:2] == [10, 40] and page["typed"]["typed"] == [10, 40]
    assert page["crossed"]["drawn"][:2] == [10, 11] and page["crossed"]["typed"] == [10, 11]  # fmt: skip
    assert page["noNumber"] == [11, 0]
    assert page["log"]["drawn"][:2] == [10, 11] and len(set(page["map"].split(","))) == 3  # fmt: skip
    assert page["turn"] == [["grey", "linear", True], ["viridis", "log", False]]
    assert page["keys"] == ["geecs-control-room:U_spatial:grenouille"]
    # a browser that stores nothing: this page's own memory
    assert page["blocked"] == [["grey", "linear", True], ["viridis", "sqrt", False]]
    # a 12-bit frame on the log scale: a colour a count, so faint counts differ
    low, high, full, _ = page["deep"]["drawn"]
    assert [low, full] == [10, 4095] and high > 4000  # the top shades round to one
    assert int(page["deep"]["drawn"][3].split(",")[0]) > 60
    assert page["written"] == 0  # nothing of it reaches a device


@needs_node
def test_the_retrievals_settings_are_the_pulses_and_save_opens_its_recipe(page) -> None:
    assert page["retrieval"] == ["frog", ["frog", "pulse-out"]]
    assert page["save"] == [
        True,
        True,
        False,
        "Not the recipe's: delay per pixel 0.9666.",
    ]
    assert page["script"] == "/config/static/embed.js"
    opened, operator = page["open"]
    assert opened == {"api": "/config", "kind": "analysis_recipe", "experiment": "", "id": "U_Quick", "fields": ["measure"], "edits": {"measure": {"delt": 0.9666}}, "running": {"measure": {"iterations": 60, "starts": 4, "target_error": 0, "max_time": 0, "delt": 0.9666, "dellam": -0.085, "lam0": 400}}}  # fmt: skip
    assert operator == "ann"
    assert page["proposed"] == "" and "when it next starts" in page["committed"]
