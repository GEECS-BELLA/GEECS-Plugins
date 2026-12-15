"""wavefront_maps_rules.js under node, each row one rule of a wavefront sensor's map views; then the real wavefront_maps.js over a fake page (skipped without node)."""

from __future__ import annotations

from typing import Any

from tests._node import call_all, needs_node, run

NO_MAP = "No map: the sensor has no analysed frame"
# two rows of three lenslets, row 0 first: the wavefront with one lenslet unfitted, the light with one unlit
WAVE = [0.5, None, -0.25, 0.0, 1.5, -2.0]
LIGHT = [10.0, 0.0, 30.0, 40.0, None, 60.0]
ROWS_W = [[0.5, None, -0.25], [0.0, 1.5, -2.0]]
ROWS_L = [[10.0, 0.0, 30.0], [40.0, None, 60.0]]
COLOURS = {"below": "<below>", "neutral": "<neutral>", "above": "<above>", "light": "<light>"}  # fmt: skip
THEME = {"xaxis": {"tickfont": {"color": "<muted>"}, "title": {"font": {"color": "<title>"}}, "tickcolor": "<rule>"}}  # fmt: skip
PLAIN = {"exponentformat": "none", "hoverformat": ".5~g"}

ROWS: list[tuple[str, str, list[Any], Any]] = [
    # the reshape: row-major, row 0 first, ny rows of nx; element k at row k // nx, column k % nx
    ("reshape: ny rows of nx, row 0 first", "reshape", [WAVE, 3, 2], {"ok": True, "nx": 3, "ny": 2, "rows": ROWS_W}),
    ("reshape: the same values on another grid", "reshape", [WAVE, 2, 3], {"ok": True, "nx": 2, "ny": 3, "rows": [[0.5, None], [-0.25, 0.0], [1.5, -2.0]]}),
    # its refusals: never a picture of an array that does not fill the grid
    ("reshape: a frame with no analysis is empty", "reshape", [[], 0, 0], {"ok": False, "why": "the map is empty"}),
    ("reshape: empty, whatever the grid says", "reshape", [[], 3, 2], {"ok": False, "why": "the map is empty"}),
    ("reshape: too few values", "reshape", [WAVE[:5], 3, 2], {"ok": False, "why": "5 values for 3 × 2 lenslets"}),
    ("reshape: too many values (a region change between the reads)", "reshape", [WAVE, 2, 2], {"ok": False, "why": "6 values for 2 × 2 lenslets"}),
    ("reshape: one value where CA delivers an empty array as one", "reshape", [[0.0], 0, 0], {"ok": False, "why": "the sensor reports 0 × 0 lenslets"}),
    ("reshape: the grid not read yet", "reshape", [WAVE, None, 2], {"ok": False, "why": "the lenslet counts are not read yet"}),
    ("reshape: a grid that is no count", "reshape", [WAVE, 2.5, 2], {"ok": False, "why": "the sensor reports 2.5 × 2 lenslets"}),
    ("reshape: the answer without the role", "reshape", [None, 3, 2], {"ok": False, "why": "the arrays hold no such map"}),
    # what a view leaves blank
    ("blank: a wavefront value that is no number; zero is a value", "blanked", ["wavefront", ROWS_W], ROWS_W),
    ("blank: a lenslet with no light, or none read", "blanked", ["intensity", ROWS_L], [[10.0, None, 30.0], [40.0, None, 60.0]]),
    ("blank: light below zero is no spot either", "blanked", ["intensity", [[-1.0, 2.0]]], [[None, 2.0]]),
    # the two range rules
    ("range: the wavefront symmetric about zero, out to its largest magnitude", "dataRange", ["wavefront", ROWS_W], [-2.0, 2.0]),
    ("range: the largest magnitude may be the positive one", "dataRange", ["wavefront", [[-1.0, 3.0]]], [-3.0, 3.0]),
    ("range: the light from zero to its largest", "dataRange", ["intensity", ROWS_L], [0, 60.0]),
    ("range: no wavefront at all still has a scale", "dataRange", ["wavefront", [[None, None]]], [-1, 1]),
    ("range: a flat wavefront still has a scale", "dataRange", ["wavefront", [[0.0, 0.0]]], [-1, 1]),
    ("range: no light at all still has a scale", "dataRange", ["intensity", [[0.0, None]]], [0, 1]),
    # Hold
    ("hold off: the data's own range on every update", "range", ["wavefront", ROWS_W, False, [-9, 9]], [-2.0, 2.0]),
    ("hold on: the range last drawn, whatever the data", "range", ["wavefront", ROWS_W, True, [-9, 9]], [-9, 9]),
    ("hold on, a smaller range held: the data may run off the scale", "range", ["intensity", ROWS_L, True, [0, 5]], [0, 5]),
    ("hold on, nothing drawn for this view yet: the data's own, then held", "range", ["intensity", ROWS_L, True, None], [0, 60.0]),
    ("range text: the wavefront's", "rangeText", ["wavefront", [-0.41234, 0.41234], "um", False], "±0.4123 um"),
    ("range text: the light's, held", "rangeText", ["intensity", [0, 31241.7], "counts", True], "0 to 31240 counts · held"),
    # the axes: millimetres from the centre where the pitch is read, else the lenslet index
    ("axes: mm from the centre, y down the rows", "axes", [4, 3, 150], {"x": [-0.225, -0.075, 0.075, 0.225], "y": [-0.15, 0, 0.15], "units": "mm", "xTitle": "x (mm)", "yTitle": "y (mm)"}),
    ("axes: no pitch, the lenslet index", "axes", [2, 2, None], {"x": [0, 1], "y": [0, 1], "units": "", "xTitle": "lenslet column", "yTitle": "lenslet row"}),
    ("axes: a pitch of zero is no pitch", "axes", [2, 1, 0], {"x": [0, 1], "y": [0], "units": "", "xTitle": "lenslet column", "yTitle": "lenslet row"}),
    # the colour scales, from the theme's colours
    ("scale: the wavefront diverges about a neutral middle", "colourscale", ["wavefront", COLOURS], [[0, "<below>"], [0.5, "<neutral>"], [1, "<above>"]]),
    ("scale: the light runs from the neutral to one hue", "colourscale", ["intensity", COLOURS], [[0, "<neutral>"], [1, "<light>"]]),
    ("view: a map the page offers", "viewOf", ["intensity", ["wavefront", "intensity"]], "intensity"),
    ("view: one it does not offer is the spot field", "viewOf", ["intensity", ["wavefront"]], "spots"),
]  # fmt: skip


@needs_node
def test_every_row() -> None:
    got = call_all("wavefront_maps_rules.js", [(fn, args) for _, fn, args, _ in ROWS])
    for (name, _, _, want), answer in zip(ROWS, got):
        assert answer == want, name


@needs_node
def test_the_heatmap_plotly_is_given() -> None:
    """One cell per lenslet, blank where the view has no value, equal aspect, row 0 at the top, a colour bar in the units."""
    axes_mm = {"x": [-0.15, 0, 0.15], "y": [-0.075, 0.075], "units": "mm", "xTitle": "x (mm)", "yTitle": "y (mm)"}  # fmt: skip
    axes_index = {"x": [0, 1, 2], "y": [0, 1], "units": "", "xTitle": "lenslet column", "yTitle": "lenslet row"}  # fmt: skip
    assert call_all("wavefront_maps_rules.js", [("axes", [3, 2, 150]), ("axes", [3, 2, None])]) == [axes_mm, axes_index]  # fmt: skip
    shared = {"colours": COLOURS, "theme": THEME, "format": PLAIN}
    wave, light = call_all(
        "wavefront_maps_rules.js",
        [
            (
                "figure",
                [
                    shared
                    | {
                        "view": "wavefront",
                        "rows": ROWS_W,
                        "range": [-2, 2],
                        "axes": axes_mm,
                        "label": "wavefront map",
                        "units": "um",
                    }
                ],
            ),  # fmt: skip
            (
                "figure",
                [
                    shared
                    | {
                        "view": "intensity",
                        "rows": ROWS_L,
                        "range": [0, 60],
                        "axes": axes_index,
                        "label": "intensity map",
                        "units": "counts",
                    }
                ],
            ),  # fmt: skip
        ],
    )
    (w,), (i,) = wave["data"], light["data"]
    assert w["type"] == i["type"] == "heatmap"
    # one value per lenslet at its place, the blanks null and never hovered
    assert w["z"] == ROWS_W and (w["x"], w["y"]) == (axes_mm["x"], axes_mm["y"])
    assert i["z"] == [[10.0, None, 30.0], [40.0, None, 60.0]]
    assert w["hoverongaps"] is False and i["hoverongaps"] is False
    # the range is the page's (data or held), never Plotly's own
    assert (w["zmin"], w["zmax"], w["zauto"]) == (-2, 2, False)
    assert (i["zmin"], i["zmax"], i["zauto"]) == (0, 60, False)
    assert w["colorscale"][1] == [0.5, "<neutral>"] and len(i["colorscale"]) == 2
    # the colour bar: the array's label and units, in the theme's faces
    assert w["colorbar"]["title"]["text"] == "wavefront map (um)"
    assert i["colorbar"]["title"]["text"] == "intensity map (counts)"
    assert w["colorbar"]["tickfont"] == {"color": "<muted>"} and w["colorbar"]["title"]["font"] == {"color": "<title>"}  # fmt: skip
    assert w["colorbar"]["exponentformat"] == "none"
    # hover: where the cell is and its value
    assert w["hovertemplate"] == "x %{x} mm · y %{y} mm<br>%{z:.5~g} um<extra></extra>"
    assert i["hovertemplate"] == "column %{x} · row %{y}<br>%{z:.5~g} counts<extra></extra>"  # fmt: skip
    for fig in (wave, light):
        x, y = fig["layout"]["xaxis"], fig["layout"]["yaxis"]
        # row 0 at the top, as the spot field is drawn; square cells
        assert y["autorange"] == "reversed"
        assert (y["scaleanchor"], y["scaleratio"]) == ("x", 1)
        assert x["constrain"] == y["constrain"] == "domain"
        assert fig["layout"]["hovermode"] == "closest"
    # the viewer's zoom is kept across updates and views of one grid; a new grid, or new axes, start whole
    assert wave["layout"]["uirevision"] == "3×2 mm"
    assert light["layout"]["uirevision"] == "3×2 "
    assert wave["layout"]["xaxis"]["title"]["text"] == "x (mm)"
    assert light["layout"]["yaxis"]["title"]["text"] == "lenslet row"


# The real wavefront_maps.js in a VM over a fake page: the page's values, Plotly, fetch and the poll timer are
# the harness's, the rules wavefront_maps_rules.js's own.
_PAGE = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const flush = async () => { for (let i = 0; i < 8; i++) await new Promise((r) => setImmediate(r)); };
function el(props = {}) {
  const on = {};
  return Object.assign({ dataset: {}, style: {}, hidden: false, textContent: "", checked: false, attrs: {},
    setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k]; },
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev) { (on[t] || []).forEach((f) => f(ev)); },
    querySelector() { return null; }, querySelectorAll() { return []; } }, props);
}
const button = (view, map, word, units) => el({ dataset: map ? { view, map, label: `${view} map`, units } : { view }, textContent: word, attrs: { "aria-pressed": String(!map) } }); // as the template draws them
const buttons = [button("spots", null, "Spot field"), button("wavefront", "wavefront_map", "Wavefront", "um"), button("intensity", "intensity_map", "Intensity", "counts")];
const image = el(), plots = el();
const box = el({ dataset: { arraysUrl: "/api/devices/wfs1/arrays" }, querySelector: (sel) => (sel === ".panel.image" ? image : null) });
const ids = { camera: box, "map-views": el({ querySelectorAll: () => buttons }), "kit-state": el({ textContent: '{"live":"ok","stale":"degraded"}' }),
  "map-panel": el({ hidden: true }), "map-plot": el(), "map-hold": el({ checked: true }), "map-none": el({ hidden: true }), "map-state": el({ dataset: { counter: "count" } }),
  "map-title": el(), "map-none-title": el(), "map-none-text": el(), "map-range": el(), "map-grid": el(), plots };
const values = { lenslets_x: 3, lenslets_y: 2, lenslet_pitch: 150 };
const Plotly = { calls: [], react(host, data, layout) { this.calls.push({ data, layout }); } };
const listeners = { document: {}, window: {} }, events = [];
const listen = (who) => (t, f) => { (listeners[who][t] = listeners[who][t] || []).push(f); };
const emit = (who, t) => (listeners[who][t] || []).forEach((f) => f());
const answers = [], asked = [], intervals = [];
let onPage = null, word = "live";
const window = {
  GeecsWavefrontMapRules: require(process.argv[1].replace("wavefront_maps.js", "wavefront_maps_rules.js")),
  GeecsCameraRules: require(path.join(dir, "camera_rules.js")),
  GeecsDevicePage: { frame: (role) => (role in values ? { value: values[role] } : undefined), entry: () => ({}), word: () => word, on: (f) => { onPage = f; } },
  GeecsPlot: { layout: (o) => ({ theme: true, ...o }), config: () => ({}), axisFormat: () => ({ exponentformat: "none", hoverformat: ".5~g" }) },
  Plotly, addEventListener: listen("window"),
};
const document = { getElementById: (id) => ids[id] || null, hidden: false, addEventListener: listen("document"),
  documentElement: {}, dispatchEvent: (ev) => { events.push([ev.type, box.dataset.framesPaused || null]); emit("document", ev.type); } };
const fetch = async (url) => {
  asked.push(url);
  const a = answers.shift();
  if (a.wait) await a.wait;
  return { ok: a.status === 200, status: a.status, json: async () => a.body };
};
const ctx = vm.createContext({ window, document, fetch, console, Event: class { constructor(type) { this.type = type; } },
  getComputedStyle: () => ({ getPropertyValue: (name) => ` <${name}> ` }), requestAnimationFrame: (f) => f(),
  setInterval: (f, ms) => { intervals.push({ f, ms, on: true }); return intervals.length; }, clearInterval: (id) => { if (intervals[id - 1]) intervals[id - 1].on = false; },
  setTimeout, clearTimeout });
const maps = (wave, light) => ({ status: 200, body: { arrays: { wavefront_map: wave, intensity_map: light }, pvs: {} } });
const tick = async () => { intervals.filter((t) => t.on).forEach((t) => t.f()); await flush(); };
const state = () => {
  const last = Plotly.calls[Plotly.calls.length - 1], up = !ids["map-plot"].hidden && !ids["map-panel"].hidden;
  return { asked: asked.length, timers: intervals.filter((t) => t.on).map((t) => t.ms), paused: box.dataset.framesPaused || null,
    spots: !image.hidden && !plots.hidden, panel: !ids["map-panel"].hidden, plot: up, drawn: Plotly.calls.length,
    z: up && last ? last.data[0].z : null, range: up && last ? [last.data[0].zmin, last.data[0].zmax] : null,
    none: ids["map-none"].hidden ? null : [ids["map-none"].dataset.state, ids["map-none-title"].textContent, ids["map-none-text"].textContent],
    title: ids["map-title"].textContent, says: ids["map-range"].textContent, grid: ids["map-grid"].textContent, chip: ids["map-state"].textContent,
    pressed: buttons.map((b) => b.getAttribute("aria-pressed")).join(",") };
};
const W = [0.5, null, -0.25, 0, 1.5, -2], L = [10, 0, 30, 40, null, 60];
(async () => {
  const out = {};
  vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
  await flush();
  out.opened = state();                                   // the spot field: nothing asked, no timer, Hold unticked
  out.holdAtLoad = ids["map-hold"].checked;
  answers.push(maps(W, L));
  buttons[1].fire("click"); out.reading = state(); await flush();
  out.wavefront = state();
  out.layout = Plotly.calls[Plotly.calls.length - 1].layout; out.scale = Plotly.calls[Plotly.calls.length - 1].data[0].colorscale;
  buttons[2].fire("click"); await flush();
  out.intensity = state();                                // the other map of the arrays held: no new ask
  answers.push(maps(W.map((v) => v && v * 2), L.map((v) => v && v * 2)));
  await tick(); out.rescaled = state();                   // a new answer: the range follows the data
  ids["map-hold"].checked = true; ids["map-hold"].fire("change");
  answers.push(maps(W.map((v) => v && v * 3), L.map((v) => v && v * 10)));
  await tick(); out.held = state();                       // Hold: the range stays
  buttons[1].fire("click"); await flush(); out.heldOther = state(); // the wavefront's own last range is the one held
  ids["map-hold"].checked = false; ids["map-hold"].fire("change"); out.released = state();
  answers.push(maps(W.slice(0, 4), L.slice(0, 4)));
  await tick(); out.short = state();                      // the array does not fill the grid: no picture
  answers.push(maps([], []));
  await tick(); out.empty = state();
  answers.push({ status: 503, body: { detail: "the arrays could not be read: no answer from the IOC" } });
  await tick(); out.failed = state();
  answers.push(maps(W, L));
  word = "stale"; onPage();
  await tick(); out.back = state();
  document.hidden = true; emit("document", "visibilitychange");
  await tick(); out.hidden = state();                     // a hidden tab asks for nothing
  answers.push(maps(W, L));
  document.hidden = false; emit("document", "visibilitychange"); out.returning = state(); await flush();
  out.visible = state();
  let release; answers.push({ ...maps(W, L), wait: new Promise((r) => { release = r; }) });
  await tick();                                           // an ask in flight...
  buttons[0].fire("click"); out.spots = state();
  release(); await flush(); await tick(); out.after = state(); // ...answers after the spot field is back: dropped
  out.events = events;
  out.left = answers.length;
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_the_maps_are_asked_for_only_while_shown_and_never_drawn_wrong() -> None:
    page = run("wavefront_maps.js", _PAGE)
    # as the page opens: the spot field, no request, no timer, the frames not paused, Hold unticked whatever the browser restored
    assert page["opened"] == page["opened"] | {"asked": 0, "timers": [], "paused": None, "spots": True, "panel": False, "pressed": "true,false,false"}  # fmt: skip
    assert page["holdAtLoad"] is False
    # Wavefront: the frames paused and said, the spot field out of sight, one ask at once and one a second after
    reading = page["reading"]
    assert reading == reading | {"asked": 1, "timers": [1000], "paused": "1", "spots": False, "panel": True, "plot": False}  # fmt: skip
    assert reading["none"] == ["loading", "Reading the map", ""]
    wave = page["wavefront"]
    assert wave["plot"] and wave["none"] is None and wave["title"] == "Wavefront"
    assert wave["z"] == [[0.5, None, -0.25], [0, 1.5, -2]] and wave["range"] == [-2, 2]
    assert (wave["says"], wave["grid"], wave["chip"]) == ("±2 um", "3 × 2 lenslets", "analysis live")  # fmt: skip
    assert wave["pressed"] == "false,true,false"
    # drawn through the theme's template, in the theme's colours
    assert page["layout"]["theme"] is True and page["layout"]["yaxis"]["autorange"] == "reversed"  # fmt: skip
    assert page["scale"] == [[0, "<--trace-6>"], [0.5, "<--rule>"], [1, "<--trace-4>"]]
    # Intensity: the same answer's other array, so no second ask; zeros blank
    light = page["intensity"]
    assert light["asked"] == 1 and light["z"] == [[10, None, 30], [40, None, 60]]
    assert (light["range"], light["says"], light["title"]) == ([0, 60], "0 to 60 counts", "Intensity")  # fmt: skip
    assert page["rescaled"]["asked"] == 2 and page["rescaled"]["range"] == [0, 120]
    # Hold keeps the range drawn when it was ticked, per view, until unticked
    assert page["held"]["z"][1][2] == 600 and page["held"]["range"] == [0, 120]
    assert page["held"]["says"] == "0 to 120 counts · held"
    assert page["heldOther"]["z"][1][2] == -6 and page["heldOther"]["range"] == [-2, 2]
    assert page["heldOther"]["asked"] == 3
    assert page["released"]["range"] == [-6, 6] and page["released"]["says"] == "±6 um"
    # an array that does not fill the grid, an empty one and a failed read: words, and no plot left up
    assert page["short"]["none"] == ["empty", NO_MAP, "4 values for 3 × 2 lenslets"]
    assert page["empty"]["none"] == ["empty", NO_MAP, "the map is empty"]
    assert page["failed"]["none"] == ["error", "No map", "the arrays could not be read: no answer from the IOC"]  # fmt: skip
    for name in ("short", "empty", "failed"):
        assert not page[name]["plot"] and page[name]["says"] == "", name
    assert page["back"]["plot"] and page["back"]["chip"] == "analysis stale"
    # a hidden tab: the timer stopped, nothing asked; visible again: asked at once, the old answer not shown meanwhile
    assert page["hidden"]["timers"] == [] and page["hidden"]["asked"] == page["back"]["asked"]  # fmt: skip
    assert page["returning"]["none"] == ["loading", "Reading the map", ""]
    assert page["visible"]["asked"] == page["back"]["asked"] + 1 and page["visible"]["plot"]  # fmt: skip
    # the spot field again: the frames resume and are said, the timer stopped, the late answer dropped
    spots = page["spots"]
    assert spots == spots | {"timers": [], "paused": None, "spots": True, "panel": False, "pressed": "true,false,false"}  # fmt: skip
    assert page["after"]["asked"] == spots["asked"] and page["after"]["drawn"] == spots["drawn"]  # fmt: skip
    # every change of view said once, with the box already marked: what camera.js and the relay's lease wait on
    assert page["events"] == [["geecs:frames", "1"], ["geecs:frames", "1"], ["geecs:frames", "1"], ["geecs:frames", None]]  # fmt: skip
    assert page["left"] == 0
