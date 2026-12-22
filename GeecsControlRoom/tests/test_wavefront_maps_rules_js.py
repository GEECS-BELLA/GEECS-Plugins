"""wavefront_maps_rules.js under node, each row one rule of a wavefront sensor's map views; then the real wavefront_maps.js over a fake page (skipped without node)."""

from __future__ import annotations

from typing import Any

from geecs_web_theme import static_dir

from geecs_control_room.images import CA_TIMEOUT_S
from tests._node import call_all, needs_node, run

NO_FRAME = "No map: the sensor has no analysed frame"
NO_MAP = "No map"
# two rows of three lenslets, row 0 first: the wavefront with one lenslet unfitted, the light with one unlit
WAVE = [0.5, None, -0.25, 0.0, 1.5, -2.0]
LIGHT = [10.0, 0.0, 30.0, 40.0, None, 60.0]
ROWS_W = [[0.5, None, -0.25], [0.0, 1.5, -2.0]]
ROWS_L = [[10.0, 0.0, 30.0], [40.0, None, 60.0]]
NO_FIT = [[None, None, None], [None, None, None]]
DARK = [[0.0, 0.0, 0.0], [0.0, None, 0.0]]
# the theme's two scales (plot.js's colourscale; GeecsWebTheme/tests/test_plot_js.py)
DIVERGING = [[0, "<below>"], [0.5, "<neutral>"], [1, "<above>"]]
SEQUENTIAL = [[0, "<neutral>"], [1, "<light>"]]
THEME = {"xaxis": {"tickfont": {"color": "<muted>"}, "title": {"font": {"color": "<title>"}}, "tickcolor": "<rule>"}}  # fmt: skip
PLAIN = {"exponentformat": "none", "hoverformat": ".5~g"}
READ = {"nx": 3, "ny": 2, "pitch": 150}
LAST = {"nx": 3, "ny": 2, "pitch": 150, "at": 1000, "fresh": True, "held": False}


def refused(why: str, title: str = NO_MAP) -> dict[str, Any]:
    """A reshape's refusal as the rule answers it: the pane's title and what the page saw."""
    return {"ok": False, "title": title, "why": why}


ROWS: list[tuple[str, str, list[Any], Any]] = [
    # the grid to reshape by: the page's own counts, or for a moment the ones it last read
    ("grid: the counts the page reads", "gridNow", [READ, None, 5000, 7000, 6], READ | {"at": 5000, "fresh": True, "held": False}),
    ("grid: read again, the last one is not consulted", "gridNow", [{"nx": 2, "ny": 2, "pitch": None}, LAST, 5000, 7000, 4], {"nx": 2, "ny": 2, "pitch": None, "at": 5000, "fresh": True, "held": False}),
    ("grid: unread for a moment (the module silent), the last one held", "gridNow", [{}, LAST, 8000, 7000, 6], LAST | {"fresh": False, "held": True}),
    ("grid: unread past the hold, nothing known", "gridNow", [{}, LAST, 8001, 7000, 6], {"at": 8001, "fresh": False, "held": False}),
    ("grid: unread and the array no longer that size, never held", "gridNow", [{}, LAST, 2000, 7000, 4], {"at": 2000, "fresh": False, "held": False}),
    ("grid: never read", "gridNow", [{"nx": None, "ny": None}, None, 0, 7000, 6], {"at": 0, "fresh": False, "held": False}),
    # the reshape: row-major, row 0 first, ny rows of nx; element k at row k // nx, column k % nx
    ("reshape: ny rows of nx, row 0 first", "reshape", [WAVE, 3, 2], {"ok": True, "nx": 3, "ny": 2, "rows": ROWS_W}),
    ("reshape: the same values on another grid", "reshape", [WAVE, 2, 3], {"ok": True, "nx": 2, "ny": 3, "rows": [[0.5, None], [-0.25, 0.0], [1.5, -2.0]]}),
    # its refusals: never a picture of an array that does not fill the grid. Only the empty array is the sensor's
    # "no analysed frame"; every other cause is a plain "No map" over what the page saw
    ("reshape: a frame with no analysis is empty", "reshape", [[], 0, 0], refused("the map is empty", NO_FRAME)),
    ("reshape: empty, whatever the grid says", "reshape", [[], 3, 2], refused("the map is empty", NO_FRAME)),
    ("reshape: too few values", "reshape", [WAVE[:5], 3, 2], refused("5 values for 3 × 2 lenslets")),
    ("reshape: too many values (a region change between the reads)", "reshape", [WAVE, 2, 2], refused("6 values for 2 × 2 lenslets")),
    ("reshape: one value where CA delivers an empty array as one", "reshape", [[0.0], 0, 0], refused("the sensor reports 0 × 0 lenslets")),
    ("reshape: the grid not read (the page's cause, not the sensor's)", "reshape", [WAVE, None, 2], refused("the lenslet counts are not read")),
    ("reshape: a grid that is no count", "reshape", [WAVE, 2.5, 2], refused("the sensor reports 2.5 × 2 lenslets")),
    ("reshape: the answer without the role", "reshape", [None, 3, 2], refused("the arrays hold no such map")),
    # what a view leaves blank
    ("blank: a wavefront value that is no number; zero is a value", "blanked", ["wavefront", ROWS_W], ROWS_W),
    ("blank: a lenslet with no light, or none read", "blanked", ["intensity", ROWS_L], [[10.0, None, 30.0], [40.0, None, 60.0]]),
    ("blank: light below zero is no spot either", "blanked", ["intensity", [[-1.0, 2.0]]], [[None, 2.0]]),
    # the frame with a value in no cell: said, never drawn
    ("blank frame: a wavefront with no fit", "blank", ["wavefront", NO_FIT], True),
    ("blank frame: one fitted lenslet is a map", "blank", ["wavefront", [[None, 0.0], [None, None]]], False),
    ("blank frame: no light in any lenslet", "blank", ["intensity", DARK], True),
    ("blank frame: one lit lenslet is a map", "blank", ["intensity", [[0.0, 3.0]]], False),
    ("blank frame: that light is still a wavefront (zeros are values)", "blank", ["wavefront", DARK], False),
    ("blank words: the wavefront's, with the grid", "blankWords", ["wavefront", 47, 35], {"title": "No wavefront on this frame", "detail": "no fit: none of 47 × 35 lenslets has a value"}),
    ("blank words: the light's, with the grid", "blankWords", ["intensity", 47, 35], {"title": "No light on this frame", "detail": "no spot in any of 47 × 35 lenslets"}),
    # the two range rules
    ("range: the wavefront symmetric about zero, out to its largest magnitude", "dataRange", ["wavefront", ROWS_W], [-2.0, 2.0]),
    ("range: the largest magnitude may be the positive one", "dataRange", ["wavefront", [[-1.0, 3.0]]], [-3.0, 3.0]),
    ("range: the light from zero to its largest", "dataRange", ["intensity", ROWS_L], [0, 60.0]),
    ("range: a flat wavefront still has a scale", "dataRange", ["wavefront", [[0.0, 0.0]]], [-1, 1]),
    # Hold
    ("hold off: the data's own range on every update", "range", ["wavefront", ROWS_W, False, [-9, 9]], [-2.0, 2.0]),
    ("hold on: the range last drawn, whatever the data", "range", ["wavefront", ROWS_W, True, [-9, 9]], [-9, 9]),
    ("hold on, a smaller range held: the data may run off the scale", "range", ["intensity", ROWS_L, True, [0, 5]], [0, 5]),
    ("hold on, nothing drawn for this view yet: the data's own, then held", "range", ["intensity", ROWS_L, True, None], [0, 60.0]),
    ("range text: the wavefront's", "rangeText", ["wavefront", [-0.41234, 0.41234], "um", False], "±0.4123 um"),
    ("range text: the light's, held", "rangeText", ["intensity", [0, 31241.7], "counts", True], "0 to 31240 counts · held"),
    # the axes: millimetres from the centre where the pitch is read, else the lenslet index
    ("axes: mm from the centre, y down the rows", "axes", [4, 3, 150], {"x": [-0.225, -0.075, 0.075, 0.225], "y": [-0.15, 0, 0.15], "step": 0.15, "units": "mm", "xTitle": "x (mm)", "yTitle": "y (mm)"}),
    ("axes: no pitch, the lenslet index", "axes", [2, 2, None], {"x": [0, 1], "y": [0, 1], "step": 1, "units": "", "xTitle": "lenslet column", "yTitle": "lenslet row"}),
    ("axes: a pitch of zero is no pitch", "axes", [2, 1, 0], {"x": [0, 1], "y": [0], "step": 1, "units": "", "xTitle": "lenslet column", "yTitle": "lenslet row"}),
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
    """One cell per lenslet, blank where the view has no value, equal aspect, row 0 at the top by the axes' own ranges, a colour bar in the units."""
    axes_mm = {"x": [-0.15, 0, 0.15], "y": [-0.075, 0.075], "step": 0.15, "units": "mm", "xTitle": "x (mm)", "yTitle": "y (mm)"}  # fmt: skip
    axes_index = {"x": [0, 1, 2], "y": [0, 1], "step": 1, "units": "", "xTitle": "lenslet column", "yTitle": "lenslet row"}  # fmt: skip
    column = {"x": [0], "y": [-0.15, 0, 0.15], "step": 0.15, "units": "mm", "xTitle": "x (mm)", "yTitle": "y (mm)"}  # fmt: skip
    single = {"x": [0], "y": [0], "step": 1, "units": "", "xTitle": "lenslet column", "yTitle": "lenslet row"}  # fmt: skip
    assert call_all("wavefront_maps_rules.js", [("axes", [3, 2, 150]), ("axes", [3, 2, None]), ("axes", [1, 3, 150]), ("axes", [1, 1, None])]) == [axes_mm, axes_index, column, single]  # fmt: skip
    shared = {"scale": DIVERGING, "theme": THEME, "format": PLAIN}
    light_scale = {"scale": SEQUENTIAL}
    wave, light, narrow, lone = call_all(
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
                    | light_scale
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
            (
                "figure",
                [
                    shared
                    | {
                        "view": "wavefront",
                        "rows": [[1.0], [2.0], [3.0]],
                        "range": [-3, 3],
                        "axes": column,
                        "label": "wavefront map",
                        "units": "um",
                    }
                ],
            ),  # fmt: skip
            (
                "figure",
                [
                    shared
                    | light_scale
                    | {
                        "view": "intensity",
                        "rows": [[5.0]],
                        "range": [0, 5],
                        "axes": single,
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
    assert w["colorscale"] == DIVERGING and i["colorscale"] == SEQUENTIAL
    # the colour bar: the array's label and units, in the theme's faces
    assert w["colorbar"]["title"]["text"] == "wavefront map (um)"
    assert i["colorbar"]["title"]["text"] == "intensity map (counts)"
    assert w["colorbar"]["tickfont"] == {"color": "<muted>"} and w["colorbar"]["title"]["font"] == {"color": "<title>"}  # fmt: skip
    assert w["colorbar"]["exponentformat"] == "none"
    # hover: where the cell is and its value
    assert w["hovertemplate"] == "x %{x} mm · y %{y} mm<br>%{z:.5~g} um<extra></extra>"
    assert i["hovertemplate"] == "column %{x} · row %{y}<br>%{z:.5~g} counts<extra></extra>"  # fmt: skip
    for fig in (wave, light, narrow, lone):
        x, y = fig["layout"]["xaxis"], fig["layout"]["yaxis"]
        # the axes carry their own ranges, never Plotly's autorange (which keeps the direction the axis had
        # last, so one draw of nothing turned every later map upside down): x ascending, y DESCENDING, so row 0
        # is at the top as the spot field is drawn
        assert x["autorange"] is False and y["autorange"] is False
        assert x["range"][0] < x["range"][1] and y["range"][0] > y["range"][1]
        # square cells
        assert (y["scaleanchor"], y["scaleratio"]) == ("x", 1)
        assert x["constrain"] == y["constrain"] == "domain"
        assert fig["layout"]["hovermode"] == "closest"
    # each range runs from the first cell's outer edge to the last's
    assert wave["layout"]["xaxis"]["range"] == [-0.225, 0.225]
    assert wave["layout"]["yaxis"]["range"] == [0.15, -0.15]
    assert light["layout"]["xaxis"]["range"] == [-0.5, 2.5]
    assert light["layout"]["yaxis"]["range"] == [1.5, -0.5]
    # the viewer's zoom is kept across updates and views of one grid; a new grid, pitch or axes start whole
    assert wave["layout"]["uirevision"] == "3×2 0.15 mm"
    assert light["layout"]["uirevision"] == "3×2 1 "
    assert wave["layout"]["xaxis"]["title"]["text"] == "x (mm)"
    assert light["layout"]["yaxis"]["title"]["text"] == "lenslet row"
    # a grid one lenslet across: that cell's centre and width, never a lone coordinate (drawn a whole unit wide)
    (n,), (one,) = narrow["data"], lone["data"]
    assert (
        "x" not in n and (n["x0"], n["dx"]) == (0, 0.15) and n["y"] == [-0.15, 0, 0.15]
    )
    assert narrow["layout"]["xaxis"]["range"] == [-0.075, 0.075]
    assert narrow["layout"]["yaxis"]["range"] == [0.225, -0.225]
    assert (one["x0"], one["dx"], one["y0"], one["dy"]) == (0, 1, 0, 1) and "x" not in one and "y" not in one  # fmt: skip
    assert lone["layout"]["yaxis"]["range"] == [0.5, -0.5]


# The real wavefront_maps.js in a VM over a fake page: the page's values, Plotly, fetch, the clock, the poll timer
# and the request's deadline are the harness's, the rules wavefront_maps_rules.js's own.
_PAGE = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]), theme = require(path.join(fs.readFileSync(0, "utf8").trim(), "plot.js")); // the theme's static folder, on stdin
const flush = async () => { for (let i = 0; i < 8; i++) await new Promise((r) => setImmediate(r)); };
// the request's deadline (camera_rules.js's `within`) is the harness's to fire: each one armed, and for how long
const deadlines = [];
global.setTimeout = (f, ms) => { deadlines.push({ f, ms }); return deadlines.length; };
global.clearTimeout = () => {};
function el(props = {}) {
  const on = {};
  return Object.assign({ dataset: {}, style: {}, hidden: false, textContent: "", checked: false, attrs: {},
    setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k]; },
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev) { (on[t] || []).forEach((f) => f(ev)); },
    querySelector() { return null; }, querySelectorAll() { return []; } }, props);
}
const button = (view, map, word, units) => el({ dataset: map ? { view, map, label: `${view} map`, units } : { view }, textContent: word, attrs: { "aria-pressed": String(!map) } }); // as the template draws them
const buttons = [button("spots", null, "Spot field"), button("wavefront", "wavefront_map", "Wavefront", "um"), button("intensity", "intensity_map", "Intensity", "counts")];
const image = el(), host = el({ clientWidth: 800, clientHeight: 600 });
const box = el({ dataset: { arraysUrl: "/api/devices/wfs1/arrays" }, querySelector: (sel) => (sel === ".panel.image" ? image : null) });
const ids = { camera: box, "map-views": el({ querySelectorAll: () => buttons }), "kit-state": el({ textContent: '{"live":"ok","stale":"degraded"}' }),
  "map-panel": el({ hidden: true }), "map-plot": host, "map-hold": el({ checked: true }), "map-none": el({ hidden: true }), "map-state": el({ dataset: { counter: "count" } }),
  "map-title": el(), "map-none-title": el(), "map-none-text": el(), "map-range": el(), "map-grid": el() }; // no #plots: a wavefront sensor's page has no lineouts section
const values = { lenslets_x: 3, lenslets_y: 2, lenslet_pitch: 150 };
const resized = [], observers = [];
const Plotly = { calls: [], fresh: [], react(h, data, layout) { h._fullLayout = { width: h.clientWidth, height: h.clientHeight }; this.calls.push({ data, layout }); },
  newPlot(h, data, layout) { this.fresh.push(layout.uirevision); this.react(h, data, layout); },
  Plots: { resize: (h) => { resized.push([h.clientWidth, h.clientHeight]); h._fullLayout = { width: h.clientWidth, height: h.clientHeight }; return Promise.resolve(); } } };
const listeners = { document: {}, window: {} }, events = [];
const listen = (who) => (t, f) => { (listeners[who][t] = listeners[who][t] || []).push(f); };
const emit = (who, t) => (listeners[who][t] || []).forEach((f) => f());
const answers = [], asked = [], intervals = [];
let onPage = null, word = "live", clock = 1000;
const window = {
  GeecsWavefrontMapRules: require(process.argv[1].replace("wavefront_maps.js", "wavefront_maps_rules.js")),
  GeecsCameraRules: require(path.join(dir, "camera_rules.js")),
  GeecsDevicePage: { frame: (role) => (role in values ? { value: values[role] } : undefined), entry: () => ({}), word: () => word, on: (f) => { onPage = f; } },
  GeecsPlot: { layout: (o) => ({ theme: true, ...o }), config: () => ({}), axisFormat: () => ({ exponentformat: "none", hoverformat: ".5~g" }),
    colourscale: theme.colourscale, mapColours: () => theme.mapTokens((name) => ` <${name}> `) },
  Plotly, addEventListener: listen("window"), ResizeObserver: class { constructor(f) { observers.push(f); } observe() {} },
};
const document = { getElementById: (id) => ids[id] || null, hidden: false, addEventListener: listen("document"),
  documentElement: {}, dispatchEvent: (ev) => { events.push([ev.type, box.dataset.framesPaused || null]); emit("document", ev.type); } };
const fetch = async (url) => {
  asked.push(url);
  const a = answers.shift();
  if (a.wait) await a.wait;
  return { ok: a.status === 200, status: a.status, json: async () => a.body };
};
const ctx = vm.createContext({ window, document, fetch, console, Event: class { constructor(type) { this.type = type; } }, performance: { now: () => clock },
  getComputedStyle: () => ({ getPropertyValue: (name) => ` <${name}> ` }), requestAnimationFrame: (f) => f(),
  setInterval: (f, ms) => { intervals.push({ f, ms, on: true }); return intervals.length; }, clearInterval: (id) => { if (intervals[id - 1]) intervals[id - 1].on = false; } });
const maps = (wave, light) => ({ status: 200, body: { arrays: { wavefront_map: wave, intensity_map: light }, pvs: {} } });
const tick = async () => { clock += 1000; intervals.filter((t) => t.on).forEach((t) => t.f()); await flush(); };
const state = () => {
  const last = Plotly.calls[Plotly.calls.length - 1], up = !host.hidden && !ids["map-panel"].hidden;
  return { asked: asked.length, timers: intervals.filter((t) => t.on).map((t) => t.ms), paused: box.dataset.framesPaused || null,
    spots: !image.hidden, panel: !ids["map-panel"].hidden, plot: up, drawn: Plotly.calls.length,
    z: up && last ? last.data[0].z : null, range: up && last ? [last.data[0].zmin, last.data[0].zmax] : null,
    none: ids["map-none"].hidden ? null : [ids["map-none"].dataset.state, ids["map-none-title"].textContent, ids["map-none-text"].textContent],
    title: ids["map-title"].textContent, says: ids["map-range"].textContent, grid: ids["map-grid"].textContent, chip: ids["map-state"].textContent,
    pressed: buttons.map((b) => b.getAttribute("aria-pressed")).join(",") };
};
const click = async (i) => { buttons[i].fire("click"); await flush(); };
const hold = (on) => { ids["map-hold"].checked = on; ids["map-hold"].fire("change"); };
const W = [0.5, null, -0.25, 0, 1.5, -2], L = [10, 0, 30, 40, null, 60], NONE = [null, null, null, null, null, null], DARK = [0, 0, 0, 0, null, 0];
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
  await click(2);
  out.intensity = state();                                // the other map of the arrays held: no new ask
  answers.push(maps(W.map((v) => v && v * 2), L.map((v) => v && v * 2)));
  await tick(); out.rescaled = state();                   // a new answer: the range follows the data
  hold(true);
  answers.push(maps(W.map((v) => v && v * 3), L.map((v) => v && v * 10)));
  await tick(); out.held = state();                       // Hold: the range stays
  await click(1); out.heldOther = state();                // the wavefront's own last range is the one held
  // ---- a frame that fills the grid with no value in any cell: said in the operator's words, never drawn
  answers.push(maps(NONE, L));
  await tick(); out.noFit = state();                      // the fit failed: no wavefront, Hold still ticked
  await click(2); out.noFitLight = state();               // the same frame's light is a map
  await click(1); out.noFitAgain = state();               // and back: the words again, whatever the views did
  answers.push(maps(W.map((v) => v && v * 5), L));
  await tick(); out.afterNoFit = state();                 // the next fitted frame is drawn, in the range held before
  out.afterNoFitLayout = Plotly.calls[Plotly.calls.length - 1].layout;
  hold(false); out.released = state();
  await click(2);
  answers.push(maps(W, DARK));
  await tick(); out.dark = state();                       // no light in any lenslet
  answers.push(maps(W, L));
  await tick(); out.afterDark = state();
  await click(1);
  // ---- an array that does not fill the grid, an empty one, a refused read
  answers.push(maps(W.slice(0, 4), L.slice(0, 4)));
  await tick(); out.short = state();
  answers.push(maps([], []));
  await tick(); out.empty = state();
  answers.push({ status: 503, body: { detail: "the arrays could not be read: no answer from the IOC" } });
  await tick(); out.failed = state();
  answers.push(maps(W, L));
  word = "stale"; onPage();
  await tick(); out.back = state();
  // ---- the page's own values unread for a moment (the module's device route missed a poll): the grid last read holds
  delete values.lenslets_x; delete values.lenslets_y; delete values.lenslet_pitch;
  answers.push(maps(W, L));
  await tick(); out.unread = state();                     // 1 s on: the map stays, and says by which counts
  answers.push(maps(W.slice(0, 4), L.slice(0, 4)));
  await tick(); out.unreadOtherSize = state();            // the array no longer that size: never drawn by old counts
  clock += 5001;                                          // past the hold
  answers.push(maps(W, L));
  await tick(); out.unreadLong = state();
  Object.assign(values, { lenslets_x: 3, lenslets_y: 2, lenslet_pitch: 150 });
  answers.push(maps(W, L));
  await tick(); out.readAgain = state();
  // ---- another region: a new plot, with the new grid's own ranges; an update of one grid is never a new plot
  out.freshSoFar = Plotly.fresh.slice();
  Object.assign(values, { lenslets_x: 2, lenslets_y: 2 });
  answers.push(maps(W.slice(0, 4), L.slice(0, 4)));
  await tick(); out.region = state(); out.regionLayout = Plotly.calls[Plotly.calls.length - 1].layout;
  Object.assign(values, { lenslets_x: 3, lenslets_y: 2 });
  answers.push(maps(W, L));
  await tick(); out.regionBack = state(); out.fresh = Plotly.fresh.slice();
  // ---- the request's deadline against the route's own wait on the IOC
  let release; answers.push({ status: 503, body: { detail: "the arrays could not be read: no answer from the IOC" }, wait: new Promise((r) => { release = r; }) });
  await tick(); out.deadlineMs = deadlines[deadlines.length - 1].ms;
  release(); await flush(); out.slow503 = state();        // the route's 503, late: its own words
  answers.push({ ...maps(W, L), wait: new Promise(() => {}) });
  await tick(); deadlines[deadlines.length - 1].f(); await flush();
  out.timedOut = state();                                 // no answer at all inside the deadline
  answers.push(maps(W, L));
  await tick(); out.answered = state();
  // ---- the host's size is the plot's: a window resized, or the density changed, while the map was out of sight
  const observe = () => observers.forEach((f) => f());
  observe(); out.resizedSame = resized.length;            // the size the plot has: nothing to do
  host.clientWidth = 500; observe(); out.resizedNarrow = resized.slice();
  host.clientWidth = 0; observe();                        // out of sight (no layout): not measured
  host.clientWidth = 640; host.hidden = true; observe(); host.hidden = false;
  out.resizedHidden = resized.length;
  observe(); out.resizedBack = resized.slice();           // in sight again at another size: measured
  // ---- the tab, the spot field, a late answer
  document.hidden = true; emit("document", "visibilitychange");
  await tick(); out.hidden = state();                     // a hidden tab asks for nothing
  answers.push(maps(W, L));
  document.hidden = false; emit("document", "visibilitychange"); out.returning = state(); await flush();
  out.visible = state();
  answers.push({ ...maps(W, L), wait: new Promise((r) => { release = r; }) });
  await tick();                                           // an ask in flight...
  buttons[0].fire("click"); out.spots = state();
  release(); await flush(); await tick(); out.after = state(); // ...answers after the spot field is back: dropped
  out.events = events;
  out.left = answers.length;
  // what Plotly was ever given: never a frame with no value, always the axes' own ranges with row 0 on top
  out.everBlank = Plotly.calls.some((c) => !c.data[0].z.flat().some((v) => v !== null));
  out.everAuto = Plotly.calls.some((c) => c.layout.yaxis.autorange !== false || c.layout.xaxis.autorange !== false || !(c.layout.yaxis.range[0] > c.layout.yaxis.range[1]));
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_the_maps_are_asked_for_only_while_shown_and_never_drawn_wrong() -> None:
    page = run("wavefront_maps.js", _PAGE, str(static_dir()))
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
    # drawn through the theme's template, in the theme's colours, row 0 at the top by the axis's own range
    assert page["layout"]["theme"] is True
    assert page["layout"]["yaxis"]["autorange"] is False and page["layout"]["yaxis"]["range"] == [0.15, -0.15]  # fmt: skip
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
    _the_blank_frames(page)
    _the_refusals_and_the_grid_held(page)
    # the page waits longer than the route waits on the IOC, so a silent IOC is the route's 503 with its words
    assert page["deadlineMs"] > CA_TIMEOUT_S * 1000
    assert page["slow503"]["none"] == ["error", NO_MAP, "the arrays could not be read: no answer from the IOC"]  # fmt: skip
    assert page["timedOut"]["none"] == ["error", NO_MAP, "the Control Room did not answer in time"]  # fmt: skip
    assert page["answered"]["plot"]
    # the plot is told when the host's size is no longer its own, and only while it is in sight
    assert page["resizedSame"] == 0 and page["resizedNarrow"] == [[500, 600]]
    assert page["resizedHidden"] == 1 and page["resizedBack"] == [
        [500, 600],
        [640, 600],
    ]
    # a hidden tab: the timer stopped, nothing asked; visible again: asked at once, the old answer not shown meanwhile
    assert page["hidden"]["timers"] == [] and page["hidden"]["asked"] == page["answered"]["asked"]  # fmt: skip
    assert page["returning"]["none"] == ["loading", "Reading the map", ""]
    assert page["visible"]["asked"] == page["answered"]["asked"] + 1 and page["visible"]["plot"]  # fmt: skip
    # the spot field again: the frames resume and are said, the timer stopped, the late answer dropped
    spots = page["spots"]
    assert spots == spots | {"timers": [], "paused": None, "spots": True, "panel": False, "pressed": "true,false,false"}  # fmt: skip
    assert page["after"]["asked"] == spots["asked"] and page["after"]["drawn"] == spots["drawn"]  # fmt: skip
    # every change of view said once, with the box already marked: what the frame sources wait on
    assert [paused for _, paused in page["events"]] == ["1"] * (len(page["events"]) - 1) + [None]  # fmt: skip
    assert {kind for kind, _ in page["events"]} == {"geecs:frames"} and len(page["events"]) == 8  # fmt: skip
    assert page["left"] == 0


def _the_blank_frames(page: dict[str, Any]) -> None:
    """A frame that fills the grid with a value in no cell is the pane's words, never a plot; the next frame draws upright."""
    # a grid-sized wavefront with no fit: a normal state (the laser off), not an error
    no_fit = ["empty", "No wavefront on this frame", "no fit: none of 3 × 2 lenslets has a value"]  # fmt: skip
    assert page["noFit"]["none"] == no_fit and not page["noFit"]["plot"] and page["noFit"]["says"] == ""  # fmt: skip
    # the same frame's light is drawn; back on Wavefront the words again (a view switch draws nothing blank)
    assert page["noFitLight"]["plot"] and page["noFitLight"]["z"] == [[10, None, 30], [40, None, 60]]  # fmt: skip
    assert page["noFitAgain"]["none"] == no_fit and not page["noFitAgain"]["plot"]
    # the next fitted frame is drawn with row 0 on top, in the range Hold kept across the blank frame
    after = page["afterNoFit"]
    assert after["plot"] and after["none"] is None and after["z"][1][2] == -10
    assert after["range"] == [-2, 2] and after["says"] == "±2 um · held"
    assert page["afterNoFitLayout"]["yaxis"]["autorange"] is False and page["afterNoFitLayout"]["yaxis"]["range"] == [0.15, -0.15]  # fmt: skip
    assert (
        page["released"]["range"] == [-10, 10] and page["released"]["says"] == "±10 um"
    )
    # no light in any lenslet: its own words; the next lit frame is drawn
    dark = ["empty", "No light on this frame", "no spot in any of 3 × 2 lenslets"]
    assert page["dark"]["none"] == dark and not page["dark"]["plot"]
    assert page["afterDark"]["plot"] and page["afterDark"]["z"] == [[10, None, 30], [40, None, 60]]  # fmt: skip
    # nothing with no value ever reached Plotly, and every layout carried its own descending y range
    assert page["everBlank"] is False and page["everAuto"] is False


def _the_refusals_and_the_grid_held(page: dict[str, Any]) -> None:
    """The titles say whose cause it is; the page's own values unread for a moment do not take the map down."""
    # an array that does not fill the grid, an empty one and a failed read: words, and no plot left up. Only the
    # empty array is the sensor's "no analysed frame"
    assert page["short"]["none"] == ["empty", NO_MAP, "4 values for 3 × 2 lenslets"]
    assert page["empty"]["none"] == ["empty", NO_FRAME, "the map is empty"]
    assert page["failed"]["none"] == ["error", NO_MAP, "the arrays could not be read: no answer from the IOC"]  # fmt: skip
    for name in ("short", "empty", "failed"):
        assert not page[name]["plot"] and page[name]["says"] == "", name
    assert page["back"]["plot"] and page["back"]["chip"] == "analysis stale"
    # unread for a moment: the map stays on the grid last read, and says so; never on an array of another size;
    # past the hold, the page's cause in plain words, not the sensor's
    assert page["unread"]["plot"] and page["unread"]["grid"] == "3 × 2 lenslets · as last read"  # fmt: skip
    assert page["unreadOtherSize"]["none"] == ["empty", NO_MAP, "the lenslet counts are not read"]  # fmt: skip
    assert page["unreadLong"]["none"] == ["empty", NO_MAP, "the lenslet counts are not read"]  # fmt: skip
    assert not page["unreadLong"]["plot"]
    assert page["readAgain"]["plot"] and page["readAgain"]["grid"] == "3 × 2 lenslets"
    # one grid is one plot, updated in place through every frame, view, blank frame and refusal above; another
    # region (or pitch) is a new plot, so nothing Plotly kept of the last grid's axes reaches it
    assert page["freshSoFar"] == ["3×2 0.15 mm"]
    assert page["region"]["plot"] and page["region"]["grid"] == "2 × 2 lenslets"
    assert page["regionLayout"]["xaxis"]["range"] == [-0.15, 0.15] and page["regionLayout"]["yaxis"]["range"] == [0.15, -0.15]  # fmt: skip
    assert page["regionBack"]["plot"] and page["fresh"] == ["3×2 0.15 mm", "2×2 0.15 mm", "3×2 0.15 mm"]  # fmt: skip
