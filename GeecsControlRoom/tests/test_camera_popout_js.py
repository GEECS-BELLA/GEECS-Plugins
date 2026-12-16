"""The camera pop-out's zoom through a window resize: the real ``camera.js`` under node, over a fake page.

In the pop-out the image box is the window's, so 1:1 and Fit window hold their
zoom with the image centred as the window changes size (Fit window's own
resize, or the window's corner); a pan or a wheel zoom gives the view back to
the operator, and a resize then leaves the image where it was put. With the
controls hidden (image-only) nothing on the image writes.
"""

from __future__ import annotations

from typing import Any

from tests._node import needs_node, run

# A pop-out page (`popout` on <body>) with an 800 × 600 frame from a stand-in relay client. The viewport's size is
# the harness's: `size(w, h)` changes it and tells camera.js's resize observers, as a browser does when the
# window grows; `window.resizeBy` (Fit window) does the same. Each step records the view the viewer last drew.
# `served` is the device's roles and values, each writable; `writes` every list the page sent.
_PAGE = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const anything = () => new Proxy(function () {}, { get: (t, k) => (k === "data" ? new Uint8ClampedArray(4) : k === Symbol.toPrimitive ? () => 0 : anything()), apply: () => anything() });
let vw = 400, vh = 300;
function el(props = {}) {
  const on = {};
  return Object.assign({ dataset: {}, style: {}, hidden: false, textContent: "", value: "0", checked: false, width: 0, height: 0,
    get clientWidth() { return vw; }, get clientHeight() { return vh; },
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false }, closest: () => el(), querySelector: () => null, querySelectorAll: () => [],
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t, ev = {}) { (on[t] || []).forEach((f) => f(ev)); },
    getContext: () => anything(), getBoundingClientRect: () => ({ left: 0, top: 0, width: vw, height: vh }), setPointerCapture() {} }, props);
}
const ids = { viewport: el(), camera: el({ dataset: { relayUrl: "https://relay.test/frame/cam1", relaySource: "cam1" } }) };
const observers = [];
const size = (w, h) => { vw = w; vh = h; observers.forEach((f) => f()); };
let drawn = null, clock = 0;
const served = { transform: "None" }, writes = [], classes = new Set(["popout"]), timers = [];
const page = { console, performance: { now: () => clock }, localStorage: { getItem: () => null, setItem() {} }, devicePixelRatio: 1,
  screen: { availWidth: 4000, availHeight: 4000 }, outerWidth: 500, outerHeight: 400, resizeBy: (dx, dy) => size(vw + dx, vh + dy),
  document: { hidden: false, fullscreenElement: null, body: el({ classList: { add() {}, remove() {}, toggle: (c, on) => (on ? classes.add(c) : classes.delete(c)), contains: (c) => classes.has(c) } }),
    getElementById: (id) => ids[id] || (ids[id] = el()), createElement: () => el(), querySelector: () => null,
    querySelectorAll: (q) => (q.includes("data-crosshair") ? [el({ dataset: { crosshair: "1" } })] : []), addEventListener() {} },
  addEventListener() {}, ResizeObserver: class { constructor(f) { this.f = f; } observe() { observers.push(this.f); } },
  getComputedStyle: () => ({ getPropertyValue: () => "", maxHeight: "600px" }),
  requestAnimationFrame() {}, setInterval() {}, setTimeout: (f) => timers.push(f), clearTimeout: (id) => { delete timers[id - 1]; },
  GeecsCameraRules: require(path.join(dir, "camera_rules.js")), GeecsScreenRules: {},
  GeecsFrameViewer: { ...globalThis.GeecsFrameViewer, create: () => ({ draw: (view) => { drawn = { ...view }; }, setFrame() {} }) },
  GeecsDevicePage: { name: "cam1", frame: (r) => (r in served ? { value: served[r] } : undefined), meta: () => ({}), entry: (r) => (r in served ? { writable: true } : undefined), view: () => ({ ok: true, roles: {} }), word: () => "unknown", on() {} },
  GeecsDeviceWrites: { make: () => ({ write: async (pairs) => { writes.push(pairs); return true; }, busy: () => false, hazardsOf: () => [] }) } };
let deliver = null;
page.GeecsFrameRelayClient = { deviceView: (box, who, form, onFrame) => { deliver = onFrame; return () => {}; } };
page.window = page;
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), vm.createContext(page));
deliver({ tag: 1, width: 800, height: 600, data: new Uint16Array(800 * 600), full: 4095, step: 1 });
const click = (id) => ids[id].fire("click");
const press = (x, y) => ids.viewport.fire("pointerdown", { button: 0, clientX: x, clientY: y, pointerId: 1 });
const move = (x, y) => ids.viewport.fire("pointermove", { clientX: x, clientY: y });
const release = (x, y) => ids.viewport.fire("pointerup", { type: "pointerup", clientX: x, clientY: y });
const at = () => ({ scale: +drawn.scale.toFixed(4), ox: +drawn.ox.toFixed(2), oy: +drawn.oy.toFixed(2) });
const out = {};
"""

_RESIZES = r"""
out.fitted = at();
click("fit-window"); size(900, 700); out.untouched = at(); // Fit window from an untouched view: still fitted, so it follows the window
size(400, 300);
click("zoom-one"); out.one = at();                       // 100 % in a 400 × 300 box: centred, overhanging every side
click("fit-window"); out.fitWindow = at(); out.fitBox = [vw, vh]; // the window grows to hold it: centred in the new box
size(1000, 800); out.corner = at();                      // the window's corner, larger still: centred again
ids.viewport.fire("pointerdown", { button: 0, clientX: 0, clientY: 0, pointerId: 1 });
ids.viewport.fire("pointermove", { clientX: 30, clientY: 20 }); ids.viewport.fire("pointerup", { type: "pointerup", clientX: 30, clientY: 20 });
out.panned = at();
size(1100, 900); out.afterPan = at();                    // panned: a resize leaves the image where it was put
click("zoom-one"); size(700, 500); out.oneAgain = at();  // 1:1 again holds it centred
ids.viewport.fire("pointerdown", { button: 0, clientX: 0, clientY: 0, pointerId: 1 });
ids.viewport.fire("pointermove", { clientX: 2, clientY: 1 }); ids.viewport.fire("pointerup", { type: "pointerup", clientX: 2, clientY: 1 });
out.clicked = at(); size(800, 600); out.afterClick = at(); // a click's jitter is no pan: nothing moved, still held, centred
deliver({ tag: 2, width: 600, height: 800, data: new Uint16Array(600 * 800), full: 4095, step: 1 });
out.newSize = at();                                      // a new frame size: centred on it at the held zoom
deliver({ tag: 3, width: 800, height: 600, data: new Uint16Array(800 * 600), full: 4095, step: 1 });
ids.viewport.fire("wheel", { preventDefault() {}, clientX: 0, clientY: 0, deltaY: -100 }); out.wheeled = at();
size(900, 700); out.afterWheel = at();                   // wheel-zoomed: likewise left where it was
console.log(JSON.stringify(out));
"""


# A crosshair, then the analysis ROI, dragged by its handle (the ROI's right edge): with the controls, with them
# hidden, and with them hidden (H) while the drag is under way.
_VIEW_ONLY = r"""
Object.assign(served, { crosshair1_use: 1, crosshair1_x: 400, crosshair1_y: 300, roi_minx: 100, roi_miny: 100, roi_sizex: 200, roi_sizey: 200 });
ids["roi-show"].checked = true;
const on = { crosshair: () => [drawn.ox + 400.5 * drawn.scale, drawn.oy + 300.5 * drawn.scale], roi: () => [drawn.ox + 300 * drawn.scale, drawn.oy + 200 * drawn.scale] };
for (const [name, where] of Object.entries(on)) {
  const drag = (during = () => {}) => {
    writes.length = 0; clock += 5000; // past the hold of the last drag's edit: drawn at the served values again
    const [x, y] = where(), before = at();
    move(x, y);
    const cursor = ids.viewport.style.cursor;
    press(x, y); move(x + 20, y); during(); release(x + 20, y);
    return { roles: writes.flat().map(([role]) => role), cursor, panned: at().ox - before.ox };
  };
  click("zoom-fit"); out[name] = { shown: drag(), midway: drag(() => click("image-only")) };
  out[name].hidden = drag();
  click("show-controls"); out[name].back = drag();
}
// a click is told half a second late (a double click ruled out first): `told` counts those that reach the page
let told = 0;
page.GeecsCameraView.clicks.push(() => { told += 1; });
const tell = () => { told = 0; timers.splice(0).forEach((f) => f()); return told; };
tell();
press(5, 5); release(5, 5); out.click = tell();
click("image-only"); press(5, 5); release(5, 5); click("show-controls"); out.hiddenClick = tell();  // made while hidden
click("image-only"); press(5, 5); click("show-controls"); release(5, 5); out.hiddenPress = tell();  // pressed while hidden
console.log(JSON.stringify(out));
"""


def _centred(
    scale: float, vw: float, vh: float, iw: int = 800, ih: int = 600
) -> dict[str, float]:
    return {
        "scale": scale,
        "ox": round((vw - iw * scale) / 2, 2),
        "oy": round((vh - ih * scale) / 2, 2),
    }


@needs_node
def test_the_popouts_1_to_1_stays_centred_as_the_window_grows() -> None:
    """1:1 then Fit window, the corner, a click or a new frame size keeps the image centred at 100 %; a pan or wheel zoom stays put."""
    page: dict[str, Any] = run("camera.js", _PAGE + _RESIZES)
    assert (
        page["untouched"]["scale"] > page["fitted"]["scale"]
    )  # refitted to the larger window, not held
    assert page["one"] == _centred(1, 400, 300)
    box_w, box_h = page[
        "fitBox"
    ]  # Fit window sized the box to the image plus the fit margin
    assert box_w >= 800 and box_h >= 600
    assert page["fitWindow"] == _centred(1, box_w, box_h)
    assert page["corner"] == _centred(1, 1000, 800)
    assert page["panned"] == {"scale": 1, "ox": 130, "oy": 120}
    assert page["afterPan"] == page["panned"]
    assert page["oneAgain"] == _centred(1, 700, 500)
    assert page["clicked"] == page["oneAgain"]
    assert page["afterClick"] == _centred(1, 800, 600)
    assert page["newSize"] == _centred(1, 800, 600, 600, 800)
    assert page["wheeled"]["scale"] > 1
    assert page["afterWheel"] == page["wheeled"]


@needs_node
def test_hidden_controls_leave_nothing_to_drag() -> None:
    """Image-only is view-only: a drag on a crosshair or the ROI pans and writes nothing, one under way is dropped; with the controls back it writes again."""
    page: dict[str, Any] = run("camera.js", _PAGE + _VIEW_ONLY)
    roles = {"crosshair": ["crosshair1_x", "crosshair1_y"], "roi": ["roi_sizex"]}
    for name, written in roles.items():
        got = page[name]
        assert got["shown"]["roles"] == got["back"]["roles"] == written
        assert got["shown"]["panned"] == 0 and got["shown"]["cursor"]
        assert got["midway"]["roles"] == []
        assert got["hidden"] == {"roles": [], "cursor": "", "panned": 20}
    assert page["click"] == 1  # with the controls, a click reaches the lineouts
    assert (
        page["hiddenClick"] == page["hiddenPress"] == 0
    )  # never late, once they are back
