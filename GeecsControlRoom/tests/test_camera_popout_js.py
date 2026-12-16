"""The camera pop-out's zoom through a window resize: the real ``camera.js`` under node, over a fake page.

In the pop-out the image box is the window's, so 1:1 and Fit window hold their
zoom with the image centred as the window changes size (Fit window's own
resize, or the window's corner); a pan or a wheel zoom gives the view back to
the operator, and a resize then leaves the image where it was put.
"""

from __future__ import annotations

from typing import Any

from tests._node import needs_node, run

# A pop-out page (`popout` on <body>) with an 800 × 600 frame from a stand-in relay client. The viewport's size is
# the harness's: `size(w, h)` changes it and tells camera.js's resize observers, as a browser does when the
# window grows; `window.resizeBy` (Fit window) does the same. Each step records the view the viewer last drew.
_POPOUT = r"""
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
let drawn = null;
const page = { console, performance: { now: () => 0 }, localStorage: { getItem: () => null, setItem() {} }, devicePixelRatio: 1,
  screen: { availWidth: 4000, availHeight: 4000 }, outerWidth: 500, outerHeight: 400, resizeBy: (dx, dy) => size(vw + dx, vh + dy),
  document: { hidden: false, fullscreenElement: null, body: el({ classList: { add() {}, remove() {}, toggle() {}, contains: (c) => c === "popout" } }),
    getElementById: (id) => ids[id] || (ids[id] = el()), createElement: () => el(), querySelector: () => null, querySelectorAll: () => [], addEventListener() {} },
  addEventListener() {}, ResizeObserver: class { constructor(f) { this.f = f; } observe() { observers.push(this.f); } },
  getComputedStyle: () => ({ getPropertyValue: () => "", maxHeight: "600px" }),
  requestAnimationFrame() {}, setInterval() {}, setTimeout() {}, clearTimeout() {},
  GeecsCameraRules: require(path.join(dir, "camera_rules.js")), GeecsScreenRules: {},
  GeecsFrameViewer: { ...globalThis.GeecsFrameViewer, create: () => ({ draw: (view) => { drawn = { ...view }; }, setFrame() {} }) },
  GeecsDevicePage: { name: "cam1", frame: () => undefined, meta: () => ({}), entry: () => undefined, view: () => ({ ok: true, roles: {} }), word: () => "unknown", on() {} },
  GeecsDeviceWrites: { make: () => ({ write: async () => true, busy: () => false, hazardsOf: () => [] }) } };
let deliver = null;
page.GeecsFrameRelayClient = { deviceView: (box, who, form, onFrame) => { deliver = onFrame; return () => {}; } };
page.window = page;
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), vm.createContext(page));
deliver({ tag: 1, width: 800, height: 600, data: new Uint16Array(800 * 600), full: 4095, step: 1 });
const click = (id) => ids[id].fire("click");
const at = () => ({ scale: +drawn.scale.toFixed(4), ox: +drawn.ox.toFixed(2), oy: +drawn.oy.toFixed(2) });
const out = {};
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
    page: dict[str, Any] = run("camera.js", _POPOUT)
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
