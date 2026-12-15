"""A wavefront sensor's map views: the page that offers them, the arrays route that serves them, and the frames they pause.

The page is the camera's template under the kind's own (``device_wavefront.html``):
a device that serves ``wavefront_map`` gets the view choice and the map's
scripts, a camera gets neither, and a sensor that omits the role is the camera
page less its lineouts section, byte for byte (the family has none of that
section's arrays, so nothing on the page asks the ``arrays`` route but a map
that shows). The two maps are the family's on-request arrays, so the
``arrays`` route serves them with no code of their own: its JSON is reshaped
here by ``wavefront_maps_rules.js`` under node, the server and the page pinned
against each other. While a map shows, the spot field asks for no frame, on
either path: ``camera.js``'s own loops and the relay's lease, each run under node.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from geecs_schemas import load_families

from geecs_control_room import device_pages
from geecs_control_room.app import create_app
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings
from geecs_web_theme.testing import node_available

from tests._node import STATIC, needs_node, run
from tests.test_images import Env

MAPS = ("wavefront_map", "intensity_map")
NX, NY = 47, 35  # the WFS20's lenslet grid at full frame


def _device(name: str, family: str, omit: tuple[str, ...] = ()) -> dict[str, Any]:
    """The module's device route for ``name``: every role of ``family`` but ``omit``, as the module resolves them."""
    roles = [
        {
            "role": r.name,
            "axis": None,
            "label": r.label,
            "type": r.type,
            "read": r.read_mode,
            "pv": f"bench:{name}:{r.suffix}",
            "writePv": f"bench:{name}:{r.write_suffix}" if r.writable else None,
        }
        for r in load_families()[family].roles
        if r.name not in omit
    ]
    return {"name": name, "family": family, "state": "live", "heartbeat": "live", "axes": [], "roles": roles}  # fmt: skip


#: The arrays the camera page's lineouts and histogram draw (the camera chain's STAT plugin).
LINEOUTS = ("profile_x", "profile_y", "cursor_profile_x", "cursor_profile_y", "histogram")  # fmt: skip
_HISTOGRAM = {"role": "histogram", "axis": None, "label": "histogram", "type": "array", "read": "on_request", "pv": "bench:wfs_stat:STAT:Histogram_RBV", "writePv": None}  # fmt: skip
_WITH_STAT = _device("wfs_stat", "wfs_contract")
_DEVICES = {
    "wfs1": _device("wfs1", "wfs_contract"),
    "wfs_old": _device("wfs_old", "wfs_contract", omit=MAPS),
    "wfs_dark": _device("wfs_dark", "wfs_contract", omit=("intensity_map",)),
    # a sensor serving one of the lineout arrays (no family does today): the section's rule, both ways
    "wfs_stat": _WITH_STAT | {"roles": [*_WITH_STAT["roles"], _HISTOGRAM]},
    "Cam1": _device("Cam1", "ad_camera_chain"),
    "CamBare": _device("CamBare", "ad_camera_chain", omit=LINEOUTS),
}
_SECTION = re.compile(
    r'\n    <details class="disc plots" id="plots">.*?</details>', re.S
)


def _room(settings: Settings) -> TestClient:
    def answer(request: httpx.Request) -> httpx.Response:
        name = request.url.path.removeprefix("/geecs/v1/devices").strip("/")
        if not name:
            return httpx.Response(200, json={"devices": list(_DEVICES.values())})
        return httpx.Response(200, json=_DEVICES[name])

    module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(answer))  # fmt: skip
    return TestClient(create_app(settings, module))


def _views(html: str) -> list[tuple[str, str]]:
    """The view choice as drawn: each button's view and the array it draws (none: the spot field)."""
    picker = re.search(r'<div class="row view-pick" id="map-views">(.*?)</div></div>', html, re.S)  # fmt: skip
    if picker is None:
        return []
    return [(view, role or "") for view, role in re.findall(r'data-view="(\w+)"(?: data-map="(\w+)")?', picker[1])]  # fmt: skip


def test_a_wavefront_sensor_with_the_maps_offers_the_three_views(settings: Settings) -> None:  # fmt: skip
    with _room(settings) as c:
        r = c.get("/device/wavefront/wfs1")
    assert r.status_code == 200
    html = r.text
    assert _views(html) == [("spots", ""), ("wavefront", "wavefront_map"), ("intensity", "intensity_map")]  # fmt: skip
    # the spot field is the view the page opens on, and the map's panel starts out of sight
    assert '<button type="button" data-view="spots" aria-pressed="true">Spot field</button>' in html  # fmt: skip
    assert '<article class="panel map" id="map-panel" hidden>' in html
    assert html.index('id="map-views"') < html.index('id="map-panel"') < html.index('<article class="panel image">')  # fmt: skip
    # each map's label and units are the family's, carried to the script; no button is a rail control
    assert 'data-map="wavefront_map" data-label="wavefront map" data-units="um"' in html
    assert 'data-map="intensity_map" data-label="lenslet intensity map" data-units="counts"' in html  # fmt: skip
    assert "data-role" not in re.search(r'id="map-views">(.*?)</article>', html, re.S)[1]  # fmt: skip
    # Hold scale, the state pane (a status a screen reader hears), the plot (an image by its label), and the
    # analysis's word beside the map
    assert 'id="map-hold"' in html and "Hold scale" in html
    assert (
        '<div class="state" data-state="empty" id="map-none" role="status" hidden>'
        in html
    )
    assert '<div class="map-plot" id="map-plot" role="img" aria-label="one value per lenslet"></div>' in html  # fmt: skip
    assert 'id="map-state" data-state="unknown" data-counter="count"' in html
    # the map's scripts and the theme's Plotly, after the camera's own; the route asked is the arrays'
    for asset in ("/theme/plotly-cartesian-3.1.1.min.js", "/theme/plot.js", "/static/wavefront_maps_rules.js", "/static/wavefront_maps.js", "/static/wavefront_maps.css"):  # fmt: skip
        assert asset in html, asset
    assert html.index("/static/camera.js") < html.index("/static/wavefront_maps_rules.js") < html.index("/static/wavefront_maps.js")  # fmt: skip
    assert 'data-arrays-url="/api/devices/wfs1/arrays"' in html
    # the two arrays are rows of the role table, read on request
    assert {'<tr data-role="wavefront_map"', '<tr data-role="intensity_map"'} <= set(re.findall(r'<tr data-role="\w+"', html))  # fmt: skip
    # no lineouts and histogram section: the family has none of its arrays, so nothing here asks /arrays but a map
    assert 'id="plots"' not in html and "Lineouts and histogram" not in html
    assert not set(LINEOUTS) & {r["role"] for r in _DEVICES["wfs1"]["roles"]}


def test_the_lineouts_section_is_drawn_for_the_devices_that_have_its_arrays(settings: Settings) -> None:  # fmt: skip
    """The camera's template always carries the section; the wavefront kind's only where the device serves one of its arrays."""
    with _room(settings) as c:
        pages = {name: c.get(f"/device/{kind}/{name}").text for kind, name in (("camera", "Cam1"), ("camera", "CamBare"), ("wavefront", "wfs1"), ("wavefront", "wfs_old"), ("wavefront", "wfs_stat"))}  # fmt: skip
    assert {name: len(_SECTION.findall(html)) for name, html in pages.items()} == {"Cam1": 1, "CamBare": 1, "wfs1": 0, "wfs_old": 0, "wfs_stat": 1}  # fmt: skip
    assert _views(pages["wfs_stat"]) == [("spots", ""), ("wavefront", "wavefront_map"), ("intensity", "intensity_map")]  # fmt: skip


def test_a_sensor_without_the_light_offers_the_wavefront_alone(settings: Settings) -> None:  # fmt: skip
    with _room(settings) as c:
        html = c.get("/device/wavefront/wfs_dark").text
    assert _views(html) == [("spots", ""), ("wavefront", "wavefront_map")]


def test_a_camera_page_carries_none_of_it(settings: Settings) -> None:
    with _room(settings) as c:
        r = c.get("/device/camera/Cam1")
    assert r.status_code == 200 and '<article class="panel image">' in r.text
    for word in ("map-views", "map-panel", "wavefront_maps", "plotly", "plot.js", "Hold scale", "image_views", "lineouts"):  # fmt: skip
        assert word not in r.text, word
    assert _views(r.text) == []
    assert 'id="plots"' in r.text and "Lineouts and histogram" in r.text


def test_a_sensor_that_omits_the_maps_is_the_camera_page_less_its_lineouts_byte_for_byte(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """The kind's template adds nothing for a device without ``wavefront_map``: what it draws is what ``device_camera.html`` draws, less the section whose arrays the family lacks."""
    with _room(settings) as c:
        own = c.get("/device/wavefront/wfs_old")
        assert own.status_code == 200 and _views(own.text) == []
        assert "wavefront_maps" not in own.text and "plotly" not in own.text
        with_stat = c.get("/device/wavefront/wfs_stat").text
        kind = device_pages.KINDS["wavefront"]
        assert kind.template == "device_wavefront.html"
        monkeypatch.setitem(device_pages.KINDS, "wavefront", device_pages.Kind(kind.family_kind, "device_camera.html"))  # fmt: skip
        camera = c.get("/device/wavefront/wfs_old").text
        assert len(_SECTION.findall(camera)) == 1
        assert _SECTION.sub("", camera) == own.text
        # and with the section's arrays served, the kind's page keeps the camera's section whole
        assert _SECTION.findall(c.get("/device/wavefront/wfs_stat").text) == _SECTION.findall(with_stat)  # fmt: skip


# ---- the arrays route serves the two maps


def _sensor() -> tuple[Env, list[float], list[float]]:
    """The route over the fake CA with the wavefront family's own roles, and what its two arrays hold.

    A tilt across a round pupil: the wavefront NaN outside it, each lenslet's
    light 0 there, as the IOC serves them (float32, row-major, row 0 first).
    """
    family = load_families()["wfs_contract"]
    roles = [{"role": r.name, "pv": f"bench:wfs:{r.suffix}", "read": r.read_mode, "type": r.type} for r in family.roles]  # fmt: skip
    env = Env(roles)
    wave, light = [], []
    for k in range(NX * NY):
        row, col = divmod(k, NX)
        inside = math.hypot(col - (NX - 1) / 2, row - (NY - 1) / 2) <= 15
        wave.append(0.01 * (col - 23) + 0.02 * (row - 17) if inside else float("nan"))
        light.append(1000.0 + k if inside else 0.0)
    by_pv = {"bench:wfs:WavefrontMap_RBV": wave, "bench:wfs:IntensityMap_RBV": light}

    async def arrays(pvs: list[str]) -> list[list[float]]:
        env.ca.calls.append(("arrays", tuple(pvs)))
        return [by_pv[pv] for pv in pvs]

    env.ca.arrays = arrays  # type: ignore[method-assign]
    return env, wave, light


async def test_the_arrays_route_serves_the_two_maps_and_nothing_else() -> None:
    env, wave, light = _sensor()
    async with env.client() as c:
        r = await c.get("/api/devices/Cam/arrays")
    assert r.status_code == 200
    body = r.json()
    # the family's on-request arrays are exactly the two maps: the raw frame is its own route's, a scalar no array
    assert set(body["arrays"]) == set(MAPS)
    assert body["pvs"] == {"wavefront_map": "bench:wfs:WavefrontMap_RBV", "intensity_map": "bench:wfs:IntensityMap_RBV"}  # fmt: skip
    assert env.ca.calls == [("arrays", ("bench:wfs:WavefrontMap_RBV", "bench:wfs:IntensityMap_RBV"))]  # fmt: skip
    # one value per lenslet, a NaN as null (JSON has none), the light's zeros as zeros
    assert len(body["arrays"]["wavefront_map"]) == len(body["arrays"]["intensity_map"]) == NX * NY  # fmt: skip
    assert body["arrays"]["wavefront_map"][0] is None and body["arrays"]["intensity_map"][0] == 0.0  # fmt: skip
    centre = 17 * NX + 23
    assert body["arrays"]["wavefront_map"][centre] == 0.0
    assert body["arrays"]["intensity_map"][centre] == 1000.0 + centre


_RESHAPE = """
const R = require(process.argv[1]);
const a = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = {};
for (const [view, role] of [["wavefront", "wavefront_map"], ["intensity", "intensity_map"]]) {
  const grid = R.reshape(a.arrays[role], a.nx, a.ny);
  const z = grid.ok ? R.blanked(view, grid.rows) : null;
  out[view] = { ok: grid.ok, why: grid.why, rows: grid.ok ? grid.rows.length : 0, columns: grid.ok ? grid.rows[0].length : 0,
    cells: grid.ok ? a.cells.map(([r, c]) => z[r][c]) : null, drawn: grid.ok ? z.flat().filter((v) => v !== null).length : 0,
    range: grid.ok ? R.dataRange(view, grid.rows) : null };
}
out.swapped = R.reshape(a.arrays.wavefront_map, a.ny, a.nx).rows[0].length; // the same count on the wrong grid: the page trusts the sensor's counts
out.other = R.reshape(a.arrays.wavefront_map, a.nx, a.ny - 1);
console.log(JSON.stringify(out));
"""


@needs_node
async def test_the_page_reshapes_the_maps_the_route_serves() -> None:
    """The route's JSON through the page's rules: element k is row k // nx, column k % nx, blank outside the pupil."""
    env, wave, light = _sensor()
    async with env.client() as c:
        body = (await c.get("/api/devices/Cam/arrays")).json()
    cells = [[0, 0], [17, 23], [17, 38], [2, 23], [32, 23], [17, 9]]
    got = run("wavefront_maps_rules.js", _RESHAPE, json.dumps({"arrays": body["arrays"], "nx": NX, "ny": NY, "cells": cells}))  # fmt: skip
    inside = sum(1 for v in light if v > 0)
    w, i = got["wavefront"], got["intensity"]
    assert (w["ok"], w["rows"], w["columns"]) == (i["ok"], i["rows"], i["columns"]) == (True, NY, NX)  # fmt: skip
    # the corner is outside the pupil (blank in both); a cell is the array's value at row * nx + column
    assert w["cells"][0] is None and i["cells"][0] is None
    assert w["cells"][1:] == pytest.approx([wave[r * NX + c] for r, c in cells[1:]])
    assert i["cells"][1:] == [light[r * NX + c] for r, c in cells[1:]]
    assert w["cells"][2] == pytest.approx(0.15) and w["cells"][3] == pytest.approx(-0.30)  # the tilt: +x to the right, +y down the rows  # fmt: skip
    assert w["drawn"] == i["drawn"] == inside and 0 < inside < NX * NY
    # the wavefront's range is symmetric, the light's starts at zero
    top = max(abs(v) for v in wave if v == v)
    assert w["range"] == pytest.approx([-top, top]) and i["range"] == [0, max(light)]
    assert got["swapped"] == NY  # reshaped as told: the counts are the sensor's
    assert got["other"] == {"ok": False, "title": "No map", "why": f"{NX * NY} values for {NX} × {NY - 1} lenslets"}  # fmt: skip


@needs_node
async def test_a_frame_with_no_analysis_is_the_empty_state_never_a_picture() -> None:
    env, _, _ = _sensor()

    async def nothing(pvs: list[str]) -> list[list[float]]:
        return [[] for _ in pvs]

    env.ca.arrays = nothing  # type: ignore[method-assign]
    async with env.client() as c:
        r = await c.get("/api/devices/Cam/arrays")
    assert r.status_code == 200 and r.json()["arrays"] == {"wavefront_map": [], "intensity_map": []}  # fmt: skip
    harness = 'const R = require(process.argv[1]); const a = JSON.parse(require("fs").readFileSync(0, "utf8")); console.log(JSON.stringify([R.reshape(a.wavefront_map, 0, 0), R.reshape(a.intensity_map, 47, 35)]));'  # fmt: skip
    unread, stale_grid = run("wavefront_maps_rules.js", harness, json.dumps(r.json()["arrays"]))  # fmt: skip
    assert unread == stale_grid == {"ok": False, "title": "No map: the sensor has no analysed frame", "why": "the map is empty"}  # fmt: skip


async def test_a_frame_with_no_fit_or_no_light_is_its_own_words() -> None:
    """Grid-sized arrays with a value in no cell (the laser off): the route serves them, and the page's rule calls each view blank."""
    env, _, _ = _sensor()

    async def laser_off(pvs: list[str]) -> list[list[float]]:
        return [[float("nan")] * (NX * NY) if pv.endswith("WavefrontMap_RBV") else [0.0] * (NX * NY) for pv in pvs]  # fmt: skip

    env.ca.arrays = laser_off  # type: ignore[method-assign]
    async with env.client() as c:
        arrays = (await c.get("/api/devices/Cam/arrays")).json()["arrays"]
    assert arrays["wavefront_map"] == [None] * (NX * NY) and arrays["intensity_map"] == [0.0] * (NX * NY)  # fmt: skip
    if not node_available():
        pytest.skip("node is not installed")
    harness = """
const R = require(process.argv[1]), a = JSON.parse(require("fs").readFileSync(0, "utf8"));
const say = (view, role) => { const g = R.reshape(a[role], 47, 35); return [g.ok, R.blank(view, g.rows), R.blankWords(view, g.nx, g.ny)]; };
console.log(JSON.stringify([say("wavefront", "wavefront_map"), say("intensity", "intensity_map")]));
"""
    wave, light = run("wavefront_maps_rules.js", harness, json.dumps(arrays))
    assert wave == [True, True, {"title": "No wavefront on this frame", "detail": "no fit: none of 47 × 35 lenslets has a value"}]  # fmt: skip
    assert light == [True, True, {"title": "No light on this frame", "detail": "no spot in any of 47 × 35 lenslets"}]  # fmt: skip


# ---- while a map shows, the spot field asks for no frame

_RELAY = """
global.window = global;
require(process.argv[1]);
const calls = [], events = {};
global.document = { hidden: false, addEventListener: (type, fn) => { events[type] = fn; } };
global.addEventListener = () => {};
global.GeecsFrameRelayClient = Object.assign(() => (form) => calls.push(form), { deviceView: GeecsFrameRelayClient.deviceView });
const box = { dataset: { relayUrl: "https://relay.test/frame/wfs1", relaySource: "wfs1" } };
GeecsFrameRelayClient.deviceView(box, "Camera page", () => "overview", () => {}, () => {});
box.dataset.framesPaused = "1"; events["geecs:frames"]();          // a map shows: the lease is released
document.hidden = true; events.visibilitychange();                   // and stays released under a hidden tab
document.hidden = false; events.visibilitychange();                  // or a tab shown again
delete box.dataset.framesPaused; events["geecs:frames"]();          // the spot field again: the form is asked for
console.log(JSON.stringify(calls));
"""


@needs_node
def test_the_relays_lease_is_released_while_a_map_shows() -> None:
    assert run("frame_relay_client.js", _RELAY) == ["overview", None, None, None, "overview"]  # fmt: skip


# The real camera.js in a VM over a fake page with no relay: its JPEG loop and, with Raw on, its raw loop ask
# this server (frame.jpg, frame.raw). Every element, canvas context and timer is the harness's; each `step`
# runs the timers that are due and lets the loops settle.
_CAMERA = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const flush = async () => { for (let i = 0; i < 12; i++) await new Promise((r) => setImmediate(r)); };
const anything = () => new Proxy(function () {}, { get: (t, k) => (k === "data" ? new Uint8ClampedArray(4) : k === Symbol.toPrimitive ? () => 0 : anything()), apply: () => anything() });
function el(props = {}) {
  const on = {};
  return Object.assign({ dataset: {}, style: {}, hidden: false, textContent: "", value: "0", checked: false, width: 0, height: 0, clientWidth: 640,
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false }, closest: () => el(), querySelector: () => null, querySelectorAll: () => [],
    addEventListener(t, f) { (on[t] = on[t] || []).push(f); }, fire(t) { (on[t] || []).forEach((f) => f()); },
    getContext: () => anything(), getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 480 }), setPointerCapture() {} }, props);
}
const box = el({ dataset: { frameUrl: "/api/devices/wfs1/frame.jpg", rawUrl: "/api/devices/wfs1/frame.raw", arraysUrl: "/api/devices/wfs1/arrays" } });
const ids = { camera: box, "kit-state": el({ textContent: "{}" }) };
const listeners = {}, timers = [], asked = [];
const document = { hidden: false, body: el(), getElementById: (id) => ids[id] || (ids[id] = el()), createElement: () => el(), querySelector: () => null, querySelectorAll: () => [],
  addEventListener: (t, f) => { (listeners[t] = listeners[t] || new Set()).add(f); }, removeEventListener: (t, f) => { if (listeners[t]) listeners[t].delete(f); } };
const say = (type) => [...(listeners[type] || [])].forEach((f) => f());
const window = { GeecsCameraRules: require(path.join(dir, "camera_rules.js")), GeecsScreenRules: {}, devicePixelRatio: 1, addEventListener() {},
  GeecsDevicePage: { name: "wfs1", frame: () => undefined, meta: () => ({}), entry: () => undefined, view: () => ({ ok: true, roles: {} }), word: () => "unknown", on() {} },
  GeecsDeviceWrites: { make: () => ({ write: async () => true, busy: () => false, hazardsOf: () => [] }) } };
const fetch = async (url) => { asked.push(String(url).split("/").pop()); return { status: 304, headers: { get: () => null } }; };
const ctx = vm.createContext({ window, document, fetch, console, performance: { now: () => 0 }, localStorage: { getItem: () => null, setItem() {} },
  ResizeObserver: class { observe() {} }, getComputedStyle: () => ({ getPropertyValue: () => "", maxHeight: "600px" }), requestAnimationFrame() {}, setInterval() {},
  setTimeout: (f) => { timers.push(f); return timers.length; }, clearTimeout() {} });
const step = async (n = 1) => { for (let i = 0; i < n; i++) { timers.splice(0).forEach((f) => f()); await flush(); } };
let mark = 0;
const since = async (n) => { await step(); mark = asked.length; await step(n); return asked.slice(mark).join(","); }; // the turn in flight ends, then n turns
const pause = (on) => { if (on) box.dataset.framesPaused = "1"; else delete box.dataset.framesPaused; say("geecs:frames"); };
(async () => {
  const out = {};
  vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
  await flush();
  out.jpeg = await since(3);                    // the spot field: frame.jpg asked on every turn
  pause(true);
  out.paused = await since(4);                  // a map shows: nothing asked
  document.hidden = true; say("visibilitychange"); document.hidden = false; say("visibilitychange");
  out.shownAgain = await since(4);              // a tab shown again is still under the map
  pause(false);
  out.resumed = await since(3);
  ids["raw-mode"].checked = true; ids["raw-mode"].fire("change");
  out.raw = await since(3);                     // Raw: frame.raw asked instead
  pause(true);
  out.rawPaused = await since(4);
  pause(false);
  out.rawResumed = await since(3);
  out.waiting = Object.values(listeners).reduce((n, set) => n + set.size, 0); // a loop that went on leaves no listener behind
  console.log(JSON.stringify(out));
})();
"""


@needs_node
def test_camera_js_asks_this_server_for_no_frame_while_a_map_shows() -> None:
    page = run("camera.js", _CAMERA)

    def only(asked: str) -> set[str]:
        return set(asked.split(","))

    assert only(page["jpeg"]) == {"frame.jpg"}
    assert page["paused"] == "" and page["shownAgain"] == ""
    assert only(page["resumed"]) == {"frame.jpg"}
    assert only(page["raw"]) == {"frame.raw"}
    assert page["rawPaused"] == ""
    assert only(page["rawResumed"]) == {"frame.raw"}
    assert page["waiting"] == 0


# The real camera_controls.js in a VM over a fake page, with and without the lineouts section (`#plots`): its
# poll of the arrays route, the plots' redraw hook and the lineout cursor are the section's alone.
_CONTROLS = r"""
const vm = require("vm"), fs = require("fs"), path = require("path");
const dir = path.dirname(process.argv[1]);
const section = process.argv[2] === "with";
const flush = async () => { for (let i = 0; i < 8; i++) await new Promise((r) => setImmediate(r)); };
function el(props = {}) {
  return Object.assign({ dataset: {}, style: {}, hidden: false, open: true, textContent: "", value: "0", checked: false, disabled: false, title: "", clientWidth: 0, clientHeight: 0,
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false }, addEventListener() {}, closest: () => el(), querySelector: () => el(), querySelectorAll: () => [], getContext: () => ({}) }, props);
}
const ids = { "kit-state": el({ textContent: "{}" }) };
const document = { hidden: false, activeElement: null, body: el(), querySelector: () => el(), querySelectorAll: () => [],
  getElementById: (id) => (id === "plots" && !section ? null : ids[id] || (ids[id] = el({ dataset: { roiRole: id.replace("c-", "") } }))) };
const V = { write: async () => true, busy: () => false, hazardsOf: () => [], value: () => undefined, hooks: [], modes: [], clicks: [], layers: [], toView: () => [0, 0], redraw() {}, displayHistogram: () => null, frameSize: () => [0, 0] };
const window = { GeecsCameraRules: require(path.join(dir, "camera_rules.js")), GeecsCameraView: V,
  GeecsDevicePage: { name: "wfs1", frame: () => undefined, meta: () => ({}), entry: () => undefined, view: () => ({ ok: true, roles: {} }), word: () => "unknown", on() {} },
  GeecsDeviceRail: { make: () => ({ fill() {} }) }, GeecsDeviceRules: { deadField: () => ({ dead: false, why: "" }) }, devicePixelRatio: 1, open() {} };
const asked = [], intervals = [];
const fetch = async (url) => { asked.push(String(url)); return { ok: true, status: 200, json: async () => ({ arrays: {} }) }; };
const ctx = vm.createContext({ window, document, fetch, console, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  setInterval: (f, ms) => { intervals.push({ f, ms }); return intervals.length; }, setTimeout, clearTimeout });
(async () => {
  let threw = null;
  try { vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx); } catch (e) { threw = String(e); }
  for (const t of intervals) { try { t.f(); } catch (e) { threw = threw || String(e); } }
  await flush();
  console.log(JSON.stringify({ threw, intervals: intervals.map((t) => t.ms), asked: asked.length, hooks: V.hooks.length, modes: V.modes.length, layers: V.layers.length, clicks: V.clicks.length }));
})();
"""


@needs_node
def test_camera_controls_ask_the_arrays_route_only_where_the_page_has_the_lineouts_section() -> None:  # fmt: skip
    import subprocess

    def controls(section: str) -> dict[str, Any]:
        done = subprocess.run(["node", "-e", _CONTROLS, str(STATIC / "camera_controls.js"), section], capture_output=True, text=True, check=True, timeout=10)  # fmt: skip
        return json.loads(done.stdout)

    camera, sensor = controls("with"), controls("without")
    # a camera's page: the section's poll (every 0.5 s while open), its redraw on a mode change, the lineout cursor
    assert camera == camera | {"threw": None, "intervals": [500], "asked": 1, "modes": 1, "layers": 1, "clicks": 1}  # fmt: skip
    # a wavefront sensor's page has no such section: nothing thrown, nothing asked, no cursor
    assert sensor == sensor | {"threw": None, "intervals": [], "asked": 0, "modes": 0, "layers": 0, "clicks": 0}  # fmt: skip
    # and what the script wires above the plots (the rail, the camera ROI) is wired the same on both
    assert sensor["hooks"] == camera["hooks"] >= 2
