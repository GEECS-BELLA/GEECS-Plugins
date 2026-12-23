"""Run the Images page's big view (images.js) under node: which tile it
opens on, which route draws it, and the trace device's stepping."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

IMAGES_JS = (
    Path(__file__).resolve().parents[2]
    / "geecs_portal"
    / "plotter"
    / "static"
    / "images.js"
)
STRIP_EXPORT_JS = IMAGES_JS.with_name("strip_export.js")

#: A page with the big view and a strip of three tiles (bins 1, 1, 2 for a
#: shots strip; bins 1, 2, 3 for a bins strip), and stubs for what
#: images.js touches: fetch records its URLs; Plotly records the draws.
_HARNESS = r"""
const assert = require('node:assert/strict');
const fetched = [];
let drawn = 0;
const listeners = {};
const node = (extra) => Object.assign({
  hidden: false, textContent: "", value: "", dataset: {}, options: [],
  addEventListener(kind, fn) { (this._on = this._on || {})[kind] = fn; },
  toggleAttribute(name, on) { this[name] = on; },
  add(option) { this.options.push(option); },
  querySelector() { return this.img; },
  getAttribute(name) { return this[name] ?? null; },
  removeAttribute(name) { delete this[name]; },
}, extra || {});
const tiles = BINS.map((bin, i) => node({
  dataset: {index: String(MODE === "shots" ? i + 1 : i), bin, caption: `tile ${i}`},
  img: {getAttribute: () => `/plot/api/images/tile.png?index=${i}&cmap=gray`,
    dataset: {tile: `/plot/api/images/tile.png?index=${i}&cmap=gray`}},
}));
const els = {
  "bigview": node({dataset: {mode: MODE === "trace" ? "shots" : MODE, device: "UC_Cam", day: "2026-10-02", scan: "1", uid: "folder:x:1",
    shots: "5", cmap: "gray", inPortal: "true", portalRoot: "/portal"}}),
  "big-image": node(), "big-trace": node(), "big-note": node(), "big-caption": node(),
  "big-processing": node(), "big-processing-box": node({hidden: true}),
};
// One row, its tiles inside it: a camera's, or (MODE "trace") a scope's
// trace row on a shots strip.
const strip = node({dataset: {cam: "1", device: "UC_Cam", ...(MODE === "trace" ? {kind: "trace"} : {})}});
strip.querySelectorAll = (sel) => (sel === ".tile" ? tiles : []);
// ROWS 2: a second camera row under it, the same bins, its slot "@2".
const tiles2 = ROWS > 1 ? BINS.map((bin, i) => node({
  dataset: {index: String(MODE === "shots" ? i + 1 : i), bin, caption: `tile ${i}`},
  img: {getAttribute: () => `/plot/api/images/tile.png?index=${i}&cam=2`,
    dataset: {tile: `/plot/api/images/tile.png?index=${i}&cam=2`}},
})) : [];
const strip2 = node({dataset: {cam: "2", device: "UC_Cam2"}});
strip2.querySelectorAll = (sel) => (sel === ".tile" ? tiles2 : []);
if (ROWS > 1) Object.assign(els, {
  "big-image@2": node(), "big-trace@2": node(), "big-note@2": node(),
  "big-processing@2": node(), "big-processing-box@2": node({hidden: true}),
});
const sendButton = node();
const document = {
  getElementById: (id) => els[id],
  querySelector: (sel) => (sel === "[data-big-send]" ? sendButton : null),
  querySelectorAll: (sel) => (sel === ".strip[data-cam]" ? (ROWS > 1 ? [strip, strip2] : [strip])
    : sel === ".strip .tile img" ? tiles.concat(tiles2).map((t) => t.img) : []),
};
const location = {search: SEARCH};
const sessionStorage = new Map([["store", 1]]);
sessionStorage.getItem = () => null; sessionStorage.setItem = () => {};
const window = {addEventListener(kind, fn) { listeners[kind] = fn; }};
const fetch = (url) => { fetched.push(String(url));
  return Promise.resolve({ok: true, json: async () => (String(url).includes("/device?")
    ? {processing_options: ["UC_Crop"]} : {figure: {data: [], layout: {}}})}); };
let observed = null;
const MutationObserver = class { constructor(fn) { observed = fn; } observe() {} };
const Plotly = {react() { drawn++; }, purge() {}};
const Option = class { constructor(text, value) { this.text = text; this.value = value; } };
"""

#: A click on Send to logbook: ``send()`` is then the picture the drawer asks
#: for, here the sources of the pictures stacked in it.
_SEND = r"""
let send = null;
window.PlotTools = {sendable: true, openSendImage(make) { send = make; }};
window.GeecsExport = {stacked: async (parts) => parts.map((p) => p.image && p.image.src)};
globalThis.Image = class { naturalWidth = 800; naturalHeight = 600;
  async decode() { if (this.src.includes("cam=2")) throw new Error("broken"); } };
Plotly.toImage = async () => `plot ${drawn}`;
els["big-trace"].getBoundingClientRect = () => ({width: 900});
sendButton._on.click();
"""


def _run(
    tmp_path: Path, mode: str, bins: list[str], search: str, body: str, rows: int = 1
) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required to run images.js")
    script = tmp_path / "images.cjs"
    script.write_text(
        f"const MODE = {json.dumps(mode)}, BINS = {json.dumps(bins)}, SEARCH = {json.dumps(search)}, ROWS = {rows};\n"
        + _HARNESS
        + IMAGES_JS.read_text().replace('"use strict";', "")
        + "\n(async () => {\nawait new Promise(setImmediate);\n"
        + body
        + "\n})().catch((e) => { console.error(e); process.exit(1); });\n"
    )
    result = subprocess.run(
        [node, str(script)], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_map_cell_opens_its_bin_tile(tmp_path: Path) -> None:
    _run(
        tmp_path,
        "bins",
        ["1", "2", "3"],
        "?bin=2",
        r"""
assert.equal(tiles[1]["aria-current"], true);
assert.equal(els["big-image"].src, "/plot/api/images/tile.png?index=1&cmap=gray&bar=true");
""",
    )


def test_on_a_shots_strip_a_map_cell_opens_its_first_shot(tmp_path: Path) -> None:
    """The shot is its tile's picture (its ROI and levels) until a recipe
    is picked; then it is the portal's processing preview."""
    _run(
        tmp_path,
        "shots",
        ["1", "1", "2"],
        "?bin=2",
        r"""
assert.equal(tiles[2]["aria-current"], true);
assert.equal(els["big-image"].src, "/plot/api/images/tile.png?index=2&cmap=gray&bar=true");
assert.ok(fetched.some((u) => u.startsWith("/portal/api/run/folder%3Ax%3A1/device?")));
assert.equal(els["big-processing-box"].hidden, false);
els["big-processing"].value = "UC_Crop";
els["big-processing"]._on.change();
const src = els["big-image"].src;
assert.ok(src.startsWith("/portal/run/folder%3Ax%3A1/image.png?"), src);
assert.ok(src.includes("shot=3") && src.includes("processing=UC_Crop"), src);
""",
    )


def test_the_big_view_follows_its_tiles_picture(tmp_path: Path) -> None:
    """A shared z scale read late, or a new colour map: the tile's picture
    changes, and the big view redraws from it (no timed retries)."""
    _run(
        tmp_path,
        "bins",
        ["1", "2", "3"],
        "",
        r"""
tiles[0].img.getAttribute = () => "";
tiles[0]._on.click();
assert.equal(els["big-note"].textContent, "Waiting for the strip's levels…");
tiles[0].img.getAttribute = () => "/plot/api/images/tile.png?index=0&zmin=1&zmax=9";
observed([{target: tiles[0].img}]);
assert.equal(els["big-image"].src, "/plot/api/images/tile.png?index=0&zmin=1&zmax=9&bar=true");
""",
    )


def test_a_clicked_tile_is_the_one_shown(tmp_path: Path) -> None:
    _run(
        tmp_path,
        "bins",
        ["1", "2", "3"],
        "",
        r"""
assert.equal(tiles[0]["aria-current"], true);
tiles[2]._on.click();
assert.equal(tiles[2]["aria-current"], true);
""",
    )


def test_a_trace_row_draws_its_tile_from_the_strips_trace_route(tmp_path: Path) -> None:
    """A trace row's tile opens as a zoomable figure from the strip's own
    trace route (the tile's rows), never the portal's processing preview."""
    _run(
        tmp_path,
        "trace",
        ["1", "2", "3"],
        "",
        r"""
await new Promise(setImmediate);
assert.ok(fetched.includes("/plot/api/images/trace?index=0&cmap=gray"), fetched.join(" "));
assert.equal(els["big-caption"].textContent, "tile 0");
assert.equal(els["big-image"].hidden, true);
assert.equal(els["big-trace"].hidden, false);
assert.equal(drawn, 1);
assert.ok(!fetched.some((u) => u.includes("/device?")), "no processing for traces");
tiles[2]._on.click();
await new Promise(setImmediate);
assert.ok(fetched.includes("/plot/api/images/trace?index=2&cmap=gray"), fetched.join(" "));
""",
    )


def test_every_row_shows_the_same_bin_and_steps_together(tmp_path: Path) -> None:
    """The big view stacks every camera row: one index for all, so a click
    on either row's tile, or a step, moves both."""
    _run(
        tmp_path,
        "bins",
        ["1", "2", "3"],
        "",
        r"""
assert.equal(els["big-image"].src, "/plot/api/images/tile.png?index=0&cmap=gray&bar=true");
assert.equal(els["big-image@2"].src, "/plot/api/images/tile.png?index=0&cam=2&bar=true");
tiles2[2]._on.click();
assert.equal(tiles[2]["aria-current"], true);
assert.equal(tiles2[2]["aria-current"], true);
assert.equal(els["big-image"].src, "/plot/api/images/tile.png?index=2&cmap=gray&bar=true");
assert.equal(els["big-image@2"].src, "/plot/api/images/tile.png?index=2&cam=2&bar=true");
assert.equal(els["big-caption"].textContent, "tile 2");
""",
        rows=2,
    )


def test_a_trace_still_loading_is_not_sent_as_the_previous_one(tmp_path: Path) -> None:
    _run(
        tmp_path,
        "trace",
        ["1", "2", "3"],
        "",
        _SEND
        + r"""
await new Promise(setImmediate);
assert.deepEqual(await send(), ["plot 1"]);
tiles[2]._on.click();
await assert.rejects(send(), /still being read/);
await new Promise(setImmediate);
assert.deepEqual(await send(), ["plot 2"]);
const stepped = send();  // a step while the picture is being drawn
tiles[1]._on.click();
await assert.rejects(stepped, /still being read/);
""",
    )


def test_a_step_away_and_back_during_a_send_is_refused(tmp_path: Path) -> None:
    _run(
        tmp_path,
        "bins",
        ["1", "2", "3"],
        "",
        _SEND
        + r"""
const sending = send();  // the rows are read one after another
tiles[2]._on.click();
tiles[0]._on.click();
await assert.rejects(sending, /still being read/);
assert.deepEqual(await send(), ["/plot/api/images/tile.png?index=0&cmap=gray&bar=true"]);
""",
    )


def test_a_row_waiting_for_its_levels_holds_no_previous_image(tmp_path: Path) -> None:
    _run(
        tmp_path,
        "bins",
        ["1", "2", "3"],
        "",
        _SEND
        + r"""
assert.deepEqual(await send(), ["/plot/api/images/tile.png?index=0&cmap=gray&bar=true"]);
tiles[1].img.getAttribute = () => "";
tiles[1]._on.click();
assert.equal(els["big-image"].getAttribute("src"), null);
await assert.rejects(send(), /still being read/);
""",
    )


def test_a_row_without_its_image_is_a_named_band(tmp_path: Path) -> None:
    _run(
        tmp_path,
        "bins",
        ["1", "2", "3"],
        "",
        _SEND
        + STRIP_EXPORT_JS.read_text()
        + r"""
const texts = [];
const ctx = {fillRect() {}, drawImage() {}, fillText(text) { texts.push(text); }};
document.createElement = () => ({getContext: () => ctx, toDataURL: () => "data:png"});
els["big-image@2"].onerror();
assert.equal(await send(), "data:png");
assert.deepEqual(texts, ["tile 0", "UC_Cam", "UC_Cam2", "no image"]);
""",
        rows=2,
    )
