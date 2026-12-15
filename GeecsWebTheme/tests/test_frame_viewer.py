"""Pin calibrated sensor coordinates and signed image samples at the shared display boundary."""

import json
import subprocess

import pytest
from geecs_web_theme import static_dir
from geecs_web_theme.testing import node_available


@pytest.mark.skipif(not node_available(), reason="node is not installed")
def test_signed_range_nonfinite_and_sensor_origin() -> None:
    program = """
const frame = require(process.argv[1]);
const rgba = new Uint8ClampedArray(16);
frame.paint([-3, 4, 7, NaN], 5, [1, 2, 3, 51, 52, 53], rgba, -2);
const geometry = {originX:10, originY:200, sw:5, sh:3, orientation:'Mirror'};
const view = {scale:2, ox:6, oy:7};
console.log(JSON.stringify([Array.from(rgba),
  frame.sensorToView(geometry, view, 11, 201),
  frame.sensorToView({...geometry, orientation:null}, view, 11, 201)]));
"""
    result = subprocess.check_output(
        ["node", "-e", program, str(static_dir() / "frame-viewer.js")], text=True
    )
    pixels, point, unknown = json.loads(result)
    assert pixels == [1, 2, 3, 255, 51, 52, 53, 255, 51, 52, 53, 255, 0, 0, 0, 0]
    assert point == [12, 9]
    assert unknown is None


@pytest.mark.skipif(not node_available(), reason="node is not installed")
def test_a_picker_is_filled_in_order_and_keeps_a_known_choice() -> None:
    """paletteOptions: every palette as an option, labelled, in order; a remembered map kept, a renamed one (NI's binary) followed to its new name, an unknown one the default."""
    program = """
globalThis.Option = function (text, value) { this.text = text; this.value = value; };
const v = require(process.argv[1]);
const select = () => ({ options: [], value: "", replaceChildren(...o) { this.options = o; } });
const kept = select(), renamed = select(), unknown = select();
v.paletteOptions(kept, "ni_binary"); v.paletteOptions(renamed, "binary"); v.paletteOptions(unknown, "no such map");
console.log(JSON.stringify({ options: kept.options.map((o) => [o.value, o.text]), kept: kept.value, renamed: renamed.value, unknown: unknown.value, ids: v.paletteNames }));
"""
    got = json.loads(subprocess.check_output(["node", "-e", program, str(static_dir() / "frame-viewer.js")], text=True))  # fmt: skip
    assert [value for value, _ in got["options"]] == got["ids"]
    assert ["ni_binary", "binary (NI)"] in got["options"] and got["kept"] == "ni_binary"
    assert got["renamed"] == "ni_binary" and got["unknown"] == got["ids"][0]
