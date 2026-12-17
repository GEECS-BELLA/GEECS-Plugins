"""camera_panel_view_rules.js under node: a tile's state and words, its remembered display, crosshair 1's place (skipped without node)."""

from __future__ import annotations

from typing import Any

import pytest

import json

from tests._node import call_all, needs_node, run

R = "camera_panel_view_rules.js"
URL = "https://relay.test/frame/UC_A"


@pytest.mark.parametrize(
    "inputs, state, why",
    [
        ({"problem": "not a camera of this experiment", "relay": ""}, "failed", "not a camera of this experiment"),
        ({"relay": ""}, "unknown", "unavailable: no frame relay is mapped for this camera"),
        ({"relay": URL, "error": "relay unreachable"}, "failed", "no frame: relay unreachable"),
        ({"relay": URL, "frame": False}, "degraded", "no frame yet"),
        ({"relay": URL, "frame": True, "age": 4.2}, "degraded", "held frame"),
        ({"relay": URL, "frame": True, "age": -2}, "degraded", "check source clock"),
        ({"relay": URL, "frame": True, "age": 0.8}, "ok", ""),
    ],
)  # fmt: skip
@needs_node
def test_a_tiles_state_and_words(inputs: dict[str, Any], state: str, why: str) -> None:
    assert call_all(R, [("tileState", [inputs])]) == [{"state": state, "why": why}]


@needs_node
def test_a_cameras_display_is_remembered_and_a_bad_one_falls_back() -> None:
    maps = ["grey", "inferno"]
    blank = {"cmap": None, "level": None, "black": None, "scale": "linear", "hide": []}
    got = call_all(R, [
        ("displayKey", ["UC_A"]),
        ("storedDisplay", ['{"cmap": "inferno", "level": 800, "black": 40, "scale": "log", "hide": [3, 1, 3, -1, "x"]}', maps]),
        ("storedDisplay", ['{"cmap": "inferno", "level": 800}', maps]),  # a display remembered before black and scale
        ("storedDisplay", ['{"cmap": "nope", "level": -3, "black": 40, "scale": "cube", "hide": 2}', maps]),
        ("storedDisplay", ["not json", maps]), ("storedDisplay", ["[1]", maps]), ("storedDisplay", [None, maps]),
    ])  # fmt: skip
    assert got[0] == "geecs-control-room:camera-panel:UC_A:display"
    assert got[1] == {
        "cmap": "inferno",
        "level": 800,
        "black": 40,
        "scale": "log",
        "hide": [1, 3],
    }
    assert got[2] == {**blank, "cmap": "inferno", "level": 800}
    assert got[3:] == [blank] * 4  # a black level only beside a white one


@needs_node
def test_the_levels_are_the_remembered_ones_held_to_the_full_scale_else_the_frames() -> (
    None
):
    auto = {"black": 12, "white": 300}
    got = call_all(R, [
        ("levelsFor", [{"level": 800, "black": 40}, auto, 4095]),
        ("levelsFor", [{"level": 9000, "black": None}, auto, 4095]),
        ("levelsFor", [{"level": 30, "black": 40}, auto, 4095]),
        ("levelsFor", [{"level": None, "black": None}, auto, 4095]),
    ])  # fmt: skip
    assert got == [
        {"black": 40, "white": 800},
        {"black": 0, "white": 4095},
        {"black": 40, "white": 41},
        auto,
    ]


@needs_node
def test_a_crosshairs_role_is_its_number_and_field() -> None:
    got = call_all(R, [("crosshairRole", [r]) for r in ("crosshair1_x", "crosshair12_shape", "crosshair2_name", "crosshair0_x", "crosshair1_colour", "transform", None)])  # fmt: skip
    assert got == [
        {"n": 1, "key": "x"},
        {"n": 12, "key": "shape"},
        {"n": 2, "key": "name"},
        None,
        None,
        None,
        None,
    ]


@needs_node
def test_a_crosshair_sits_at_its_pixels_middle_and_is_never_smaller_than_eight_pixels() -> (
    None
):
    view = {"scale": 0.5, "ox": 10, "oy": 20}
    on = {"use": 1, "x": 100, "y": 40, "sx": 10, "sy": 200, "r": 255, "g": 0, "b": 0}
    got = call_all(R, [
        ("crosshair", [on, view, 400, 300]), ("crosshair", [{**on, "use": 0}, view, 400, 300]),
        ("crosshair", [{**on, "x": 400}, view, 400, 300]), ("crosshair", [{**on, "r": None}, view, 400, 300]),
        ("crosshair", [{**on, "name": " Laser "}, view, 400, 300, 3, True]),
    ])  # fmt: skip
    assert got[0] == {
        "n": 1,
        "name": "1",
        "box": False,
        "cx": 60.25,
        "cy": 40.25,
        "halfX": 8,
        "halfY": 50,
        "colour": "#ff0000",
    }
    assert got[1:3] == [None, None]  # off, outside the image
    assert (
        got[3]["colour"] is None
    )  # a colour not read: the page's accent, as on the camera page
    assert (got[4]["n"], got[4]["name"], got[4]["box"]) == (3, "Laser", True)


@needs_node
def test_the_beams_centre_is_the_weighted_middle_of_its_upper_half() -> None:
    # a 5 x 3 frame, the beam at x 3, y 1, its right neighbour half as bright; a lone dim pixel left out
    full = [0, 0, 0, 0, 0, 0, 30, 0, 100, 50, 0, 0, 0, 0, 0]
    got = call_all(R, [
        ("beamCentre", [full, 5, 3, 0, None, 5, 3]),
        ("beamCentre", [[5] * 15, 5, 3, 10, None, 5, 3]),  # nothing above black
        # a binned overview: bins of 2, the bin at column 1, row 0 of a 6 x 4 sensor
        ("beamCentre", [[0, 900, 0, 0, 0, 0], 3, 2, 0, {"step": 2, "left": 0, "top": 0, "width": 6, "height": 4}, 6, 4]),
    ])  # fmt: skip
    assert got[0] == {"x": 3, "y": 1}  # (3 * 100 + 4 * 50) / 150 = 3.33
    assert got[1] is None
    assert got[2] == {
        "x": 3,
        "y": 1,
    }  # the bin's sensor pixels 2-3 and 0-1: its middle (2.5, 0.5), rounded


@needs_node
def test_the_mark_is_remembered_with_its_orientation_and_measures_the_beam() -> None:
    got = call_all(R, [
        ("referenceKey", ["UC_A"]),
        ("storedReference", ['{"x": 10, "y": 4, "orientation": "Rot90"}']),
        ("storedReference", ['{"x": 10.5, "y": 4, "orientation": "Rot90"}']), ("storedReference", ['{"x": 10, "y": 4}']),
        ("storedReference", ["nope"]), ("storedReference", [None]),
        ("offsetWords", [{"x": 13, "y": 2}, {"x": 10, "y": 4}]), ("offsetWords", [{"x": 10, "y": 4}, {"x": 10, "y": 4}]),
        ("offsetWords", [None, {"x": 10, "y": 4}]),
    ])  # fmt: skip
    assert got[0] == "geecs-control-room:camera-panel:UC_A:mark"
    assert got[1] == {"x": 10, "y": 4, "orientation": "Rot90"}
    assert got[2:6] == [None] * 4
    assert got[6:] == ["beam +3, −2 px from mark", "beam 0, 0 px from mark", ""]


@needs_node
def test_the_readout_and_a_snapshots_name_and_caption() -> None:
    when = [2026, 12, 16, 9, 3, 7]
    got = call_all(R, [
        ("readoutWords", [{"x": 12, "y": 40, "value": 812}, True]), ("readoutWords", [{"x": 1, "y": 2, "value": 3}, False]),
        ("readoutWords", [None, True]),
        ("snapshotName", ["UC_A", when]), ("snapshotName", ["Amp chain / north?", when]),
        ("snapshotCaption", [{"label": "Amp 2", "camera": "UC_Amp2", "number": "7", "date": when, "cmap": "grey", "low": 0, "high": 812, "scale": "log"}]),
        ("snapshotCaption", [{"label": "UC_A", "camera": "UC_A", "number": None, "date": when, "cmap": "grey", "low": 0, "high": 0, "scale": "linear"}]),
    ])  # fmt: skip
    assert got[:3] == ["x 12 y 40 · bin peak 812", "x 1 y 2 · 3", ""]
    assert got[3:5] == [
        "UC_A 2026-12-16 09-03-07.png",
        "Amp chain _ north_ 2026-12-16 09-03-07.png",
    ]
    assert got[5] == "Amp 2 (UC_Amp2) · frame 7 · 2026-12-16 09:03:07 · grey 0–812 log"
    assert got[6] == "UC_A · no frame · 2026-12-16 09:03:07 · grey 0–0 linear"


@needs_node
def test_a_crosshair_needs_only_its_place_and_a_frames_levels_match_the_viewers() -> (
    None
):
    view = {"scale": 1, "ox": 0, "oy": 0}
    data = list(range(1000)) + [4095]
    got = call_all(R, [
        ("crosshair", [{"use": 1, "x": 5, "y": 5}, view, 10, 10]), ("crosshair", [{"use": 1, "x": None, "y": 5}, view, 10, 10]),
        ("frameLevels", [data, 4095, [0] * 4096]),
    ])  # fmt: skip
    assert (got[0]["halfX"], got[0]["halfY"], got[0]["colour"]) == (8, 8, None)
    assert got[1] is None
    assert got[2] == {
        "black": 1,
        "white": 999,
    }  # the 0.1 % and 99.9 % points of 1001 values
    # the same as the theme's own auto levels (GeecsFrameViewer.autoLevels over its histogram)
    theirs = run(
        R,
        "const V = globalThis.GeecsFrameViewer, d = "
        + json.dumps(data)
        + "; console.log(JSON.stringify(V.autoLevels(V.histogram(d, 4095), 4095)));",
    )
    assert theirs == got[2]


@needs_node
def test_a_panels_saved_display_reads_writes_and_compares() -> None:
    maps = ["grey", "inferno"]
    got = call_all(R, [
        ("panelDisplay", [{"colormap": "inferno", "scale": "log", "black": 40, "white": 1800}, maps]),
        ("panelDisplay", [{"colormap": "nope", "scale": "linear", "white": 900}, maps]),  # unknown map: the default; no black: 0
        ("panelDisplay", [{"scale": "sqrt"}, maps]), ("panelDisplay", [None, maps]),
        ("displayDocument", [{"cmap": "inferno", "scale": "log", "level": 1800, "black": 40}]),
        ("displayDocument", [{"cmap": None, "scale": "linear", "level": None, "black": None}]),
        ("displayDocument", [{"cmap": None, "scale": "linear", "level": 30, "black": 40}]),  # held above black
        ("sameShown", [{"cmap": "inferno", "scale": "log", "level": 1800, "black": 40, "hide": [1]}, {"cmap": "inferno", "scale": "log", "level": 1800, "black": 40}]),
        ("sameShown", [{"cmap": None, "scale": "linear", "level": None, "black": 7}, {"cmap": None, "scale": "linear", "level": None, "black": None}]),
        ("sameShown", [{"cmap": None, "scale": "log", "level": None, "black": None}, {"cmap": None, "scale": "linear", "level": None, "black": None}]),
        ("panelDisplayKey", ["amps", "UC_A"]),
    ])  # fmt: skip
    assert got[0] == {"cmap": "inferno", "scale": "log", "level": 1800, "black": 40}
    assert got[1] == {"cmap": None, "scale": "linear", "level": 900, "black": 0}
    assert (
        got[2] == {"cmap": None, "scale": "sqrt", "level": None, "black": None}
        and got[3] is None
    )
    assert got[4] == {"scale": "log", "colormap": "inferno", "black": 40, "white": 1800}
    assert got[5] == {"scale": "linear"} and got[6] == {
        "scale": "linear",
        "black": 40,
        "white": 41,
    }
    assert got[7:10] == [
        True,
        True,
        False,
    ]  # the crosshairs hidden aside; an auto black ignored; the scale counts
    assert got[10] == "geecs-control-room:camera-panel:amps:UC_A:panel-display"


@needs_node
def test_a_saved_panel_is_known_for_the_one_drawn() -> None:
    tiles = [
        {"camera": "UC_A", "label": "A", "display": {"scale": "log", "white": 900}},
        {"camera": "UC_B", "label": "UC_B", "display": None},
    ]
    panel = {"title": "Amps", "cameras": [{"camera": "UC_A", "label": "A", "display": {"colormap": None, "scale": "log", "black": None, "white": 900}}, {"camera": "UC_B", "label": None, "display": None}]}  # fmt: skip
    moved = {**panel, "cameras": [panel["cameras"][1], panel["cameras"][0]]}
    relabelled = {
        **panel,
        "cameras": [{**panel["cameras"][0], "label": "Amp A"}, panel["cameras"][1]],
    }
    redisplayed = {
        **panel,
        "cameras": [
            {**panel["cameras"][0], "display": {"scale": "linear", "white": 900}},
            panel["cameras"][1],
        ],
    }
    got = call_all(R, [("panelIsDrawn", [p, "Amps", tiles]) for p in (panel, moved, relabelled, redisplayed, None)] + [("panelIsDrawn", [panel, "Other", tiles])])  # fmt: skip
    assert got == [True, False, False, False, False, False]


@needs_node
def test_the_grid_is_as_large_as_fits_with_no_tile_taller_than_its_image() -> None:
    base = {"columns": 4, "rowFixed": 36, "gap": 6, "margin": 2}
    got = call_all(R, [
        # wide images in a tall space: the width decides, the rows only as tall as the images
        ("gridLayout", [{**base, "aspects": [0.25] * 4, "availW": 1200, "availH": 700}]),
        # tall images: the height decides, the columns narrower than the width allows
        ("gridLayout", [{**base, "aspects": [3, 3, 3, 3], "availW": 1200, "availH": 700}]),
        # six tiles, two rows, each row as tall as its tallest; an unknown shape taken as the known ones' middle
        ("gridLayout", [{**base, "aspects": [0.5, 1, None, 0.5, 0.5, 0.5], "availW": 1200, "availH": 700}]),
        # a tile's borders narrow its frame
        ("gridLayout", [{**base, "aspects": [0.25] * 4, "availW": 1200, "availH": 700, "border": 4}]),
        # an extreme shape never passes the space (no least width to overflow it)
        ("gridLayout", [{**base, "aspects": [50], "columns": 1, "availW": 1200, "availH": 700}]),
    ])  # fmt: skip
    wide, tall, two, bordered, extreme = got
    assert (wide["w"], wide["heights"], wide["height"]) == (
        295,
        [112],
        112,
    )  # 36 + 291 × 0.25 + 4, rounded down
    assert (
        tall["w"] == 224 and tall["heights"] == [700] and tall["width"] == 4 * 224 + 18
    )  # (700 - 40) / 3 + 4
    assert (
        len(two["heights"]) == 2
        and two["heights"][0] > two["heights"][1]
        and two["height"] <= 700
    )
    assert bordered["heights"] == [111]  # 36 + (295 - 4 - 4) × 0.25 + 4, rounded down
    assert extreme["height"] <= 700 and extreme["width"] <= 1200


@needs_node
def test_a_shared_change_keeps_each_cameras_share_of_its_full_scale() -> None:
    got = call_all(R, [
        ("sharedDisplay", [{"cmap": "inferno", "scale": "log"}, 4095, 65535]),
        ("sharedDisplay", [{"level": 2000, "black": 100}, 4095, 65535]),
        ("sharedDisplay", [{"level": None, "black": None}, 4095, None]),  # auto: shared, full scale or not
        ("sharedDisplay", [{"level": 2000, "black": 100}, 4095, None]),  # no frame yet: levels left out
        ("sharedDisplay", [{"hide": [1]}, 4095, 4095]),  # the crosshairs hidden never shared
        ("sharedDisplay", [{"level": 4095, "black": 4094}, 4095, 255]),  # held inside the full scale, white above black
    ])  # fmt: skip
    assert got[0] == {"cmap": "inferno", "scale": "log"}
    assert got[1] == {
        "black": round(100 / 4095 * 65535),
        "level": round(2000 / 4095 * 65535),
    }
    assert got[2] == {"level": None, "black": None} and got[3] == {} and got[4] == {}
    assert got[5] == {"black": 254, "level": 255}
