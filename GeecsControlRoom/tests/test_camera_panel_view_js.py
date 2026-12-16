"""camera_panel_view_rules.js under node: a tile's state and words, its remembered display, crosshair 1's place (skipped without node)."""

from __future__ import annotations

from typing import Any

import pytest

from tests._node import call_all, needs_node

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
    got = call_all(R, [
        ("displayKey", ["UC_A"]),
        ("storedDisplay", ['{"cmap": "inferno", "level": 800}', maps]),
        ("storedDisplay", ['{"cmap": "nope", "level": -3}', maps]),
        ("storedDisplay", ["not json", maps]),
        ("storedDisplay", [None, maps]),
        ("levelFor", [{"level": 800}, 300, 4095]), ("levelFor", [{"level": 9000}, 300, 4095]), ("levelFor", [{"level": None}, 300, 4095]),
    ])  # fmt: skip
    assert got[0] == "geecs-control-room:camera-panel:UC_A:display"
    assert (
        got[1:5]
        == [{"cmap": "inferno", "level": 800}] + [{"cmap": None, "level": None}] * 3
    )
    assert got[5:] == [
        800,
        4095,
        300,
    ]  # remembered, held to the full scale; else the frame's own


@needs_node
def test_crosshair_one_sits_at_its_pixels_middle_and_is_never_smaller_than_eight_pixels() -> (
    None
):
    view = {"scale": 0.5, "ox": 10, "oy": 20}
    on = {"use": 1, "x": 100, "y": 40, "sx": 10, "sy": 200, "r": 255, "g": 0, "b": 0}
    got = call_all(R, [
        ("crosshair", [on, view, 400, 300]), ("crosshair", [{**on, "use": 0}, view, 400, 300]),
        ("crosshair", [{**on, "x": 400}, view, 400, 300]), ("crosshair", [{**on, "r": None}, view, 400, 300]),
    ])  # fmt: skip
    assert got[0] == {
        "cx": 60.25,
        "cy": 40.25,
        "halfX": 8,
        "halfY": 50,
        "colour": "#ff0000",
    }
    assert got[1:] == [None, None, None]  # off, outside the image, a value not live
