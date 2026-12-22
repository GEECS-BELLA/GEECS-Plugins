"""The same gate used by configs CI and promotion checks Canopy IR in its experiment."""

import json
from pathlib import Path

import pytest
from geecs_configurator.validation import problems

SCREEN = "scanner_configs/experiments/Test/screens/power.screen.json"
PANEL = "scanner_configs/experiments/Test/panel_devices.yaml"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    folder = (tmp_path / SCREEN).parent
    folder.mkdir(parents=True)
    (tmp_path / PANEL).write_text("devices:\n  supply: {family: easydriver}\n")
    geometry = dict(x=0, y=0, width=150, height=30)
    node = dict(
        id="set",
        type="geecs-set",
        geometry=geometry,
        props=dict(
            target="geecs://supply/current_sp",
            readback="geecs://supply/current",
            label="Current",
        ),
    )
    doc = dict(
        schemaVersion="1.0",
        kind="screen",
        id="power",
        metadata=dict(
            title="Power", size=dict(width=150, height=30), source=dict(type="test")
        ),
        macros=[],
        root=node,
    )
    (tmp_path / SCREEN).write_text(json.dumps(doc))
    return tmp_path


def test_registry_check_and_recheck(tree: Path) -> None:
    assert problems(tree, [SCREEN]) == []
    (tree / PANEL).write_text("devices:\n  supply: {family: chicane_r56}\n")
    assert "unknown role" in problems(tree, [PANEL])[0]


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("target", "geecs://supply/current", "not writable"),
        ("target", "geecs://supply/current_sp/m2", "axis"),
        ("target", "bare:PV", "does not match"),
        ("readback", "geecs://supply/reset", "not readable"),
        ("unrecognised", True, "Additional properties"),
    ],
)
def test_invalid_controls(tree: Path, field: str, value: object, error: str) -> None:
    path = tree / SCREEN
    doc = json.loads(path.read_text())
    doc["root"]["props"][field] = value
    path.write_text(json.dumps(doc))
    assert error in problems(tree, [SCREEN])[0]


def test_db_candidate_is_reported_for_live_resolution(tree: Path, caplog) -> None:
    path = tree / SCREEN
    path.write_text(
        path.read_text().replace("geecs://supply/", "geecs://DatabaseDevice/")
    )
    assert problems(tree, [SCREEN]) == []
    assert "awaiting module roster resolution" in caplog.text


def test_geometry_cannot_follow_two_devices(tree: Path) -> None:
    path = tree / SCREEN
    doc = json.loads(path.read_text())
    doc["formulas"] = [
        dict(
            name="bend",
            expression="a + b",
            bindings=dict(a="geecs://a/position", b="geecs://b/position"),
        )
    ]
    doc["root"]["rules"] = [
        dict(id="move", name="move", formula="bend", default=0, targetProperty="x")
    ]
    path.write_text(json.dumps(doc))
    assert "at most one device" in problems(tree, [SCREEN])[0]


def test_invalid_json_is_an_error_on_the_gate_path(tree: Path) -> None:
    (tree / SCREEN).write_text("{")
    assert SCREEN in problems(tree, [SCREEN])[0]


def test_panel_permission_and_widget_rules(tree: Path) -> None:
    (tree / PANEL).write_text(
        "devices:\n  supply: {family: easydriver, allow: [output]}\n"
    )
    assert "not enabled" in problems(tree, [SCREEN])[0]
    path = tree / SCREEN
    doc = json.loads(path.read_text())
    doc["root"]["rules"] = [
        {
            "id": "bad",
            "name": "bad",
            "targetProperty": "target",
            "formula": "bend",
            "default": 0,
        }
    ]
    path.write_text(json.dumps(doc))
    assert "targetProperty" in problems(tree, [SCREEN])[0]


def test_home_refuses_deleting_the_last_screen_format(tree: Path) -> None:
    folder = (tree / SCREEN).parent
    home = folder.parent / "home.yaml"
    home.write_text("schema_version: 1\nareas: [{title: Area, screens: [power]}]\n")
    old = SCREEN.removesuffix(".screen.json") + ".yaml"
    assert problems(tree, [], [old]) == []  # IR is still present
    (tree / old).write_text("schema_version: 1\ntitle: Power\ngroups: []\n")
    (tree / SCREEN).unlink()
    assert problems(tree, [], [SCREEN]) == []  # YAML still answers
    (tree / old).unlink()
    assert any("home.yaml" in error for error in problems(tree, [], [SCREEN, old]))
