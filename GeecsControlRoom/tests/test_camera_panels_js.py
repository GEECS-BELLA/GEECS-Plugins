"""camera_panels_rules.js under node: the document a draft saves, what keeps it from saving, the picker's cap, the order, the tiles (skipped without node)."""

from __future__ import annotations

import pytest

from tests._node import call_all, needs_node

R = "camera_panels_rules.js"
DRAFT = {"name": "amps", "title": " Amps ", "cameras": [{"camera": "UC_A", "label": " Amp A "}, {"camera": "UC_B", "label": "  "}]}  # fmt: skip


@needs_node
def test_a_draft_saves_as_the_schemas_document() -> None:
    doc, back = call_all(R, [("documentOf", [DRAFT]), ("draftOf", ["amps", {"title": "Amps", "cameras": [{"camera": "UC_A", "label": "Amp A"}, {"camera": "UC_B"}]}])])  # fmt: skip
    # trimmed, and a blank label left out (the tile reads the camera's name)
    assert doc == {"schema_version": 1, "title": "Amps", "cameras": [{"camera": "UC_A", "label": "Amp A"}, {"camera": "UC_B"}]}  # fmt: skip
    assert back == {"name": "amps", "title": "Amps", "cameras": [{"camera": "UC_A", "label": "Amp A"}, {"camera": "UC_B", "label": ""}]}  # fmt: skip


@needs_node
def test_a_tiles_saved_display_survives_a_save_from_this_page() -> None:
    shown = {"colormap": "inferno", "scale": "log", "black": 40, "white": 1800}
    doc = call_all(
        R,
        [
            (
                "documentOf",
                [
                    {
                        **DRAFT,
                        "cameras": [{"camera": "UC_A", "label": "", "display": shown}],
                    }
                ],
            )
        ],
    )[0]
    back = call_all(R, [("draftOf", ["amps", {"title": "Amps", "cameras": [{"camera": "UC_A", "display": shown}, {"camera": "UC_B", "display": None}]}])])[0]  # fmt: skip
    assert doc["cameras"] == [
        {"camera": "UC_A", "display": shown}
    ]  # never set here, never dropped
    assert back["cameras"] == [
        {"camera": "UC_A", "label": "", "display": shown},
        {"camera": "UC_B", "label": ""},
    ]


@pytest.mark.parametrize(
    "draft, opts, said",
    [
        (DRAFT, {"max": 8, "isNew": False}, []),
        (DRAFT, {"max": 8, "isNew": True, "taken": ["other"]}, []),
        ({**DRAFT, "name": ""}, {"max": 8, "isNew": True}, ["give the panel a name"]),
        ({**DRAFT, "name": "-x"}, {"max": 8, "isNew": True}, ["a name is letters, digits, _ . and -, starting with a letter or digit"]),
        (DRAFT, {"max": 8, "isNew": True, "taken": ["amps"]}, ["amps already exists: choose it from the list, or another name"]),
        ({**DRAFT, "name": ""}, {"max": 8, "isNew": False}, []),  # a saved panel keeps its name
        ({**DRAFT, "title": "  "}, {"max": 8, "isNew": False}, ["give the panel a title"]),
        ({**DRAFT, "cameras": []}, {"max": 8, "isNew": False}, ["choose at least one camera"]),
        (DRAFT, {"max": 1, "isNew": False}, ["at most 1 cameras"]),
    ],
)  # fmt: skip
@needs_node
def test_what_keeps_a_draft_from_saving(
    draft: dict, opts: dict, said: list[str]
) -> None:
    assert call_all(R, [("problems", [draft, opts])]) == [said]


@needs_node
def test_the_picker_adds_at_the_end_up_to_the_most_and_takes_out() -> None:
    a = [{"camera": "UC_A", "label": "x"}]
    added, full, taken = call_all(R, [("toggle", [a, "UC_B", 8]), ("toggle", [a, "UC_B", 1]), ("toggle", [a, "UC_A", 8])])  # fmt: skip
    assert added == [{"camera": "UC_A", "label": "x"}, {"camera": "UC_B", "label": ""}]
    assert full == a  # no room: unchanged
    assert taken == []


@needs_node
def test_a_camera_moves_by_one_place_and_holds_at_the_ends() -> None:
    abc = [{"camera": c, "label": ""} for c in "ABC"]
    later, first, last = call_all(
        R, [("move", [abc, 0, 1]), ("move", [abc, 0, -1]), ("move", [abc, 2, 1])]
    )
    assert [t["camera"] for t in later] == ["B", "A", "C"]
    assert first == abc and last == abc


@pytest.mark.parametrize(
    "n, shape", [(0, (0, 0)), (1, (1, 1)), (4, (1, 4)), (5, (2, 4)), (8, (2, 4))]
)
@needs_node
def test_tiles_are_four_to_a_row(n: int, shape: tuple[int, int]) -> None:
    (g,) = call_all(R, [("grid", [n, 4])])
    assert (g["rows"], g["columns"]) == shape
