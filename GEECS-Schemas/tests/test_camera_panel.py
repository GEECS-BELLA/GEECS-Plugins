"""CameraPanel: up to 8 cameras by registry name, each once; which names are cameras is the registry's."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from geecs_schemas import (
    CAMERA_PANEL_MAX,
    CameraPanel,
    NativeDevices,
    PanelDevices,
    registry_cameras,
)


def _panel(n: int) -> dict:
    return {"title": "Amps", "cameras": [{"camera": f"UC_Cam{i}"} for i in range(n)]}


def test_a_panel_round_trips() -> None:
    shown = {"colormap": "inferno", "scale": "log", "black": 40, "white": 1800}
    doc = {"schema_version": 1, "title": "Amplifier chain", "cameras": [{"camera": "UC_Amp2", "label": "Amp 2 input", "display": shown}, {"camera": "UC_Amp4", "label": None, "display": None}]}  # fmt: skip
    panel = CameraPanel.model_validate(doc)
    assert panel.model_dump(mode="json") == doc
    assert CameraPanel.tier == "operator"


@pytest.mark.parametrize("n", [1, CAMERA_PANEL_MAX])
def test_one_to_eight_cameras(n: int) -> None:
    assert len(CameraPanel.model_validate(_panel(n)).cameras) == n


@pytest.mark.parametrize(
    "doc, why",
    [
        (_panel(0), "at least 1"),
        (_panel(CAMERA_PANEL_MAX + 1), "at most 8"),
        ({"title": "A", "cameras": [{"camera": "UC_A"}, {"camera": "UC_B"}, {"camera": "UC_A"}]}, "named twice: UC_A"),
        ({"title": "", "cameras": [{"camera": "UC_A"}]}, "at least 1 character"),
        ({"title": "A", "cameras": [{"camera": "UC/A"}]}, "one URL path segment"),
        ({"title": "A", "cameras": [{"camera": "UC_A", "label": ""}]}, "at least 1 character"),
        ({"title": "A", "cameras": [{"camera": "UC_A", "url": "http://relay/frame/UC_A"}]}, "extra"),  # never a URL
    ],
)  # fmt: skip
def test_a_bad_panel_is_refused(doc: dict, why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        CameraPanel.model_validate(doc)


def test_the_registrys_cameras_are_its_camera_family_devices() -> None:
    """A device of a camera family in either file is a camera (the native entry's family first); one the files give different families is not."""
    native = NativeDevices.model_validate(
        {
            "devices": {
                "UC_Cam": {"kind": "aravis_camera", "trigger_source": "software"},
                "UC_Relabelled": {"kind": "aravis_camera", "trigger_source": "line1"},
                "UC_Rowed": {"kind": "aravis_camera", "trigger_source": "line0"},
                "U_Scope": {"kind": "array_detector", "trigger_source": "external", "template": "scope_contract"},
                "U_Stage": {"kind": "epics_motor", "axes": ["x"]},
            }
        }
    )  # fmt: skip
    panel = PanelDevices.model_validate(
        {
            "devices": {
                "UC_Relabelled": {"family": "plc_dio"},  # the two files disagree: no kind's
                "UC_Rowed": {"family": "ad_camera_chain"},
                "UC_Bench": {"family": "ad_camera_chain", "prefix": "BENCH:cam:"},  # the panel file's alone
                "U_Supply": {"family": "easydriver", "prefix": "BENCH:ps:"},
            }
        }
    )  # fmt: skip
    assert registry_cameras(native, panel) == {"UC_Cam", "UC_Rowed", "UC_Bench"}
    assert registry_cameras(native, PanelDevices()) == {"UC_Cam", "UC_Relabelled", "UC_Rowed"}  # fmt: skip


@pytest.mark.parametrize(
    "display, why",
    [
        ({"black": 40}, "a black level needs a white level"),
        ({"black": 900, "white": 900}, "must be above the black level"),
        ({"scale": "cube"}, "'linear', 'sqrt' or 'log'"),
        ({"white": 0}, "greater than or equal to 1"),
        ({"colormap": ""}, "at least 1 character"),
        ({"colour": "grey"}, "Extra inputs are not permitted"),
    ],
)  # fmt: skip
def test_a_tiles_display_holds_its_levels_in_order(display: dict, why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        CameraPanel.model_validate(
            {"title": "A", "cameras": [{"camera": "UC_A", "display": display}]}
        )


def test_a_tiles_display_may_be_only_a_map_or_a_white_level() -> None:
    for display in ({"colormap": "viridis"}, {"white": 1200}, {}):
        tile = CameraPanel.model_validate(
            {"title": "A", "cameras": [{"camera": "UC_A", "display": display}]}
        ).cameras[0]
        assert tile.display is not None and tile.display.scale == "linear"
