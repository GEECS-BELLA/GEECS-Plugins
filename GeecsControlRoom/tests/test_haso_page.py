"""The HASO page over GeecsCanopy's own module: one sensor of two devices, with LIFT and without, its camera named, unnamed or not answering."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from geecs_canopy.testing import PANELS, POLICY, live, write_documents
from geecs_schemas import load_families

from tests.test_module_contract import put, room  # noqa: F401 - the fixture

REGISTRY = "schema_version: 1\ndevices:\n  U_Haso: {kind: aravis_camera, trigger_source: line1, template: haso_camera}\n"  # fmt: skip
LIFT = ", ".join(n for n in load_families()["live_wavefront"].role_names() if n.startswith("lift_"))  # fmt: skip
ROWS = (
    PANELS
    + f"""\
  haso: {{family: live_wavefront, prefix: "bench:haso:", camera: U_Haso}}
  plain: {{family: live_wavefront, prefix: "bench:plain:", camera: U_Haso, omit: [{LIFT}]}}
  alone: {{family: live_wavefront, prefix: "bench:alone:"}}
  wrong: {{family: live_wavefront, prefix: "bench:wrong:", camera: plain}}
  lost: {{family: live_wavefront, prefix: "bench:lost:", camera: Nowhere}}
"""
)
GRANTS = POLICY + "  - {operators: [ann], families: [haso_camera, live_wavefront]}\n"


@pytest.fixture
def haso(room, tmp_path: Path):  # noqa: F811
    write_documents(tmp_path, registry=REGISTRY, panels=ROWS, policy=GRANTS)
    return room


def _views(text: str) -> list[str]:
    return re.findall(r'data-view="(\w+)"', text)


def _camera(text: str) -> str:
    """The markup of the camera's part of the rail."""
    return re.search(r'<div class="of-camera" data-of="camera">(.*?)<p class="shared', text, re.S)[1]  # fmt: skip


async def test_one_page_draws_the_wavefront_and_its_camera(haso) -> None:
    r = await haso.client.get("/device/haso/haso")
    text = r.text
    assert r.status_code == 200
    assert _views(text) == ["phase_map", "raw_phase_map", "intensity_map", "slopes_x_map", "slopes_y_map", "spots"]  # fmt: skip
    assert 'data-view="phase_map" data-units="um" aria-pressed="true"' in text
    assert 'data-map-url="/api/devices/haso/map" data-camera="U_Haso"' in text
    # the camera's acquisition, by its own family's panel, under its own mark; none of it outside
    own = _camera(text)
    drawn = set(re.findall(r'data-role="(\w+)"', own))
    assert drawn == {"acquire", "exposure", "period", "gain", "trigger_mode", "trigger_delay"}  # fmt: skip
    rest = text.replace(own, "").split('<details class="disc roles-all">')[0]
    assert not {"exposure", "gain", "trigger_mode"} & set(re.findall(r'data-role="(\w+)"', rest))  # fmt: skip
    # the wavefront's settings, all of them
    family = load_families()["live_wavefront"]
    assert {x.name for x in family.roles if x.writable} <= set(re.findall(r'data-role="(\w+)"', rest))  # fmt: skip
    assert "The settings below are shared" in text and "never change how a scan is analysed" in text  # fmt: skip
    assert 'data-source="lift"' in text and 'id="lift-line"' in text
    # no record's name is in the page's markup but where the module gives it: none of the IOCs' suffixes
    page = Path(__file__).parents[1] / "geecs_control_room"
    ours = "".join((page / p).read_text() for p in ("templates/device_haso.html", "static/haso.js", "static/haso_rules.js", "maps.py"))  # fmt: skip
    assert "_RBV" not in ours and "Pupil:" not in ours and "Lift:" not in ours


async def test_a_sensor_without_lift_has_none_of_it(haso) -> None:
    text = (await haso.client.get("/device/haso/plain")).text
    assert "lift_" not in text and "data-source" not in text and "lift-line" not in text
    assert len(_views(text)) == 6 and "Compute LIFT" not in text


async def test_a_wavefront_whose_row_names_no_camera_draws_without_one(haso) -> None:
    text = (await haso.client.get("/device/haso/alone")).text
    assert _views(text)[-1] == "slopes_y_map" and "data-of" not in text and "data-camera" not in text  # fmt: skip


async def test_a_camera_the_module_does_not_serve_is_said_and_the_rest_draws(haso) -> None:  # fmt: skip
    r = await haso.client.get("/device/haso/lost")
    assert r.status_code == 200 and "Acquisition not drawn" in r.text
    assert (
        "Nowhere is not a camera in this experiment" in r.text
        and "data-camera" not in r.text
    )
    assert 'data-view="phase_map"' in r.text  # fmt: skip


async def test_a_row_naming_another_kind_of_device_draws_none_of_its_controls(haso) -> None:  # fmt: skip
    text = (await haso.client.get("/device/haso/wrong")).text
    assert "plain is not a camera in this experiment" in text and "data-camera" not in text  # fmt: skip


async def test_the_cameras_controls_are_refused_while_a_scan_holds_it_and_the_wavefronts_are_not(haso) -> None:  # fmt: skip
    roles = {d: {r["role"]: r for r in (await haso.client.get(f"/api/devices/{d}")).json()["roles"]} for d in ("U_Haso", "haso")}  # fmt: skip
    hare, lock = haso.env.hare, roles["U_Haso"]["lock"]["pv"]
    hare.values[lock], hare.meta[lock] = live(1), {"enumChoices": ["Free", "Locked"]}
    hare.meta[roles["haso"]["pupil_left"]["writePv"]] = {"controlLow": 0.0, "controlHigh": 13.8}  # fmt: skip
    status, body = await put(haso, "U_Haso", role="exposure", value=0.001)
    assert (status, body["code"]) == (423, "run_lock_held")
    assert (await put(haso, "haso", role="pupil_left", value=2.5))[0] == 200
    assert (await put(haso, "haso", role="lift_compute", value=1))[0] == 200
    # the sensor's size bounds an edge, from the record's own limits
    assert (await put(haso, "haso", role="pupil_left", value=99))[1]["code"] == "out_of_bounds"  # fmt: skip
    hare.values[lock] = live(0)
    assert (await put(haso, "U_Haso", role="exposure", value=0.001))[0] == 200


async def test_a_hasos_camera_has_a_camera_page_of_its_own_with_a_crop_no_one_can_change(haso) -> None:  # fmt: skip
    r = await haso.client.get("/device/camera/U_Haso")
    assert r.status_code == 200 and 'data-title="Acquisition"' in r.text
    roles = {x["role"]: x for x in (await haso.client.get("/api/devices/U_Haso")).json()["roles"]}  # fmt: skip
    assert roles["min_x"]["writePv"] is None
    other = await haso.client.get("/device/haso/U_Haso")
    assert other.status_code == 422 and "Open it as a camera" in other.text
    # the wavefront's maps are never JSON: the arrays route has none of them
    assert (await haso.client.get("/api/devices/haso/arrays")).status_code == 404
