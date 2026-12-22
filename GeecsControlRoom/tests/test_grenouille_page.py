"""The GRENOUILLE page over GeecsCanopy's own module: one instrument of three devices, its cameras named, unnamed or not answering."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from geecs_canopy.testing import PANELS, POLICY, live, write_documents

from tests.test_module_contract import put

REGISTRY = "schema_version: 1\ndevices:\n  U_Trace: {kind: aravis_camera, trigger_source: line1}\n  U_Beam: {kind: aravis_camera, trigger_source: line1}\n"  # fmt: skip
ROWS = (
    PANELS
    + """\
  frog: {family: live_frog, prefix: "bench:frog:", camera: U_Trace, beam_camera: U_Beam}
  one: {family: live_frog, prefix: "bench:one:", camera: U_Trace}
  alone: {family: live_frog, prefix: "bench:alone:"}
  lost: {family: live_frog, prefix: "bench:lost:", camera: Nowhere, beam_camera: U_Beam}
"""
)
GRANTS = POLICY + "  - {operators: [ann], families: [ad_camera_chain]}\n"


@pytest.fixture
def frog(room, tmp_path: Path):
    write_documents(tmp_path, registry=REGISTRY, panels=ROWS, policy=GRANTS)
    room.root = tmp_path
    return room


def _curves(pv: str):
    async def arrays(pvs: list[str]) -> list[list[float]]:
        assert pvs == [pv]  # the sample has a route of its own
        return [[7.0, 31.0, float("nan"), 1.0]]

    return arrays


def _views(text: str) -> list[str]:
    return re.findall(r'data-view="(\w+)"', text)


def _of(text: str, view: str) -> set[str]:
    """The roles drawn in one camera's part of the rail."""
    own = re.search(rf'<div class="of-camera" data-of="{view}".*?<div class="out" id="{view}-out"', text, re.S)[0]  # fmt: skip
    return set(re.findall(r'data-role="(\w+)"', own))


async def test_one_page_draws_the_pulse_and_both_cameras(frog) -> None:
    r = await frog.client.get("/device/grenouille/frog")
    text = r.text
    assert r.status_code == 200
    assert _views(text) == ["temporal", "spatial"]
    for view, name in (("temporal", "U_Trace"), ("spatial", "U_Beam")):
        assert f'data-of="{view}" data-camera="{name}"' in text
        assert _of(text, view) == {"acquire", "exposure", "period", "gain", "trigger_mode", "trigger_delay"}  # fmt: skip
        assert f'/device/camera/{name}"' in text
    assert "Temporal camera" in text and "Spatial camera" in text
    ids = re.findall(r'\bid="([^"]+)"', text)
    assert len(ids) == len(set(ids))  # two cameras of one family, no id twice
    pane = text.split('<div class="pane">')[1].split('<details class="disc roles-all">')[0]  # fmt: skip
    assert re.findall(r'class="live" data-role="(\w+)"', pane)[0] == "pulse_width"
    assert 'data-arrays-url="/api/devices/frog/arrays" data-sample-url="/api/devices/frog/sample"' in text  # fmt: skip
    # no record's name is in the page but where the module gives it
    page = Path(__file__).parents[1] / "geecs_control_room"
    ours = "".join((page / p).read_text() for p in ("templates/device_grenouille.html", "static/grenouille.js", "static/grenouille_rules.js"))  # fmt: skip
    assert not re.search(r"\w_RBV(?!,| \()", ours.replace("CurvesLayout_RBV", ""))


async def test_a_row_naming_one_camera_or_none_draws_what_it_names(frog) -> None:
    one = (await frog.client.get("/device/grenouille/one")).text
    assert _views(one) == ["temporal"] and "spatial" not in one
    alone = (await frog.client.get("/device/grenouille/alone")).text
    assert (
        _views(alone) == []
        and "data-of" not in alone
        and 'id="cmap"' not in alone
        and 'id="plot-time"' in alone
    )


async def test_a_camera_the_files_do_not_know_is_said_and_the_rest_draws(frog) -> None:
    text = (await frog.client.get("/device/grenouille/lost")).text
    assert "Temporal camera not drawn" in text and "Nowhere is not a camera" in text
    assert 'data-of="spatial" data-camera="U_Beam"' in text and "acquire" in _of(text, "spatial")  # fmt: skip


async def test_each_cameras_settings_are_refused_by_its_own_run_lock(frog) -> None:
    hare = frog.env.hare
    for name, held in (("U_Trace", 1), ("U_Beam", 0)):
        roles = (await frog.client.get(f"/api/devices/{name}")).json()["roles"]
        lock = next(r["pv"] for r in roles if r["role"] == "lock")
        hare.values[lock], hare.meta[lock] = live(held), {"enumChoices": ["Free", "Locked"]}  # fmt: skip
    status, body = await put(frog, "U_Trace", role="exposure", value=0.001)
    assert (status, body["code"]) == (423, "run_lock_held")
    assert (await put(frog, "U_Beam", role="exposure", value=0.001))[0] == 200


SETTINGS = ["iterations", "starts", "target_error", "max_time", "delay_per_pixel", "wavelength_per_pixel", "trace_center", "revert"]  # fmt: skip


async def test_the_retrievals_settings_are_the_pulses_own_in_a_closed_box(frog) -> None:
    for name in ("frog", "alone"):  # with its cameras or without
        text = (await frog.client.get(f"/device/grenouille/{name}")).text
        group = re.search(r'<details class="group fold"[^>]*data-title="Retrieval"[^>]*>.*?</details>', text, re.S)[0]  # fmt: skip
        assert not re.search(r"^<details[^>]* open", group)
        assert list(dict.fromkeys(re.findall(r'data-role="(\w+)"', group))) == SETTINGS
        assert (
            "save-recipe" not in text and "data-editor" not in text
        )  # no configurator here
    roles = {r["role"]: r for r in (await frog.client.get("/api/devices/frog")).json()["roles"]}  # fmt: skip
    assert {n for n, r in roles.items() if r["writePv"]} == set(SETTINGS)
    policy = POLICY + "  - {operators: [ann], families: [live_frog]}\n"
    write_documents(frog.root, registry=REGISTRY, panels=ROWS, policy=policy)
    assert (await put(frog, "frog", role="iterations", value=5000))[0] == 422
    status, body = await put(frog, "frog", role="iterations", value=30)
    assert status == 200, body


async def test_the_pulses_curves_are_one_array(frog) -> None:
    roles = {r["role"]: r for r in (await frog.client.get("/api/devices/frog")).json()["roles"]}  # fmt: skip
    frog.ca.arrays = _curves(roles["curves"]["pv"])
    got = (await frog.client.get("/api/devices/frog/arrays")).json()
    assert got["arrays"] == {"curves": [7.0, 31.0, None, 1.0]}  # a NaN is a gap
    other = await frog.client.get("/device/camera/frog")
    assert other.status_code == 422 and "Open it as a grenouille" in other.text
