"""The device pages: the picker lists the registry by kind, a page resolves its device with the module, and every misfit is a pane."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from geecs_control_room.app import create_app
from geecs_schemas import load_families

from geecs_control_room.device_pages import (
    GRID_MIN,
    KINDS,
    auto_panel,
    drawn_panel,
    page_panel,
    registered,
)
from geecs_control_room.home import launcher
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings

_NATIVE = """schema_version: 1
devices:
  Cam1: {kind: aravis_camera, trigger_source: line0}
  Mot1: {kind: epics_motor, axes: [m1, m2]}
"""
_PANEL = """schema_version: 1
devices:
  Cam2: {family: ad_camera_chain, omit: [image], labels: {exposure: Shutter}}
  ps1: {family: easydriver}
"""
_ROSTER = [
    {"name": "Cam1", "family": "ad_camera_chain", "state": "live"},
    {"name": "Mot1", "family": "motor_record", "state": "stale"},
    {"name": "Cam2", "family": "ad_camera_chain", "state": "error"},
    {"name": "U_DB", "family": "PhantomCamera", "source": "gateway", "state": "live"},
]


def _body(name: str) -> dict:
    d = next(d for d in _ROSTER if d["name"] == name)
    axes = ["m1", "m2"] if name == "Mot1" else []
    roles = [{"role": "desc", "axis": a, "label": "description"} for a in axes]
    if name == "Cam2":  # as the module resolves it: image omitted, exposure relabelled
        roles = [{"role": "exposure", "axis": None, "label": "Shutter"}, {"role": "cam1_counter", "axis": None, "label": "camera frames"}]  # fmt: skip
    return d | {"axes": axes, "heartbeat": "live", "roles": roles}


@pytest.fixture
def folder(settings: Settings) -> Path:
    folder = settings.experiment_dir
    folder.mkdir(parents=True)
    (folder / "native_devices.yaml").write_text(_NATIVE)
    (folder / "panel_devices.yaml").write_text(_PANEL)
    return folder


def _room(settings: Settings, down: bool = False, refuse: int = 0) -> TestClient:
    def answer(request: httpx.Request) -> httpx.Response:
        if down:
            raise httpx.ConnectError("refused", request=request)
        if refuse:
            return httpx.Response(refuse, json={"code": "refused", "detail": "no read for this key"})  # fmt: skip
        path = request.url.path.removeprefix("/geecs/v1")
        if path == "/devices":
            return httpx.Response(200, json={"devices": _ROSTER})
        name = path.removeprefix("/devices/")
        if name not in {d["name"] for d in _ROSTER}:
            return httpx.Response(404, json={"code": "not_found", "detail": f"no device {name!r}"})  # fmt: skip
        return httpx.Response(200, json=_body(name))

    module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(answer))  # fmt: skip
    return TestClient(create_app(settings, module))


def _pane(html: str) -> tuple[str, str]:
    state, title = re.search(r'class="state" data-state="(\w+)">\s*<div class="t">([^<]*)<', html).groups()  # fmt: skip
    return state, title


def test_the_registry_lists_each_kind_from_both_files(settings: Settings, folder: Path) -> None:  # fmt: skip
    cams, problem = registered(settings, "camera")
    assert problem is None and cams == [{"name": "Cam1", "family": "ad_camera_chain"}, {"name": "Cam2", "family": "ad_camera_chain"}]  # fmt: skip
    assert [d["name"] for d in registered(settings, "motor")[0]] == ["Mot1"]
    assert [d["name"] for d in registered(settings, "supply")[0]] == ["ps1"]
    assert registered(settings, "trace")[0] == []


def test_the_roster_read_annotates_each_row_or_says_unknown(settings: Settings, folder: Path) -> None:  # fmt: skip
    with _room(settings) as c:
        body = c.get("/api/device/camera").json()
    assert body["roster"] is True and [(d["name"], d["state"], d["kit"]) for d in body["devices"]] == [("Cam1", "live", "ok"), ("Cam2", "error", "failed")]  # fmt: skip
    with _room(settings, down=True) as c:
        body = c.get("/api/device/camera").json()
    assert body["roster"] is False and {d["state"] for d in body["devices"]} == {"unknown"}  # fmt: skip
    assert body["detail"].startswith("the module did not answer")


def test_the_picker_draws_the_select_and_the_free_text_goes(settings: Settings, folder: Path) -> None:  # fmt: skip
    with _room(settings) as c:
        r = c.get("/device/camera")
        assert r.status_code == 200 and re.findall(r'<option value="(\w+)"', r.text) == ["Cam1", "Cam2"]  # fmt: skip
        assert 'name="typed"' in r.text
        go = c.get("/device/camera", params={"typed": " Bench Cam "}, follow_redirects=False)  # fmt: skip
        assert (go.status_code, go.headers["location"]) == (303, "/device/camera/Bench%20Cam")  # fmt: skip


def test_a_device_draws_its_resolved_roles_by_level(settings: Settings, folder: Path) -> None:  # fmt: skip
    with _room(settings) as c:
        r = c.get("/device/camera/Cam2")
    assert r.status_code == 200 and 'id="device-state" data-state="failed">error<' in r.text  # fmt: skip
    roles = re.findall(r'<tr data-role="(\w+)"', r.text)
    assert (
        "image" not in roles and "exposure" in roles
    )  # the panel entry omits and relabels
    assert "<td>Shutter</td>" in r.text and '<details class="disc"><summary>Expert' in r.text  # fmt: skip
    assert 'data-current="Cam2"' in r.text  # the switcher


def test_a_native_devices_page_links_to_the_restart_of_its_ioc(settings: Settings, folder: Path, tmp_path: Path) -> None:  # fmt: skip
    service = {"name": "cam2", "state": "running", "since": None, "behind": None}
    status = {"checked": "2026-12-24T10:00:00+00:00", "hosts": [{"host": "one", "ok": True, "error": None, "services": [service]}]}  # fmt: skip
    (tmp_path / "iocs.json").write_text(json.dumps(status))
    (tmp_path / "home.yaml").write_text(json.dumps({"facility": "Lab", "experiments": [{"id": "x", "title": "X"}], "server_ioc_status_file": str(tmp_path / "iocs.json")}))  # fmt: skip
    known = replace(settings, home_file=tmp_path / "home.yaml", troubleshoot_url="https://door/fix")  # fmt: skip
    with _room(known) as c:
        assert 'href="https://door/fix/restart/one/cam2"' in c.get("/device/camera/Cam2").text  # fmt: skip
        assert "Restart its IOC" not in c.get("/device/settables/U_DB").text
    with _room(settings) as c:
        assert "Restart its IOC" not in c.get("/device/camera/Cam2").text


def test_a_per_axis_device_has_a_table_per_axis(settings: Settings, folder: Path) -> None:  # fmt: skip
    with _room(settings) as c:
        r = c.get("/device/motor/Mot1")
    assert r.status_code == 200
    assert set(re.findall(r'data-axis="(\w+)"', r.text)) == {"m1", "m2"} and r.text.count("axis m") == 2  # fmt: skip


@pytest.mark.parametrize(
    "path, status, state, title",
    [
        ("/device/camera/Nope", 404, "denied", "Nope is not on the module's roster"),
        ("/device/camera/Mot1", 422, "denied", "Wrong kind: motor_record is a motor"),
        ("/device/camera/U_DB", 422, "denied", "Wrong kind: U_DB (a GEECS DB device, PhantomCamera) is a settables"),
        ("/device/pump/Cam1", 404, "error", "No device kind 'pump'"),
        ("/device/pump", 404, "error", "No device kind 'pump'"),
    ],
)  # fmt: skip
def test_a_device_the_page_cannot_draw_is_a_pane(settings: Settings, folder: Path, path: str, status: int, state: str, title: str) -> None:  # fmt: skip
    with _room(settings) as c:
        r = c.get(path)
    assert r.status_code == status and _pane(r.text) == (state, title.replace("'", "&#39;"))  # fmt: skip


def test_a_silent_module_is_stale_and_the_page_asks_again(settings: Settings, folder: Path) -> None:  # fmt: skip
    with _room(settings, down=True) as c:
        r = c.get("/device/camera/Cam1")
    assert r.status_code == 503 and _pane(r.text) == ("stale", "The module did not answer")  # fmt: skip
    assert (
        'data-recover="1"' in r.text and "<option" in r.text
    )  # the picker still draws


def test_the_home_opens_a_kinds_picker(settings: Settings, folder: Path) -> None:  # fmt: skip
    (folder / "home.yaml").write_text("device_pages:\n  - {title: Cameras, families: [ad_camera_chain]}\n  - {title: Mixed, families: [ad_camera_chain, motor_record]}\n")  # fmt: skip
    assert [(p.href, p.reason) for p in launcher(settings).device_pages] == [("device/camera", ""), ("", "no one page draws its families")]  # fmt: skip
    assert set(KINDS) == {
        "camera",
        "trace",
        "motor",
        "supply",
        "sensor",
        "live_analysis",
        "loop",
        "wavefront",
        "haso",
        "grenouille",
        "settables",
    }


@pytest.mark.parametrize("status, state", [(401, "denied"), (403, "denied"), (409, "error"), (503, "stale")])  # fmt: skip
def test_only_a_silent_module_asks_again(settings: Settings, folder: Path, status: int, state: str) -> None:  # fmt: skip
    with _room(settings, refuse=status) as c:
        r = c.get("/device/camera/Cam1")
    assert _pane(r.text)[0] == state and ("data-recover" in r.text) == (state == "stale")  # fmt: skip
    assert state == "stale" or "no read for this key" in r.text


def test_a_device_the_two_files_disagree_on_is_no_kind(settings: Settings, folder: Path) -> None:  # fmt: skip
    (folder / "panel_devices.yaml").write_text(_PANEL + "  Mot1: {family: easydriver}\n")  # fmt: skip
    rows, problem = registered(settings, "motor")
    assert rows == [] and problem == "Mot1: native_devices.yaml names motor_record, panel_devices.yaml easydriver; not listed"  # fmt: skip
    assert "Mot1" not in [d["name"] for d in registered(settings, "supply")[0]]


@pytest.mark.parametrize(
    ("path", "trail"),
    [
        ("/device/camera/Cam2", '<a href="/device/camera">camera</a><span class="sep" aria-hidden="true">›</span><span class="mono" aria-current="page">Cam2</span>'),
        ("/device/camera/Nope", '<a href="/device/camera">camera</a><span class="sep" aria-hidden="true">›</span><span class="mono" aria-current="page">Nope</span>'),
        ("/device/motor", '<span aria-current="page">motor</span>'),
    ],
)  # fmt: skip
def test_every_device_page_has_the_way_back(settings: Settings, folder: Path, path: str, trail: str) -> None:  # fmt: skip
    """The brand is the home's link and the trail's first step; then the kind's picker; the page itself is not a link."""
    with _room(settings) as c:
        html = c.get(path).text
    assert '<a class="brand" href="/">' in html
    nav = re.search(r'<nav class="crumbs" aria-label="Breadcrumb">(.*?)</nav>', html, re.S).group(1)  # fmt: skip
    assert trail in nav
    assert html.index('class="brand"') < html.index(
        'class="crumbs"'
    )  # right after the brand


def test_an_unknown_kind_has_no_trail_but_the_brand(settings: Settings, folder: Path) -> None:  # fmt: skip
    with _room(settings) as c:
        html = c.get("/device/nope").text
    assert '<a class="brand" href="/">' in html and 'class="crumbs"' not in html


# ---- the panel a page draws: the family's, else the automatic layout


def _entry(role: str, kind: str, writable: bool, read: str = "monitor") -> dict:
    return {"role": role, "type": kind, "writePv": f"pv:{role}:SP" if writable else None, "read": read}  # fmt: skip


def test_the_automatic_layout_is_every_writable_role_then_every_monitored_reading() -> (
    None
):
    entries = [_entry("Velocity", "setpoint", True), _entry("Position", "readback", False), _entry("Home", "command", True, "never"),
               _entry("Mode", "enum", True), _entry("Trace", "array", False, "on_request")]  # fmt: skip
    panel = auto_panel(entries)
    assert panel["rail"] == [{"title": "Settings", "roles": ["Velocity", "Home", "Mode"], "layout": "fields"}]  # role order, nothing hidden  # fmt: skip
    assert panel["readings"] == [
        "Position"
    ]  # an array is no reading (it carries no word)


def test_many_switches_get_a_grid_of_their_own() -> None:
    switches = [_entry(f"DO{i}", "enum", True) for i in range(GRID_MIN)]
    assert auto_panel(switches)["rail"] == [{"title": "Settings", "roles": [f"DO{i}" for i in range(GRID_MIN)], "layout": "grid"}]  # fmt: skip
    mixed = auto_panel([_entry("Gain", "setpoint", True), *switches])["rail"]
    assert [(g["title"], g["layout"]) for g in mixed] == [("Settings", "fields"), ("Switches", "grid")]  # fmt: skip
    few = auto_panel([_entry("Gain", "setpoint", True), *switches[: GRID_MIN - 1]])[
        "rail"
    ]
    assert [(g["title"], g["layout"]) for g in few] == [("Settings", "fields")]
    assert (
        auto_panel([_entry("T", "readback", False)])["rail"] == []
    )  # nothing settable


def test_a_device_draws_only_the_roles_it_serves_and_a_tweak_only_whole() -> None:
    motor = load_families()["motor_record"].panel.model_dump(mode="json")
    served = {r.name for r in load_families()["motor_record"].roles}
    whole = drawn_panel(motor, served)
    assert whole["tweak"] == {"val": {"step": "twv", "forward": "twf", "reverse": "twr"}} and whole["inside"] == {"twv", "twf", "twr"}  # fmt: skip
    # a device that omits the step: no tweak; the target and the two commands each drawn by their own type
    part = drawn_panel(motor, served - {"twv"})
    assert part["tweak"] == {} and part["inside"] == set()
    assert part["rail"][0]["roles"] == ["val", "twf", "twr", "stop"]
    # a group with none of its roles served is not drawn; a reading the device omits is not either
    gone = drawn_panel(motor, served - {"homf", "homr", "hls"})
    assert [g["title"] for g in gone["rail"]] == ["Move", "Speed"] and "hls" not in gone["readings"]  # fmt: skip


@pytest.mark.parametrize("panel", ["none", "naming it"])
def test_a_cameras_rail_never_carries_its_camera_roi(panel: str) -> None:
    """The camera ROI is the camera page's own (one draft, behind its dialog): never a rail field, whatever the family's panel says."""
    from geecs_schemas import FamilyFile

    doc = load_families()["ad_camera_chain"].model_dump(mode="json")
    if (
        panel == "none"
    ):  # a camera family with no panel: the automatic layout, every writable role
        doc["panel"] = None
    else:  # a panel that names the camera ROI in a rail group
        doc["panel"]["rail"][0]["roles"] += ["min_x", "size_x"]
    family = FamilyFile.model_validate(doc)
    body = {
        "roles": [
            _entry(r.name, r.type, r.writable, r.read_mode) | {"axis": None}
            for r in family.roles
        ]
    }
    drawn = page_panel(body, family, [], kind="camera")
    railed = {r for g in drawn["panel"]["rail"] for r in g["roles"]}
    assert railed and not railed & {"min_x", "min_y", "size_x", "size_y"}


@pytest.mark.parametrize("titled", [False, True])
def test_a_group_widget_reads_settings_as_the_automatic_layout_only_where_the_page_draws_one(monkeypatch: pytest.MonkeyPatch, titled: bool) -> None:  # fmt: skip
    """``settings`` is every group of an automatic layout; on a family panel it is a title like any (a rail group named so is drawn)."""
    from geecs_schemas import FamilyFile

    from geecs_control_room import device_pages

    doc = load_families()["easydriver"].model_dump(mode="json")
    if titled:
        doc["panel"]["rail"][0]["title"] = "settings"
    else:
        doc["panel"] = None
    family = FamilyFile.model_validate(doc)
    monkeypatch.setattr(device_pages, "load_families", lambda: {"easydriver": family})
    body = {"family": "easydriver", "roles": [_entry(r.name, r.type, r.writable, r.read_mode) | {"axis": None} for r in family.roles]}  # fmt: skip
    got = device_pages.group_panel(body, "settings")
    assert got.problem is None and got.panel is not None
    want = [doc["panel"]["rail"][0]["roles"]] if titled else [g["roles"] for g in auto_panel(body["roles"])["rail"]]  # fmt: skip
    assert [g["roles"] for g in got.panel["rail"]] == want
    assert device_pages.group_panel(body, "Faults").problem == (None if titled else "the device as the module serves it draws no group 'Faults'")  # fmt: skip


def test_a_repeated_heading_draws_every_group_of_that_title_in_order(monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """The schema's reading: a title names every rail group so headed, each drawn as the page draws it, a group the device serves none of dropped."""
    from geecs_schemas import FamilyFile

    from geecs_control_room import device_pages

    doc = load_families()["easydriver"].model_dump(mode="json")
    doc["panel"]["rail"][1]["title"] = doc["panel"]["rail"][0]["title"]
    family = FamilyFile.model_validate(doc)
    monkeypatch.setattr(device_pages, "load_families", lambda: {"easydriver": family})
    roles = [_entry(r.name, r.type, r.writable, r.read_mode) | {"axis": None} for r in family.roles]  # fmt: skip
    both = device_pages.group_panel({"family": "easydriver", "roles": roles}, "Output")
    assert [g["roles"] for g in both.panel["rail"]] == [["output_sp", "current_sp"], ["reset"]]  # fmt: skip
    served = [
        e for e in roles if e["role"] != "reset"
    ]  # the device omits the second group's one role
    one = device_pages.group_panel({"family": "easydriver", "roles": served}, "Output")
    assert [g["roles"] for g in one.panel["rail"]] == [["output_sp", "current_sp"]]


def test_a_loop_is_drawn_whole_by_the_settables_page() -> None:
    """A feedback loop (``loop_contract``) is its own page kind, ``loop``, whose body is the settables page's: the loop's own records (shared roles) drawn once, each axis's in its pane, and together every control the loop contract gives an operator."""
    from geecs_schemas import role_places

    from geecs_control_room import device_pages
    from geecs_control_room.device_pages import kind_of, shared_panel, tables

    family = load_families()["loop_contract"]
    assert kind_of("loop_contract") == "loop"
    assert device_pages.KINDS["loop"].template in device_pages.SETTABLES_TEMPLATES
    places = role_places(list(family.roles), ("x", "y"))
    body = {"axes": ["x", "y"], "roles": [_entry(r.name, r.type, r.writable, r.read_mode) | {"axis": axis, "shared": r.shared} for axis, r in places]}  # fmt: skip
    own = shared_panel(body, family, [])["panel"]
    assert [g["title"] for g in own["rail"]] == ["Loop"]
    assert own["rail"][0]["roles"] == ["mode", "use_current", "accept", "average"]
    assert own["readings"][:4] == [
        "mode_taken",
        "state",
        "reason",
        "reason_text",
    ]  # the mode the engine took, never only the one asked for
    drawn = page_panel(body, family, [], kind="loop", axis="y")["panel"]
    assert [g["title"] for g in drawn["rail"]] == ["Target", "Tuning", "Travel limits"]
    railed = {r for g in own["rail"] + drawn["rail"] for r in g["roles"]}
    assert railed == {
        r.name for r in family.roles if r.writable
    }  # every write an operator has, none hidden and none drawn twice
    assert not set(own["readings"]) & set(drawn["readings"])
    # the role tables: the device's own first, under no axis, then each axis's
    assert [axis for axis, _ in tables(body, family)] == [None, "x", "y"]
    assert "mode" in {row["name"] for row in tables(body, family)[0][1]}
    assert (
        family.role("mode").settled_by == "mode_taken"
    )  # a preset restore writes the mode last
    # the actuator's readback beside the last target, and the histories an operator reads a loop by
    assert drawn["readings"][drawn["readings"].index("target") + 1] == "actuator"
    assert [(t.title, t.roles) for t in family.panel.trends] == [("Value", ["value_display", "setpoint_display", "mean_display"]), ("Averaged error", ["mean_error"]), ("Actuator", ["actuator", "target"])]  # fmt: skip


def test_a_daq_draws_only_the_channels_it_wires() -> None:
    """An NI DAQ (``niusb_621x``) is a settables page under ``supply``; a device that wires one AO draws that output and the unit's state, nothing else."""
    from geecs_control_room.device_pages import kind_of

    family = load_families()["niusb_621x"]
    assert kind_of("niusb_621x") == kind_of("niusb_6525") == "supply"
    kept = {"ao1", "connected", "last_error", "model", "serial", "firmware"}
    body = {"roles": [_entry(r.name, r.type, r.writable, r.read_mode) | {"axis": None} for r in family.roles if r.name in kept]}  # fmt: skip
    drawn = page_panel(body, family, [], kind="supply")["panel"]
    assert drawn["rail"] == [{"title": "Analog outputs", "roles": ["ao1"], "layout": "fields"}]  # fmt: skip
    assert drawn["readings"] == ["connected", "last_error"]


def test_a_gaussmeter_is_a_settables_page_under_sensor_with_readings_and_no_rail() -> (
    None
):
    """A sensor's family (``ls455``) draws on the settables page under ``sensor``: its readings, nothing to write."""
    from geecs_control_room.device_pages import kind_of

    family = load_families()["ls455"]
    assert kind_of("ls455") == "sensor" and KINDS["sensor"].template == "device.html"
    body = {"roles": [_entry(r.name, r.type, r.writable, r.read_mode) | {"axis": None} for r in family.roles]}  # fmt: skip
    drawn = page_panel(body, family, [], kind="sensor")["panel"]
    assert drawn["rail"] == []
    assert drawn["readings"][:2] == ["rawfield", "field"]


def test_a_wavefront_sensor_is_the_camera_page_under_a_kind_of_its_own() -> None:
    """``wfs_contract`` draws on the camera page's template under ``wavefront``: its own rail and readings, no camera ROI."""
    from geecs_control_room.device_pages import OWN_ROLES, kind_of

    family = load_families()["wfs_contract"]
    assert kind_of("wfs_contract") == "wavefront"
    # the kind's own template is the camera's with the kind's views added (tests/test_wavefront_maps.py)
    assert KINDS["camera"].template == "device_camera.html"
    assert KINDS["wavefront"].template == "device_wavefront.html"
    extends = '{% extends "device_camera.html" %}'
    assert extends in (Path(__file__).parents[1] / "geecs_control_room/templates/device_wavefront.html").read_text()  # fmt: skip
    # a kind of its own: nothing keyed by the camera kind (its ROI's roles, a registry entry) reaches it
    assert family.kind == "wavefront_sensor" and "wavefront" not in OWN_ROLES
    body = {"roles": [_entry(r.name, r.type, r.writable, r.read_mode) | {"axis": None} for r in family.roles]}  # fmt: skip
    drawn = page_panel(body, family, [], kind="wavefront")["panel"]
    assert [g["title"] for g in drawn["rail"]] == ["Acquisition", "Pupil", "Analysis"]
    assert drawn["rail"][0]["roles"][:2] == ["acquire", "image_mode"]
    assert {"roc", "mean_curvature", "spots_found", "low_power"} <= set(
        drawn["readings"]
    )
    # the raw frame, where an instance serves one, by the role names the camera page asks for; no JPEG
    assert {"raw_frame", "raw_width", "raw_height", "raw_counter"} <= {r.name for r in family.roles}  # fmt: skip
    assert "image" not in {r.name for r in family.roles}


def test_a_group_of_the_devices_own_records_is_drawn_with_no_axis_and_an_axiss_with_its_axis() -> None:  # fmt: skip
    """A screen's group widget on a per-axis family with shared roles: ``Loop`` (the loop's own) bound with no axis, ``Tuning`` on an axis."""
    from geecs_schemas import role_places

    from geecs_control_room import device_pages

    family = load_families()["loop_contract"]
    places = role_places(list(family.roles), ("x", "y"))
    body = {"family": "loop_contract", "axes": ["x", "y"], "roles": [_entry(r.name, r.type, r.writable, r.read_mode) | {"axis": axis, "shared": r.shared} for axis, r in places]}  # fmt: skip
    own = device_pages.group_panel(body, "Loop")
    assert own.problem is None and [g["roles"] for g in own.panel["rail"]] == [["mode", "use_current", "accept", "average"]]  # fmt: skip
    assert "mode" in own.specs and "gain" not in own.specs
    on_y = device_pages.group_panel(body, "Tuning", "y")
    assert on_y.problem is None and [g["roles"] for g in on_y.panel["rail"]] == [["gain", "deadband", "max_step"]]  # fmt: skip
    assert "no group 'Loop'" in device_pages.group_panel(body, "Loop", "y").problem


def test_a_loop_pages_frame_is_the_camera_its_row_names_and_its_first_two_axes(settings: Settings, folder: Path) -> None:  # fmt: skip
    """The loop page draws a frame only where the loop's panel row names a camera: that camera, and the loop's first two axes as the frame's x and y."""
    from geecs_control_room.device_pages import loop_extras

    body = {"axes": ["x", "y"], "roles": []}
    (folder / "panel_devices.yaml").write_text(_PANEL + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: Cam1}\n  lfs: {family: loop_contract, prefix: "bench:lfs:", axes: [z]}\n')  # fmt: skip
    assert loop_extras(settings, "loop", "stab", body)["frame"] == {
        "camera": "Cam1",
        "x": "x",
        "y": "y",
        "problem": None,
    }
    (folder / "panel_devices.yaml").write_text(_PANEL + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: Mot1}\n  lfs: {family: loop_contract, prefix: "bench:lfs:", axes: [z]}\n')  # fmt: skip
    assert (
        "Mot1 is not a camera"
        in loop_extras(settings, "loop", "stab", body)["frame"]["problem"]
    )  # a device that is no camera: said, never asked for
    # a camera with a panel row of its own (its `ioc:`, its labels: how deployed cameras are written) is a camera
    (folder / "panel_devices.yaml").write_text(_PANEL + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: Cam1}\n  Cam1: {family: ad_camera_chain, ioc: adtest-cam1}\n  lfs: {family: loop_contract, prefix: "bench:lfs:", axes: [z]}\n')  # fmt: skip
    assert loop_extras(settings, "loop", "stab", body)["frame"] == {"camera": "Cam1", "x": "x", "y": "y", "problem": None}  # fmt: skip
    (folder / "panel_devices.yaml").write_text(_PANEL + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: lfs}\n  lfs: {family: loop_contract, prefix: "bench:lfs:", axes: [z]}\n')  # fmt: skip
    assert (
        "lfs is not a camera"
        in loop_extras(settings, "loop", "stab", body)["frame"]["problem"]
    )  # another loop
    (folder / "panel_devices.yaml").write_text(_PANEL + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: Nowhere}\n  lfs: {family: loop_contract, prefix: "bench:lfs:", axes: [z]}\n')  # fmt: skip
    assert (
        "Nowhere is not a camera"
        in loop_extras(settings, "loop", "stab", body)["frame"]["problem"]
    )  # no such device
    (folder / "panel_devices.yaml").write_text(_PANEL + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: Cam1}\n  lfs: {family: loop_contract, prefix: "bench:lfs:", axes: [z]}\n')  # fmt: skip
    assert (
        loop_extras(settings, "loop", "lfs", {"axes": ["z"], "roles": []})["frame"]
        is None
    )  # no camera named
    assert loop_extras(settings, "loop", "gone", body)["frame"] is None  # no such row
    assert (
        loop_extras(settings, "supply", "stab", body)["frame"] is None
        and loop_extras(settings, "loop", "stab", None)["frame"] is None
    )  # another kind; an unresolved device
    (folder / "panel_devices.yaml").write_text("devices: [not a mapping\n")
    assert (
        loop_extras(settings, "loop", "stab", body)["frame"] is None
    )  # unreadable files: the page still draws, with no frame


def test_a_loop_pages_analysis_is_the_live_analysis_its_row_names(settings: Settings, folder: Path) -> None:  # fmt: skip
    """The loop page shows an analysis only where the loop's panel row names one: its name and the readings its family lists, as that device serves them."""
    from geecs_control_room.device_pages import loop_extras

    body = {"axes": ["x", "y"], "roles": []}
    rows = '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], analysis: an}\n  an: {family: live_analysis, prefix: "bench:an:"%s}\n  lfs: {family: loop_contract, prefix: "bench:lfs:", axes: [z]}\n'  # fmt: skip
    (folder / "panel_devices.yaml").write_text(_PANEL + rows % "")
    got = loop_extras(settings, "loop", "stab", body)
    assert got["frame"] is None  # no camera named
    an = got["analysis"]
    assert (an["name"], an["steps"], an["sample"]) == ("an", True, True)
    listed = load_families()["live_analysis"].panel.readings
    assert [r["role"] for r in an["readings"]] == listed
    assert {"role": "analysis_time", "label": "analysis time", "units": "ms"} in an["readings"]  # fmt: skip
    # a role the analysis's row omits is not listed, and the page is told what is not served
    (folder / "panel_devices.yaml").write_text(_PANEL + rows % ", omit: [core, steps, sample], labels: {recipe: Recipe file}")  # fmt: skip
    an = loop_extras(settings, "loop", "stab", body)["analysis"]
    assert "core" not in [r["role"] for r in an["readings"]] and (an["steps"], an["sample"]) == (False, False)  # fmt: skip
    assert {"role": "recipe", "label": "Recipe file", "units": ""} in an["readings"]
    assert loop_extras(settings, "loop", "lfs", {"axes": ["z"], "roles": []})["analysis"] is None  # none named  # fmt: skip
    assert loop_extras(settings, "supply", "stab", body) == {"frame": None, "analysis": None}  # another kind  # fmt: skip
    (folder / "panel_devices.yaml").write_text(_PANEL + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], analysis: gone}\n')  # fmt: skip
    assert loop_extras(settings, "loop", "stab", body) == {"frame": None, "analysis": None}  # files refused: the page still draws  # fmt: skip


def test_a_cameras_crosshairs_are_its_own_groups_on_a_compact_rail(settings: Settings, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """#1589: each served crosshair is a group of its own (shown, name, x, y, the radii, one colour picker, shape), off the rail's Crosshairs group; the rail is compact; the LabVIEW maps are offered."""
    fields = {"use": "bit", "name": "setpoint", "x": "setpoint", "y": "setpoint", "sx": "setpoint", "sy": "setpoint", "r": "setpoint", "g": "setpoint", "b": "setpoint", "shape": "enum"}  # fmt: skip
    roles = [{"role": f"crosshair1_{f}", "axis": None, "label": f"crosshair 1 {f}", "type": t, "writePv": f"OVER1:1:{f}"} for f, t in fields.items()]  # fmt: skip
    roles.append({"role": "exposure", "axis": None, "label": "exposure", "type": "setpoint", "writePv": "cam1:AcquireTime"})  # fmt: skip
    plain = _body
    monkeypatch.setattr(sys.modules[__name__], "_body", lambda name: plain(name) | ({"roles": roles} if name == "Cam1" else {}))  # fmt: skip
    with _room(settings) as c:
        html = c.get("/device/camera/Cam1").text
    assert 'id="camera" data-compact' in html
    assert "<h4>Crosshair 1</h4>" in html and "<h4>Crosshair 2</h4>" not in html
    # every group folds, open at load, and so do the readings: the family's, the crosshair's and the page's own
    for fold in ('<details class="group fold" data-roles=', 'data-title="Acquisition" data-hue="1" open>', '<details class="group fold crosshair" data-hue="3" data-crosshair="1" open>', '<details class="group fold camera-roi" data-hue="4" open>', '<details class="group fold display" data-hue="5" hidden open>', '<details class="fold stats" open>'):  # fmt: skip
        assert fold in html, fold
    assert (
        '<button class="btn sm show-controls" type="button" id="show-controls"' in html
    )  # image-only's way back, over the image
    assert re.search(r'id="heartbeat">[^<]*</span>\s*<button class="btn sm ghost fold-all" type="button" id="fold-all" aria-controls="camera">Collapse all</button>\s*<button class="btn sm ghost fit-window" type="button" id="fit-window"[^>]*>Fit window</button>\s*<button class="btn sm ghost image-only" type="button" id="image-only"[^>]*>Hide controls</button>\s*<button class="btn sm ghost pop-out" type="button" id="pop-out" data-url="/device/camera/Cam1\?window=1"[^>]*>Pop out</button>\s*</header>', html)  # fmt: skip
    # the pop-out window is the same page with `popout` on <body>
    with _room(settings) as c:
        assert (
            '<body class="kit popout"' in c.get("/device/camera/Cam1?window=1").text
            and '<body class="kit"' in html
        )
    assert (
        "<h4>Crosshairs</h4>" not in html
    )  # the family's group: every role of it drawn by the page
    for drawn in ('id="c-xh1-x"', 'id="c-xh1-name"', 'data-radius-role="crosshair1_sx"', 'data-radius-role="crosshair1_sy"', 'data-colour="1"', 'data-role="crosshair1_shape"', 'type="checkbox" id="c-xh1-use"'):  # fmt: skip
        assert drawn in html, drawn
    assert (
        len(re.findall(r'<input [^>]*data-role="crosshair1_x"', html)) == 1
    )  # one control: never also on the rail
    assert (
        '<label for="c-xh1-x">x ' in html
    )  # the group names the crosshair: its fields say only what they are
    assert (
        '<select id="cmap"></select>' in html
    )  # the palettes are every viewer's one list (frame-viewer.js's PALETTES), filled by the page


def test_every_camera_page_key_is_named_on_its_control(
    settings: Settings, folder: Path
) -> None:
    """Each key camera.js answers (F, H, Esc) is on a control as ``aria-keyshortcuts`` and in its tooltip; the zoom readout's tooltip lists the mouse."""
    script = (
        Path(__file__).resolve().parents[1] / "geecs_control_room/static/camera.js"
    ).read_text()
    keys = {k.capitalize() for k in re.findall(r'key === "(\w+)"', script)}
    assert keys == {
        "F",
        "H",
        "Escape",
    }  # a new key: name it on its control, and in the user doc's table
    with _room(settings) as c:
        html = c.get("/device/camera/Cam1").text
    named: set[str] = set()
    for button in re.findall(r"<button [^>]*>", html):
        shortcuts, title = (
            re.search(r'aria-keyshortcuts="([^"]*)"', button),
            re.search(r'title="([^"]*)"', button),
        )
        for key in shortcuts[1].split() if shortcuts else []:
            named.add(key)
            word = "Esc" if key == "Escape" else key
            assert title and re.search(rf"[(;] ?(\w+ or )?{word}\b", title[1]), (
                key,
                button,
            )  # "(F; …", "(H or Esc)"
    assert named == keys
    doc = (
        Path(__file__).resolve().parents[2] / "docs/web_services/control_room.md"
    ).read_text()
    assert all(
        f"| **{'Esc' if k == 'Escape' else k}** |" in doc for k in keys
    )  # and in the user doc's table
    readout = re.search(r'id="zoom-level" title="([^"]*)"', html)
    assert readout and all(w in readout[1] for w in ("scroll", "drag", "double-click"))


def test_the_camera_page_as_a_rail_asks_no_frame_and_draws_its_controls_alone(settings: Settings, folder: Path) -> None:  # fmt: skip
    """``?rail=1`` (#1669, framed in a camera panel's viewer): a compact page of its own (not the pop-out: no image-only or window sizing), no relay and no lineouts, its links a new tab; the default page is unchanged."""
    s = replace(settings, frame_relays={"Cam1": "https://relay.test/frame/Cam1"})
    with _room(s) as c:
        page, rail = (
            c.get("/device/camera/Cam1").text,
            c.get("/device/camera/Cam1?rail=1").text,
        )
    assert '<body class="kit rail-only"' in rail and '<body class="kit"' in page
    assert "/static/camera_rail.css" in rail and "/static/camera_rail.css" not in page
    assert (
        '<base target="_blank">' in rail and "<base" not in page
    )  # a link never opens the full page in the rail
    # no frame asked: neither the relay's address nor its client, and the image shows nothing
    assert (
        'data-relay-url="https://relay.test/frame/Cam1"' in page
        and "data-relay-url" not in rail
    )
    assert (
        "/theme/frame_relay_client.js" in page
        and "/theme/frame_relay_client.js" not in rail
    )
    assert (
        'id="plots"' in page and 'id="plots"' not in rail
    )  # no lineouts: nothing polls the arrays route
    # the controls are the page's own: the same rail and writes
    for kept in (
        'id="camera" data-compact',
        '<details class="group fold',
        "/static/camera.js",
        "/static/camera_controls.js",
    ):
        assert kept in rail, kept
