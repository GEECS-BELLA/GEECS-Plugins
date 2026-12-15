"""The Control Room against GeecsCanopy's own module, in process: the route shapes the pages read.

The module is built the way its own suite builds it (``geecs_canopy.testing``:
a ``FakeHare``, the device documents, the journal in a temp file), its app
mounted at ``/geecs`` on an ``httpx.ASGITransport`` that ``ModuleClient`` is
pointed at. A route or field rename in GeecsCanopy fails this suite in the
same PR. geecs-canopy is a dev-only dependency: ``geecs_control_room`` never
imports it (the ``control-room-edges`` contract).
"""

from __future__ import annotations

import asyncio
import html
import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
import numpy as np
from geecs_canopy.testing import (
    EXPERIMENT,
    PANELS,
    REGISTRY,
    POLICY,
    FakeSquirrel,
    live,
    make_env,
    write_documents,
)

from geecs_control_room.app import create_app
from geecs_control_room.images import Images
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings
from tests._node import call_all, needs_node
from tests.test_images import FakeCa

#: Every field screen.js reads from a role of /api/devices/{name}.
ROLE_FIELDS = {"role", "axis", "pv", "read", "writable", "verdict"}
#: Every field home.js reads from a journal row (and home.py's ``device``).
#: And the camera page's: a role's label and its run-lock flag.
CAMERA_FIELDS = ROLE_FIELDS | {"label", "locked"}
JOURNAL_FIELDS = {"device", "time", "outcome", "role", "axis", "value", "operator", "canopy_code"}  # fmt: skip


class _Failing(httpx.AsyncBaseTransport):
    """The module's transport, failing every request whose path ends in one of ``broken``."""

    def __init__(self, inner: httpx.AsyncBaseTransport, broken: set[str]) -> None:
        self.inner, self.broken = inner, broken

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if any(request.url.path.endswith(b) for b in self.broken):
            raise httpx.ConnectError("refused", request=request)
        return await self.inner.handle_async_request(request)


@pytest.fixture
async def room(tmp_path: Path):
    env = make_env(tmp_path, squirrel=FakeSquirrel())
    canopy = FastAPI()
    canopy.mount("/geecs", env.app)
    broken: set[str] = set()
    module = ModuleClient(
        "http://canopy.test",
        "read-key",
        transport=_Failing(httpx.ASGITransport(app=canopy), broken),
    )
    settings = Settings(experiment=EXPERIMENT, configs_root=tmp_path, canopy_url="http://canopy.test", read_key="read-key")  # fmt: skip
    ca = FakeCa()

    app = create_app(settings, module, camera=Images(ca))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://room.test") as client:  # fmt: skip
        yield SimpleNamespace(env=env, client=client, broken=broken, ca=ca)


async def put(room, device: str, **body):
    r = await room.client.post(f"/api/devices/{device}/put", json={"operator": "ann", **body})  # fmt: skip
    return r.status_code, r.json()


async def test_a_device_carries_what_the_screen_reads(room) -> None:
    first = await room.client.get("/api/devices/ps1")
    assert first.status_code == 200 and {"state", "heartbeat"} <= set(first.json())  # fmt: skip
    roles = {r["role"]: r for r in first.json()["roles"]}
    assert all(ROLE_FIELDS <= set(r) for r in roles.values())
    await asyncio.sleep(0)  # the module subscribes as a task
    room.env.hare.on_frame({roles["current"]["pv"]: live(1.0)})
    again = {r["role"]: r for r in (await room.client.get("/api/devices/ps1")).json()["roles"]}  # fmt: skip
    assert again["current"]["verdict"] == "live"
    assert again["current_sp"]["writable"] is True and again["current"]["read"] == "monitor"  # fmt: skip


async def test_an_accepted_put_names_its_journal_row(room) -> None:
    status, body = await put(room, "Mot1", role="homf", axis="m1", value=1, confirm=True)  # fmt: skip
    assert (status, body["outcome"]) == (200, "accepted")
    assert isinstance(body["journalId"], int) and "code" not in body


@pytest.mark.parametrize(
    "device, body, status, code",
    [
        ("ps1", {"role": "reset", "value": 1, "operator": "bob"}, 403, "not_permitted"),
        ("Mot1", {"role": "homf", "axis": "m1", "value": 1}, 428, "confirm_required"),
    ],
)  # fmt: skip
async def test_a_refusal_carries_outcome_code_and_journal_row(room, device, body, status, code) -> None:  # fmt: skip
    got, answer = await put(room, device, **body)
    assert (got, answer["code"], answer["outcome"]) == (status, code, "denied")
    assert isinstance(answer["journalId"], int)


async def test_out_of_bounds_carries_its_detail(room) -> None:
    roles = (await room.client.get("/api/devices/ps1")).json()["roles"]
    sp = next(r["pv"] for r in roles if r["role"] == "current_sp")
    room.env.hare.meta[sp] = {"controlLow": 0.0, "controlHigh": 10.0}
    status, body = await put(room, "ps1", role="current_sp", value=11.0)
    assert (status, body["code"]) == (422, "out_of_bounds")
    assert body["outcome"] and body["detail"]


async def test_the_home_lists_come_from_the_roster_and_the_journal(room) -> None:
    await put(room, "Mot1", role="homf", axis="m1", value=1, confirm=True)
    roles = (await room.client.get("/api/devices/ps1")).json()["roles"]
    await asyncio.sleep(0)
    current = next(r["pv"] for r in roles if r["role"] == "current")
    room.env.hare.on_frame({current: live(1.0, severity="MAJOR", alarmStatus=3)})
    body = (await room.client.get("/api/home/devices")).json()
    assert body["ok"] and body["journal"] and body["unread"] == []
    assert {d["name"] for d in body["devices"]} == {"Cam1", "Mot1", "ps1"}
    assert {d["name"] for d in body["not_live"]} == {
        "Cam1",
        "Mot1",
        "ps1",
    }  # no heartbeat yet
    assert [d["name"] for d in body["in_alarm"]] == ["ps1"]
    last = next(d["last"] for d in body["not_live"] if d["name"] == "Mot1")
    assert JOURNAL_FIELDS <= set(last) and last["outcome"] == "accepted"


async def test_a_live_device_leaves_not_live_and_its_family_reaches_the_pickers(room) -> None:  # fmt: skip
    roles = (await room.client.get("/api/devices/ps1")).json()["roles"]
    await asyncio.sleep(0)
    room.env.hare.on_frame({r["pv"]: live(0) for r in roles if r["read"] == "monitor"})
    body = (await room.client.get("/api/home/devices")).json()
    families = {d["name"]: d["family"] for d in body["devices"]}
    assert families == {"Cam1": "ad_camera_chain", "Mot1": "motor_record", "ps1": "easydriver"}  # fmt: skip
    # live although its set-tolerance record never connected (an IOC not yet serving :TOL): read once, never judged
    assert {d["name"] for d in body["not_live"]} == {"Cam1", "Mot1"}
    tol = next(r for r in roles if r["role"] == "current_tol")
    assert (tol["read"], tol["verdict"], tol["connected"]) == (
        "once",
        None,
        None,
    )  # the module never subscribes it: the page reads it over Hare
    ps1_word = (await room.client.get("/api/devices/ps1")).json()["state"]
    assert ps1_word == "live" and "ps1" not in {d["name"] for d in body["in_alarm"]}


async def test_a_device_route_that_fails_is_unread(room) -> None:
    room.broken.add("/devices/Cam1")
    body = (await room.client.get("/api/home/devices")).json()
    assert body["ok"] and body["unread"] == [{"name": "Cam1"}]
    assert (await room.client.get("/api/devices/Cam1")).json()["code"] == "module_unreachable"  # fmt: skip


async def test_a_button_applies_a_setup_and_the_page_reads_its_run(room) -> None:
    folder = room.env.folder
    room.env.hare.meta["bench:ps1:current:SP"] = {"controlLow": 0.0, "controlHigh": 5.0}
    (folder / "setups").mkdir()
    (folder / "setups" / "park.yaml").write_text(
        "name: park\ndescription: park it\nsteps:\n"
        "  - {do: set, device: ps1, variable: current_sp, value: 1.0}\n"
    )
    # a setup the module cannot walk is listed with its problem (the setups page's "cannot run")
    (folder / "setups" / "broken.yaml").write_text(
        "name: broken\ndescription: applies a missing setup\nsteps:\n  - {do: apply, setup: nowhere}\n"
    )
    (folder / "screens").mkdir()
    (folder / "screens" / "s.yaml").write_text(
        "title: S\ngroups:\n  - {title: G, at: [1, 1], widgets: [{kind: button, label: Park, bind: {action: park}}]}\n"  # fmt: skip
    )
    page = await room.client.get("/screens/s")
    assert page.status_code == 200 and 'data-action="park"' in page.text
    listed = {p["name"]: p for p in (await room.client.get("/api/actions")).json()["plans"]}  # fmt: skip
    # every field screen.js and the setups page (setups.js) read from a listed setup
    assert {"name", "description", "steps", "hazardSteps", "digest", "running"} <= set(listed["park"])  # fmt: skip
    assert listed["broken"]["problem"]
    # the digest of the setup as shown travels through, and binds the run to it
    started = await room.client.post("/api/actions/park/run", json={"operator": "ann", "digest": listed["park"]["digest"]})  # fmt: skip
    assert started.status_code == 202
    for _ in range(100):
        run = (
            await room.client.get(f"/api/actions/runs/{started.json()['runId']}")
        ).json()
        if run["state"] != "running":
            break
        await asyncio.sleep(0.01)
    assert {"id", "plan", "operator", "state", "steps"} <= set(run) and run["state"] == "done"  # fmt: skip
    # the setups page lists each step: what it did, on which device and role
    assert {"index", "do", "device", "role", "state", "journalId"} <= set(run["steps"][0])  # fmt: skip


#: Every field home.js reads from a preset, a diff row and the diff's counts.
PRESET_FIELDS = {"id", "name", "time", "operator", "scope", "golden", "pvCount"}
ROW_FIELDS = {"device", "role", "axis", "saved", "live", "tolerance", "word"}


async def test_the_presets_region_reads_what_the_module_answers(room) -> None:
    sp, mot = "bench:ps1:current:SP", "test:mot1:m1.VAL"
    fake = room.env.squirrel  # the FakeSquirrel behind the module's client
    room.env.hare.meta[sp] = {"controlLow": 0.0, "controlHigh": 5.0}
    for pv, value in (
        (sp, 1.0),
        ("bench:ps1:current", 1.0),
        (mot, 2.0),
        ("test:mot1:m1.RBV", 2.0),
    ):
        room.env.hare.values[pv] = live(value)
    for address, rb, device, role in ((sp, "bench:ps1:current", "ps1", "current_sp"), (mot, "test:mot1:m1.RBV", "Mot1", "m1.val")):  # fmt: skip
        fake.handle(httpx.Request("POST", "http://s/squirrel/v1/pvs", json={"setpointAddress": address, "readbackAddress": rb, "device": device, "description": role}))  # fmt: skip
    fake.values = {sp: 1.0, mot: 2.0}
    saved = await room.client.post("/api/presets", json={"name": "bench-a", "operator": "ann", "scope": {"devices": ["ps1", "Mot1"]}})  # fmt: skip
    assert saved.status_code == 201 and PRESET_FIELDS <= set(saved.json())
    listing = (await room.client.get("/api/home/presets")).json()
    assert listing["ok"] and [p["name"] for p in listing["presets"]] == ["bench-a"] and listing["screens"] == []  # fmt: skip
    room.env.hare.values[sp] = live(1.5)
    sid = saved.json()["id"]
    diff = (
        await room.client.get(f"/api/presets/{sid}/diff", params={"devices": ["ps1"]})
    ).json()
    assert [r["device"] for r in diff["rows"]] == ["ps1"] and ROW_FIELDS <= set(
        diff["rows"][0]
    )
    assert diff["rows"][0]["word"] == "differs" and diff["counts"]["differs"] == 1
    gold = await room.client.post(
        f"/api/presets/{sid}/golden", json={"operator": "ann"}
    )
    assert gold.status_code == 200 and gold.json()["golden"] is True
    chip = (await room.client.get("/api/home/baseline")).json()
    assert (chip["ok"], chip["golden"], chip["differs"], chip["incomplete"], chip["presets"]) == (True, 1, 1, 0, [{"name": "bench-a", "differs": 1, "incomplete": 0}])  # fmt: skip
    del room.env.hare.values[
        mot
    ]  # the motor's setpoint unread now: the baseline is incomplete, never "as baseline"
    chip = (
        await room.client.get("/api/home/baseline", params={"fresh": "true"})
    ).json()
    assert (chip["differs"], chip["incomplete"]) == (1, 1)
    room.env.hare.values[mot] = live(2.0)
    started = await room.client.post(f"/api/presets/{sid}/restore", json={"operator": "ann", "confirm": True, "devices": ["ps1"]})  # fmt: skip
    assert started.status_code == 202 and {"runId", "id", "plan", "state", "steps"} <= set(started.json())  # fmt: skip
    for _ in range(100):
        run = (
            await room.client.get(f"/api/actions/runs/{started.json()['runId']}")
        ).json()
        if run["state"] != "running":
            break
        await asyncio.sleep(0.01)
    assert (
        run["state"] == "done"
        and run["plan"] == f"restore:{sid}"
        and fake.restores == []
    )


#: Every field device_pages.py and device.js read from the device route (the roles' are ROLE_FIELDS).
DEVICE_FIELDS = {"family", "axes", "state", "heartbeat", "roles"}


@pytest.mark.parametrize(
    "path, status, words",
    [
        ("/device/camera/Cam1", 200, ['data-role="exposure"', 'id="device-state"']),
        ("/device/motor/Mot1", 200, ['data-axis="m1"']),
        ("/device/supply/ps1", 200, ['data-role="current"']),
        ("/device/camera/Mot1", 422, ["Wrong kind: motor_record is a motor"]),
        ("/device/camera/Nope", 404, ["not on the module&#39;s roster"]),
    ],
)  # fmt: skip
async def test_a_device_page_resolves_through_the_module(room, path: str, status: int, words: list[str]) -> None:  # fmt: skip
    r = await room.client.get(path)
    assert r.status_code == status and all(w in r.text for w in words)


async def test_the_device_page_reads_its_fields_and_the_picker_its_states(room) -> None:  # fmt: skip
    body = (await room.client.get("/api/devices/Mot1")).json()
    assert DEVICE_FIELDS <= set(body) and body["axes"] == ["m1"]
    assert all(ROLE_FIELDS <= set(r) for r in body["roles"])
    listing = (await room.client.get("/api/device/camera")).json()
    assert listing["roster"] is True and [(d["name"], d["state"]) for d in listing["devices"]] == [("Cam1", "unknown")]  # fmt: skip


def assert_camera_relay_state(page: str, mapped: bool) -> None:
    (toggle,) = re.findall(r'<input\b[^>]*\bid="raw-mode"[^>]*>', page)
    (error,) = re.findall(r'<div\b[^>]*\bid="image-error"[^>]*>', page)
    assert ("disabled" in toggle) is (not mapped)
    assert ("hidden" in error) is mapped
    assert ("image unavailable" in page) is (not mapped)
    assert ("No frame relay is configured for Cam1." in page) is (not mapped)


async def test_the_camera_page_serves_plot_arrays_and_retires_the_frame_routes(room) -> None:  # fmt: skip
    roles = {r["role"]: r for r in (await room.client.get("/api/devices/Cam1")).json()["roles"]}  # fmt: skip
    assert all(CAMERA_FIELDS <= set(r) for r in roles.values())
    assert roles["image"]["read"] == "once" and roles["exposure"]["locked"] is True
    for suffix in ("frame.jpg", "frame.raw"):
        assert (await room.client.get(f"/api/devices/Cam1/{suffix}")).status_code == 404
    assert room.ca.calls == []
    arrays = (await room.client.get("/api/devices/Cam1/arrays")).json()
    asked = {r: e["pv"] for r, e in roles.items() if e["read"] == "on_request" and e["type"] == "array"}  # fmt: skip
    assert arrays["pvs"] == asked and set(asked) == {"profile_x", "profile_y", "cursor_profile_x", "cursor_profile_y", "histogram"}  # fmt: skip
    # the raw frame's source: the module names it (read never) and its on-request scalars, none judged, none in /arrays
    assert (
        roles["raw_frame"]["read"] == "never" and roles["raw_frame"]["verdict"] is None
    )
    assert {roles[r]["read"] for r in ("raw_width", "raw_height", "raw_counter")} == {"on_request"}  # fmt: skip
    assert all(roles[r]["verdict"] is None for r in ("raw_width", "raw_height", "raw_counter"))  # fmt: skip
    page = await room.client.get("/device/camera/Cam1")
    assert_camera_relay_state(page.text, mapped=False)
    assert "data-relay-url" not in page.text
    assert (
        'id="hazard-dialog"' in page.text
    )  # a policy-marked role is asked, then sent with confirm


def page_json(text: str, element: str) -> object:
    """The JSON a page carries in ``<script type="application/json" id=element>``."""
    m = re.search(
        rf'<script type="application/json" id="{element}">(.*?)</script>', text
    )
    assert m, element
    return json.loads(m.group(1))


def stop_start(role: str) -> str:
    """A panel button pair as the trace template draws it: 0 then 1, disabled until the module's word."""
    return "".join(f'<button type="button" data-role="{role}" data-value="{v}" data-pair aria-pressed="false" disabled>{w}</button>' for v, w in ((0, "Stop"), (1, "Start")))  # fmt: skip


async def test_the_trace_page_draws_the_familys_panel_and_reads_the_trace_at_the_pvs_the_module_names(room, tmp_path: Path) -> None:  # fmt: skip
    # a bench scope beside the shared documents, written before the module's first read
    write_documents(tmp_path, panels=PANELS + '  scope1: {family: scope_contract, prefix: "bench:scope1:"}\n', policy=POLICY.replace("easydriver]", "easydriver, scope_contract]"))  # fmt: skip
    roles = {r["role"]: r for r in (await room.client.get("/api/devices/scope1")).json()["roles"]}  # fmt: skip
    assert all(CAMERA_FIELDS <= set(r) for r in roles.values())
    assert (roles["data"]["read"], roles["time_axis"]["read"], roles["arr_counter"]["read"]) == ("on_request", "on_request", "monitor")  # fmt: skip
    assert roles["data"]["verdict"] is None and roles["ch_a_range"]["writable"] is True
    page = await room.client.get("/device/trace/scope1")
    assert page.status_code == 200 and 'id="trace"' in page.text and "/api/devices/scope1/trace" in page.text  # fmt: skip
    # the rail is the family's panel, each role drawn by its type: enums as selects, setpoints as numbers
    assert [t for t in ("<h4>Acquisition</h4>", "<h4>Trigger</h4>", "<h4>Channel A</h4>", "<h4>Channel D</h4>") if t not in page.text] == []  # fmt: skip
    assert re.search(
        r'<select id="c-\d+-\d+" data-role="ch_a_range" disabled>', page.text
    )
    assert 'data-role="trigger_level" step="any"' in page.text and 'data-role="num_images" step="1"' in page.text  # fmt: skip
    assert ["ch_a_enable", "ch_a_range", "ch_a_coupling", "ch_a_offset"] in [json.loads(html.unescape(g)) for g in re.findall(r'data-roles="([^"]*)"', page.text)]  # fmt: skip
    assert 'class="live" data-role="ch_a_overrange"' in page.text
    assert page_json(page.text, "trace-ys") == [{"role": "data", "label": "capture", "units": "V", "counter": "arr_counter"}]  # fmt: skip
    assert 'id="yrole"' not in page.text  # one array: no toggle
    # acquire, named in the panel's buttons, is a Stop / Start pair writing 0 and 1, not a select
    assert (
        stop_start("acquire") in page.text and '<select id="c-acquire"' not in page.text
    )
    # the plot is Plotly through the theme's template: the vendored bundle and plot.js, both served from /theme
    assert '/theme/plotly-cartesian-3.1.1.min.js' in page.text and '/theme/plot.js' in page.text and '<canvas id="trace-plot"' not in page.text  # fmt: skip
    for asset in ("/theme/plotly-cartesian-3.1.1.min.js", "/theme/plot.js"):
        assert (await room.client.get(asset)).status_code == 200, asset
    # the trace: the counter, the capture and its channel count, the axis, at the PVs the module names
    room.ca.floats_by = {roles["data"]["pv"]: np.zeros(8, dtype=np.float32), roles["time_axis"]["pv"]: np.arange(2, dtype=np.float32)}  # fmt: skip
    room.ca.scalars = {roles["arr_channels"]["pv"]: 4.0}
    trace = await room.client.get("/api/devices/scope1/trace")
    assert trace.status_code == 200 and (trace.headers["x-trace-channels"], trace.headers["x-trace-samples"]) == ("4", "2")  # fmt: skip
    asked = [a for k, a in room.ca.calls if k in ("floats", "scalar")]
    assert asked == [roles["arr_counter"]["pv"], (roles["data"]["pv"],), roles["arr_channels"]["pv"], roles["arr_counter"]["pv"], (roles["time_axis"]["pv"],)]  # fmt: skip


async def test_the_trace_page_draws_a_spectrometer_through_the_same_template(room, tmp_path: Path) -> None:  # fmt: skip
    # the bench spectrometer beside the shared documents: the other array_detector family, one channel
    write_documents(tmp_path, panels=PANELS + '  cct1: {family: spectrometer_contract, prefix: "bench:cct1:"}\n', policy=POLICY.replace("easydriver]", "easydriver, spectrometer_contract]"))  # fmt: skip
    roles = {r["role"]: r for r in (await room.client.get("/api/devices/cct1")).json()["roles"]}  # fmt: skip
    assert (roles["spectrum"]["read"], roles["wavelength"]["read"], roles["arr_counter"]["read"]) == ("on_request", "on_request", "monitor")  # fmt: skip
    assert roles["background_save"]["read"] == "never" and roles["background_save"]["writable"] is True  # fmt: skip
    page = await room.client.get("/device/trace/cct1")
    assert page.status_code == 200 and 'id="trace"' in page.text and "/api/devices/cct1/trace" in page.text  # fmt: skip
    assert [t for t in ("<h4>Acquisition</h4>", "<h4>Trigger</h4>", "<h4>Background</h4>") if t not in page.text] == []  # fmt: skip
    assert (
        "<h4>Channel A</h4>" not in page.text
    )  # the spectrometer's rail, not the scope's
    assert '<button class="btn sm" type="button" data-role="background_save" data-value="1" disabled>Save background</button>' in page.text  # fmt: skip
    assert 'data-role="integration_time" step="any"' in page.text and 'data-role="averages" step="1"' in page.text  # fmt: skip
    assert 'class="live" data-role="saturated"' in page.text and 'data-x-units="nm"' in page.text  # fmt: skip
    # two arrays over the wavelengths, each by its own counter; the toggle shows processed while subtraction is on
    assert page_json(page.text, "trace-ys") == [
        {"role": "spectrum", "label": "raw spectrum", "units": "counts", "counter": "arr_counter"},
        {"role": "processed", "label": "processed spectrum", "units": "counts", "counter": "proc_counter"},
    ]  # fmt: skip
    assert page_json(page.text, "trace-show-while") == {
        "processed": "background_enable"
    }
    assert '<button type="button" data-y="processed" aria-pressed="false">processed spectrum</button>' in page.text  # fmt: skip
    assert stop_start("acquire") in page.text
    assert (roles["processed"]["read"], roles["proc_counter"]["read"], roles["processed"]["verdict"]) == ("on_request", "monitor", None)  # fmt: skip
    # one channel: the counter, the spectrum (no channel count asked), the counter, the wavelengths
    room.ca.floats_by = {roles["spectrum"]["pv"]: np.zeros(8, dtype=np.float32), roles["wavelength"]["pv"]: np.arange(8, dtype=np.float32)}  # fmt: skip
    trace = await room.client.get("/api/devices/cct1/trace")
    assert trace.status_code == 200 and (trace.headers["x-trace-channels"], trace.headers["x-trace-samples"]) == ("1", "8")  # fmt: skip
    asked = [a for k, a in room.ca.calls if k in ("floats", "scalar")]
    assert asked == [roles["arr_counter"]["pv"], (roles["spectrum"]["pv"],), roles["arr_counter"]["pv"], (roles["wavelength"]["pv"],)]  # fmt: skip
    # ?y=processed: PROC's own array, held on PROC's own counter, at the PVs the module names; the axis is shared
    room.ca.floats_by[roles["processed"]["pv"]] = np.ones(8, dtype=np.float32)
    room.ca.calls.clear()
    processed = await room.client.get("/api/devices/cct1/trace?y=processed")
    assert processed.status_code == 200 and np.frombuffer(processed.content, dtype="<f4")[8:].tolist() == [1.0] * 8  # fmt: skip
    asked = [a for k, a in room.ca.calls if k in ("floats", "scalar")]
    assert asked[:3] == [roles["proc_counter"]["pv"], (roles["processed"]["pv"],), roles["proc_counter"]["pv"]]  # fmt: skip
    unknown = await room.client.get("/api/devices/cct1/trace?y=wavelength")
    assert unknown.status_code == 404 and unknown.json()["detail"] == "the axis wavelength draws no array 'wavelength': it draws spectrum, processed"  # fmt: skip
    # Saturated_RBV is an enum reading and its alarm is the IOC's: MINOR on the CCT (a clipped
    # spectrum is a warning about the data), so on a live device the role and the device stay
    # live while it reads Saturated. The module's rule stands for an IOC that serves it MAJOR:
    # the role is in error, and so is the device while it reads so, and both recover with it
    await asyncio.sleep(0)  # the module subscribes as a task
    monitored = [r["pv"] for r in roles.values() if r["read"] == "monitor"]
    for count in (
        1,
        2,
    ):  # every monitored role framed, the counters advancing: a live device
        room.env.hare.on_frame({pv: live(count) for pv in monitored})
    assert (await room.client.get("/api/devices/cct1")).json()["state"] == "live"
    rows = (
        (live(1, severity="MINOR", alarmStatus=1), ("live", "live")),
        (live(1, severity="MAJOR", alarmStatus=1), ("error", "error")),
        (live(0), ("live", "live")),
    )
    for frame, words in rows:
        room.env.hare.on_frame({roles["saturated"]["pv"]: frame})
        device = (await room.client.get("/api/devices/cct1")).json()
        saturated = next(r for r in device["roles"] if r["role"] == "saturated")
        assert (saturated["verdict"], device["state"]) == words, frame
    # a STAT1 reading is fresh by the plugin's counter AND computed by its flag: with the
    # centroid off while spectra keep coming, the held centroid reads 'off', never 'live'
    room.env.clock[0] += (
        10  # the counters framed above age out: these frames carry the freshness
    )
    room.env.hare.on_frame({roles["stat_counter"]["pv"]: live(1), roles["compute_centroid"]["pv"]: live(0), roles["compute_statistics"]["pv"]: live(1), roles["centroid_index"]["pv"]: live(25.0), roles["total"]["pv"]: live(4.0e6)})  # fmt: skip
    room.env.hare.on_frame({roles["stat_counter"]["pv"]: live(2)})
    by_role = {r["role"]: r["verdict"] for r in (await room.client.get("/api/devices/cct1")).json()["roles"]}  # fmt: skip
    assert by_role["centroid_index"] == "off" and by_role["total"] == "live"


async def test_the_directory_reads_the_states_and_heartbeats_the_module_serves(room, tmp_path: Path) -> None:  # fmt: skip
    # a bench scope (served by an IOC, so a heartbeat) and a bench spectrometer beside the shared documents
    panels = PANELS + '  scope1: {family: scope_contract, prefix: "bench:scope1:", ioc: scopeioc}\n  cct1: {family: spectrometer_contract, prefix: "bench:cct1:"}\n'  # fmt: skip
    write_documents(tmp_path, panels=panels)
    body = (await room.client.get("/api/home/devices")).json()
    assert body["ok"] and set(body["words"]) == {
        "Cam1",
        "Mot1",
        "ps1",
        "scope1",
        "cct1",
    }
    assert {n: body["words"][n]["state"] for n in ("Cam1", "scope1", "cct1")} == {"Cam1": "unknown", "scope1": "unknown", "cct1": "unknown"}  # fmt: skip
    assert body["words"]["Cam1"]["heartbeat"] is None and body["words"]["scope1"]["heartbeat"] == "unknown"  # fmt: skip
    # the scope's IOC heartbeat advances: the module's word reaches the row
    await asyncio.sleep(0)
    room.env.hare.on_frame({"SCOPEIOC:HEARTBEAT": live(1)})
    room.env.hare.on_frame({"SCOPEIOC:HEARTBEAT": live(2)})
    beat = (await room.client.get("/api/home/devices")).json()["words"]["scope1"]
    assert (beat["heartbeat"], beat["heartbeatKit"]) == ("live", "ok")
    # every device under its page kind, linked; the trace group holds both array detectors
    html = (await room.client.get("/")).text
    groups = re.findall(r'data-group="([^"]+)"', html)
    assert groups == ["camera", "trace", "motor", "supply"]
    for kind, name in (
        ("camera", "Cam1"),
        ("trace", "scope1"),
        ("trace", "cct1"),
        ("supply", "ps1"),
    ):
        assert f'<a href="/device/{kind}/{name}">{name}</a>' in html
    assert '<td class="mono">scopeioc</td>' in html
    # and the page it links to leads back
    page = (await room.client.get("/device/trace/cct1")).text
    assert '<a href="/device/trace">trace</a>' in page and '<span class="mono" aria-current="page">cct1</span>' in page  # fmt: skip


# ---- the settables page: a motor (two axes), a supply, and the module's DB devices, through one template


def _db_devices() -> list:
    """Two GEECS DB devices as the module's gateway source serves them (``gateway._role``'s shape): a PLC's channels, a filter wheel."""
    from geecs_canopy.native import Resolved
    from geecs_schemas import Role

    def var(name: str, pv: str, kind: str, writable: bool, **more) -> Role:
        fields = {
            "name": name,
            "suffix": pv,
            "label": name,
            "units": None,
            "type": kind,
        }
        return Role.model_construct(**fields | ({"writable": True, "write": pv + ":SP"} if writable else {}) | more)  # fmt: skip

    status = Role(name="connected", suffix="connected", type="enum", label="connected")
    plc = [var(f"DO.Ch{i}", f"do_ch{i}", "enum", True) for i in range(1, 6)] + [var("DI.Ch1", "di_ch1", "enum", False), status]  # fmt: skip
    wheel = [var("Position", "position", "enum", True), var("Comment", "comment", "setpoint", True, text="string"), var("Temperature", "temperature", "readback", False, units="degC"), status]  # fmt: skip

    def resolved(name: str, family: str, roles: list) -> Resolved:
        return Resolved(name, family, f"Test:{name.lower()}:", (), tuple(roles), (), None, frozenset(r.name for r in roles if r.writable), "gateway")  # fmt: skip

    # a DB device type that is also an installed family's name: still a DB device, by its source
    collides = [
        var(
            "Position", "position", "setpoint", True, limits=(0.0, 10.0), tolerance=0.05
        ),
        status,
    ]
    return [resolved("U_PLC", "PLC Digital Output", plc), resolved("U_Wheel", "Thorlabs FW102C", wheel), resolved("DBMotor", "motor_record", collides)]  # fmt: skip


@pytest.fixture
async def db_room(tmp_path: Path, request):
    """The room over a module that also serves two DB devices (read before the first request)."""
    env = make_env(tmp_path, gateway=_db_devices)
    write_documents(tmp_path, registry=REGISTRY.replace("axes: [m1]", "axes: [m1, m2]"), policy=POLICY.replace("easydriver]", "easydriver, PLC Digital Output]"))  # fmt: skip
    await env.module.read_gateway()
    canopy = FastAPI()
    canopy.mount("/geecs", env.app)
    module = ModuleClient("http://canopy.test", "read-key", transport=httpx.ASGITransport(app=canopy))  # fmt: skip
    settings = Settings(experiment=EXPERIMENT, configs_root=tmp_path, canopy_url="http://canopy.test", read_key="read-key", frame_relays=getattr(request, "param", {}))  # fmt: skip
    app = create_app(settings, module, camera=Images(FakeCa()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://room.test") as client:  # fmt: skip
        yield SimpleNamespace(env=env, client=client)


async def _meta(room, device: str, role: str, axis, meta: dict) -> None:
    """Hare's metadata for one role's PVs (read and write), as the module reads its bounds."""
    entry = next(r for r in (await room.client.get(f"/api/devices/{device}")).json()["roles"] if (r["role"], r["axis"]) == (role, axis))  # fmt: skip
    for pv in {entry["pv"], entry["writePv"]}:
        room.env.hare.meta[pv] = {"pv": pv} | meta


def _groups(text: str) -> list[tuple[str, list[str]]]:
    """Each rail group's heading and roles, in the page's order (a section, or a fold: the camera's)."""
    found = re.findall(r'<(?:section|details) class="group([^"]*)" data-roles="([^"]*)"[^>]*>\s*(?:<summary>)?<h4>([^<]*)</h4>', text)  # fmt: skip
    return [(title + (" (grid)" if "grid-cells" in cls else ""), json.loads(html.unescape(roles))) for cls, roles, title in found]  # fmt: skip


async def test_a_motor_draws_one_rail_per_axis_with_its_tweak(db_room) -> None:
    page = (await db_room.client.get("/device/motor/Mot1")).text
    # the axis selector, one pane per axis, the second hidden
    assert re.findall(r'data-axis-pick="(\w+)"', page) == ["m1", "m2"]
    assert '<div class="camera axis-pane" data-axis-pane="m1">' in page and '<div class="camera axis-pane" data-axis-pane="m2" hidden>' in page  # fmt: skip
    # the family's panel, once per axis; the tweak's roles stay in their group, drawn with the target
    assert _groups(page) == [("Move", ["val", "twv", "twf", "twr", "stop"]), ("Home", ["homf", "homr"]), ("Speed", ["velo"])] * 2  # fmt: skip
    for axis in ("m1", "m2"):
        assert f'data-role="twr" data-axis="{axis}" data-step="twv" data-value="1" aria-label="tweak reverse" disabled>−</button>' in page  # fmt: skip
        assert f'<input type="number" id="c-{axis}-1-1-step" data-role="twv" data-axis="{axis}" step="any" disabled>' in page  # fmt: skip
        assert f'class="live" data-role="hls" data-axis="{axis}"' in page
    assert (
        len(re.findall(r'<input[^>]*data-role="twv"', page)) == 2
    )  # in the tweak only, never a field of its own
    assert "Laid out automatically" not in page
    # every write names its axis: the module takes it and answers (its bounds read from the record, as Hare serves them)
    await _meta(db_room, "Mot1", "val", "m2", {"controlLow": -5.0, "controlHigh": 5.0})
    status, answer = await put(db_room, "Mot1", role="val", axis="m2", value=1.5)
    assert status == 200 and answer["outcome"] == "accepted", json.dumps(answer)
    assert db_room.env.hare.puts[-1][0].endswith("m2.VAL")


async def test_a_supply_draws_its_output_pair_and_readings(db_room) -> None:
    page = (await db_room.client.get("/device/supply/ps1")).text
    assert _groups(page) == [
        ("Output", ["output_sp", "current_sp"]),
        ("Faults", ["reset"]),
    ]
    assert 'data-role="output_sp" data-value="0" data-pair aria-pressed="false" disabled>Off</button>' in page  # fmt: skip
    assert [r for r in ("current", "voltage", "output", "fault", "interlock") if f'class="live" data-role="{r}"' not in page] == []  # fmt: skip
    assert 'id="hazard-dialog"' in page and 'id="operator"' in page and 'data-axis-pick' not in page  # fmt: skip
    # the setpoint is judged by its IOC's set-tolerance record: the drawn control names the role, the module serves
    # it (read once, never judged, never written, no reading of the strip), and the page carries no number of its own
    assert 'data-role="current_sp" step="any" data-readback="current" data-tol-by="current_tol" disabled>' in page  # fmt: skip
    tol = {r["role"]: r for r in (await db_room.client.get("/api/devices/ps1")).json()["roles"]}["current_tol"]  # fmt: skip
    assert (tol["pv"], tol["read"], tol["writable"], tol["writePv"], tol["verdict"]) == ("bench:ps1:current:TOL", "once", False, None, None)  # fmt: skip
    assert (
        'data-tol="' not in page and 'class="live" data-role="current_tol"' not in page
    )


async def test_a_db_device_is_laid_out_automatically_and_written_through_the_module(db_room) -> None:  # fmt: skip
    roster = (await db_room.client.get("/api/device/settables")).json()
    assert [(d["name"], d["family"]) for d in roster["devices"]] == [("DBMotor", "motor_record"), ("U_PLC", "PLC Digital Output"), ("U_Wheel", "Thorlabs FW102C")]  # fmt: skip
    plc = await db_room.client.get("/device/settables/U_PLC")
    assert plc.status_code == 200 and "Laid out automatically" in plc.text
    # five writable channels: a grid of their own; the read-only channel and the state are readings
    assert _groups(plc.text) == [
        ("Settings (grid)", [f"DO.Ch{i}" for i in range(1, 6)])
    ]
    assert re.findall(r'class="live" data-role="([^"]+)"', plc.text) == [
        "DI.Ch1",
        "connected",
    ]
    wheel = (await db_room.client.get("/device/settables/U_Wheel")).text
    assert _groups(wheel) == [("Settings", ["Position", "Comment"])]
    assert re.search(r'<select id="c-1-1" data-role="Position" disabled>', wheel)
    # a text setting is a text field from the first draw (the module says so), and the DB's units are shown
    assert (
        '<input type="text" id="c-1-2" data-role="Comment" data-readback="Comment" disabled>'
        in wheel
    )
    assert re.search(
        r'data-role="Temperature"><span class="k">Temperature <small>degC</small>',
        wheel,
    )
    # a native device under settables, and a DB device under motor: the wrong kind, with the way to the right one
    wrong = await db_room.client.get("/device/motor/U_PLC")
    assert wrong.status_code == 422 and "/device/settables/U_PLC" in wrong.text
    assert (await db_room.client.get("/device/settables/Mot1")).status_code == 422
    # a channel written through the module's put route, the operator's name, sent once
    await _meta(db_room, "U_PLC", "DO.Ch3", None, {"enumChoices": ["off", "on"]})
    status, answer = await put(db_room, "U_PLC", role="DO.Ch3", value=1)
    assert status == 200 and answer["outcome"] == "accepted", json.dumps(answer)
    assert db_room.env.hare.puts[-1][0] == "Test:u_plc:do_ch3:SP"  # fmt: skip
    # and the home's directory lists them under settables, linked
    home = (await db_room.client.get("/")).text
    assert '<a href="/device/settables/U_Wheel">U_Wheel</a>' in home


async def test_a_screens_group_widget_draws_a_devices_rail_group_as_its_page_does(db_room) -> None:  # fmt: skip
    (db_room.env.folder / "screens").mkdir()
    (db_room.env.folder / "screens" / "s.yaml").write_text(
        "title: S\ngroups:\n  - {title: G, at: [1, 1], widgets: [\n"
        "      {kind: group, bind: {device: ps1, group: Output}},\n"
        "      {kind: group, label: Stage, bind: {device: Mot1, group: Move, axis: m2}},\n"
        "      {kind: group, bind: {device: U_PLC, group: settings}},\n"
        "      {kind: group, bind: {device: ps1, group: Faults}}]}\n"
    )
    page = (await db_room.client.get("/screens/s")).text
    # the family's group (the screen's label over its title), the motor's on the bound axis, a DB device's automatic layout
    plc = [f"DO.Ch{i}" for i in range(1, 6)]
    assert _groups(page) == [("Output", ["output_sp", "current_sp"]), ("Stage", ["val", "twv", "twf", "twr", "stop"]), ("Settings (grid)", plc), ("Faults", ["reset"])]  # fmt: skip
    supply = (await db_room.client.get("/device/supply/ps1")).text
    motor = (await db_room.client.get("/device/motor/Mot1")).text
    assert (
        _groups(supply)[0] == _groups(page)[0]
        and _groups(motor)[0][1] == _groups(page)[1][1]
    )  # as the device pages draw them
    assert 'data-role="output_sp" data-value="0" data-pair aria-pressed="false" disabled>Off</button>' in page  # fmt: skip
    assert 'data-role="twr" data-axis="m2" data-step="twv" data-value="1"' in page and 'data-axis="m1"' not in page  # fmt: skip
    # each device's readings (per axis) folded under its first group widget only; every id on the page once
    assert re.findall(r"<summary>Readings · ([\w ]+)</summary>", page) == ["ps1", "Mot1 m2", "U_PLC"]  # fmt: skip
    assert 'class="live" data-role="hls" data-axis="m2"' in page and 'class="live" data-role="DI.Ch1"' in page  # fmt: skip
    ids = re.findall(r' id="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    # each widget is its device's (polled, written through the module's put route as any screen control)
    assert re.findall(r'<div class="w" data-kind="group" data-device="(\w+)"', page) == ["ps1", "Mot1", "U_PLC", "ps1"]  # fmt: skip
    await _meta(db_room, "U_PLC", "DO.Ch2", None, {"enumChoices": ["off", "on"]})
    status, answer = await put(db_room, "U_PLC", role="DO.Ch2", value=1)
    assert status == 200 and answer["outcome"] == "accepted", json.dumps(answer)


async def test_a_db_device_is_classified_by_its_source_never_by_its_type_name(
    db_room,
) -> None:
    """A DB device type spelled like an installed family (``motor_record``) is a DB device: never the family's page or panel."""
    page = await db_room.client.get("/device/settables/DBMotor")
    assert page.status_code == 200 and "Laid out automatically" in page.text
    assert _groups(page.text) == [("Settings", ["Position"])]
    # its DB tolerance reaches the field through the module's route: `differs` is judged within it
    assert re.search(
        r'data-role="Position" step="any" data-readback="Position" data-tol="0.05"',
        page.text,
    )
    wrong = await db_room.client.get("/device/motor/DBMotor")
    assert wrong.status_code == 422 and "/device/settables/DBMotor" in wrong.text


# ---- the setpoint control over the module's own answers (device_rules.js under node)


async def _roles(room, device: str) -> dict:
    """The module's route entries for ``device`` by (role, axis)."""
    body = (await room.client.get(f"/api/devices/{device}")).json()
    return {(r["role"], r["axis"]): r for r in body["roles"]}


@needs_node
async def test_a_setpoint_field_tracks_the_write_record_the_module_names(room) -> None:
    cam, mot, ps = (await _roles(room, "Cam1")), (await _roles(room, "Mot1")), (await _roles(room, "ps1"))  # fmt: skip
    exposure = cam[("exposure", None)]
    assert exposure["pv"].endswith("AcquireTime_RBV") and exposure["writePv"].endswith("AcquireTime")  # fmt: skip
    got = call_all("device_rules.js", [
        ("sources", [exposure, "exposure", False]),  # the field tracks AcquireTime, the _RBV beside it
        ("sources", [mot[("val", "m1")], "rbv", False]),  # .VAL, .RBV beside it
        ("sources", [mot[("velo", "m1")], "velo", False]),  # one record
        ("sources", [ps[("current_sp", None)], "current", False]),  # current:SP, current beside it
    ])  # fmt: skip
    assert got == [{"field": "write", "set": True}, {"field": "self", "set": True}, {"field": "self", "set": False}, {"field": "self", "set": True}]  # fmt: skip


@needs_node
async def test_an_accepted_write_clears_the_draft_and_a_refusal_keeps_it(room) -> None:
    await _meta(
        room, "ps1", "current_sp", None, {"controlLow": 0.0, "controlHigh": 10.0}
    )
    answers = [
        (await put(room, "ps1", role="current_sp", value=2.0))[1],
        (await put(room, "ps1", role="current_sp", value=11.0))[1],  # out of bounds
        (await put(room, "ps1", role="reset", value=1, operator="bob"))[
            1
        ],  # not permitted
    ]
    assert [a["outcome"] for a in answers] == ["accepted", "refused", "denied"]
    oks = call_all("device_rules.js", [("accepted", [a]) for a in answers])
    assert call_all("device_rules.js", [("keepsDraft", [ok]) for ok in oks]) == [
        False,
        True,
        True,
    ]


@needs_node
async def test_a_settled_mismatch_is_flagged_and_cleared_when_they_agree(room) -> None:
    await _meta(
        room, "ps1", "current_sp", None, {"controlLow": 0.0, "controlHigh": 10.0}
    )
    roles = await _roles(room, "ps1")
    sp_pv, mv_pv = (
        roles[("current_sp", None)]["writePv"],
        roles[("current", None)]["pv"],
    )
    status, answer = await put(room, "ps1", role="current_sp", value=5.0)
    assert (status, answer["outcome"]) == (200, "accepted")
    sp = (await room.env.hare.get(sp_pv))[
        "value"
    ]  # the setpoint record holds the write
    tol_pv = roles[("current_tol", None)]["pv"]
    room.env.hare.values[tol_pv] = live(0.005)  # the IOC's current:TOL
    [tol] = call_all(
        "device_rules.js",
        [("tolerance", [{"by": await room.env.hare.get(tol_pv), "precision": 2}])],
    )  # the record's 0.005 A, never PREC 2's 0.01
    marks = call_all("device_rules.js", [
        ("mark", [{"armedAt": 0, "now": 500, "sp": sp, "mv": 4.0, "tol": tol}]),  # not settled yet
        ("mark", [{"armedAt": 0, "now": 1000, "sp": sp, "mv": 4.0, "tol": tol}]),  # settled: the supply sits at 4 A
        ("mark", [{"armedAt": 0, "now": 3000, "sp": sp, "mv": 4.996, "tol": tol}]),  # within 0.005: agrees
    ])  # fmt: skip
    assert (sp, tol, marks) == (5.0, 0.005, ["waiting", "differs", "agrees"])
    assert mv_pv != sp_pv
    # the module's route fails one poll (the page keeps no entry), then answers again: the arming survives the silence
    room.broken.add("/devices/ps1")
    silent = await room.client.get("/api/devices/ps1")
    room.broken.clear()
    back = await room.client.get("/api/devices/ps1")
    assert (
        silent.status_code >= 500 and back.status_code == 200
    )  # device.js: a 5xx is the module silent
    known = [False, any(r["role"] == "current_sp" for r in back.json()["roles"])]
    judged = {"set": True, "armedAt": 0, "now": 9000, "sp": sp, "mv": 4.0, "tol": tol}
    states = call_all(
        "device_rules.js", [("settleMark", [judged | {"known": k}]) for k in known]
    )
    assert states == ["waiting", "differs"]
    assert call_all("device_rules.js", [("disarms", [x]) for x in states]) == [
        False,
        False,
    ]


@needs_node
async def test_a_motor_is_judged_by_done_moving_within_its_deadband(room) -> None:
    await _meta(room, "Mot1", "val", "m1", {"controlLow": -10.0, "controlHigh": 10.0})
    roles = await _roles(room, "Mot1")
    status, answer = await put(room, "Mot1", role="val", axis="m1", value=3.0)
    assert (status, answer["outcome"]) == (200, "accepted"), json.dumps(answer)
    hare = room.env.hare
    hare.values[roles[("rdbd", "m1")]["pv"]] = live(0.01)
    sp = (await hare.get(roles[("val", "m1")]["writePv"]))["value"]
    rdbd = await hare.get(
        roles[("rdbd", "m1")]["pv"]
    )  # the page passes the role's frame
    rules = call_all("device_rules.js", [("tolerance", [{"by": rdbd, "precision": 4}]), ("done", [live(0)]), ("done", [live(1)])])  # fmt: skip
    tol, moving, stopped = rules
    marks = call_all("device_rules.js", [
        ("mark", [{"armedAt": 0, "now": 5000, "isDone": moving, "sp": sp, "mv": 1.2, "tol": tol}]),  # DMOV 0: waiting
        ("mark", [{"armedAt": 0, "now": 9000, "isDone": stopped, "sp": sp, "mv": 2.95, "tol": tol}]),  # stopped short
        ("mark", [{"armedAt": 0, "now": 9000, "isDone": stopped, "sp": sp, "mv": 2.995, "tol": tol}]),  # inside RDBD
    ])  # fmt: skip
    assert (sp, tol, marks) == (3.0, 0.01, ["waiting", "differs", "agrees"])


async def test_a_select_and_a_valued_toggle_draw_the_rails_controls_and_write_through_the_put_route(room) -> None:  # fmt: skip
    (room.env.folder / "screens").mkdir()
    (room.env.folder / "screens" / "s.yaml").write_text(
        "title: S\ngroups:\n  - {title: G, at: [1, 1], widgets: [\n"
        "      {kind: select, bind: {device: Cam1, role: transform}},\n"
        "      {kind: select, bind: {device: Cam1, role: crosshair1_shape}},\n"
        "      {kind: toggle, bind: {device: ps1, role: current_sp}, values: {on: 2, off: 0}}]}\n"
    )
    page = (await room.client.get("/screens/s")).text
    # the rail's select (the family's narrowing on it) and the rail's two-state pair writing the toggle's numbers
    assert re.search(
        r'<select id="w-[^"]+" data-role="transform"[^>]*disabled></select>', page
    )
    assert (
        'data-role="crosshair1_shape" data-choices="[&#34;Cross&#34;, &#34;Rectangle&#34;]"'
        in page
    )
    assert re.findall(r'data-role="current_sp" data-value="([^"]+)" data-pair aria-pressed', page) == ["0.0", "2.0"]  # fmt: skip
    roles = {r["role"]: r for r in (await room.client.get("/api/devices/Cam1")).json()["roles"]}  # fmt: skip
    assert roles["transform"]["type"] == "enum" and roles["transform"]["writable"]
    sp = next(r["pv"] for r in (await room.client.get("/api/devices/ps1")).json()["roles"] if r["role"] == "current_sp")  # fmt: skip
    room.env.hare.meta[sp] = {"controlLow": 0.0, "controlHigh": 5.0}
    room.env.hare.meta[roles["transform"]["writePv"] or roles["transform"]["pv"]] = {"enumChoices": ["None", "Rot90"]}  # fmt: skip
    status, body = await put(
        room, "ps1", role="current_sp", value=2.0
    )  # the pair's "On"
    assert (status, body["outcome"]) == (200, "accepted")
    status, body = await put(
        room, "Cam1", role="transform", value=1
    )  # the option, by index
    assert (status, body["outcome"]) == (200, "accepted") and room.env.hare.puts[-1][
        1
    ] == 1


async def test_the_camera_page_draws_its_familys_panel_with_the_rails_controls(
    room,
) -> None:
    """The camera's rail and readings are the family's panel, drawn by the shared macros; its camera ROI and its crosshairs (issue 1589: a group each) stay its own, the ROI out of the rail's reach."""
    page = (await room.client.get("/device/camera/Cam1")).text
    assert _groups(page) == [
        ("Acquisition", ["acquire", "exposure", "period", "gain", "trigger_mode", "trigger_delay"]),
        ("Analysis ROI", ["roi_minx", "roi_miny", "roi_sizex", "roi_sizey"]),
    ]  # fmt: skip
    for n in (
        1,
        2,
    ):  # every crosshair the family serves: the rail's controls and the page's radii and colour
        assert f"<h4>Crosshair {n}</h4>" in page and f'data-radius-role="crosshair{n}_sx"' in page and f'data-colour="{n}"' in page  # fmt: skip
        assert (
            f'data-role="crosshair{n}_shape"' in page
            and f'data-role="crosshair{n}_name"' in page
        )
    # the analysis ROI's own tools sit inside its group, once
    roi_box = re.search(
        r'data-title="Analysis ROI" data-hue="2" open>(.*?)</details>', page, re.S
    )
    assert roi_box and 'id="roi-full"' in roi_box.group(1) and 'id="roi-show"' in roi_box.group(1) and page.count('id="roi-full"') == 1  # fmt: skip
    # a setting is the setpoint control; acquire the panel's Stop / Start pair
    assert re.search(r'<div class="field setpoint"><label for="[^"]+">exposure <small>s</small></label><input type="number" id="[^"]+" data-role="exposure"', page)  # fmt: skip
    assert re.search(r'<label for="[^"]+">trigger delay <small>us</small></label><input type="number" id="[^"]+" data-role="trigger_delay"', page)  # fmt: skip
    assert re.findall(r'data-role="acquire" data-value="(\d)" data-pair aria-pressed="false" disabled>(\w+)<', page) == [("0", "Stop"), ("1", "Start")]  # fmt: skip
    # the readings strip is the panel's; the camera ROI's fields carry no data-role, so the rail never writes them
    assert re.findall(r'<div class="live" data-role="([^"]+)"', page)[:3] == ["state", "rate", "pixel_format"]  # fmt: skip
    rail = re.search(r'<aside class="rail panel-rail">.*?</aside>', page, re.S).group(0)
    assert 'data-roi-role="min_x"' in rail and 'data-role="min_x"' not in rail


async def test_a_misnamed_setup_file_is_the_screens_422_never_a_500(room) -> None:
    """``load_setups`` refuses a file whose ``name`` is not its stem with a plain ValueError."""
    folder = room.env.folder
    (folder / "setups").mkdir()
    (folder / "setups" / "parking.yaml").write_text(
        "name: park\nsteps:\n  - {do: wait, seconds: 1}\n"
    )
    (folder / "screens").mkdir()
    (folder / "screens" / "s.yaml").write_text(
        "title: S\ngroups:\n  - {title: G, at: [1, 1], widgets: [{kind: button, label: Park, bind: {action: park}}]}\n"  # fmt: skip
    )
    page = await room.client.get("/screens/s")
    assert page.status_code == 422 and "file stem" in page.text


async def test_a_live_analysis_page_reads_its_sample_and_finds_its_source_by_the_rosters_prefix(room, tmp_path: Path) -> None:  # fmt: skip
    """The live-analysis page over the module's own routes: a panel device of the family, its sample at the PV the module names, its stream's device by the roster's ``prefix``."""
    write_documents(tmp_path, panels=PANELS + '  charge: {family: live_analysis, prefix: "bench:charge:"}\n')  # fmt: skip
    page = await room.client.get("/device/live_analysis/charge")
    assert page.status_code == 200 and 'data-sample-url="/api/devices/charge/sample"' in page.text  # fmt: skip
    roles = {r["role"]: r for r in (await room.client.get("/api/devices/charge")).json()["roles"]}  # fmt: skip
    assert (roles["sample"]["read"], roles["sample"]["verdict"]) == ("never", None)
    room.ca.stamped_by = {roles["sample"]["pv"]: ([3.0, 2.0, 1.25], 1.7e9)}
    room.ca.texts = {roles["sample_layout"]["pv"]: "unique_id,flags,charge_pC", roles["stream"]["pv"]: "bench:ps1:Pva1:Image"}  # fmt: skip
    body = (await room.client.get("/api/devices/charge/sample")).json()
    assert (body["names"][2], body["values"][2]) == ("charge_pC", 1.25)
    assert body["source"] == {"name": "ps1", "kind": "supply"}


async def test_a_loop_draws_its_own_records_once_and_a_pane_per_axis(db_room) -> None:
    """A per-axis family with shared roles (``loop_contract``): the loop's own controls once, above the axis panes and with no axis; each axis's in its pane; and the module writes each where it lives."""
    write_documents(
        db_room.env.folder.parents[2],
        registry=REGISTRY.replace("axes: [m1]", "axes: [m1, m2]"),
        panels=PANELS
        + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y]}\n',
        policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"),
    )
    page = (await db_room.client.get("/device/loop/stab")).text
    assert (
        await db_room.client.get("/device/supply/stab")
    ).status_code == 422  # a loop is no supply: its own kind
    assert (
        'id="loop-frame"' not in page and "loop_frame.js" not in page
    )  # its row names no camera
    # the loop's page: its own controls once and with no axis, an axis a column of the tables, no axis panes
    assert 'class="body settables loop-page" id="settables"' in page and "data-axis-pane" not in page and "data-axis-pick" not in page  # fmt: skip
    assert re.findall(r'role="tab" id="tab-\w+" data-tab="(\w+)" aria-controls="pane-\w+" aria-selected="(\w+)"', page) == [("operate", "true"), ("control", "false")]  # fmt: skip
    assert re.findall(r'data-role="mode" data-value="(\d)" data-pair', page) == ["0", "1", "2"] and not re.findall(r'data-role="mode" data-axis', page)  # fmt: skip
    assert len(re.findall(r'<input[^>]*data-role="average"', page)) == 1 and not re.findall(r'data-role="average" data-axis', page)  # fmt: skip
    for role in ("use_current", "accept"):
        assert len(re.findall(rf'<button[^>]*data-role="{role}" data-value="1"', page)) == 1  # fmt: skip
    for role in ("mode_taken", "state", "reason", "reason_text", "averages", "steps", "owns", "off_since_boot"):  # fmt: skip
        assert page.count(f'data-ro="{role}">') == 1, (
            role
        )  # the loop's own readings: once, no axis
    for axis in ("x", "y"):
        for role in ("setpoint", "gain", "deadband", "max_step", "limit_low", "limit_high"):  # fmt: skip
            assert len(re.findall(rf'<input[^>]*data-role="{role}" data-axis="{axis}"', page)) == 1, (role, axis)  # fmt: skip
        for role in ("value", "mean_error", "actuator", "step", "target", "resolution"):  # fmt: skip
            assert page.count(f'data-ro="{role}" data-axis="{axis}"') == 1, (role, axis)
        assert page.count(f'data-ro="error" data-axis="{axis}"') == 1  # the big number
    assert (
        page.count('<div class="alarms"></div>') == 1 and "data-shared" not in page
    )  # one line: every role the module calls an error, an axis's too
    # every reading carries the module's word beside it (device_rail.js paints the sibling .ws)
    assert len(re.findall(r'data-ro="[a-z_]+"(?: data-axis="\w")?>—</span> <small[^>]*>[^<]*</small><span class="ws">', page)) == page.count("data-ro=")  # fmt: skip
    assert page.index('data-pane="operate"') < page.index('data-role="setpoint"') < page.index('data-pane="control"') < page.index('data-role="gain"')  # fmt: skip
    assert 'src="/static/loop_page.js"' in page
    # the trends are each axis's (the loop names none of its own), asked with the axis
    assert (
        page.count('data-trends-url="/api/devices/stab/trends" data-axis="x"') == 1
    )  # a section an axis: one read for its plots
    # the folded role tables: the loop's own first, with no axis, then each axis's
    assert re.findall(r'<span class="eyebrow">axis (\w+)</span>', page) == ["x", "y"]
    assert 'data-role="heartbeat" data-type="counter"' in page
    # a write of the loop's own names no axis, an axis's names it: the module puts each where it lives
    await _meta(db_room, "stab", "mode", None, {"enumChoices": ["Off", "Shadow", "Closed"]})  # fmt: skip
    status, answer = await put(db_room, "stab", role="mode", value=1)
    assert status == 200 and answer["outcome"] == "accepted", json.dumps(answer)
    assert db_room.env.hare.puts[-1][0] == "bench:stab:Mode"
    await _meta(db_room, "stab", "gain", "y", {"controlLow": 0.0, "controlHigh": 1.0})
    status, answer = await put(db_room, "stab", role="gain", axis="y", value=0.5)
    assert status == 200 and answer["outcome"] == "accepted", json.dumps(answer)
    assert db_room.env.hare.puts[-1][0] == "bench:stab:y:Gain"
    status, answer = await put(db_room, "stab", role="mode", axis="x", value=1)
    assert answer["code"] == "bad_request" and "takes no axis" in answer["detail"]


@pytest.mark.parametrize(
    ("db_room", "mapped"),
    [({}, False), ({"Cam1": "https://relay.test/frame/Cam1"}, True)],
    indirect=["db_room"],
)
async def test_a_loop_whose_row_names_a_camera_draws_that_cameras_raw_frame(
    db_room,
    mapped,
) -> None:
    """A mapped camera gets a frame pane. Without a relay the operator sees the reason and the left column holds the trends."""
    write_documents(
        db_room.env.folder.parents[2],
        registry=REGISTRY.replace("axes: [m1]", "axes: [m1, m2]"),
        panels=PANELS
        + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: Cam1}\n',
        policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"),
    )
    page = (await db_room.client.get("/device/loop/stab")).text
    if not mapped:
        assert (
            "image unavailable" in page
            and "No frame relay is configured for Cam1." in page
        )
        assert "data-relay-url" not in page and "data-raw-url" not in page
        assert 'id="loop-frame"' not in page and "loop_frame.js" not in page
        assert (
            page.index('class="loop-left"')
            < page.index("Value · x")
            < page.index('class="loop-right"')
        )
        return
    assert (
        page.index('class="loop-left"')
        < page.index('id="loop-frame"')
        < page.index('class="loop-right"')
    )  # the picture on the left, the tabs on the right
    # with a picture the trends are in the tabs: the first trend under Operate, the rest under Controller
    assert page.index('data-pane="operate"') < page.index("Value · x") < page.index('data-pane="control"') < page.index("Averaged error · x") < page.index("Actuator · x")  # fmt: skip
    assert '<span class="eyebrow">Cam1 · raw frame</span>' in page
    for script in ("/static/camera_rules.js", "/static/loop_rules.js", "/static/loop_frame.js"):  # fmt: skip
        assert f'src="{script}"' in page
    assert page.index('src="/static/device.js"') < page.index(
        'src="/static/loop_frame.js"'
    )  # the page object first
    assert "camera.js" not in page  # the camera page's own script is not this page's
    # the loop's roles the marks read are served on both axes
    roles = (await db_room.client.get("/api/devices/stab")).json()["roles"]
    assert {(r["role"], r["axis"]) for r in roles} >= {("value", "x"), ("value", "y"), ("setpoint_applied", "x"), ("setpoint_applied", "y")}  # fmt: skip


@pytest.mark.parametrize(
    "db_room", [{"Cam1": "https://relay.test/frame/Cam1"}], indirect=True
)
async def test_configured_relay_serves_camera_and_loop_display(db_room) -> None:
    write_documents(
        db_room.env.folder.parents[2],
        registry=REGISTRY.replace("axes: [m1]", "axes: [m1, m2]"),
        panels=PANELS
        + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: Cam1}\n',
        policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"),
    )
    for route, renderer in [
        ("camera/Cam1", "camera.js"),
        ("loop/stab", "loop_frame.js"),
    ]:
        page = (await db_room.client.get("/device/" + route)).text
        assert (
            'data-relay-url="https://relay.test/frame/Cam1" data-relay-source="Cam1"'
            in page
        )
        assert "data-raw-url" not in page
        assert page.index("/theme/frame_relay_client.js") < page.index(
            "/static/" + renderer
        )
        if route.startswith("camera"):
            assert_camera_relay_state(page, mapped=True)


@pytest.mark.parametrize(
    "db_room", [{"Cam1": "https://relay.test/frame/Cam1"}], indirect=True
)
async def test_a_loop_whose_row_names_an_analysis_shows_it_in_a_measurement_tab(
    db_room,
) -> None:
    """The loop page with an analysis: a third tab, read only, asking this server's sample route for the analysis (never the loop), its readings marked for the tab's own script (never the rail's), and no control of the analysis."""
    write_documents(
        db_room.env.folder.parents[2],
        registry=REGISTRY.replace("axes: [m1]", "axes: [m1, m2]"),
        panels=PANELS
        + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: Cam1, analysis: an}\n  an: {family: live_analysis, prefix: "bench:an:"}\n',
        policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"),
    )
    page = (await db_room.client.get("/device/loop/stab")).text
    assert 'id="tab-measure" data-tab="measure" aria-controls="pane-measure"' in page
    pane = page[page.index('id="pane-measure"') : page.index('id="write-out"')]
    assert 'data-analysis="an" data-camera="Cam1" data-sample-url="/api/devices/an/sample"' in pane  # fmt: skip
    assert (
        'id="an-source" hidden' in pane
    )  # said when the analysis's stream is another device's
    assert 'href="/device/live_analysis/an"' in pane
    for role in ("connected", "analysed", "dropped", "recipe", "core", "applied", "edited"):  # fmt: skip
        assert f'data-an="{role}"' in pane
    # the rail fills `data-ro` and writes `data-role` from the loop: the analysis's tab carries neither
    assert "data-ro=" not in pane and "data-role=" not in pane and "<input" not in pane and "<button" not in pane  # fmt: skip
    assert 'id="an-steps"' in pane and 'id="loop-frame-crop" hidden' in page
    for script in ("/static/loop_rules.js", "/static/live_analysis_rules.js", "/static/loop_measure.js"):  # fmt: skip
        assert page.count(f'src="{script}"') == 1
    assert page.index('src="/static/loop_page.js"') < page.index('src="/static/loop_measure.js"')  # fmt: skip
    # a loop naming none has two tabs and none of this
    write_documents(
        db_room.env.folder.parents[2],
        registry=REGISTRY.replace("axes: [m1]", "axes: [m1, m2]"),
        panels=PANELS
        + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y]}\n',
        policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"),
    )
    page = (await db_room.client.get("/device/loop/stab")).text
    assert "pane-measure" not in page and "loop_measure.js" not in page and "live_analysis_rules.js" not in page  # fmt: skip


async def test_a_loop_whose_camera_is_no_camera_says_so_and_asks_for_no_frame(
    db_room,
) -> None:
    write_documents(
        db_room.env.folder.parents[2],
        registry=REGISTRY.replace("axes: [m1]", "axes: [m1, m2]"),
        panels=PANELS
        + '  stab: {family: loop_contract, prefix: "bench:stab:", axes: [x, y], camera: NoSuchCam}\n',
        policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"),
    )
    page = (await db_room.client.get("/device/loop/stab")).text
    assert "NoSuchCam is not a camera" in page and "frame.raw" not in page and "loop_frame.js" not in page  # fmt: skip
    assert (
        page.count('data-role="mode" data-value="0"') == 1
        and 'data-pane="operate"' in page
    )  # the controls are drawn all the same


@pytest.mark.parametrize("role", ["mode", "accept", "use_current", "average", "error", "value", "reason_text", "state"])  # fmt: skip
async def test_a_loop_that_omits_a_role_draws_the_rest(db_room, role: str) -> None:
    """A role the device lacks (the row's ``omit``) is not drawn, and the page is drawn all the same: never a 500."""
    write_documents(
        db_room.env.folder.parents[2],
        registry=REGISTRY.replace("axes: [m1]", "axes: [m1, m2]"),
        panels=PANELS
        + f'  stab: {{family: loop_contract, prefix: "bench:stab:", axes: [x, y], omit: [{role}]}}\n',
        policy=POLICY.replace("easydriver]", "easydriver, loop_contract]"),
    )
    r = await db_room.client.get("/device/loop/stab")
    assert r.status_code == 200, r.text[-400:]
    main = r.text[r.text.index('id="settables"') : r.text.index('id="write-out"')]
    assert f'data-role="{role}"' not in main and f'data-ro="{role}"' not in main
    assert 'data-pane="operate"' in main and 'data-role="gain" data-axis="x"' in main
