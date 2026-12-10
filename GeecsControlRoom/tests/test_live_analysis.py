"""The live-analysis page: its sample route over the fake CA (named by the IOC's layout, never the registry), the source by prefix, and the page itself."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from geecs_schemas import load_families

from geecs_control_room.app import create_app
from geecs_control_room.device_pages import KINDS, kind_of
from geecs_control_room.images import Images
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.samples import SAMPLE_HOLD_S, Samples, names_of, router, source_of  # fmt: skip
from geecs_control_room.settings import Settings
from tests.test_images import FakeCa

P = "Bench:charge:"
SAMPLE, LAYOUT, STREAM = P + "Sample_RBV", P + "SampleLayout_RBV", P + "Stream_RBV"
#: The analysis as the module's device route resolves it: the family's roles, under the panel entry's prefix.
ROLES = [
    {
        "role": r.name,
        "axis": None,
        "pv": P + r.suffix,
        "read": r.read_mode,
        "type": r.type,
        "label": r.label,
        "writePv": None,
        "writable": False,
    }  # fmt: skip
    for r in load_families()["live_analysis"].roles
]
ROSTER = [
    {"name": "charge", "family": "live_analysis", "source": "native", "prefix": P},
    {"name": "ict", "family": "scope_contract", "source": "native", "prefix": "Bench:ict:"},
    {"name": "ic", "family": "ad_camera_chain", "source": "native", "prefix": "Bench:ic:"},
    {"name": "U_Old", "family": "Point Grey Camera", "source": "gateway", "prefix": "Bench:U_Old:"},
]  # fmt: skip


class Module:
    """The module's roster and device route, stubbed; ``down`` refuses every call, ``reads`` counts them by path."""

    def __init__(self, roster: list[dict[str, Any]] = ROSTER, roles: list[dict[str, Any]] = ROLES) -> None:  # fmt: skip
        self.roster, self.roles, self.down, self.reads = roster, roles, False, []

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/geecs/v1")
        self.reads.append(path)
        if self.down:
            raise httpx.ConnectError("refused", request=request)
        if path == "/devices":
            return httpx.Response(200, json={"devices": self.roster})
        name = path.removeprefix("/devices/")
        if name != "charge":
            return httpx.Response(404, json={"code": "not_found", "detail": name})
        body = {"name": "charge", "family": "live_analysis", "source": "native", "axes": [], "actions": []}  # fmt: skip
        return httpx.Response(200, json=body | {"state": "live", "heartbeat": None, "roles": self.roles})  # fmt: skip

    def client(self) -> ModuleClient:
        return ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(self.answer))  # fmt: skip


def fake_ca(stream: str = "Bench:ict:Pva1:Image") -> FakeCa:
    ca = FakeCa()
    ca.stamped_by = {SAMPLE: ([41.0, 0.0, 1.5, math.nan, 7.0], 1.7e9)}
    ca.texts = {LAYOUT: "unique_id, flags,charge_pC,width", STREAM: stream}
    return ca


def app_of(ca: FakeCa, module: Module, clock: list[float]) -> httpx.AsyncClient:
    app = FastAPI()
    app.state.module = module.client()
    images = Images(ca, fetch=None, clock=lambda: clock[0])  # type: ignore[arg-type]
    app.include_router(router(Samples(images, clock=lambda: clock[0])))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://room.test")  # fmt: skip


URL = "/api/devices/charge/sample"


async def test_the_sample_is_named_by_the_iocs_own_layout() -> None:
    ca, module = fake_ca(), Module()
    async with app_of(ca, module, [0.0]) as c:
        body = (await c.get(URL)).json()
    # the names are the IOC's, never the registry's; the layout and the sample may differ in length (append-only)
    assert body["names"] == ["unique_id", "flags", "charge_pC", "width"]
    assert body["values"] == [
        41.0,
        0.0,
        1.5,
        None,
        7.0,
    ]  # NaN travels as null; the extra element kept
    assert body["stamp"] == 1.7e9  # the record's own time: the frame's
    assert body["stream"] == "Bench:ict:Pva1:Image"
    assert body["source"] == {"name": "ict", "kind": "trace"}
    # read at the PVs the module named, the sample with its stamp
    assert {("stamped", SAMPLE), ("text", LAYOUT), ("text", STREAM)} <= set(ca.calls)


async def test_the_sample_is_held_and_shared_within_its_hold() -> None:
    ca, module, clock = fake_ca(), Module(), [0.0]
    async with app_of(ca, module, clock) as c:
        await c.get(URL)
        await c.get(URL)
        assert [k for k, _ in ca.calls].count("stamped") == 1
        clock[0] += SAMPLE_HOLD_S * 1.01
        await c.get(URL)
    assert [k for k, _ in ca.calls].count("stamped") == 2
    # the roster is read once per ROUTE_TTL_S, not once per sample
    assert module.reads.count("/devices") == 1


async def test_a_silent_sample_is_words_and_a_missing_role_a_404() -> None:
    ca = fake_ca()
    ca.stamped_by = {}
    async with app_of(ca, Module(), [0.0]) as c:
        r = await c.get(URL)
    assert r.status_code == 503 and r.json()["detail"].startswith(
        f"the sample ({SAMPLE})"
    )
    module = Module(roles=[r for r in ROLES if r["role"] != "sample_layout"])
    async with app_of(fake_ca(), module, [0.0]) as c:
        r = await c.get(URL)
    assert r.status_code == 404 and "sample_layout" in r.json()["detail"]


async def test_the_sample_before_the_first_frame_has_no_stamp() -> None:
    """The IOC's initial sample (PINI, TSE=-2: TIME 0) reads as the EPICS epoch over CA; it is no frame's stamp."""
    ca = fake_ca()
    ca.stamped_by = {SAMPLE: ([math.nan, math.nan, math.nan], 631152000.0)}
    async with app_of(ca, Module(), [0.0]) as c:
        body = (await c.get(URL)).json()
    assert body["stamp"] is None and body["values"] == [None, None, None]


async def test_a_silent_roster_is_no_source_never_an_error() -> None:
    module = Module()
    module.roster = [
        {"name": "ict", "family": "scope_contract", "source": "native"}
    ]  # an older module: no prefix
    async with app_of(fake_ca(), module, [0.0]) as c:
        body = (await c.get(URL)).json()
    assert body["source"] is None and body["values"][2] == 1.5


@pytest.mark.parametrize(
    "stream, want",
    [
        ("Bench:ict:Pva1:Image", {"name": "ict", "kind": "trace"}),
        ("Bench:ic:Pva1:Image", {"name": "ic", "kind": "camera"}),  # ic: is not a beginning of ict:
        ("Bench:U_Old:image", {"name": "U_Old", "kind": "settables"}),
        ("Bench:charge:Anything", None),  # never the analysis itself
        ("Other:ict:Pva1:Image", None),
    ],
)  # fmt: skip
def test_the_source_is_the_roster_device_whose_prefix_begins_the_stream(stream: str, want: Any) -> None:  # fmt: skip
    assert source_of(stream, ROSTER, "charge") == want


def test_the_longest_prefix_wins() -> None:
    roster = ROSTER + [{"name": "ict_pva", "family": "nope", "source": "native", "prefix": "Bench:ict:Pva1:"}]  # fmt: skip
    assert source_of("Bench:ict:Pva1:Image", roster, "charge") == {"name": "ict_pva", "kind": None}  # fmt: skip


def test_the_layout_is_comma_split_and_trimmed() -> None:
    assert names_of(" a , b,c ") == ["a", "b", "c"] and names_of("") == []


def test_the_kind_is_its_own_page() -> None:
    assert kind_of("live_analysis") == "live_analysis"
    assert KINDS["live_analysis"].template == "device_live_analysis.html"


# ---- the page


@pytest.fixture
def folder(settings: Settings) -> Path:
    folder = settings.experiment_dir
    folder.mkdir(parents=True)
    (folder / "native_devices.yaml").write_text("schema_version: 1\ndevices: {}\n")
    (folder / "panel_devices.yaml").write_text(f'schema_version: 1\ndevices:\n  charge: {{family: live_analysis, prefix: "{P}"}}\n')  # fmt: skip
    return folder


def test_the_page_is_the_health_the_values_the_source_and_the_steps_read_only(settings: Settings, folder: Path) -> None:  # fmt: skip
    with TestClient(create_app(settings, Module().client())) as c:
        picker = c.get("/device/live_analysis")
        page = c.get("/device/live_analysis/charge")
    assert picker.status_code == 200 and re.findall(r'<option value="(\w+)"', picker.text) == ["charge"]  # fmt: skip
    assert page.status_code == 200
    html = page.text
    assert 'data-sample-url="/api/devices/charge/sample"' in html
    readings = re.findall(r'<div class="live" data-role="(\w+)"', html)
    assert readings[:2] == ["connected", "stream_status"]
    assert {"recipe", "core", "applied", "edited"} <= set(readings)
    # no output is named by the page: the values are drawn from the sample, never from the family
    assert "charge_pC" not in html
    # read only: no control, no rail
    assert 'class="rail' not in html and "data-value=" not in html and "<input type=\"number\"" not in html  # fmt: skip
    assert 'id="steps"' in html and 'id="source-link"' in html
    assert (
        "/static/live_analysis.js" in html and "/static/live_analysis_rules.js" in html
    )
