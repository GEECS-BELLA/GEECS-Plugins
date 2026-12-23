"""The home's own half: the device read sorts the module's words, the launcher reads home.yaml, this experiment's tab.

The facility's half (the home file, other services, the hosts) is ``test_home_facility.py``.

The kit's rules on ``home.html`` are ``test_app.py``'s template guard, which walks every template.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from geecs_control_room.app import create_app
from geecs_control_room.home import launcher, sort_devices, words
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings
from tests.test_device_pages import _NATIVE, _PANEL, _room

_WORDS = ["live", "stale", "not answering", "unreachable", "off", "error", "unknown"]


def _detail(
    verdict: str, *, heartbeat: str | None = "live", sp: str | None = None
) -> dict:
    roles = [{"role": "readback", "axis": None, "verdict": verdict}]
    roles += [{"role": "setpoint", "axis": "m1", "verdict": sp}] if sp else []
    return {"heartbeat": heartbeat, "roles": roles}


def test_every_word_lands_in_its_list() -> None:
    roster = [{"name": w, "family": "f", "state": w} for w in _WORDS]
    roster.append({"name": "alarmed_sp", "family": "f", "state": "live"})
    details = {w: _detail(w) for w in _WORDS} | {"alarmed_sp": _detail("live", sp="error")}  # fmt: skip
    lists = sort_devices(roster, details)
    assert [d["name"] for d in lists["not_live"]] == [w for w in _WORDS if w != "live"]
    assert [d["name"] for d in lists["in_alarm"]] == ["error", "alarmed_sp"]
    assert lists["in_alarm"][1]["cause"] == "error: setpoint[m1]"


def test_a_row_names_its_cause() -> None:
    roster = [{"name": "ps1", "family": "fastps", "state": "unreachable"}]
    detail = _detail("unreachable", heartbeat="unreachable")
    (row,) = sort_devices(roster, {"ps1": detail})["not_live"]  # fmt: skip
    assert row["cause"] == "heartbeat unreachable; unreachable: readback"
    assert row["kit"] == "degraded"  # fmt: skip
    (silent,) = sort_devices(roster, {})["not_live"]
    assert "no detail" in silent["cause"]
    (between,) = sort_devices([roster[0] | {"state": "stale"}], {"ps1": _detail("live")})["not_live"]  # fmt: skip
    assert between["cause"] == "the module's state is stale; it names no role"


def _module(roster: list[dict], fail: bool = False) -> ModuleClient:
    def answer(request: httpx.Request) -> httpx.Response:
        if fail:
            raise httpx.ConnectError("refused")
        path = request.url.path
        if path.endswith("/devices"):
            return httpx.Response(200, json={"experiment": "Bench", "devices": roster})
        return httpx.Response(200, json=_detail("live"))

    return ModuleClient(
        "http://canopy.test", "k", transport=httpx.MockTransport(answer)
    )


def test_the_lists_read_none_when_all_are_live_and_never_when_the_module_is_silent(settings: Settings) -> None:  # fmt: skip
    roster = [{"name": "m", "family": "motor_record", "state": "live"}]
    with TestClient(create_app(settings, _module(roster))) as c:
        body = c.get("/api/home/devices").json()
    assert body["ok"] and body["not_live"] == body["in_alarm"] == []
    assert body["devices"] == [{"name": "m", "family": "motor_record", "kind": "motor"}]
    with TestClient(create_app(settings, _module(roster, fail=True))) as c:
        body = c.get("/api/home/devices").json()
    assert (
        not body["ok"] and "not_live" not in body and "did not answer" in body["detail"]
    )


def test_an_unread_detail_never_lets_the_alarm_list_read_none(settings: Settings) -> None:  # fmt: skip
    """A live roster with a timed-out detail: ok, no alarms read, and the device named as unread (not "none")."""
    roster = [{"name": "m", "family": "motor_record", "state": "live"}]

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/devices"):
            return httpx.Response(200, json={"experiment": "Bench", "devices": roster})
        raise httpx.ReadTimeout("the module took too long")

    module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(answer))  # fmt: skip
    with TestClient(create_app(settings, module)) as c:
        body = c.get("/api/home/devices").json()
    assert body["ok"] and body["in_alarm"] == [] and body["unread"] == [{"name": "m"}]
    assert sort_devices(roster, {"m": _detail("live")})["unread"] == []


_HOME = """schema_version: 1
areas:
  - title: Bench
    screens: [sim_bench, absent]
device_pages:
  - {title: Cameras, families: [ad_camera_chain]}
  - {title: Pumps, families: [no_such_family]}
links: [scanner, portal, transport]
"""


def test_settings_read_the_links_the_scanner_pair_included() -> None:
    env = {
        "GEECS_EXPERIMENT": "Bench",
        "GEECS_CONFIGS_ROOT": "/configs",
        "GEECS_CONTROL_ROOM_CANOPY_URL": "http://canopy.test",
        "GEECS_CONTROL_ROOM_READ_KEY": "k",
        "GEECS_CONTROL_ROOM_SCANNER_URL": "http://127.0.0.1:8300/",
        "GEECS_CONTROL_ROOM_SCANNER_BROWSER_URL": "/scanner",
        "GEECS_CONTROL_ROOM_LOGBOOK_URL": "/logbook",
    }
    s = Settings.from_env(env)
    assert s.scanner_url == "http://127.0.0.1:8300"
    assert dict(s.links) == {"scanner": "/scanner", "logbook": "/logbook"}


def test_a_live_db_device_is_not_read_in_detail_and_never_unread(settings: Settings) -> None:  # fmt: skip
    roster = [{"name": n, "source": "gateway", "state": s} for n, s in (("U_A", "live"), ("U_B", "unreachable"))]  # fmt: skip
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/devices"):
            return httpx.Response(200, json={"experiment": "Bench", "devices": roster})
        asked.append(path.rsplit("/", 1)[-1])
        return httpx.Response(200, json=_detail("unreachable"))

    module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(answer))  # fmt: skip
    with TestClient(create_app(settings, module)) as c:
        body = c.get("/api/home/devices").json()
    assert asked == ["U_B"] and body["unread"] == []
    assert [row["name"] for row in body["not_live"]] == ["U_B"]
    assert (
        body["not_live"][0]["kind"] == "settables"
    )  # its row links the settables page, never the raw JSON


# ---- the registry's devices, the module's words


@pytest.fixture
def registry(settings: Settings) -> Path:
    """The device pages' registry documents (two cameras, a motor, a supply) in the experiment's folder."""
    folder = settings.experiment_dir
    folder.mkdir(parents=True)
    (folder / "native_devices.yaml").write_text(_NATIVE)
    (folder / "panel_devices.yaml").write_text(_PANEL)
    return folder


def test_every_registry_device_has_a_word_and_a_page_kind(settings: Settings, registry: Path) -> None:  # fmt: skip
    with _room(settings) as c:
        body = c.get("/api/home/devices").json()
    kinds = {d["name"]: d["kind"] for d in body["devices"]}
    assert kinds == {"Cam1": "camera", "Cam2": "camera", "Mot1": "motor", "ps1": "supply", "U_DB": "settables"}  # fmt: skip
    assert {n: w["state"] for n, w in body["words"].items()} == {"Cam1": "live", "Cam2": "error", "Mot1": "stale", "ps1": "not on the roster", "U_DB": "live"}  # fmt: skip
    assert words(["a", "c"], [{"name": "a", "state": "live"}])["c"]["kit"] == "unknown"


def own(c: TestClient) -> dict:
    (exp,) = c.get("/api/state").json()["experiments"]
    return exp


def test_a_silent_module_leaves_every_device_page_openable(settings: Settings, registry: Path) -> None:  # fmt: skip
    with _room(settings, down=True) as c:
        d = own(c)["devices"]
    assert {r["name"]: r.get("url") for r in d["rows"]} == {"Cam1": "device/camera/Cam1", "Cam2": "device/camera/Cam2", "Mot1": "device/motor/Mot1", "ps1": "device/supply/ps1"}  # fmt: skip
    assert "did not answer" in d["silent"] and d["live"] == 0
    assert d["attention"] == [] and d["worst"] == "unknown" and len(d["unsure"]) == 4


_CONFLICT = ("schema_version: 1\ndevices:\n  Mot1: {kind: epics_motor, axes: [m1]}\n", "schema_version: 1\ndevices:\n  Mot1: {family: easydriver}\n")  # fmt: skip


@pytest.mark.parametrize(("native", "panel", "says"), [(None, None, "did not answer"), ("devices: [", None, "did not answer"), (*_CONFLICT, "did not answer")])  # fmt: skip
def test_no_device_to_list_says_why(settings: Settings, native: str | None, panel: str | None, says: str) -> None:  # fmt: skip
    settings.experiment_dir.mkdir(parents=True)
    for name, text in (("native", native), ("panel", panel)):
        if text is not None:
            (settings.experiment_dir / f"{name}_devices.yaml").write_text(text)
    with _room(settings, down=True) as c:
        d = own(c)["devices"]
    assert d["state"] == "unread" and says in d["detail"]


def test_a_registry_conflict_is_passed_on(settings: Settings, registry: Path) -> None:
    (registry / "panel_devices.yaml").write_text(_CONFLICT[1])
    with _room(settings) as c:
        assert "Mot1" in own(c)["devices"]["problem"]


# ---- this experiment's tab: home.yaml's screens and links, the settings' URLs


def with_links(settings: Settings, **links: str) -> Settings:
    return Settings(**{**settings.__dict__, "links": links, "canopy_browser_url": "/canopy"})  # fmt: skip


def opened(entries: list[dict]) -> dict[str, str]:
    return {e["title"]: e["url"] or e["note"] for e in entries}


def test_the_tab_opens_what_home_yaml_lists_and_says_what_is_missing(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    folder = settings.experiment_dir
    (folder / "screens").mkdir(parents=True)
    (folder / "home.yaml").write_text(_HOME)
    (folder / "screens" / "sim_bench.screen.json").write_text("{}")
    s = with_links(settings, portal="http://portal.test/", transport="/canopy/t.html")
    with TestClient(create_app(s, module)) as c:
        exp = own(c)
        assert opened(exp["links"]) == {"Scanner": "not configured: GEECS_CONTROL_ROOM_SCANNER_URL", "Data Portal": "http://portal.test/", "Presets": "presets"}  # fmt: skip
        assert list(opened(exp["screens"]).items()) == [("Sim bench", "/canopy/screens/operator.html?screen=sim_bench"), ("Absent", "no screens/absent.yaml or absent.screen.json"), ("Cameras", "device/camera"), ("Pumps", "no family no_such_family installed"), ("Transport", "/canopy/t.html"), ("Setups", "setups"), ("Camera panels", "camera-panels")]  # fmt: skip
        assert exp["edit"] == "" and exp["problem"] == ""
        (folder / "screens" / "sim_bench.yaml").write_text("title: Bench")  # YAML wins
        assert opened(own(c)["screens"])["Sim bench"] == "screens/sim_bench"
        for page in ("setups", "presets", "camera-panels", "device/camera"):  # fmt: skip
            assert c.get(f"/{page}").status_code == 200
        # a preset's scope takes a screen by its file's name, one that opens
        assert c.get("/api/home/presets").json()["screens"] == ["sim_bench"]


@pytest.mark.parametrize(("text", "says"), [(None, "no home.yaml"), ("links: [http://elsewhere]\n", "links")])  # fmt: skip
def test_without_a_usable_home_yaml_the_tab_keeps_its_own_pages(settings: Settings, module: ModuleClient, text: str | None, says: str) -> None:  # fmt: skip
    settings.experiment_dir.mkdir(parents=True)
    if text:
        (settings.experiment_dir / "home.yaml").write_text(text)
    with TestClient(create_app(settings, module)) as c:
        exp = own(c)
    assert says in exp["problem"]
    assert opened(exp["links"] + exp["screens"]) == {"Setups": "setups", "Presets": "presets", "Camera panels": "camera-panels"}  # fmt: skip


def test_the_configurator_opens_on_this_experiments_documents(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    """The config editor link, the list's edit link and a screen's Edit screen: links to the configurator, never its API."""
    assert settings.editor_url("screen", "x.yaml") == ""  # not configured: no link
    s = with_links(settings, config_editor="http://cfg.test:8800/")
    assert s.editor_url("screen", "sim bench.yaml") == "http://cfg.test:8800/?experiment=Bench&kind=screen&id=sim+bench.yaml"  # fmt: skip
    s.experiment_dir.mkdir(parents=True)
    (s.experiment_dir / "home.yaml").write_text("links: [config_editor]\n")
    assert launcher(s).links[0].href == "http://cfg.test:8800/?experiment=Bench"
    with TestClient(create_app(s, module)) as c:
        assert own(c)["edit"] == "http://cfg.test:8800/?experiment=Bench&kind=home_layout&id=home.yaml"  # fmt: skip
        assert 'href="http://cfg.test:8800/?experiment=Bench&amp;kind=screen&amp;id=nope.yaml"' in c.get("/screens/nope").text  # fmt: skip


@pytest.mark.parametrize(("read_at", "says"), [(None, "has not read the GEECS DB: db down"), ("2030-01-01T00:00:00+00:00", "those of 2030-01-01")])  # fmt: skip
def test_an_unread_geecs_db_is_never_clear(settings: Settings, read_at: str | None, says: str) -> None:  # fmt: skip
    """The roster then lacks the DB devices, or holds old ones: one live device is not all of them."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/devices"):
            gateway = {"readAt": read_at, "error": "db down"}
            return httpx.Response(200, json={"devices": [{"name": "m", "family": "motor_record", "state": "live"}], "sources": {"gateway": gateway}})  # fmt: skip
        return httpx.Response(200, json=_detail("live"))

    module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(answer))  # fmt: skip
    with TestClient(create_app(settings, module)) as c:
        d = own(c)["devices"]
    assert (d["live"], d["total"], d["worst"]) == (1, 1, "unknown")
    assert says in d["problem"]


def test_an_unreadable_home_yaml_takes_down_its_list_alone(settings: Settings, module: ModuleClient) -> None:  # fmt: skip
    settings.experiment_dir.mkdir(parents=True)
    (settings.experiment_dir / "home.yaml").write_bytes(b"areas: \xff\xfe")
    with TestClient(create_app(settings, module)) as c:
        assert own(c)["problem"]
