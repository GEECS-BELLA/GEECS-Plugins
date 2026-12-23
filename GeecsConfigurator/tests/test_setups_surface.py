"""Setups on the surface: capture reads and never writes, the diff is the scanner's, relayed; Apply is a link.

Two layers: a fake scanner (an httpx mock transport recording every request)
for what this service sends and refuses, and the scanner's real demo app for
the routes' shapes (a rename there fails here). A captured setup is saved
through the one save route, so its author, tier and ownership are the
save's (scratch bare repo as origin).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from conftest import git
from fastapi.testclient import TestClient

from geecs_configurator.app import create_app
from geecs_configurator.settings import Settings

SCANNER = "http://scanner.test"
B = "?experiment=Bench"


class FakeScanner:
    """The scanner's routes as a recording mock: readbacks by name, a canned diff."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str, Any]] = []
        self.readings: dict[str, Any] = {"U_PS:Current": 1.25, "U_Jet:Pressure": 2.0}
        self.words: dict[str, str] = {"U_PLC:shutter1": "off"}
        self.devices = httpx.Response(200, json={"devices": [], "complete": True, "detail": ""})  # fmt: skip

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.seen.append((request.method, request.url.path, body))
        path, q = request.url.path, request.url.params
        if path == "/api/readback":
            name, word = q["variable"], q.get("word") == "true"
            if word and (
                name in self.words or name == "U_Slow:X"
            ):  # a slow numeric channel answers its second read
                return httpx.Response(200, json={"variable": name, "ok": True, "text": self.words.get(name, "1.250")})  # fmt: skip
            if (
                name in self.words
            ):  # the flag, never the wording, says "read it as a word"
                return httpx.Response(200, json={"variable": name, "ok": False, "detail": "any words the scanner chooses", "not_numeric": True})  # fmt: skip
            if name in self.readings:
                return httpx.Response(200, json={"variable": name, "ok": True, "value": self.readings[name]})  # fmt: skip
            return httpx.Response(200, json={"variable": name, "ok": False, "detail": "no answer from the gateway"})  # fmt: skip
        if path == "/api/device-list":
            return self.devices
        if path.endswith("/diff"):
            return httpx.Response(200, json={"name": "low_power", "digest": "abc", "rows": [], "changes": 0, "unread": 0})  # fmt: skip
        return httpx.Response(404, json={"detail": "no route"})


@pytest.fixture
def fake() -> FakeScanner:
    return FakeScanner()


def _app(settings: Settings, fake: FakeScanner) -> TestClient:
    return TestClient(create_app(settings, consumer_http=httpx.Client(transport=httpx.MockTransport(fake))))  # fmt: skip


@pytest.fixture
def surface(root: Path, fake: FakeScanner) -> TestClient:
    """Read-only (no commit path) with a scanner for Bench."""
    with _app(Settings(configs_root=root, experiment="Bench", scanner_url=SCANNER), fake) as c:  # fmt: skip
        yield c


@pytest.fixture
def committing_surface(origin: Path, fake: FakeScanner, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> TestClient:  # fmt: skip
    """The commit path on over origin, owning Bench, with a scanner for Bench."""
    monkeypatch.setattr("geecs_configurator.app.FRESH_S", -1.0)
    env = {"GEECS_CONFIGURATOR_EXPERIMENTS": "Bench", "GEECS_CONFIGURATOR_STATE_DIR": str(tmp_path_factory.mktemp("service")), "GEECS_CONFIGURATOR_ORIGIN": str(origin), "GEECS_CONFIGURATOR_RECONCILE_SECONDS": "0", "GEECS_CONFIGURATOR_FETCH_SECONDS": "0", "GEECS_CONFIGURATOR_EXPERIMENT": "Bench", "GEECS_CONFIGURATOR_SCANNER_URL": f"Bench={SCANNER},Empty={SCANNER}"}  # fmt: skip
    with _app(Settings.from_env(env), fake) as c:
        yield c


CAPTURE = {"name": "warm", "description": "as it is now", "operator": "Ada", "variables": ["U_PS:Current", "U_PLC:shutter1", "U_Gone:X", "U_Slow:X", "nonsense"]}  # fmt: skip


# ------------------------------------------------------------------ capture


def test_capture_reads_every_variable_and_writes_nothing(surface: TestClient, fake: FakeScanner) -> None:  # fmt: skip
    r = surface.post(f"/api/setups/capture{B}", json=CAPTURE)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["id"] == "warm.yaml"
    steps = out["document"]["steps"]
    assert steps == [
        {"do": "set", "device": "U_PS", "variable": "Current", "value": 1.25},
        {
            "do": "set",
            "device": "U_PLC",
            "variable": "shutter1",
            "value": "off",
        },  # read again as a word
    ]
    captured = out["document"]["captured"]
    assert captured["by"] == "Ada" and captured["readbacks"] == [{"device": "U_PS", "variable": "Current"}, {"device": "U_PLC", "variable": "shutter1"}]  # fmt: skip
    assert [u["variable"] for u in out["unread"]] == [
        "U_Gone:X",
        "U_Slow:X",
        "nonsense",
    ]  # a silent numeric read is never re-read as a word
    # a read, only: every request to the scanner was a GET of its readback
    assert {(m, p) for m, p, _ in fake.seen} == {("GET", "/api/readback")}


def test_capture_refuses_without_an_operator_a_bad_name_or_any_reading(surface: TestClient, fake: FakeScanner) -> None:  # fmt: skip
    for body, words in (
        ({**CAPTURE, "operator": "  "}, "operator is required"),
        ({**CAPTURE, "variables": []}, "choose the variables"),
        ({**CAPTURE, "name": "warm.yaml"}, "file stem"),
        ({**CAPTURE, "variables": ["U_Gone:X"]}, "nothing to capture"),
    ):
        r = surface.post(f"/api/setups/capture{B}", json=body)
        assert r.status_code == 422 and words in r.text, r.text


def test_no_scanner_no_capture_or_diff(root: Path, fake: FakeScanner) -> None:
    with _app(Settings(configs_root=root, experiment="Bench"), fake) as c:
        assert c.post(f"/api/setups/capture{B}", json=CAPTURE).status_code == 503
        assert c.get(f"/api/setups/low_power/diff{B}").status_code == 503
    assert fake.seen == []


def test_a_capture_saves_through_the_save_route_as_the_operators(committing_surface: TestClient, origin: Path) -> None:  # fmt: skip
    draft = committing_surface.post(f"/api/setups/capture{B}", json=CAPTURE).json()
    r = committing_surface.put(f"/api/documents/setup/{draft['id']}{B}", json={"document": draft["document"], "etag": "", "operator": "Ada", "create": True})  # fmt: skip
    assert r.status_code == 200 and r.json()["outcome"] == "committed", r.text
    assert (
        git("log", "-1", "--format=%an", "main", cwd=origin) == "Ada via configurator"
    )
    saved = yaml.safe_load(git("show", "main:scanner_configs/experiments/Bench/setups/warm.yaml", cwd=origin))  # fmt: skip
    assert saved["steps"][0]["value"] == 1.25 and saved["captured"]["by"] == "Ada"
    # a second capture under the same name never replaces the first
    r = committing_surface.put(f"/api/documents/setup/{draft['id']}{B}", json={"document": draft["document"], "etag": "", "operator": "Bo", "create": True})  # fmt: skip
    assert r.status_code == 409


# ------------------------------------------------------------------ the diff, relayed; Apply, a link


def test_the_diff_and_the_device_list_are_the_scanners(surface: TestClient, fake: FakeScanner) -> None:  # fmt: skip
    assert surface.get(f"/api/setups/low_power/diff{B}").json()["digest"] == "abc"
    assert surface.get(f"/api/device-list{B}").json() == fake.devices.json()
    assert [(m, p) for m, p, _ in fake.seen] == [("GET", "/api/setups/low_power/diff"), ("GET", "/api/device-list")]  # fmt: skip


# ------------------------------------------------------------------ Validate, against the device list

SETUP = {"name": "low_power", "steps": [{"do": "set", "device": "U_PS", "variable": "Current", "value": 1.5}]}  # fmt: skip


def _validate(client: TestClient, document: Any = SETUP, kind: str = "setup") -> Any:
    r = client.post(f"/api/validate/{kind}{B}", json={"document": document})
    assert r.status_code == 200, r.text
    return r.json()


def test_validate_reads_the_list_once_and_a_problem_leaves_the_setup_valid(surface: TestClient, fake: FakeScanner) -> None:  # fmt: skip
    out = _validate(surface, {**SETUP, "steps": SETUP["steps"] * 3})
    assert out["ok"] and out["errors"] == [] and out["devices"]["checked"]
    assert [p["loc"] for p in out["devices"]["problems"]] == [["steps", i, "device"] for i in range(3)]  # fmt: skip
    assert [(m, p) for m, p, _ in fake.seen] == [("GET", "/api/device-list")]


def test_only_a_valid_setup_asks_for_the_devices(surface: TestClient, fake: FakeScanner) -> None:  # fmt: skip
    assert "devices" not in _validate(surface, {"name": "x", "steps": []})
    assert "devices" not in _validate(surface, {}, "archive_policy")
    assert fake.seen == []


@pytest.mark.parametrize("answer, says", [
    (httpx.Response(404, json={"detail": "Not Found"}), "answered 404"),
    (httpx.Response(200, json={"devices": [{"name": "U_PS"}]}), "not a device list"),
    (httpx.Response(200, text="<html>a proxy</html>"), "not a device list"),
])  # fmt: skip
def test_a_scanner_that_gives_no_list_leaves_the_schemas_answer_and_says_so(surface: TestClient, fake: FakeScanner, answer: httpx.Response, says: str) -> None:  # fmt: skip
    fake.devices = answer
    out = _validate(surface)
    assert out["ok"] and not out["devices"]["checked"]
    assert says in out["devices"]["detail"] and out["devices"]["problems"] == []


def test_with_no_scanner_validate_says_the_devices_were_not_checked(root: Path, fake: FakeScanner) -> None:  # fmt: skip
    with _app(Settings(configs_root=root, experiment="Bench"), fake) as c:
        out = _validate(c)
    assert out["ok"] and "no scanner configured" in out["devices"]["detail"]


def test_a_save_neither_asks_for_the_devices_nor_refuses_over_them(committing_surface: TestClient, fake: FakeScanner) -> None:  # fmt: skip
    assert _validate(committing_surface)["devices"]["problems"]
    fake.seen.clear()
    r = committing_surface.put(f"/api/documents/setup/new.yaml{B}", json={"document": {**SETUP, "name": "new"}, "etag": "", "operator": "Ada", "create": True})  # fmt: skip
    assert r.status_code == 200 and r.json()["outcome"] == "committed", r.text
    assert fake.seen == []


def test_no_route_applies_a_setup(surface: TestClient, fake: FakeScanner) -> None:  # fmt: skip
    """The apply left this service: a setup is applied from the Control Room's setups page."""
    assert surface.post(f"/api/setups/low_power/apply{B}", json={"operator": "Ada"}).status_code in (404, 405)  # fmt: skip
    assert fake.seen == []


def test_apply_links_to_the_control_rooms_setups_page_for_an_owned_experiment(root: Path, fake: FakeScanner) -> None:  # fmt: skip
    """The link opens the experiment's own Control Room at /setups#<name>; another box's experiment, one with no Control Room, or none set, shows none."""
    other = root / "scanner_configs/experiments/Empty/setups"
    other.mkdir(parents=True)
    (other / "low_power.yaml").write_text(
        "name: low_power\nsteps:\n  - {do: wait, seconds: 1}\n"
    )
    env = {"GEECS_CONFIGS_ROOT": str(root), "GEECS_EXPERIMENT": "Bench", "GEECS_CONFIGURATOR_EXPERIMENTS": "Bench", "GEECS_CONFIGURATOR_SCANNER_URL": f"Bench={SCANNER},Empty={SCANNER}", "GEECS_CONFIGURATOR_CONTROL_ROOM_URL": "https://front.test/control/"}  # fmt: skip
    with _app(Settings.from_env(env), fake) as c:
        page = c.get(f"/{B}&kind=setup&id=low_power.yaml").text
        assert 'href="https://front.test/control/setups#low_power"' in page
        assert 'id="live-apply"' not in c.get("/?experiment=Empty&kind=setup&id=low_power.yaml").text  # fmt: skip
    env["GEECS_CONFIGURATOR_EXPERIMENTS"] = "Bench,Empty"
    env["GEECS_CONFIGURATOR_CONTROL_ROOM_URL"] = "Bench=https://front.test/bench"
    with _app(Settings.from_env(env), fake) as c:
        assert 'href="https://front.test/bench/setups#low_power"' in c.get(f"/{B}&kind=setup&id=low_power.yaml").text  # fmt: skip
        # owned, but its Control Room is not named: never the other experiment's
        assert 'id="live-apply"' not in c.get("/?experiment=Empty&kind=setup&id=low_power.yaml").text  # fmt: skip
    env["GEECS_CONFIGURATOR_CONTROL_ROOM_URL"] = (
        "Bench=https://front.test/bench,https://x.test"
    )
    with pytest.raises(Exception, match="CONTROL_ROOM_URL"):
        Settings.from_env(env)
    del env["GEECS_CONFIGURATOR_CONTROL_ROOM_URL"]
    with _app(Settings.from_env(env), fake) as c:
        assert 'id="live-apply"' not in c.get(f"/{B}&kind=setup&id=low_power.yaml").text  # fmt: skip
    assert fake.seen == []


def test_a_silent_scanner_is_a_502(root: Path) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with TestClient(create_app(Settings(configs_root=root, experiment="Bench", scanner_url=SCANNER), consumer_http=httpx.Client(transport=httpx.MockTransport(down)))) as c:  # fmt: skip
        assert c.get(f"/api/setups/low_power/diff{B}").status_code == 502
        r = c.post(f"/api/setups/capture{B}", json=CAPTURE)
        assert r.status_code == 422 and "nothing to capture" in r.text
        out = _validate(c)
        assert out["ok"] and "did not answer" in out["devices"]["detail"]


# ------------------------------------------------------------------ against the scanner's real demo app


@pytest.fixture
def demo(root: Path, tmp_path: Path) -> TestClient:
    """This app, its scanner the scanner's demo app (stepped by hand)."""
    from geecs_scanner.service import ScannerService, StreamCache
    from geecs_scanner.service.demo import DemoQueueClient, DemoReadback, DemoResolver, demo_preflight  # fmt: skip
    from geecs_scanner.web import create_app as scanner_app

    streams = StreamCache(clock=lambda: 1_000.0)
    manager = DemoQueueClient(streams, period=0.0, user="contract")
    service = ScannerService(manager, DemoResolver(), experiment="Demo", identity="contract", streams=streams, preflight=demo_preflight, readback=DemoReadback(manager), heartbeat_path=tmp_path / "hb.json")  # fmt: skip
    with TestClient(scanner_app(service)) as scanner:
        settings = Settings(configs_root=root, experiment="Bench", scanner_url=str(scanner.base_url))  # fmt: skip
        with TestClient(create_app(settings, consumer_http=scanner)) as c:
            yield c


def test_capture_and_diff_against_the_scanners_routes(demo: TestClient) -> None:
    out = demo.post(f"/api/setups/capture{B}", json={**CAPTURE, "variables": ["U_S1H:current"]}).json()  # fmt: skip
    assert out["document"]["steps"][0]["value"] == 0.0 and out["unread"] == []
    d = demo.get(f"/api/setups/low_power/diff{B}").json()
    assert {r["variable"] for r in d["rows"]} == {"current", "Jet pressure", "shutter1", "shutter2"}  # fmt: skip


def test_the_scanners_readback_reads_a_word(demo: TestClient) -> None:
    from geecs_configurator.apply import ScannerClient

    scanner: ScannerClient = demo.app.state.consumers.scanners["Bench"]
    status, body = scanner.readback("U_148_PLC:shutter1", word=True)
    assert status == 200 and body["text"] == "off"
