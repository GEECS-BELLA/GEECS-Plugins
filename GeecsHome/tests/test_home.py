"""The site file, the reads, the view and the app, over fake services."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from geecs_home.app import create_app
from geecs_home.site import Site, SiteError

ROOT = Path(__file__).resolve().parents[1]
TODAY = dt.date(2026, 12, 23)


def word(state: str, kit: str) -> dict:
    return {"state": state, "kit": kit, "heartbeat": "live", "heartbeatKit": "ok"}


DEVICES = {
    "ok": True,
    "devices": [
        {"name": "Cam1", "family": "gige", "kind": "camera"},
        {"name": "Cam2", "family": "gige", "kind": "camera"},
        {"name": "Mot1", "family": "motor", "kind": None},
        {"name": "Box", "family": "dg645", "kind": "settables"},
    ],
    "words": {
        "Cam1": word("live", "ok"),
        "Cam2": word("not answering", "degraded"),
        "Mot1": word("live", "ok"),
        "Box": word("live", "ok"),
    },
    "not_live": [{"name": "Cam2", "ioc": "cam2", "cause": "heartbeat stale"}],
    "in_alarm": [{"name": "Mot1", "ioc": "mot1", "cause": "error: position"}],
}
SITE = {
    "facility": "LabA",
    "experiments": [
        {"id": "beam", "title": "Beam", "server_scanner_url": "http://scan", "server_control_room_url": "http://room", "control_room_url": "https://door"},
        {"id": "bench", "title": "Bench", "server_control_room_url": "http://room", "devices": ["Cam1", "Gone"]},
        {"id": "bare", "title": "Bare"},
    ],
    "rooms": [
        {"id": "timing", "title": "Timing", "spans": True, "devices": ["Box"]},
        {"id": "cave", "title": "Cave", "devices": ["Cam1", "Cam2"]},
    ],
    "services": [
        {"title": "Portal", "url": "https://door/portal", "server_health_url": "http://portal/health"},
        {"title": "Docs", "url": "https://docs"},
    ],
}  # fmt: skip


class Lab:
    """The other services: an answer per URL, the calls counted; an exception is raised."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.answers: dict = {
            "http://scan/api/status": {"run_word": "running", "run_kit": "running"},
            "http://scan/api/progress": {"scan_number": 7, "shots_done": 3, "planned_total": 10, "plan_name": "p"},
            "http://room/api/home/devices": DEVICES,
            "http://portal/health": {"ok": True},
        }  # fmt: skip

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(str(request.url))
        answer = self.answers[str(request.url)]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)  # fmt: skip

    def state(self, **site) -> dict:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        app = create_app(Site.model_validate(SITE | site), client, lambda: TODAY)
        with TestClient(app) as web:
            return web.get("/api/state").json()


@pytest.fixture
def lab() -> Lab:
    return Lab()


def test_an_experiment_shows_its_run_and_sorts_its_devices(lab):
    beam = lab.state()["experiments"][0]
    assert (beam["run"]["word"], beam["run"]["scan_number"], beam["run"]["shots_done"]) == ("running", 7, 3)  # fmt: skip
    devices = beam["devices"]
    # the alarm outranks the silent camera, though the module calls Mot1 live
    assert [(d["name"], d["kit"]) for d in devices["attention"]] == [("Mot1", "failed"), ("Cam2", "degraded")]  # fmt: skip
    assert (devices["live"], devices["total"], devices["worst"]) == (3, 4, "failed")
    assert [(r["id"], r["total"], r["bad"], r["kit"]) for r in devices["rooms"]] == [
        ("timing", 1, 0, "ok"),
        ("cave", 2, 1, "degraded"),
        ("unplaced", 1, 1, "failed"),
    ]
    urls = {d["name"]: d.get("url") for d in devices["rows"]}
    assert urls["Cam1"] == "https://door/device/camera/Cam1"
    assert urls["Mot1"] is None  # no page draws its family


def test_a_device_with_no_value_yet_is_said_not_raised(lab):
    quiet = {"words": DEVICES["words"] | {"Cam2": word("unknown", "unknown")}, "not_live": [], "in_alarm": []}  # fmt: skip
    lab.answers["http://room/api/home/devices"] = DEVICES | quiet
    beam = lab.state()["experiments"][0]["devices"]
    assert (beam["attention"], beam["quiet"], beam["live"], beam["worst"]) == ([], ["Cam2"], 3, "ok")  # fmt: skip
    assert [(r["bad"], r["quiet"]) for r in beam["rooms"]] == [(0, 0), (0, 1), (0, 0)]


def test_a_bench_shows_only_its_devices_and_their_rooms(lab):
    bench = lab.state()["experiments"][1]["devices"]
    assert [d["name"] for d in bench["rows"]] == ["Cam1", "Gone"]
    assert [d["name"] for d in bench["attention"]] == ["Gone"]  # named, but nobody lists it  # fmt: skip
    assert [r["id"] for r in bench["rooms"]] == ["cave", "unplaced"]


def test_an_experiment_without_services_is_only_links(lab):
    bare = lab.state()["experiments"][2]
    assert bare["run"] is None and bare["devices"] == {"state": "none"}


def test_a_dormant_device_counts_nowhere_until_it_is_live_or_overdue(lab):
    dormant = {
        "Cam2": {"why": "Removed", "review": "2027-01-15"},
        "Cam1": {"why": "Resting", "review": "2027-01-15"},
        "Stage": {"why": "Unplugged", "review": "2026-12-01"},
    }
    beam = lab.state(dormant=dormant)["experiments"][0]["devices"]
    assert [d["name"] for d in beam["attention"]] == ["Mot1"]
    assert (beam["live"], beam["total"]) == (2, 2)
    # Stage has no registry entry any more and is still listed
    assert {d["name"]: (d["live"], d["overdue"]) for d in beam["dormant"]} == {"Cam1": (True, False), "Cam2": (False, False), "Stage": (False, True)}  # fmt: skip


@pytest.mark.parametrize(
    "answer",
    [httpx.ConnectError("no"), httpx.Response(502), httpx.Response(200, text="<html>"), httpx.Response(200, json=[])],
)  # fmt: skip
def test_a_silent_source_is_unread_never_clear(lab, answer):
    lab.answers |= {"http://room/api/home/devices": answer, "http://scan/api/status": answer}  # fmt: skip
    beam = lab.state()["experiments"][0]
    assert beam["devices"]["state"] == "unread" and "live" not in beam["devices"]
    assert beam["run"]["ok"] is False and beam["run"]["kit"] == "degraded"


def test_the_control_rooms_own_reason_is_passed_on(lab):
    lab.answers["http://room/api/home/devices"] = {"ok": False, "detail": "the module answered 503"}  # fmt: skip
    assert lab.state()["experiments"][0]["devices"]["detail"] == "the module answered 503"  # fmt: skip


@pytest.mark.parametrize(
    "answer, kit",
    [({"ok": True}, "ok"), ({"status": "ok"}, "ok"), ({"ok": False}, "degraded"), (httpx.Response(503), "failed"), (httpx.ReadTimeout("slow"), "failed")],
)  # fmt: skip
def test_a_services_health(lab, answer, kit):
    lab.answers["http://portal/health"] = answer
    portal, docs = lab.state()["services"]
    assert portal["health"]["kit"] == kit and docs["health"] is None


def test_two_experiments_and_many_tabs_share_one_read(lab):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lab))
    with TestClient(create_app(Site.model_validate(SITE), client)) as web:
        for _ in range(5):
            web.get("/api/state")
    assert lab.calls.count("http://room/api/home/devices") == 1


def test_the_page_works_behind_a_prefix(lab):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lab))
    with TestClient(create_app(Site.model_validate(SITE), client)) as web:
        page = web.get("/", headers={"X-Forwarded-Prefix": "/home"})
        assert 'data-root="/home"' in page.text and "/home/static/home.js" in page.text
        assert web.get("/static/home.js").status_code == 200
        assert web.get("/healthz").json() == {"status": "ok", "facility": "LabA"}


def test_every_route_is_a_read():
    app = create_app(Site.model_validate(SITE))
    assert {m for r in app.routes for m in getattr(r, "methods", None) or ()} <= {"GET", "HEAD"}  # fmt: skip


def test_the_example_validates():
    site = Site.from_path(ROOT / "examples" / "home.yaml")
    assert [e.id for e in site.experiments] == ["beamline", "bench"]


@pytest.mark.parametrize(
    "change, says",
    [
        ({"experiments": []}, "at least 1"),
        ({"rooms": [{"id": "a", "title": "A", "devices": ["X"]}, {"id": "b", "title": "B", "devices": ["X"]}]}, "listed twice: X"),
        ({"services": [{"title": "Bad", "url": "javascript:alert(1)"}]}, "not an http"),
        ({"dormant": {"X": {"why": "no date"}}}, "review"),
        ({"typo": 1}, "typo"),
    ],
)  # fmt: skip
def test_a_bad_site_file_says_why(tmp_path, change, says):
    import yaml

    path = tmp_path / "home.yaml"
    path.write_text(yaml.safe_dump(SITE | change))
    with pytest.raises(SiteError, match=says):
        Site.from_path(path)
    with pytest.raises(SiteError):
        Site.from_path(tmp_path / "absent.yaml")
