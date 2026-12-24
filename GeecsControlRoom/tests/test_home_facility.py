"""The home's facility half: the home file, other services over HTTP, the hosts; over fake services."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from geecs_control_room import home_sources as sources
from geecs_control_room.app import create_app
from geecs_control_room.home import restart_page
from geecs_control_room.home_site import Site, SiteError, load_site, own_id
from geecs_control_room.home_sources import Sources
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
NOW = dt.datetime(2026, 12, 23, 12, 0, tzinfo=dt.timezone.utc)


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
    "unread": [],
    "not_live": [
        {
            "name": "Cam2",
            "state": "not answering",
            "kit": "degraded",
            "cause": "heartbeat stale",
        }
    ],
    "in_alarm": [
        {
            "name": "Mot1",
            "state": "live",
            "kit": "ok",
            "cause": "error: position",
        }
    ],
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


def room(tmp: Path, site: dict, client: httpx.AsyncClient | None = None, **more: str) -> TestClient:  # fmt: skip
    """A Control Room serving the experiment ``Own`` of ``site``, its own module silent."""

    def down(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    path = tmp / "home-site.yaml"
    path.write_text(json.dumps(site | {"experiments": [*site["experiments"], {"id": "own", "title": "Own"}]}))  # fmt: skip
    settings = Settings("Own", tmp, "http://canopy.test", "k", home_file=path, **more)  # fmt: skip
    module = ModuleClient("http://canopy.test", "k", transport=httpx.MockTransport(down))  # fmt: skip
    return TestClient(create_app(settings, module, client, now=lambda: NOW))


class Lab:
    """The other services: an answer per URL, the calls counted; an exception is raised."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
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

    def state(self, **beam) -> dict:
        first, *rest = SITE["experiments"]
        site = SITE | {"experiments": [first | beam, *rest]}
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        with room(self.tmp, site, client) as web:
            answer = web.get("/api/state").json()
        assert answer["experiments"].pop()["id"] == "own"
        return answer


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    return Lab(tmp_path)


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


def devices_of(lab, **answer) -> dict:
    lab.answers["http://room/api/home/devices"] = DEVICES | {"not_live": [], "in_alarm": []} | answer  # fmt: skip
    return lab.state()["experiments"][0]["devices"]


def silent(name: str, state: str, kit: str, cause: str) -> dict:
    words = DEVICES["words"] | {"Cam2": word("live", "ok")}
    row = {"name": name, "state": state, "kit": kit, "cause": cause}
    return {"words": words | {name: word(state, kit)}, "not_live": [row]}


def test_no_value_yet_is_said_apart_and_never_reads_clear(lab):
    beam = devices_of(
        lab, **silent("Cam2", "unknown", "unknown", "unknown: value, error[x]")
    )
    assert (beam["attention"], beam["unsure"], beam["worst"]) == ([], ["Cam2"], "unknown")  # fmt: skip
    assert [(r["unsure"], r["kit"]) for r in beam["rooms"]] == [(0, "ok"), (1, "unknown"), (0, "ok")]  # fmt: skip


def test_an_unknown_device_with_unreachable_roles_needs_attention(lab):
    beam = devices_of(lab, **silent("Cam2", "unknown", "unknown", "unreachable: gain; unknown: x"))  # fmt: skip
    assert [d["name"] for d in beam["attention"]] == ["Cam2"] and beam["unsure"] == []


def test_alarms_that_were_not_read_never_read_clear(lab):
    live = {n: word("live", "ok") for n in DEVICES["words"]}
    beam = devices_of(lab, words=live, unread=[{"name": "Box"}])
    assert (beam["attention"], beam["unsure"], beam["worst"]) == ([], ["Box"], "unknown")  # fmt: skip
    assert devices_of(lab, words=live)["worst"] == "ok"


def test_a_device_the_words_leave_out_is_still_shown(lab):
    alarm = {"name": "Mot1", "state": "error", "kit": "failed", "cause": "error: position"}  # fmt: skip
    beam = devices_of(lab, words={}, not_live=[alarm], in_alarm=[alarm])
    assert (beam["total"], beam["live"]) == (4, 3)
    assert [d["name"] for d in beam["attention"]] == ["Mot1"]


def test_a_bench_shows_only_its_devices_and_their_rooms(lab):
    bench = lab.state()["experiments"][1]["devices"]
    assert [d["name"] for d in bench["rows"]] == ["Cam1", "Gone"]
    assert [d["name"] for d in bench["attention"]] == ["Gone"]  # named, but nobody lists it  # fmt: skip
    assert [r["id"] for r in bench["rooms"]] == ["cave", "unplaced"]


def test_a_dormant_device_outside_the_named_ones_is_still_listed(lab):
    rest = {"Cam2": {"why": "Removed", "review": "2027-01-15"}}
    beam = lab.state(devices=["Cam1"], dormant=rest)["experiments"][0]["devices"]
    assert [d["name"] for d in beam["dormant"]] == ["Cam2"] and beam["total"] == 1


def test_an_experiment_without_services_is_only_links(lab):
    bare = lab.state()["experiments"][2]
    assert bare["run"] is None and bare["devices"] == {"state": "none"}


def test_a_dormant_device_counts_nowhere_until_it_is_live_or_overdue(lab):
    dormant = {
        "Cam2": {"why": "Removed", "review": "2027-01-15"},
        "Cam1": {"why": "Resting", "review": "2027-01-15"},
        "Stage": {"why": "Unplugged", "review": "2026-12-01"},
        "Mot1": {"why": "Parked", "review": "2027-01-15"},  # in alarm: it is on
    }
    beam, bench, _ = (e["devices"] for e in lab.state(dormant=dormant)["experiments"])
    assert beam["attention"] == [] and (beam["live"], beam["total"]) == (1, 1)
    assert bench["dormant"] == []  # another experiment's
    # Stage has no registry entry any more and is still listed
    assert {d["name"]: (d["on"], d["overdue"]) for d in beam["dormant"]} == {"Cam1": (True, False), "Cam2": (False, False), "Stage": (False, True), "Mot1": (True, False)}  # fmt: skip


@pytest.mark.parametrize(
    "answer",
    [httpx.ConnectError("no"), httpx.Response(502), httpx.Response(200, text="<html>"), httpx.Response(200, json=[]), httpx.Response(200, json={"ok": True}), httpx.Response(200, json=DEVICES | {"words": None}), httpx.Response(200, json=DEVICES | {"devices": [{}]})],
)  # fmt: skip
def test_a_silent_source_is_unread_never_clear(lab, answer):
    lab.answers["http://room/api/home/devices"] = answer
    beam = lab.state()["experiments"][0]
    assert beam["devices"]["state"] == "unread" and "live" not in beam["devices"]
    assert beam["run"]["word"] == "running"  # the rest of the page stands


@pytest.mark.parametrize("answer", [httpx.ConnectError("no"), httpx.Response(200, json=[])])  # fmt: skip
def test_a_silent_scanner_is_a_state(lab, answer):
    lab.answers["http://scan/api/status"] = answer
    run = lab.state()["experiments"][0]["run"]
    assert run["ok"] is False and run["kit"] == "degraded"


@pytest.mark.parametrize(
    "bad",
    [{"cause": ["unreachable: gain"]}, {"cause": {"a": 1}}, {"state": ["unknown"]}, {"kit": 3}, {"family": ["x"]}, {"kind": {}}, {"name": 7}],
)  # fmt: skip
def test_a_field_of_another_type_unreads_one_experiment_only(lab, bad):
    """It parses, so only the read's own check keeps it from failing the page."""
    row = {"name": "Cam2", "state": "unknown", "kit": "unknown", "family": "gige", "kind": "camera", "cause": ""}  # fmt: skip
    lab.answers["http://room/api/home/devices"] = httpx.Response(200, json=DEVICES | {"devices": [row | bad], "not_live": [row | bad]})  # fmt: skip
    beam, bench, bare = lab.state()["experiments"]
    assert beam["devices"]["state"] == bench["devices"]["state"] == "unread"
    assert beam["run"]["ok"] and bare["devices"]["state"] == "none"


@pytest.mark.parametrize("field, value", [("shots_done", "NaN"), ("planned_total", '"40"'), ("plan_name", "[]")])  # fmt: skip
def test_a_progress_field_of_another_type_unreads_the_run_only(lab, field, value):
    lab.answers["http://scan/api/progress"] = httpx.Response(200, text=f'{{"{field}": {value}}}')  # fmt: skip
    beam = lab.state()["experiments"][0]
    assert not beam["run"]["ok"] and beam["devices"]["state"] == "ok"


async def _slow_reads() -> None:
    """A Control Room slower than a page waits: "reading", one read, then its answer; its age is bounded."""
    now, gate, calls = [0.0], asyncio.Event(), []

    async def answer(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        await gate.wait()
        return httpx.Response(200, json=DEVICES)

    s = Sources(httpx.AsyncClient(transport=httpx.MockTransport(answer)), lambda: now[0])  # fmt: skip
    first, second = await asyncio.gather(s.devices("http://room"), s.devices("http://room"))  # fmt: skip
    assert first["reading"] and second["reading"] and len(calls) == 1
    gate.set()
    await asyncio.sleep(0.01)
    assert (await s.devices("http://room"))["ok"] and len(calls) == 1
    gate.clear()
    now[0] = 20.0  # past its period: the kept answer stands in, the next is read
    assert (await s.devices("http://room"))["ok"]
    await asyncio.sleep(0.01)
    assert len(calls) == 2
    now[0] = 40.0  # too old to show
    assert (await s.devices("http://room"))["reading"]
    await s.aclose()


def test_a_slow_control_room_does_not_hold_the_page(monkeypatch):
    monkeypatch.setattr(sources, "DEVICES_WAIT_S", 0.02)
    asyncio.run(_slow_reads())


def test_the_control_rooms_own_reason_is_passed_on(lab):
    lab.answers["http://room/api/home/devices"] = {"ok": False, "detail": "the module answered 503"}  # fmt: skip
    assert lab.state()["experiments"][0]["devices"]["detail"] == "the module answered 503"  # fmt: skip


@pytest.mark.parametrize(
    "answer, kit",
    [({"ok": True}, "ok"), ({"status": "ok"}, "ok"), ({"ok": False}, "degraded"), ({"status": "failed"}, "degraded"), ({"ok": True, "status": "failed"}, "degraded"), ({"status": "UP"}, "ok"), ({"status": "starting"}, "unknown"), ({"ok": None}, "unknown"), (httpx.Response(200, text="<html>Sign in</html>"), "unknown"), (httpx.Response(503), "failed"), (httpx.ReadTimeout("slow"), "failed")],
)  # fmt: skip
def test_a_services_health(lab, answer, kit):
    lab.answers["http://portal/health"] = answer
    portal, docs = lab.state()["services"]
    assert portal["health"]["kit"] == kit and docs["health"] is None


def svc(name: str, state: str = "running", behind: bool | None = False) -> dict:
    return {"name": name, "state": state, "since": "2026-12-20T01:02:03+00:00", "behind": behind}  # fmt: skip


def systems(tmp_path, *hosts: dict, age: float = 20, dormant: dict | None = None, **more) -> dict:  # fmt: skip
    """The page's systems for one status file, checked ``age`` seconds ago."""
    path = tmp_path / "iocs.json"
    checked = (NOW - dt.timedelta(seconds=age)).isoformat()
    path.write_text(
        json.dumps(
            {"checked": checked, "wanted_at": NOW.isoformat(), "hosts": list(hosts)}
            | more
        )
    )
    return read_systems(path, dormant)


def read_systems(path: Path, dormant: dict | None = None) -> dict:
    exp = {"id": "beam", "title": "Beam", "dormant": dormant or {}}
    site = {"facility": "LabA", "experiments": [exp], "server_ioc_status_file": str(path)}  # fmt: skip
    with room(path.parent, site) as web:
        assert 'href="#systems"' in web.get("/").text
        return web.get("/api/state").json()["systems"]


def host(name: str, *services: dict, error: str | None = None) -> dict:
    return {"host": name, "ok": error is None, "error": error, "services": list(services)}  # fmt: skip


def test_the_hosts_are_counted_and_the_worst_comes_first(tmp_path):
    got = systems(tmp_path, host("one", svc("cam1"), svc("cam2", "restarting")), host("two", svc("mot1", "stopped"), svc("test1", "bench"), svc("x", "unlisted")), host("three", svc("ps1", behind=True), svc("ps2", behind=None)))  # fmt: skip
    assert (got["running"], got["wanted"], got["behind"], got["worst"]) == (
        3,
        5,
        1,
        "failed",
    )
    assert [a["name"] for a in got["attention"]] == ["mot1", "cam2", "x"]
    assert [(h["kit"], h["running"], h["wanted"]) for h in got["hosts"]] == [("degraded", 1, 2), ("failed", 0, 1), ("ok", 2, 2)]  # fmt: skip


def test_all_running_is_ok_and_a_host_not_read_is_not(tmp_path):
    up = host("one", svc("cam1"))
    assert systems(tmp_path, up)["worst"] == "ok"
    got = systems(tmp_path, up, host("two", error="no answer in 25 s"))
    assert (got["worst"], got["unread"], got["hosts"][1]["kit"]) == ("failed", ["two"], "failed")  # fmt: skip
    lost = host("two", svc("cam9"), error="no answer") | {"ok": False}
    assert (
        systems(tmp_path, up, lost)["wanted"] == 1
    )  # nothing counts on a host not read


@pytest.mark.parametrize("hosts", [[], [host("one"), host("two")], [host("one", svc("cam1"), svc("cam2", "paused"))]])  # fmt: skip
def test_nothing_known_or_an_unknown_word_is_not_all_well(tmp_path, hosts):
    assert systems(tmp_path, *hosts)["worst"] == "unknown"


def test_an_old_list_of_what_should_run_is_not_all_well(tmp_path):
    ago = {h: (NOW - dt.timedelta(hours=h)).isoformat() for h in (0.5, 2)}
    recent, old = (systems(tmp_path, host("one", svc("cam1")), wanted_at=ago[h]) for h in (0.5, 2))  # fmt: skip
    assert (recent["worst"], recent["wanted_old"]) == ("ok", False)
    assert (old["worst"], old["wanted_old"]) == ("unknown", True)
    for at in (None, (NOW + dt.timedelta(hours=1)).isoformat()):  # not known; not yet
        assert systems(tmp_path, host("one", svc("cam1")), wanted_at=at)["worst"] == "unknown"  # fmt: skip


@pytest.mark.parametrize("age", [301, -301])
def test_an_old_status_is_never_well_and_raises_nothing(tmp_path, age):
    got = systems(tmp_path, host("one", svc("cam1"), svc("cam2", "stopped")), age=age)
    assert got["stale"] and got["worst"] == "unknown" and got["attention"] == []
    assert {s["kit"] for s in got["hosts"][0]["services"]} == {"unknown"}


def test_a_dormant_devices_service_may_be_stopped(tmp_path):
    off = {"U_Old_Box": {"why": "spare", "review": "2027-01-01"}}
    got = systems(tmp_path, host("one", svc("u-old-box", "stopped"), svc("cam1")), dormant=off)  # fmt: skip
    assert (got["worst"], got["running"], got["wanted"]) == ("ok", 1, 1)
    assert got["hosts"][0]["services"][0]["state"] == "dormant"


HOSTS = [host("one", svc("cam1"))]


@pytest.mark.parametrize(
    "text",
    [
        None,
        "{",
        "[]",
        json.dumps({"hosts": HOSTS}),
        json.dumps({"checked": "2026-12-23T12:00:00", "hosts": HOSTS}),
        json.dumps({"checked": NOW.isoformat(), "hosts": [host("one", svc("cam1") | {"state": ["up"]})]}),
        json.dumps({"checked": NOW.isoformat(), "hosts": [host("one", svc("cam1") | {"since": "soon"})]}),
        json.dumps({"checked": NOW.isoformat(), "hosts": [{"host": "one"}]}),
        json.dumps({"checked": NOW.isoformat(), "hosts": [host("\ud800")]}),
        json.dumps({"checked": NOW.isoformat(), "wanted_at": "today", "hosts": HOSTS}),
        "[" * 200000,
    ],
)  # fmt: skip
def test_a_status_that_cannot_be_read_is_said_so(tmp_path, text):
    path = tmp_path / "iocs.json"
    if text is not None:
        path.write_text(text)
    assert read_systems(path)["state"] == "unread"


def test_a_facility_without_the_check_has_no_systems_page(lab):
    assert lab.state()["systems"] == {"state": "none"}


def test_two_experiments_and_many_tabs_share_one_read(lab):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lab))
    with room(lab.tmp, SITE, client) as web:
        for _ in range(5):
            web.get("/api/state")
    assert lab.calls.count("http://room/api/home/devices") == 1


def test_the_page_works_behind_a_prefix(lab):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lab))
    with room(lab.tmp, SITE, client) as web:
        page = web.get("/", headers={"X-Forwarded-Prefix": "/home"})
        assert 'data-root="/home"' in page.text and "/home/static/home.js" in page.text
        assert web.get("/static/home.js").status_code == 200
        assert web.get("/healthz").json() == {"status": "ok", "experiment": "Own"}


def test_the_example_validates():
    site = Site.from_path(ROOT / "examples" / "home-site.yaml")
    assert [e.id for e in site.experiments] == ["beamline", "bench"]


@pytest.mark.parametrize(
    "change, says",
    [
        ({"experiments": []}, "at least 1"),
        ({"rooms": [{"id": "a", "title": "A", "devices": ["X"]}, {"id": "b", "title": "B", "devices": ["X"]}]}, "listed twice: X"),
        ({"services": [{"title": "Bad", "url": "javascript:alert(1)"}]}, "not an http"),
        ({"experiments": [{"id": "a", "title": "A", "dormant": {"X": {"why": "no date"}}}]}, "review"),
        ({"rooms": [{"id": "unsure", "title": "A"}]}, "reserved"),
        ({"services": [{"title": "Bad", "url": "http://host:port"}]}, "[Pp]ort"),
        ({"services": [{"title": "Bad", "url": "http://"}]}, "not an http"),
        ({"typo": 1}, "typo"),
    ],
)  # fmt: skip
def test_a_bad_site_file_says_why(tmp_path, change, says):
    import yaml

    path = tmp_path / "home-site.yaml"
    path.write_text(yaml.safe_dump(SITE | change))
    with pytest.raises(SiteError, match=says):
        Site.from_path(path)
    with pytest.raises(SiteError):
        Site.from_path(tmp_path / "absent.yaml")


@pytest.mark.parametrize(
    ("experiment", "expected"),
    [("Undulator", "undulator"), ("Test Stand 2", "test-stand-2"), ("_x_", "x")],
)
def test_an_experiments_id_is_its_geecs_name_in_lower_case(experiment, expected):
    assert own_id(experiment) == expected


def test_a_bad_home_file_never_takes_the_control_room_down(tmp_path):
    """It says what is wrong and shows this experiment alone; the device pages stay up."""
    path = tmp_path / "home-site.yaml"
    path.write_text("facility: [")
    settings = Settings("Own", tmp_path, "http://canopy.test", "k", home_file=path)
    with TestClient(create_app(settings)) as web:
        page = web.get("/").text
        assert "home file was not used" in page and "home-site.yaml" in page
        assert [e["id"] for e in web.get("/api/state").json()["experiments"]] == ["own"]
        assert web.get("/setups").status_code == 200


def test_a_home_file_without_this_experiment_still_shows_it_and_says_so(tmp_path):
    path = tmp_path / "home-site.yaml"
    path.write_text(json.dumps(SITE))
    site, problem = load_site(path, "Own")
    assert [e.id for e in site.experiments] == ["own", "beam", "bench", "bare"]
    assert "'own'" in problem
    assert load_site(None, "Own") == (Site(facility="Own", experiments=[{"id": "own", "title": "Own"}]), "")  # fmt: skip


def test_a_list_with_a_problem_or_nothing_in_it_is_never_clear(lab):
    lab.answers["http://room/api/home/devices"] = DEVICES | {"not_live": [], "in_alarm": [], "words": {n: word("live", "ok") for n in DEVICES["words"]}}  # fmt: skip
    assert lab.state()["experiments"][0]["devices"]["worst"] == "ok"
    assert lab.state(devices=[])["experiments"][0]["devices"]["worst"] == "unknown"
    lab.answers["http://room/api/home/devices"] |= {"problem": "Mot1: two families"}
    devices = lab.state()["experiments"][0]["devices"]
    assert devices["worst"] == "unknown" and "ok" not in {r["kit"] for r in devices["rooms"]}  # fmt: skip


@pytest.mark.parametrize("word_", ["\ud800", None])
def test_an_answer_that_cannot_be_drawn_is_one_source_unread(lab, word_):
    """A lone surrogate, and JSON nested past the parser's depth."""
    deep = "[" * 100_000 + "]" * 100_000
    bad = httpx.Response(200, content=json.dumps({"run_word": word_, "run_kit": "ok"}) if word_ else deep)  # fmt: skip
    for url in ("http://scan/api/status", "http://portal/health"):
        lab.answers[url] = bad
    state = lab.state()
    assert state["experiments"][0]["run"]["ok"] is False
    assert state["services"][0]["health"]["kit"] == "unknown"


def test_the_restart_page_of_a_native_devices_ioc(tmp_path):
    """Only where Troubleshoot is known, and for the one running IOC of its name."""
    folder = tmp_path / "scanner_configs/experiments/Own"
    folder.mkdir(parents=True)
    rows = {"U_Mot1": {}, "U_Cam1": {"ioc": "cams"}, "U_Off": {}, "U_Two": {}}
    entries = {n: {"family": "easydriver"} | r for n, r in rows.items()}
    (folder / "panel_devices.yaml").write_text(json.dumps({"schema_version": 1, "devices": entries}))  # fmt: skip
    path = tmp_path / "iocs.json"
    hosts = [host("one", svc("u-mot1", "restarting"), svc("cams"), svc("u-off", "stopped"), svc("u-two")), host("two", svc("u-two"))]  # fmt: skip
    path.write_text(json.dumps({"checked": NOW.isoformat(), "wanted_at": None, "hosts": hosts}))  # fmt: skip
    site = Site.model_validate({"facility": "LabA", "experiments": [{"id": "own", "title": "Own"}], "server_ioc_status_file": str(path)})  # fmt: skip

    def pages(where: str) -> list[str]:
        settings = Settings("Own", tmp_path, "http://canopy.test", "k", troubleshoot_url=where)  # fmt: skip

        async def all_() -> list[str]:
            async with httpx.AsyncClient() as client:
                read = Sources(client)
                return [await restart_page(settings, site, read, d) for d in (*rows, "U_LabVIEW")]  # fmt: skip

        return asyncio.run(all_())

    assert pages("https://door/fix") == ["https://door/fix/restart/one/u-mot1", "https://door/fix/restart/one/cams", "", "", ""]  # fmt: skip
    assert pages("") == [""] * 5


def test_the_pages_know_where_troubleshoot_is(tmp_path):
    env = {"GEECS_CONTROL_ROOM_EXPERIMENT": "Own", "GEECS_CONTROL_ROOM_CONFIGS_ROOT": str(tmp_path), "GEECS_CONTROL_ROOM_CANOPY_URL": "http://c", "GEECS_CONTROL_ROOM_READ_KEY": "k"}  # fmt: skip
    assert Settings.from_env(env).troubleshoot_url == ""
    assert Settings.from_env(env | {"GEECS_CONTROL_ROOM_TROUBLESHOOT_URL": "https://door/fix/"}).troubleshoot_url == "https://door/fix"  # fmt: skip
    site = {"facility": "LabA", "experiments": []}
    with room(tmp_path, site, troubleshoot_url="https://door/fix") as web:
        assert web.get("/api/state").json()["troubleshoot"] == "https://door/fix"
