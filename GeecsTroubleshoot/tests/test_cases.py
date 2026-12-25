"""A report from the click to the logbook, against the real logbook app."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import time
from pathlib import Path

import httpx
import pytest
from conftest import CAMERA, LOGBOOK, OLD, PUMP, ROOM, SCANNER, finished, report
from geecs_logbook.tags import parse_tags
from geecs_web_theme.testing import node_available

from geecs_troubleshoot import desk
from geecs_troubleshoot.models import Case, Finding, Subject
from geecs_troubleshoot.paths import PROBLEMS, STANDARD, checks_for
from geecs_troubleshoot.post import Logbook, body, tag
from geecs_troubleshoot.reads import GetOnly, Reads
from geecs_troubleshoot.settings import Settings, SettingsError


def texts(case: dict) -> dict[str, tuple[str, str]]:
    return {f["check"]: (f["state"], f["text"]) for f in case["findings"]}


def entries(facility) -> list[dict]:
    from fastapi.testclient import TestClient

    return TestClient(facility.logbook).get(f"/api/month/{dt.date.today():%Y-%m}/entries").json()  # fmt: skip


def test_a_device_report_is_checked_and_posted(facility, serve):
    client = serve()
    sent = report(client, "device", CAMERA, "frozen")
    assert sent.status_code == 201
    case = finished(client, sent.json()["id"])
    found = texts(case)
    assert found["device_state"] == ("ok", "Its state is live")
    assert found["heartbeat"][0] == "ok"
    assert found["container"] == ("ok", "Its container on host1 is running, started 2 days ago")  # fmt: skip
    assert found["same_host"] == (
        "problem",
        "Also not running on this host: lab-motor (stopped)",
    )
    assert found["other_devices"] == ("ok", f"Other devices with a fault now: {PUMP}")
    [entry] = entries(facility)
    assert case["entry_url"] == f"https://door.test/lab/logbook/entry/{entry['entry_id']}"  # fmt: skip
    assert (entry["author"], entry["book"]) == ("Ada", "ops")
    assert entry["tags"] == ["troubleshoot", "u_cam1"]
    assert (entry["payload"]["kind"], entry["payload"]["devices"]) == ("problem", [CAMERA])  # fmt: skip
    assert f"https://door.test/troubleshoot/cases/{case['id']}" in entry["body_md"]


def checked(client, id: str) -> dict:
    """The case once it is checked, with nothing pressed."""
    for _ in range(200):
        if (case := client.get(f"/api/cases/{id}").json())["status"] == "checked":
            return case
        time.sleep(0.02)
    raise AssertionError(case)


def test_a_check_posts_nothing_until_somebody_presses(facility, serve, monkeypatch):
    monkeypatch.setattr(desk, "RETRY_S", 0.02)
    client = serve()
    id = report(client, "device", CAMERA, "frozen").json()["id"]
    case = checked(client, id)
    time.sleep(0.2)  # rounds of the retry
    assert case["findings"] and (case["entry_id"], case["post_by"]) == (None, None)
    assert facility.posts == 0 and entries(facility) == []
    # by who posts, who need not be who reported; pressed again, it is the same post
    for by in ("Grace", "Bob"):
        sent = client.post(f"/api/cases/{id}/post", json={"by": by})
        assert (sent.status_code, sent.json()["post_by"]) == (202, "Grace")
    finished(client, id)
    [entry] = entries(facility)
    assert (entry["author"], facility.posts) == ("Grace", 1)


def test_a_late_post_the_logbook_refuses_is_tried_for_a_day_of_its_own(facility, serve, monkeypatch):  # fmt: skip
    monkeypatch.setattr(desk, "RETRY_S", 0.03)
    real, clock, refused = facility.logbook_transport(), [dt.datetime.now().astimezone()], []  # fmt: skip

    class Door(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if not refused:
                refused.append(1)
                return httpx.Response(422, request=request)
            return await real.handle_async_request(request)

    monkeypatch.setattr(facility, "logbook_transport", Door)
    client = serve(now=lambda: clock[0])
    id = report(client, "device", CAMERA, "error").json()["id"]
    checked(client, id)
    clock[0] += desk.GIVE_UP * 2
    client.post(f"/api/cases/{id}/post", json={"by": "Ada"})
    for _ in range(100):
        if client.get(f"/api/cases/{id}").json()["entry_id"]:
            break
        time.sleep(0.02)
    assert refused and facility.posts == 1


def test_a_case_that_cannot_be_posted_says_so(facility, serve):
    from geecs_troubleshoot.store import Store

    client = serve()
    store = Store(facility.root / "state/cases.db")
    base = {"experiment": "Lab", "reporter": "Ada", "created_at": dt.datetime.now().astimezone()}  # fmt: skip
    ioc = Subject(kind="ioc", name="host1/lab-cam1")
    store.save(Case(id="busy", subject=ioc, problem="not-sure", **base))
    store.save(Case(id="alone", subject=ioc, problem="restart", status="checked", **base))  # fmt: skip
    store.close()
    for id, by, code in (("busy", "Ada", 409), ("alone", "Ada", 404), ("none", "Ada", 404), ("busy", " ", 422)):  # fmt: skip
        assert client.post(f"/api/cases/{id}/post", json={"by": by}).status_code == code
    assert facility.posts == 0


@pytest.mark.skipif(not node_available(), reason="node is not installed")
def test_the_case_page_offers_the_post_and_then_follows_it():
    here = Path(__file__).parent
    case = {"id": "x", "title": "cam", "problem": "error", "problem_title": "Error", "reporter": "Ada", "created_at": "2030-01-01T10:00:00Z", "findings": [], "entry_id": None, "entry_url": "", "scan_url": "", "post_by": None, "post_problem": "", "refused": False}  # fmt: skip
    asked = case | {"status": "checked", "post_by": "Ada"}
    says = [case | {"status": "checking"}, case | {"status": "checked"}, asked, asked | {"entry_id": "e1"}]  # fmt: skip
    done = subprocess.run(["node", here / "case_page.js", here.parent / "geecs_troubleshoot/static/case.js"], input=json.dumps(says), capture_output=True, text=True, timeout=20)  # fmt: skip
    assert done.returncode == 0, done.stderr
    checking, offered, posting, posted = json.loads(done.stdout)
    assert (checking["form"], checking["waits"]) == (False, True)
    assert (offered["form"], offered["waits"]) == (True, False)
    assert (posting["form"], posting["waits"], posting["sent"]) == (False, True, {"by": "Ada"})  # fmt: skip
    assert (posted["form"], posted["waits"]) == (False, False) and "Posted" in posted["text"]  # fmt: skip


def test_only_the_logbook_is_written(facility, serve):
    client = serve()
    for kind, name in (("device", CAMERA), ("ioc", "host1/lab-cam1"), ("ioc", "services/Scanner"), ("scanner", "lab")):  # fmt: skip
        finished(client, report(client, kind, name, "not-sure").json()["id"])
    assert facility.sent and {m for m, _ in facility.sent} == {"GET"}
    assert facility.posts == 4


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "HEAD"])
async def test_the_reading_client_refuses_every_other_method(method):
    async def never(request):
        raise AssertionError("sent")

    async with httpx.AsyncClient(transport=GetOnly(httpx.MockTransport(never))) as client:  # fmt: skip
        with pytest.raises(PermissionError):
            await client.request(method, "http://x.test/")


def test_the_problem_adds_checks_and_removes_none():
    for kind, rows in PROBLEMS.items():
        assert "not-sure" in rows
        for problem in rows:
            assert set(STANDARD[kind]) <= set(checks_for(kind, problem))


def test_the_same_report_again_opens_the_same_case(facility, serve):
    clock = [dt.datetime.now().astimezone()]
    client = serve(now=lambda: clock[0])
    first = report(client, "device", CAMERA, "frozen")
    again = report(client, "device", CAMERA, "frozen")
    assert (again.status_code, again.json()["id"]) == (200, first.json()["id"])
    assert report(client, "device", CAMERA, "error").status_code == 201
    clock[0] += desk.SAME + dt.timedelta(seconds=1)
    assert report(client, "device", CAMERA, "frozen").status_code == 201


def test_a_silent_logbook_is_tried_again_and_posted_once(facility, serve, monkeypatch):
    monkeypatch.setattr(desk, "RETRY_S", 0.05)
    facility.logbook_down = True
    client = serve()
    id = report(client, "device", CAMERA, "error").json()["id"]
    assert "did not answer" in finished(client, id, posted=False)["post_problem"]
    facility.logbook_down = False
    assert finished(client, id)["post_problem"] == ""
    assert len(entries(facility)) == 1


def test_a_create_whose_answer_was_lost_is_found_not_repeated(facility, serve, monkeypatch):  # fmt: skip
    monkeypatch.setattr(desk, "RETRY_S", 0.05)
    real, lost = facility.logbook_transport(), []

    class Loses(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            answer = await real.handle_async_request(request)
            if request.method == "POST" and not lost:
                lost.append(1)
                raise httpx.ReadTimeout("late", request=request)
            return answer

    monkeypatch.setattr(facility, "logbook_transport", Loses)
    client = serve()
    finished(client, report(client, "device", CAMERA, "error").json()["id"])
    assert lost and facility.posts == 1 and len(entries(facility)) == 1


def test_a_restart_finishes_the_case(facility, serve):
    from geecs_troubleshoot.store import Store

    settings = facility.settings()
    store = Store(settings.state_dir / "cases.db")
    store.save(Case(id="left", subject=Subject(kind="device", name=CAMERA), problem="error", experiment="Lab", reporter="Ada", created_at=dt.datetime.now().astimezone()))  # fmt: skip
    store.close()
    assert finished(serve(), "left")["findings"]


def test_a_source_that_is_down_is_not_checked_and_not_a_fault(facility, serve):
    facility.status(age_s=4000)
    facility.front()
    client = serve()
    client.get("/api/subjects")
    del facility.answers[f"{ROOM}/api/devices/{CAMERA}"]
    found = texts(finished(client, report(client, "device", CAMERA, "error").json()["id"]))  # fmt: skip
    assert found["device_state"] == ("unknown", "The device's page did not answer (ConnectError)")  # fmt: skip
    assert found["device_ioc"] == ("unknown", "The IOC status is 1 hour old")  # fmt: skip


def test_the_lists_outlive_their_source(facility, serve):
    client = serve()
    before = client.get("/api/subjects").json()
    facility.answers.clear()
    facility.iocs.unlink()
    after = serve().get("/api/subjects").json()
    assert after["device"] == before["device"] and after["ioc"] == before["ioc"]
    assert len(after["old"]) == 3 and before["old"] == []


def test_a_dormant_device_is_refused_with_its_reason(serve):
    client = serve()
    refused = report(client, "device", OLD, "error")
    assert refused.status_code == 409 and "lens is out" in refused.json()["detail"]
    assert report(client, "device", "U_Nope", "error").status_code == 404
    assert report(client, "device", CAMERA, "failed").status_code == 422


def test_a_labview_device_says_how_little_is_known(facility, serve):
    facility.answers[f"{ROOM}/api/devices/{PUMP}"] = {"source": "gateway", "state": "not answering", "roles": []}  # fmt: skip
    client = serve()
    case = finished(client, report(client, "device", PUMP, "frozen").json()["id"])
    assert [f["check"] for f in case["findings"]] == ["device_state", "recent_writes", "other_devices"]  # fmt: skip
    assert "not connected" in case["findings"][0]["text"]


def test_an_ioc_the_registry_does_not_name_is_found_by_the_devices_own_name(facility, serve):  # fmt: skip
    path = facility.root / "configs/scanner_configs/experiments/Lab/panel_devices.yaml"
    path.write_text(path.read_text().replace(", ioc: lab-cam1", ""))
    client = serve()
    # no service bears the device's name: not known, and not a fault
    found = texts(finished(client, report(client, "device", CAMERA, "error").json()["id"]))  # fmt: skip
    assert found["device_ioc"][0] == "unknown"
    facility.iocs.write_text(facility.iocs.read_text().replace("lab-cam1", "u-cam1"))
    facility.front()
    client = serve()
    found = texts(finished(client, report(client, "device", CAMERA, "frozen").json()["id"]))  # fmt: skip
    assert found["container"][0] == "ok"
    found = texts(finished(client, report(client, "ioc", "host1/u-cam1", "down").json()["id"]))  # fmt: skip
    assert found["devices_served"] == (
        "ok",
        f"It serves {CAMERA}. Those with a fault: none known",
    )


def test_a_down_ioc_says_so(facility, serve):
    facility.status(state="stopped")
    facility.front()
    client = serve()
    found = texts(finished(client, report(client, "ioc", "host1/lab-cam1", "down").json()["id"]))  # fmt: skip
    assert found["container"] == ("problem", "Its container on host1 is stopped")
    assert found["devices_served"] == (
        "ok",
        f"It serves {CAMERA}. Those with a fault: none known",
    )


NOW = dt.datetime.now().timestamp


@pytest.mark.parametrize(
    ("progress", "state", "says"),
    [
        ({"state": "running", "shots_done": 50, "waiting_on": CAMERA, "waiting_s": 0.2}, "ok", "running: 50 of 100"),
        ({"state": "running", "shots_done": 50, "updated_at": 1.0}, "unknown", "last news"),
        ({"state": "paused", "shots_done": 5, "paused_reason": "no beam"}, "problem", "paused after 5 of 100 shots: no beam"),
        ({"state": "done", "shots_done": 100, "exit_status": "success", "waiting_on": CAMERA}, "ok", "last scan, 8, ended"),
        ({"state": "aborted", "shots_done": 9, "exit_status": "abort"}, "problem", "ended after 9 of 100 shots: abort"),
    ],
)  # fmt: skip
def test_a_healthy_scan_is_not_a_problem(facility, serve, progress, state, says):
    facility.answers[f"{SCANNER}/api/progress"] = {"available": True, "scan_number": 8, "planned_total": 100, "updated_at": NOW()} | progress  # fmt: skip
    client = serve()
    found = texts(finished(client, report(client, "scanner", "lab", "stuck").json()["id"]))  # fmt: skip
    assert found["progress"][0] == state and says in found["progress"][1]


def test_a_silent_hosts_iocs_stay_in_the_list_and_can_be_reported(facility, serve):
    before = serve().get("/api/subjects").json()
    facility.status(up=False)
    facility.front()
    client = serve()
    after = client.get("/api/subjects").json()
    assert after["ioc"] == before["ioc"] and after["old"] == ["not answering: host1"]
    found = texts(finished(client, report(client, "ioc", "host1/lab-cam1", "down").json()["id"]))  # fmt: skip
    assert found["container"] == ("problem", "host1 did not answer: timed out")


def test_a_partial_device_list_takes_no_device_away(facility, serve):
    serve().get("/api/subjects")
    del facility.devices["rows"][PUMP]
    facility.devices["problem"] = "the GEECS DB was not read"
    facility.front()
    client = serve()
    lists = client.get("/api/subjects").json()
    assert PUMP in [d["name"] for d in lists["device"]]
    assert lists["old"] == ["the GEECS DB was not read"]
    assert report(client, "device", PUMP, "error").status_code == 201


def test_no_fault_is_said_only_when_every_device_was_read(facility, serve):
    from conftest import device

    facility.devices["rows"][PUMP] = device(PUMP, "unknown", "Pump", "settables")
    facility.devices["rows"][CAMERA] = device(CAMERA, "live", "ad_camera_chain", "camera", unread=True)  # fmt: skip
    facility.front()
    client = serve()
    found = texts(finished(client, report(client, "ioc", "host1/lab-cam1", "not-sure").json()["id"]))  # fmt: skip
    assert found["devices_served"][0] == "unknown"
    found = texts(finished(client, report(client, "scanner", "lab", "wont-start").json()["id"]))  # fmt: skip
    assert found["devices"][0] == "unknown" and PUMP in found["devices"][1]


@pytest.mark.parametrize(("verdict", "says"), [("not answering", "its power, its cable"), ("error", "an error or alarm"), ("stale", "nothing new"), ("unreachable", "its configuration, not the device")])  # fmt: skip
def test_a_fault_behind_a_running_ioc_is_said_to_be_there(facility, serve, verdict, says):  # fmt: skip
    page = facility.answers[f"{ROOM}/api/devices/{CAMERA}"]
    page["state"] = page["roles"][0]["verdict"] = verdict
    client = serve()
    case = finished(client, report(client, "device", CAMERA, "error").json()["id"])
    assert case["findings"][0]["check"] == "heartbeat" and says in case["findings"][0]["text"]  # fmt: skip


def test_the_iocs_of_one_experiment_do_not_wait_for_anothers_list(facility, serve, monkeypatch):  # fmt: skip
    from conftest import device

    monkeypatch.setattr("geecs_troubleshoot.reads.TTL_S", -1)  # every read is seen

    facility.devices["rows"][CAMERA] = device(CAMERA, "error", "ad_camera_chain", "camera", cause="error: detector")  # fmt: skip
    facility.front()
    two = "http://scanner2.test"
    folder = facility.root / "configs/scanner_configs/experiments/Two"
    folder.mkdir()
    (folder / "panel_devices.yaml").write_text("schema_version: 1\ndevices:\n  U_Far: {family: ad_camera_chain, prefix: 'two:far:', ioc: two-far}\n")  # fmt: skip
    client = serve(GEECS_TROUBLESHOOT_LOGBOOKS=f"Lab={LOGBOOK},Two={LOGBOOK}", GEECS_TROUBLESHOOT_SCANNERS=f"Lab={SCANNER},Two={two}")  # fmt: skip
    client.get("/api/subjects")
    facility.sent.clear()
    case = finished(client, report(client, "ioc", "host1/lab-cam1", "not-sure").json()["id"])  # fmt: skip
    assert any(f["text"].startswith(f"{CAMERA}: ") for f in case["findings"])
    assert not [url for _, url in facility.sent if url.startswith(two)]


def test_one_unreadable_case_does_not_hold_up_the_rest(facility, serve, monkeypatch):
    import sqlite3

    monkeypatch.setattr(desk, "RETRY_S", 0.05)
    facility.logbook_down = True
    client = serve()
    id = report(client, "device", CAMERA, "error").json()["id"]
    finished(client, id, posted=False)
    with sqlite3.connect(facility.root / "state/cases.db") as db:
        db.execute("INSERT INTO cases VALUES ('old', 'k', '2020-01-01', 1, '{}')")
    facility.logbook_down = False
    assert finished(client, id)["entry_id"]


def test_whatever_stops_a_post_is_said_on_the_case(facility, serve, monkeypatch):
    def broken(case, url):
        raise ValueError("too long")

    monkeypatch.setattr("geecs_troubleshoot.post.body", broken)
    client = serve()
    id = report(client, "device", CAMERA, "error").json()["id"]
    assert "ValueError" in finished(client, id, posted=False)["post_problem"]
    assert client.post("/api/cases", json={"subject": {"kind": "device", "name": CAMERA}, "problem": "frozen", "reporter": "\x1c"}).status_code == 422  # fmt: skip


async def test_a_hung_service_is_waited_for_once(facility):
    import asyncio

    calls = []

    async def slow(request):
        calls.append(request)
        await asyncio.sleep(0.05)
        raise httpx.ReadTimeout("late", request=request)

    reads = Reads(facility.settings(), httpx.MockTransport(slow))
    for _ in range(2):
        gone = await asyncio.gather(*(reads.front_page() for _ in range(5)), return_exceptions=True)  # fmt: skip
        assert all("did not answer" in str(g) for g in gone)
    assert len(calls) == 1


async def test_two_listings_at_once_both_answer(facility):
    import asyncio

    from geecs_troubleshoot.subjects import Subjects

    subjects = Subjects(Reads(facility.settings(), facility.transport()))
    lists = await asyncio.gather(*(subjects.listing() for _ in range(8)))
    assert all(x["device"] and x["ioc"] for x in lists)


def test_a_second_experiment_is_checked_as_itself(facility, serve):
    two, folder = "http://scanner2.test", facility.root / "configs/scanner_configs/experiments/Test Stand 2"  # fmt: skip
    folder.mkdir()
    (folder / "panel_devices.yaml").write_text(f"schema_version: 1\ndevices:\n  {CAMERA}: {{family: ad_camera_chain, prefix: 'two:cam1:', ioc: lab-motor}}\n")  # fmt: skip
    facility.answers[f"{two}/api/device-list"] = {"complete": True, "devices": [{"name": CAMERA, "source": "native", "family": "ad_camera_chain", "connected": False}]}  # fmt: skip
    client = serve(GEECS_TROUBLESHOOT_LOGBOOKS=f"Lab={LOGBOOK},Test Stand 2={LOGBOOK}", GEECS_TROUBLESHOOT_SCANNERS=f"Lab={SCANNER},Test Stand 2={two}")  # fmt: skip
    subject = {"kind": "device", "name": CAMERA, "experiment": "test-stand-2"}
    sent = client.post("/api/cases", json={"subject": subject, "problem": "error", "reporter": "Ada"})  # fmt: skip
    case = finished(client, sent.json()["id"])
    assert case["experiment"] == "Test Stand 2"
    assert texts(case)["device_state"] == ("problem", "Its state is unreachable")
    found = texts(finished(client, report(client, "ioc", "host1/lab-motor", "down").json()["id"]))  # fmt: skip
    assert found["devices_served"] == ("problem", f"It serves {CAMERA}. Those with a fault now: {CAMERA}")  # fmt: skip


def test_an_iocs_faulty_device_tells_its_own_state(facility, serve):
    device = facility.devices["rows"][CAMERA]
    facility.devices["rows"][CAMERA] = device | {"word": "error"}
    facility.answers[f"{ROOM}/api/devices/{CAMERA}"]["state"] = "error"
    facility.front()
    client = serve()
    case = finished(client, report(client, "ioc", "host1/lab-cam1", "down").json()["id"])  # fmt: skip
    assert texts(case)["device_state"] == ("problem", f"{CAMERA}: Its state is error")


@pytest.mark.parametrize("beat, says", [("live", 5), ("unreachable", 1)])
def test_an_ioc_with_many_faulty_devices_is_not_told_over_and_over(facility, serve, beat, says):  # fmt: skip
    """Three tell their state, the heartbeat's line comes once, the rest are named; of an IOC that does not answer, that alone."""
    names = [f"U_M{n}" for n in range(5)]
    registry = next(facility.root.rglob("panel_devices.yaml"))
    registry.write_text("schema_version: 1\ndevices:\n" + "".join(f"  {n}: {{family: ad_camera_chain, prefix: 'lab:{n}:', ioc: lab-cam1}}\n" for n in names))  # fmt: skip
    like = facility.devices["rows"][CAMERA]
    for n in names:
        facility.devices["rows"][n] = like | {"name": n, "word": "error"}
        facility.answers[f"{ROOM}/api/devices/{n}"] = {"source": "native", "state": "error", "heartbeat": beat, "roles": []}  # fmt: skip
    facility.front()
    client = serve()
    case = finished(client, report(client, "ioc", "host1/lab-cam1", "down").json()["id"])  # fmt: skip
    own = [f["text"] for f in case["findings"] if "U_M" in f["text"] and f["check"] != "devices_served"]  # fmt: skip
    assert len(own) == says, own
    if beat == "unreachable":
        assert own == ["U_M0: Its IOC's heartbeat is unreachable"]
    else:
        assert sum("Its IOC is running" in t for t in own) == 1
        assert own[-1].endswith("with a fault too: U_M3, U_M4")


@pytest.mark.parametrize("last, fault, judged, says", [
    ("dark: 5 counts", 0, "ok", "The last it said of an error, which may have passed: last error: dark: 5 counts"),
    ('+0,"No error"', 0, "ok", "It reports no error or fault of its own"),
    ("0, 1, NO ERROR DETECTED", 0, "ok", "It reports no error or fault of its own"),
    ("", 0, "ok", "It reports no error or fault of its own"),
    ("STATUS OK", 0, "ok", "It reports no error or fault of its own"),
    ("", 1, "problem", "It reports readbacks unverified is on"),
])  # fmt: skip
def test_a_device_is_quoted(facility, serve, last, fault, judged, says):
    page = facility.answers[f"{ROOM}/api/devices/{CAMERA}"]
    page["family"] = "delay_generator"
    page["roles"] = [
        {"role": "error_message", "label": "last error", "verdict": "live", "value": last},
        {"role": "unverified", "label": "readbacks unverified", "verdict": "error" if fault else "live", "severity": "MAJOR", "value": fault},
        {"role": "a_delay", "label": "A delay", "verdict": "error", "severity": "MAJOR", "value": 1},
    ]  # fmt: skip
    case = finished(client := serve(), report(client, "device", CAMERA, "error").json()["id"])  # fmt: skip
    assert texts(case)["device_message"] == (judged, says)


def test_an_error_text_is_a_problem_with_the_devices_state(facility, serve):
    page = facility.answers[f"{ROOM}/api/devices/{CAMERA}"]
    page |= {"family": "delay_generator", "state": "error", "roles": [{"role": "error_message", "label": "last error", "verdict": "live", "value": "no trigger"}]}  # fmt: skip
    case = finished(client := serve(), report(client, "device", CAMERA, "error").json()["id"])  # fmt: skip
    assert texts(case)["device_message"][0] == "problem"


@pytest.mark.parametrize("buffer, judged, says", [
    (b"no trigger\0old", "problem", "The last it said of an error, which may have passed: last error: no trigger"),
    ("70 \u00b0C".encode() + b"\0", "problem", "The last it said of an error, which may have passed: last error: 70 \u00b0C"),
    (b"\0\0\0", "ok", "It reports no error or fault of its own"),
    (b"", "ok", "It reports no error or fault of its own"),
    (b"No error\0\0", "ok", "It reports no error or fault of its own"),
])  # fmt: skip
@pytest.mark.parametrize("signed", [False, True])
def test_an_error_text_served_as_characters_is_read_as_text(facility, serve, buffer, judged, says, signed):  # fmt: skip
    value = [c - 256 if signed and c > 127 else c for c in buffer]
    page = facility.answers[f"{ROOM}/api/devices/{CAMERA}"]
    page |= {"family": "scope_contract", "state": "error", "roles": [{"role": "last_error", "label": "last error", "verdict": "live", "value": value}]}  # fmt: skip
    case = finished(client := serve(), report(client, "device", CAMERA, "error").json()["id"])  # fmt: skip
    assert texts(case)["device_message"] == (judged, says)


def test_an_old_error_text_does_not_stand_for_an_unread_fault(facility, serve):
    page = facility.answers[f"{ROOM}/api/devices/{CAMERA}"]
    page |= {"family": "delay_generator", "roles": [{"role": "error_message", "label": "last error", "verdict": "live", "value": "no trigger"}, {"role": "unverified", "verdict": "unreachable", "value": None}]}  # fmt: skip
    case = finished(client := serve(), report(client, "device", CAMERA, "error").json()["id"])  # fmt: skip
    state, text = texts(case)["device_message"]
    assert state == "unknown" and "cannot be read" in text and "no trigger" in text


def test_an_error_value_that_is_not_read_is_no_message(facility, serve):
    page = facility.answers[f"{ROOM}/api/devices/{CAMERA}"]
    page["family"] = "delay_generator"
    page["roles"] = [{"role": "error_message", "label": "last error", "verdict": "unreachable", "value": None}, {"role": "unverified", "verdict": "error", "severity": "INVALID", "value": 1}]  # fmt: skip
    case = finished(client := serve(), report(client, "device", CAMERA, "error").json()["id"])  # fmt: skip
    assert texts(case)["device_message"][0] == "unknown"


def test_recent_writes_are_told_once_each_with_what_was_refused(facility, serve):
    now = dt.datetime.now(dt.timezone.utc)

    def write(id, hours, outcome, **more):
        return {"id": id, "time": (now - dt.timedelta(hours=hours)).isoformat(), "operator": "Ann", "device": CAMERA, "role": "trigger_mode", "axis": None, "value": 3, "outcome": outcome, "attempt": None, "detail": None, "canopy_code": None, **more}  # fmt: skip

    url = f"{ROOM}/api/devices/{CAMERA}/writes"
    facility.answers[url] = {"writes": [write(1, 30, "accepted"), write(2, 3, "attempted"), write(3, 3, "accepted", attempt=2), write(4, 2, "denied", detail="locked by a scan"), write(5, 1, "attempted"), write(6, 0.5, "accepted", detail="clamped: the record took 5.0")]}  # fmt: skip
    client = serve()
    case = finished(client, report(client, "device", CAMERA, "setting").json()["id"])
    state, text = texts(case)["recent_writes"]
    assert (
        state == "ok"
        and text.count("trigger mode to 3 by Ann") == 4
        and "(clamped: the record took 5.0)" in text
    )
    order = [text.index(s) for s in ("1 hour ago, with no answer recorded", "2 hours ago, not accepted: locked by a scan", "3 hours ago")]  # fmt: skip
    assert order == sorted(order)


def test_no_recent_write_is_not_said_of_scans_or_labview(facility, serve):
    facility.answers[f"{ROOM}/api/devices/{CAMERA}/writes"] = {"writes": []}
    client = serve()
    case = finished(client, report(client, "device", CAMERA, "error").json()["id"])
    text = texts(case)["recent_writes"][1]
    assert "from the web pages" in text and "LabVIEW" in text


def log(count=1, last_min=0.0, text="No reply within 1000 ms", **more):
    """One kind of error line, last printed so many minutes ago; more than once: in each of the last minutes."""
    minutes = [stamp(last_min + n)[:16] for n in ((2, 1, 0) if count > 1 else (0,))]
    return {"text": text, "count": count, "first": stamp(600), "last": stamp(last_min), "minutes": minutes, **more}  # fmt: skip


def stamp(minutes: float) -> str:
    """So long ago, as Docker writes it."""
    then = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=minutes)
    return then.strftime("%Y-%m-%dT%H:%M:%S.123456789Z")


def seen(minutes: float) -> str:
    """So long ago, as the collector writes it."""
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=minutes)).isoformat()  # fmt: skip


def logged(facility, own: dict, read_min: float = 1) -> dict:
    """Write host1's logs: ``own`` for the camera's IOC, and three others that print one line each start."""
    usual = {"container": "x", "seen": seen(read_min), "started": stamp(700), "began": stamp(700), "ready": stamp(699), "errors": [log(text="lab:{}:HDF1 write error 3")], "tail": []}  # fmt: skip
    services = {f"lab-cam{n}": json.loads(json.dumps(usual).replace("{}", f"lab_cam{n}")) for n in (1, 2, 3, 4)}  # fmt: skip
    services["lab-cam1"] |= own
    folder = facility.root / "logs"
    folder.mkdir()
    (folder / "host1.json").write_text(json.dumps({"read": seen(read_min), "services": services}))  # fmt: skip
    return {"GEECS_TROUBLESHOOT_IOC_LOG_DIR": str(folder)}


USUAL = log(text="lab:lab_cam1:HDF1 write error 7")


@pytest.mark.parametrize("own, state, says", [
    ({"errors": [USUAL]}, "ok", "repeats no error now"),
    ({"errors": [USUAL, log(3997, 1)]}, "problem", 'keeps saying: "No reply within 1000 ms" (3997 times in 9 hours, last 1 minute ago)'),
    ({"errors": [USUAL, log(3997, 300)]}, "ok", 'has said: "No reply within 1000 ms" (3997 times'),
    ({"errors": [log(9, 4000)]}, "ok", "repeats no error now"),
    ({"errors": [log(text="2026/12/24 02:15:57.003 lab: port L0 not connected")]}, "ok", 'has said: "lab: port L0'),
    ({"errors": [], "ready": None}, "problem", "has not finished starting"),
    ({"errors": [], "ready": None, "began": None}, "ok", "repeats no error now"),
    ({"errors": [log(3, 1, minutes=[stamp(7000)[:16], stamp(3000)[:16], stamp(1)[:16]])]}, "ok", "has said"),
    ({"errors": [], "started": stamp(60)}, "problem", "has not finished starting"),
    ({"errors": [], "ready": stamp(800)}, "problem", "has not finished starting"),
])  # fmt: skip
def test_the_iocs_log_tells_what_other_logs_do_not(facility, serve, own, state, says):  # fmt: skip
    client = serve(**logged(facility, own))
    for kind, name in (("device", CAMERA), ("ioc", "host1/lab-cam1")):
        found = texts(finished(client, report(client, kind, name, "not-sure").json()["id"]))  # fmt: skip
        assert found["ioc_log"][0] == state and says in found["ioc_log"][1]
        assert "HDF1" not in found["ioc_log"][1]


def test_a_line_that_repeats_in_many_logs_is_still_a_problem(facility, serve):
    env = logged(facility, {"errors": [log(500, 1)]})
    path = facility.root / "logs/host1.json"
    body = json.loads(path.read_text())
    for name in ("lab-cam2", "lab-cam3", "lab-cam4"):
        body["services"][name]["errors"] = [log(500, 1)]
    path.write_text(json.dumps(body))
    client = serve(**env)
    case = finished(client, report(client, "device", CAMERA, "error").json()["id"])
    state, text = texts(case)["ioc_log"]
    assert state == "problem" and "3 other IOCs repeat it too" in text


def test_programs_of_one_name_on_other_hosts_are_compared(facility, serve):
    env = logged(facility, {"errors": [log(text="unreachable: cam")]})
    body = json.loads((facility.root / "logs/host1.json").read_text())
    for host in ("host2", "host3", "host4"):
        (facility.root / f"logs/{host}.json").write_text(json.dumps(body))
    client = serve(**env)
    case = finished(client, report(client, "ioc", "host1/lab-cam1", "down").json()["id"])  # fmt: skip
    assert "unreachable" not in texts(case)["ioc_log"][1]


def test_an_ioc_that_moved_is_read_where_it_is(facility, serve):
    env = logged(facility, {"errors": [log(500, 1)]})
    body = json.loads((facility.root / "logs/host1.json").read_text())
    body["services"] = {"lab-cam1": body["services"]["lab-cam1"] | {"seen": seen(400), "errors": []}}  # fmt: skip
    (facility.root / "logs/a-host.json").write_text(json.dumps(body))
    client = serve(**env)
    case = finished(client, report(client, "device", CAMERA, "error").json()["id"])
    assert texts(case)["ioc_log"][0] == "problem"


def test_the_log_of_a_replaced_container_is_told_beside_the_new_ones(facility, serve):
    before = {"container": "old", "started": stamp(900), "began": stamp(900), "ready": stamp(899), "errors": [log(text="fatal: refused")], "tail": [[stamp(700), "bye"]]}  # fmt: skip
    client = serve(**logged(facility, {"errors": [], "previous": before}))
    case = finished(client, report(client, "device", CAMERA, "error").json()["id"])
    assert "fatal: refused" in texts(case)["ioc_log_before"][1]
    [kept] = [f["lines"] for f in case["findings"] if f["check"] == "ioc_log_before"]
    assert kept[-1].endswith("bye")
    assert "bye" not in entries(facility)[0]["body_md"]


def test_an_old_or_missing_log_is_not_evidence(facility, serve):
    client = serve(**logged(facility, {"errors": [log(99)]}, read_min=60))
    found = texts(finished(client, report(client, "device", CAMERA, "error").json()["id"]))  # fmt: skip
    assert found["device_ioc_log"] == (
        "unknown",
        "The IOC's log was last read 1 hour ago",
    )


@pytest.mark.parametrize("state", ["ok", "unread"])
def test_another_experiments_device_never_gets_our_control_rooms_answer(facility, serve, state):  # fmt: skip
    client = serve(GEECS_TROUBLESHOOT_LOGBOOKS=f"Lab={LOGBOOK},Two={LOGBOOK}", GEECS_TROUBLESHOOT_SCANNERS=None)  # fmt: skip
    row = {"name": CAMERA, "word": "unreachable", "kit": "failed", "family": "", "kind": None, "cause": "", "alarm": False, "unread": False}  # fmt: skip
    two = {"id": "two", "devices": {"state": "ok", "silent": "", "problem": "", "rows": [row], "attention": [row], "unsure": []}}  # fmt: skip
    facility.answers[f"{ROOM}/api/state"]["experiments"].append(two)
    client.get("/api/subjects")
    if state == "unread":
        two["devices"] = {"state": "unread", "detail": "its Control Room did not answer"}  # fmt: skip
        client = serve(GEECS_TROUBLESHOOT_LOGBOOKS=f"Lab={LOGBOOK},Two={LOGBOOK}", GEECS_TROUBLESHOOT_SCANNERS=None)  # fmt: skip
    subject = {"kind": "device", "name": CAMERA, "experiment": "two"}
    sent = client.post("/api/cases", json={"subject": subject, "problem": "error", "reporter": "Ada"})  # fmt: skip
    found = texts(finished(client, sent.json()["id"]))
    assert found["device_state"][0] == ("problem" if state == "ok" else "unknown")
    assert "heartbeat" not in found


def test_one_unread_registry_does_not_hide_an_iocs_devices(facility, serve):
    client = serve(GEECS_TROUBLESHOOT_LOGBOOKS=f"Lab={LOGBOOK},Nowhere={LOGBOOK}")
    found = texts(finished(client, report(client, "ioc", "host1/lab-cam1", "down").json()["id"]))  # fmt: skip
    assert found["devices_served"] == ("ok", f"It serves {CAMERA}. Those with a fault: none known")  # fmt: skip


def test_restarts_are_said(facility, serve):
    client = serve()
    found = texts(finished(client, report(client, "ioc", "host1/lab-motor", "down").json()["id"]))  # fmt: skip
    assert "restarted by Docker 3 times" in found["container"][1]


async def test_a_control_room_still_reading_is_asked_again(facility, monkeypatch):
    monkeypatch.setattr("geecs_troubleshoot.reads.READING_S", 0.01)
    whole = facility.answers[f"{ROOM}/api/state"]
    answers = [{"experiments": [{"id": "lab", "devices": {"state": "reading", "detail": "still waiting"}}]}, whole]  # fmt: skip
    reads = Reads(facility.settings(), httpx.MockTransport(lambda r: httpx.Response(200, json=answers.pop(0))))  # fmt: skip
    assert len((await reads.roster(reads.settings.experiments[0])).rows) == 3


@pytest.mark.parametrize("refused", [False, True])
def test_a_silent_logbook_is_tried_until_it_answers_a_refusal_for_a_day(facility, serve, monkeypatch, refused):  # fmt: skip
    monkeypatch.setattr(desk, "RETRY_S", 0.03)
    real, clock, open_ = facility.logbook_transport(), [dt.datetime.now().astimezone()], []  # fmt: skip

    class Door(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if open_:
                return await real.handle_async_request(request)
            if refused:
                return httpx.Response(422, request=request)
            raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(facility, "logbook_transport", Door)
    client = serve(now=lambda: clock[0])
    id = report(client, "device", CAMERA, "error").json()["id"]
    assert finished(client, id, posted=False)["refused"] is refused
    clock[0] += dt.timedelta(days=3)
    time.sleep(0.1)  # a try already begun ends
    open_.append(1)
    time.sleep(0.3)
    assert bool(client.get(f"/api/cases/{id}").json()["entry_id"]) is not refused


def click(lists: dict, want: list, scans: tuple = (), **at: str) -> dict:
    """Press the buttons ``want`` on the real page script; what the page needs still, its address and what it sent."""
    here = Path(__file__).parent
    done = subprocess.run(["node", here / "click_through.js", here.parent / "geecs_troubleshoot/static/report.js"], input=json.dumps({"lists": lists, "want": want, "scans": scans, "search": at.pop("search", ""), "at": at}), capture_output=True, text=True, timeout=20)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.skipif(not node_available(), reason="node is not installed")
@pytest.mark.parametrize(
    "want",
    [
        [("kinds", "Device"), ("names", CAMERA), ("problems", "Error or alarm")],
        [("kinds", "IOC or service"), ("names", "host1/lab-cam1"), ("problems", "I'm not sure")],
        [("kinds", "Scanner"), ("problems", "I'm not sure")],
    ],
)  # fmt: skip
def test_each_kind_can_be_clicked_through_and_is_taken(facility, serve, want):
    client = serve()
    lists = client.get("/api/subjects").json()
    page = click(lists, want)
    assert page["need"] == ""
    assert client.post("/api/cases", json=page["sent"]).status_code == 201
    kind, name = page["sent"]["subject"]["kind"], page["sent"]["subject"]["name"]
    linked = click(lists, [], kind=kind, name=name, problem=page["sent"]["problem"])
    assert linked["sent"]["subject"]["name"] == name


@pytest.mark.skipif(not node_available(), reason="node is not installed")
def test_a_link_keeps_the_experiment_of_two_devices_of_one_name(facility, serve):
    lists = serve().get("/api/subjects").json()
    lists["scanner"].append({"name": "two", "title": "Two"})
    lists["device"].append(next(d for d in lists["device"] if d["name"] == CAMERA) | {"experiment": "two"})  # fmt: skip
    page = click(lists, [], kind="device", name=CAMERA, problem="error", search="?of=two")  # fmt: skip
    assert page["sent"]["subject"]["experiment"] == "two"
    assert page["address"].endswith("?of=two")


def test_a_device_left_out_of_a_complete_scanner_list_is_said(facility, serve):
    rows = [{"name": n, "source": "native", "family": "ad_camera_chain", "connected": True} for n in (CAMERA, PUMP)]  # fmt: skip
    whole = facility.answers[f"{SCANNER}/api/device-list"] = {"complete": True, "detail": "", "devices": rows}  # fmt: skip
    client = serve(GEECS_TROUBLESHOOT_CONTROL_ROOM_URL=None)
    client.get("/api/subjects")
    whole |= {"devices": rows[:1], "detail": f"{PUMP}: its files disagree"}
    client = serve(GEECS_TROUBLESHOOT_CONTROL_ROOM_URL=None)
    lists = client.get("/api/subjects").json()
    assert PUMP in [d["name"] for d in lists["device"]]
    assert lists["old"] == [f"{PUMP}: its files disagree"]
    found = texts(finished(client, report(client, "scanner", "lab", "wont-start").json()["id"]))  # fmt: skip
    assert found["devices"][0] == "unknown" and "disagree" in found["devices"][1]


def test_an_iocs_device_that_was_not_read_is_named_beside_one_that_was(facility, serve):  # fmt: skip
    folder = facility.root / "configs/scanner_configs/experiments/Two"
    folder.mkdir()
    (folder / "panel_devices.yaml").write_text("schema_version: 1\ndevices:\n  Two_Pump: {family: ad_camera_chain, prefix: 'two:p:', ioc: lab-cam1}\n")  # fmt: skip
    client = serve(GEECS_TROUBLESHOOT_LOGBOOKS=f"Lab={LOGBOOK},Two={LOGBOOK}")
    case = finished(client, report(client, "ioc", "host1/lab-cam1", "down").json()["id"])  # fmt: skip
    served = [(f["state"], f["text"]) for f in case["findings"] if f["check"] == "devices_served"]  # fmt: skip
    assert [s for s, _ in served] == ["ok", "unknown"]
    assert "Two_Pump, whose state is not known" in served[1][1]


async def test_a_post_is_found_on_a_later_page_and_when_deleted(facility):
    from fastapi.testclient import TestClient

    logbook = TestClient(facility.logbook)
    entry = {"day": f"{dt.date.today()}", "book": "ops", "author": "Ada", "body_md": "older #troubleshoot"}  # fmt: skip
    for _ in range(501):
        logbook.post("/api/entries", json=entry)
    exp = facility.settings().experiments[0]
    case = Case(id="abc123", created_at=dt.datetime.now(dt.timezone.utc), subject=Subject(kind="device", name=CAMERA), problem="error", reporter="Ada", experiment="Lab")  # fmt: skip
    book = Logbook(facility.logbook_transport())
    first = await book.post(exp, case)
    assert await book.post(exp, case) == first
    logbook.request("DELETE", f"/api/entries/{first}")
    assert await book.post(exp, case) == first


def test_a_hung_status_file_does_not_hold_up_the_lists(facility, serve, monkeypatch):
    import threading

    client = serve(GEECS_TROUBLESHOOT_CONTROL_ROOM_URL=None)
    iocs = client.get("/api/subjects").json()["ioc"]
    assert iocs
    let_go = threading.Event()
    monkeypatch.setattr("geecs_troubleshoot.reads._ioc_file", lambda path: let_go.wait(20) and {})  # fmt: skip
    monkeypatch.setattr("geecs_troubleshoot.subjects.LIST_TIMEOUT_S", 0.2)
    client = serve(GEECS_TROUBLESHOOT_CONTROL_ROOM_URL=None)
    try:
        lists = client.get("/api/subjects").json()
    finally:
        let_go.set()
    assert lists["ioc"] == iocs and lists["device"]
    assert "the IOC list did not answer in time" in lists["old"]


def test_no_registry_file_is_no_native_device(facility, serve):
    (facility.root / "configs/scanner_configs/experiments/Lab/panel_devices.yaml").unlink()  # fmt: skip
    facility.answers[f"{ROOM}/api/devices/{PUMP}"] = {"source": "gateway", "state": "live", "roles": []}  # fmt: skip
    client = serve()
    found = texts(finished(client, report(client, "device", PUMP, "error").json()["id"]))  # fmt: skip
    assert "device_ioc" not in found


@pytest.mark.parametrize(
    ("answer", "state"),
    [({"status": "ok"}, "ok"), ({"ok": False}, "problem"), ({"status": "running"}, "unknown"), (["page"], "unknown"), (None, "problem")],
)  # fmt: skip
def test_a_health_route_is_judged_as_on_the_front_page(facility, serve, answer, state):
    if answer is not None:
        facility.answers["http://x.test/health"] = answer
    client = serve(GEECS_TROUBLESHOOT_HEALTH_URLS="X=http://x.test/health")
    found = texts(finished(client, report(client, "ioc", "services/X", "down").json()["id"]))  # fmt: skip
    assert found["health"][0] == state


def test_a_new_facility_starts_with_its_experiment_alone(tmp_path):
    settings = Settings.from_env({"GEECS_EXPERIMENT": "Next", "STATE_DIRECTORY": str(tmp_path)})  # fmt: skip
    [exp] = settings.experiments
    assert (exp.name, exp.logbook_url, exp.scanner_url) == ("Next", "http://127.0.0.1:8400", "http://127.0.0.1:8300")  # fmt: skip
    assert settings.control_room_url == ""
    beside = Settings.from_env({"GEECS_EXPERIMENT": "Next", "STATE_DIRECTORY": str(tmp_path), "GEECS_CONTROL_ROOM_PORT": "8700"})  # fmt: skip
    assert beside.control_room_url == "http://127.0.0.1:8700"
    with pytest.raises(SettingsError, match="GEECS_EXPERIMENT"):
        Settings.from_env({"STATE_DIRECTORY": str(tmp_path)})


def test_without_a_control_room_or_iocs_the_checks_left_still_run(facility, serve):
    client = serve(GEECS_TROUBLESHOOT_CONTROL_ROOM_URL=None, GEECS_TROUBLESHOOT_IOC_STATUS_FILE=None, GEECS_CONFIGS_ROOT=None)  # fmt: skip
    lists = client.get("/api/subjects").json()
    assert [d["name"] for d in lists["device"]] == [CAMERA, PUMP]
    assert (lists["device"][0]["camera"], lists["ioc"], lists["old"]) == (True, [], [])
    case = finished(client, report(client, "device", PUMP, "frozen").json()["id"])
    assert texts(case) == {
        "device_state": ("problem", texts(case)["device_state"][1]),
        "other_devices": ("ok", "Other devices with a fault: none known"),
    }
    assert {u for _, u in facility.sent} <= {f"{SCANNER}/api/device-list"}


async def test_check_names_what_is_missing_and_what_it_costs(facility):
    from geecs_troubleshoot.doctor import survey

    facility.answers[f"{LOGBOOK}/health"] = {
        "ok": True,
        "experiment": "Lab",
        "writable": True,
    }
    settings = facility.settings(GEECS_CONFIGS_ROOT=None)
    del facility.answers[f"{ROOM}/api/state"]
    rows = {name: (word, text) for word, name, text in await survey(settings, Reads(settings, facility.transport()))}  # fmt: skip
    assert rows["Lab logbook"][0] == rows["Lab scanner"][0] == "ok"
    assert rows["Lab device registry"][0] == "not set" and "not matched to its IOC" in rows["Lab device registry"][1]  # fmt: skip
    assert rows["Control Room"][0] == "FAILED"
    # the status file stands in for the Control Room's copy
    assert rows["IOC status"][0] == "ok"
    facility.answers[f"{LOGBOOK}/health"] = {"ok": True, "experiment": "Lab", "writable": False}  # fmt: skip
    [first, *_] = await survey(settings, Reads(settings, facility.transport()))
    assert first[0] == "FAILED"


def test_outside_words_cannot_tag_or_mark_up_a_post():
    case = Case(id="c1", subject=Subject(kind="ioc", name="h/2-bad name"), problem="down", experiment="Lab", reporter="Ada", created_at=dt.datetime.now().astimezone(), findings=[Finding(check="x", state="problem", text="see #magnet <b>\n- [a](b)")])  # fmt: skip
    text = body(case)
    assert parse_tags(text) == ["troubleshoot", "bad-name"]
    assert "<b>" not in text and "[a]" not in text
    assert len(tag("U_" + "x" * 60)) == 32


@pytest.mark.parametrize("path", ["/", f"/device/{CAMERA}/frozen", "/ioc/host1/lab-cam1", "/scanner/lab/failed"])  # fmt: skip
def test_a_link_prefills_and_creates_nothing(facility, serve, path):
    page = serve().get(path)
    assert page.status_code == 200 and ">Check it<" in page.text
    assert facility.posts == 0


def test_an_unknown_case_is_a_404(serve):
    client = serve()
    assert client.get("/cases/none").status_code == client.get("/api/cases/none").status_code == 404  # fmt: skip
