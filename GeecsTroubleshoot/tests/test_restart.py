"""A restart of the case's IOC, from the button to the logbook, over a helper that listens on a real socket."""

from __future__ import annotations

import asyncio
import json
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from conftest import CAMERA, LOGBOOK, PUMP, ROOM, SCANNER, finished, report
from geecs_web_theme.testing import node_available

from geecs_troubleshoot import desk, doctor
from geecs_troubleshoot.post import Logbook
from geecs_troubleshoot.reads import Reads

STATUS = f"{SCANNER}/api/status"


class Helper:
    """The facility's helper: ``says`` holds its answers, ``asked`` what it was asked."""

    def __init__(self, folder: str) -> None:
        self.path = f"{folder}/ask.sock"
        self.asked: list[dict] = []
        self.says = {"check": {"result": "can", "text": "yes"}, "restart": {"result": "done", "text": "it was restarted"}}  # fmt: skip
        self.hold = threading.Event()
        self.hold.set()
        outer = self

        class One(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                question = json.loads(self.rfile.readline())
                outer.asked.append(question)
                if question["do"] == "restart":
                    outer.hold.wait(20)
                if (said := outer.says[question["do"]]) is not None:
                    self.wfile.write((said if isinstance(said, str) else json.dumps(said)).encode() + b"\n")  # fmt: skip

        self.server = socketserver.ThreadingUnixStreamServer(self.path, One)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def did(self) -> list[dict]:
        return [q for q in self.asked if q["do"] == "restart"]


@pytest.fixture()
def helper(monkeypatch):
    """A helper that says yes, and no waiting after a restart."""
    monkeypatch.setattr(desk, "AFTER_S", 0.01)
    folder = tempfile.mkdtemp(dir="/tmp")  # a socket's path is short
    made = Helper(folder)
    yield made
    made.hold.set()
    made.server.shutdown()
    made.server.server_close()
    shutil.rmtree(folder)


@pytest.fixture()
def page(serve, helper):
    """The service with the helper."""
    return serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path)


def opened(client, kind="device", name=CAMERA, problem="not-sure") -> str:
    id = report(client, kind, name, problem).json()["id"]
    finished(client, id)
    return id


def press(client, id, by="Grace"):
    return client.post(f"/api/cases/{id}/restart", json={"by": by})


def ended(client, id, posted=True) -> dict:
    for _ in range(300):
        [*_, last] = client.get(f"/api/cases/{id}").json()["restarts"]
        if last["state"] != "restarting" and not last["looking"] and (last["entry_id"] or not posted):  # fmt: skip
            return last
        time.sleep(0.02)
    raise AssertionError(last)


def entries(facility) -> list[dict]:
    from fastapi.testclient import TestClient

    return TestClient(facility.logbook).get("/api/entries", params={"book": "ops", "since": "2000-01-01T00:00:00+00:00"}).json()["entries"]  # fmt: skip


@pytest.mark.parametrize(("kind", "name"), [("device", CAMERA), ("ioc", "host1/lab-cam1")])  # fmt: skip
def test_a_press_restarts_the_ioc_once_and_the_logbook_has_who_and_how(facility, helper, page, kind, name):  # fmt: skip
    id = opened(page, kind, name)
    offer = page.get(f"/api/cases/{id}/restart").json()
    assert (offer["can"], offer["host"], offer["service"]) == (True, "host1", "lab-cam1") and CAMERA in offer["stops"]  # fmt: skip
    assert offer["first"] == "yes"  # what the host says to know first
    assert helper.did() == []
    assert press(page, id).status_code == 202
    last = ended(page, id)
    assert (last["by"], last["state"], last["text"]) == ("Grace", "done", "it was restarted")  # fmt: skip
    assert last["after"] and {f["state"] for f in last["after"]} == {"ok"}
    assert helper.did() == [{"do": "restart", "host": "host1", "service": "lab-cam1"}]
    first, second = sorted(entries(facility), key=lambda e: "Restart 1" in e["body_md"])
    assert second["author"] == "Grace" and "lab-cam1 on host1: restarted" in second["body_md"]  # fmt: skip
    assert f"Case {id}" in first["body_md"] and f"Case {id}" not in second["body_md"]
    assert "restart" in second["tags"] and page.get(f"/api/cases/{id}").json()["entry_id"] == first["entry_id"]  # fmt: skip


@pytest.mark.parametrize(("status", "says"), [
    ({"connected": True, "manager_state": "executing_queue", "re_state": "running"}, "is scanning"),
    ({"connected": True, "manager_state": "executing_queue", "re_state": "idle"}, "is scanning"),
    ({"connected": True, "manager_state": "idle", "re_state": "idle", "running_item_uid": "u1"}, "is scanning"),
    ({"connected": True, "manager_state": "idle", "re_state": "paused"}, "is scanning"),
    ({"connected": False, "manager_state": "idle"}, "not known"),
    ({}, "not known"),
    (None, "not known"),
])  # fmt: skip
def test_nothing_is_restarted_during_a_scan_or_when_nobody_can_say(facility, helper, page, status, says):  # fmt: skip
    id = opened(page)
    if status is None:
        del facility.answers[STATUS]
    else:
        facility.answers[STATUS] = status
    offer = page.get(f"/api/cases/{id}/restart").json()
    assert offer["can"] is False and says in offer["why"]
    refused = press(page, id)
    assert refused.status_code == 409 and says in refused.json()["detail"]
    assert helper.did() == [] and page.get(f"/api/cases/{id}").json()["restarts"] == []


def test_what_the_host_does_not_allow_is_said_in_its_words(helper, page):
    helper.says["check"] = {"result": "refused", "text": "lab-cam1 is not a kind"}
    id = opened(page)
    assert page.get(f"/api/cases/{id}/restart").json() == {"shown": True, "can": False, "why": "lab-cam1 is not a kind"}  # fmt: skip
    assert press(page, id).status_code == 409 and helper.did() == []


@pytest.mark.parametrize(("kind", "name"), [("device", PUMP), ("scanner", "lab"), ("ioc", "services/Scanner")])  # fmt: skip
def test_what_has_no_ioc_offers_nothing(helper, page, kind, name):
    id = opened(page, kind, name)
    assert page.get(f"/api/cases/{id}/restart").json()["shown"] is False
    assert press(page, id).status_code == 404 and helper.asked == []


def test_a_facility_without_the_helper_offers_nothing(serve):
    client = serve()
    id = opened(client)
    assert client.get(f"/api/cases/{id}/restart").json()["shown"] is False
    assert press(client, id).status_code == 404


def test_a_helper_that_is_not_there_is_said(serve):
    client = serve(GEECS_TROUBLESHOOT_RESTART_SOCKET="/tmp/no-such.sock")
    assert "does not answer" in client.get(f"/api/cases/{opened(client)}/restart").json()["why"]  # fmt: skip


def test_two_presses_from_two_cases_make_one_restart(helper, page):
    helper.hold.clear()
    one, two = opened(page), opened(page, "ioc", "host1/lab-cam1")
    assert press(page, one).status_code == 202
    helper.says["check"] = {
        "result": "refused",
        "text": "it is stopped, which may be on purpose",
    }  # as the host sees it now
    again = press(page, two)
    assert again.status_code == 409 and "being restarted" in again.json()["detail"]
    assert press(page, one).status_code == 409
    helper.hold.set()
    ended(page, one)
    assert len(helper.did()) == 1


@pytest.mark.parametrize(("said", "state"), [
    ({"result": "can", "text": "yes"}, "unknown"), (None, "unknown"), ("{", "unknown"), ({"result": "sure"}, "unknown"), ([1], "unknown"),
    ({"result": "failed", "text": "no space"}, "failed"),
])  # fmt: skip
def test_a_restart_that_did_not_go_well_is_never_told_as_one_that_did(facility, helper, page, said, state):  # fmt: skip
    helper.says["restart"] = said
    id = opened(page)
    press(page, id)
    last = ended(page, id)
    assert last["state"] == state and last["after"] == []
    [post] = [e for e in entries(facility) if "Restart 1" in e["body_md"]]
    assert ": restarted**" not in post["body_md"]


def test_a_refusal_at_the_last_moment_is_shown_and_not_posted(facility, helper, page):
    helper.says["restart"] = {"result": "refused", "text": "started 9 s ago"}
    id = opened(page)
    press(page, id)
    assert ended(page, id, posted=False)["state"] == "refused"
    time.sleep(0.1)
    assert len(entries(facility)) == 1


def test_a_fault_that_stays_is_told_after(facility, helper, page):
    body = facility.answers[f"{ROOM}/api/devices/{CAMERA}"]
    body["state"] = body["roles"][0]["verdict"] = "error"
    id = opened(page)
    press(page, id)
    assert "problem" in {f["state"] for f in ended(page, id)["after"]}


def test_a_silent_logbook_gets_the_restart_later_and_once(facility, helper, serve, monkeypatch):  # fmt: skip
    monkeypatch.setattr(desk, "RETRY_S", 0.05)
    client = serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path)
    id = opened(client)
    facility.logbook_down = True
    press(client, id)
    assert ended(client, id, posted=False)["entry_id"] is None
    facility.logbook_down = False
    assert ended(client, id)["entry_id"]
    time.sleep(0.2)
    assert len([e for e in entries(facility) if "Restart 1" in e["body_md"]]) == 1


def test_a_restart_this_service_did_not_see_the_end_of_is_not_known(facility, helper, page, serve):  # fmt: skip
    helper.hold.clear()
    id = opened(page)
    press(page, id)
    page.__exit__(None, None, None)
    last = ended(serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path), id)
    assert last["state"] == "unknown" and "Troubleshoot itself" in last["text"]


def test_a_known_outcome_outlives_this_service(facility, helper, page, serve, monkeypatch):  # fmt: skip
    monkeypatch.setattr(desk, "AFTER_S", 60)
    id = opened(page)
    press(page, id)
    for _ in range(200):
        if page.get(f"/api/cases/{id}").json()["restarts"][0]["looking"]:
            break
        time.sleep(0.02)
    page.__exit__(None, None, None)
    last = ended(serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path), id)
    assert (last["state"], last["after"]) == ("done", [])


def test_a_report_posted_while_its_restart_is_waits_for_no_round(facility, helper, serve, monkeypatch):  # fmt: skip
    # RETRY_S is a minute: only the work under way can post it in time
    client = serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path)
    id = report(client, "device", CAMERA, "not-sure").json()["id"]
    while client.get(f"/api/cases/{id}").json()["status"] != "checked":
        time.sleep(0.02)
    real, begun, go = Logbook.post_restart, threading.Event(), threading.Event()

    async def slow(*args):
        begun.set()
        while not go.is_set():
            await asyncio.sleep(0.01)
        return await real(*args)

    monkeypatch.setattr(Logbook, "post_restart", slow)
    press(client, id)
    assert begun.wait(10)
    client.post(f"/api/cases/{id}/post", json={"by": "Ada"})
    go.set()
    assert finished(client, id)["entry_id"] and ended(client, id)["entry_id"]
    assert len(entries(facility)) == 2


def test_a_camera_that_refused_is_told_so_in_the_logbook(facility, helper, page):
    helper.says["restart"] = {"result": "no_camera", "text": "power-cycle the camera"}
    id = opened(page)
    press(page, id)
    assert ended(page, id)["state"] == "no_camera"
    [post] = [e for e in entries(facility) if "Restart 1" in e["body_md"]]
    assert "refused by its camera" in post["body_md"] and "power-cycle" in post["body_md"].replace("\\", "")  # fmt: skip


def test_without_a_scanner_nobody_can_say_that_none_runs(helper, serve):
    client = serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path, GEECS_TROUBLESHOOT_SCANNERS=None)  # fmt: skip
    id = opened(client)
    assert "nobody can say" in client.get(f"/api/cases/{id}/restart").json()["why"]
    assert press(client, id).status_code == 409 and helper.did() == []


def test_a_restart_the_logbook_refuses_is_tried_for_a_day_of_its_own(facility, helper, serve, monkeypatch):  # fmt: skip
    import datetime as dt

    from geecs_troubleshoot.post import Logbook, NotPosted

    monkeypatch.setattr(desk, "RETRY_S", 0.03)
    clock, tries = [dt.datetime.now().astimezone()], []
    client = serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path, now=lambda: clock[0])
    id = opened(client)
    clock[0] += dt.timedelta(days=3)

    async def no(*_):
        tries.append(1)
        raise NotPosted("the logbook answered 422", True)

    monkeypatch.setattr(Logbook, "post_restart", no)
    # the sources' own times are now, three days before this clock
    press(client, id)
    last = ended(client, id, posted=False)
    time.sleep(0.2)
    assert len(tries) > 1 and client.get(f"/api/cases/{id}").json()["restarts"][0]["post_problem"]  # fmt: skip
    clock[0] += dt.timedelta(days=2)
    time.sleep(0.1)
    n = len(tries)
    time.sleep(0.2)
    assert len(tries) == n and last["state"] == "done"


def test_a_press_needs_a_name(page):
    id = opened(page)
    assert press(page, id, by="  ").status_code == 422
    assert press(page, "nope").status_code == 404


async def test_the_survey_says_whether_the_helper_listens(facility, helper):
    for given, word in ((helper.path, "ok"), ("/tmp/no-such.sock", "FAILED"), (None, "not set")):  # fmt: skip
        settings = facility.settings(GEECS_TROUBLESHOOT_RESTART_SOCKET=given)
        reads = Reads(settings, facility.transport())
        assert [w for w, name, _ in await doctor.survey(settings, reads) if name == "Restart helper"] == [word]  # fmt: skip
        await reads.aclose()


def test_a_case_of_two_experiments_asks_the_scanner_of_the_one_that_has_the_ioc(facility, helper, serve):  # fmt: skip
    folder = facility.root / "configs/scanner_configs/experiments/Two"
    folder.mkdir()
    client = serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path, GEECS_TROUBLESHOOT_LOGBOOKS=f"Lab={LOGBOOK},Two={LOGBOOK}", GEECS_TROUBLESHOOT_SCANNERS=f"Lab={SCANNER},Two=http://scanner2.test")  # fmt: skip
    id = opened(client)
    assert client.get(f"/api/cases/{id}/restart").json()["can"] is True
    assert Path(helper.path).is_socket()


# ---- with no report ---------------------------------------------------------

ALONE = "/api/restart/host1/lab-cam1"


def alone(client, address=ALONE, by="Grace", id=""):
    return client.post(address, json={"by": by, "id": id or uuid.uuid4().hex})


def test_a_restart_needs_no_report_and_only_the_restart_is_posted(facility, helper, page):  # fmt: skip
    assert "lab-cam1 on host1" in page.get("/restart/host1/lab-cam1").text
    offer = page.get(ALONE).json()
    assert offer["can"] and CAMERA in offer["stops"] and offer["first"] == "yes"
    assert helper.did() == [] and entries(facility) == []
    sent = alone(page)
    assert sent.status_code == 202
    id = sent.json()["id"]
    last = ended(page, id)
    assert (last["by"], last["state"], {f["state"] for f in last["after"]}) == ("Grace", "done", {"ok"})  # fmt: skip
    [post] = entries(facility)
    first, blank, *after, gap, tags = post["body_md"].splitlines()
    assert first.startswith("**lab-cam1 on host1: restarted** at ") and first.endswith(", from the page")  # fmt: skip
    assert (blank, gap) == ("", "") and after and all(a.startswith("- after: ok: ") for a in after)  # fmt: skip
    assert tags.startswith("#troubleshoot #restart #lab-cam1 · [Restart 1 of case ") and tags.endswith(f"/cases/{id})")  # fmt: skip
    case = page.get(f"/api/cases/{id}").json()
    assert (case["status"], case["findings"], case["entry_id"], case["posting"], case["reporter"]) == ("checked", [], None, False, "Grace")  # fmt: skip
    assert page.get(f"/cases/{id}").status_code == 200
    # its case can be pressed again, as any
    assert press(page, id, "Ada").status_code == 202
    ended(page, id)
    assert len(entries(facility)) == 2 and len(helper.did()) == 2


def test_with_no_report_the_same_refusals_hold_and_nothing_is_kept(facility, helper, page):  # fmt: skip
    assert alone(page, by=" ").status_code == 422
    for address, code, says in (("/api/restart/host1/nope", 409, "no host"), ("/api/restart/host9/lab-cam1", 409, "no host"), ("/api/restart/services/Scanner", 404, "not an IOC")):  # fmt: skip
        assert says in page.get(address).json()["why"]
        refused = alone(page, address)
        assert refused.status_code == code and says in refused.json()["detail"]
    helper.says["check"] = {"result": "refused", "text": "lab-cam1 is not an IOC"}
    assert page.get(ALONE).json()["why"] == "lab-cam1 is not an IOC"
    assert alone(page).status_code == 409
    helper.says["check"] = {"result": "can", "text": ""}
    facility.answers[STATUS] = {"connected": True, "manager_state": "executing_queue"}
    assert "is scanning" in page.get(ALONE).json()["why"]
    assert alone(page).status_code == 409
    assert helper.did() == [] and kept(facility) == 0


def test_a_press_sent_again_is_the_same_restart(facility, helper, page):
    """Its answer may have been lost: the page sends it again, and finds what it began."""
    first = alone(page, id="ab" * 16)
    again = alone(page, id="ab" * 16)  # while it is restarted
    assert (again.status_code, again.json()["id"]) == (202, first.json()["id"])
    assert first.json()["id"] == "ab" * 16
    ended(page, "ab" * 16)
    late = alone(page, id="ab" * 16)
    assert late.status_code == 202 and len(late.json()["restarts"]) == 1
    assert len(helper.did()) == 1 and kept(facility) == 1


def test_presses_of_one_id_at_once_all_get_the_one_restart(facility, helper, page):
    with ThreadPoolExecutor(4) as many:
        got = list(many.map(lambda _: alone(page, id="cd" * 16), range(4)))
    assert {g.status_code for g in got} == {202}
    ended(page, "cd" * 16)
    assert len(helper.did()) == 1 and kept(facility) == 1


def test_a_press_with_the_id_of_something_else_changes_nothing(facility, helper, page):  # fmt: skip
    id = report(page, "ioc", "host1/lab-cam1", "not-sure").json()["id"]
    before = page.get(f"/api/cases/{id}").json()["created_at"]
    assert alone(page, id=id).status_code == 409
    assert page.get(f"/api/cases/{id}").json()["created_at"] == before
    for bad in ("x" * 32, "ab", "../" + "a" * 20):
        assert alone(page, id=bad).status_code == 422
    assert helper.did() == []


def kept(facility) -> int:
    import sqlite3

    [file] = facility.root.rglob("cases.db")
    return sqlite3.connect(file).execute("SELECT count(*) FROM cases").fetchone()[0]


def test_nobody_can_report_a_restart(page):
    assert report(page, "ioc", "host1/lab-cam1", "restart").status_code == 422


def test_with_no_report_a_silent_logbook_gets_it_later_and_once(facility, helper, serve, monkeypatch):  # fmt: skip
    monkeypatch.setattr(desk, "RETRY_S", 0.05)
    client = serve(GEECS_TROUBLESHOOT_RESTART_SOCKET=helper.path)
    facility.logbook_down = True
    id = alone(client).json()["id"]
    assert ended(client, id, posted=False)["entry_id"] is None
    facility.logbook_down = False
    assert ended(client, id)["entry_id"]
    time.sleep(0.2)
    assert len(entries(facility)) == 1


# ---- the page's script ----------------------------------------------------


def shown(posting: bool, *restarts: dict) -> dict:
    """A case as the server answers it."""
    base = {"service": "cam", "by": "Ada", "at": "2030-01-01T10:00:00Z", "text": "", "looking": False, "after": [], "entry_id": None, "post_problem": "", "post_refused": False}  # fmt: skip
    return {"status": "checked", "posting": posting, "restarts": [base | r for r in restarts]}  # fmt: skip


def followed(*cases: dict, press: bool = False, **more: object) -> list[dict]:
    here = Path(__file__).parent
    done = subprocess.run(["node", here / "restart_page.js", here.parent / "geecs_troubleshoot/static/restart.js"], input=json.dumps({"cases": cases, "press": press} | more), capture_output=True, text=True, timeout=20)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


node = pytest.mark.skipif(not node_available(), reason="node is not installed")


@node
def test_the_page_follows_the_logbook_after_the_restart_ended():
    steps = followed(
        shown(False, {"state": "restarting"}),
        shown(True, {"state": "done"}),
        shown(True, {"state": "done", "post_problem": "the logbook did not answer"}),
        shown(False, {"state": "done", "entry_id": "e1"}),
    )
    assert [s["waits"] for s in steps] == [[2000], [10000], [10000], []]
    assert "did not answer" in steps[2]["rows"][1] and len(steps[3]["rows"]) == 1
    assert [s["offers"] for s in steps] == [
        0,
        1,
        1,
        1,
    ]  # the hosts are not asked at each read
    assert [s["button"] for s in steps] == [False, True, True, True]


@node
@pytest.mark.parametrize("last", [{"state": "refused"}, {"state": "done", "post_problem": "422", "post_refused": True}])  # fmt: skip
def test_the_page_stops_when_nothing_more_is_to_come(last):
    """Nothing touched, or a day of refusals: the server says that it does not post."""
    steps = followed(shown(False, {"state": "restarting"}), shown(False, last))
    assert steps[-1]["waits"] == [] and steps[-1]["button"]


@node
def test_a_press_while_the_last_one_is_posted_leaves_one_round():
    first = {"state": "done", "post_problem": "silent"}
    steps = followed(shown(True, first), shown(True, first, {"state": "restarting"}), shown(False, first, {"state": "done"}), press=True)  # fmt: skip
    assert steps[1]["waits"] == [2000] and not steps[1]["button"]
    assert steps[-1]["waits"] == [] and steps[-1]["button"]


def test_the_case_says_whether_its_restart_is_still_posted(facility, helper, page):
    id = opened(page)
    facility.logbook_down = True
    press(page, id)
    ended(page, id, posted=False)
    assert page.get(f"/api/cases/{id}").json()["posting"]


IOC = {"host": "h", "service": "cam"}


@node
def test_a_page_with_no_case_offers_at_once_and_a_press_goes_to_the_case():
    can = {"shown": True, "can": True, "service": "cam", "host": "h", "stops": "", "first": "Not while it moves."}  # fmt: skip
    before, after = followed({}, ioc=IOC, answer=can, press=True)
    assert before["asked"] == ["GET /api/restart/h/cam"] and before["button"]
    assert before["first"] == "Not while it moves."
    assert after["asked"][1:] == ["POST /api/restart/h/cam"] and after["href"] == "/cases/new"  # fmt: skip


@node
@pytest.mark.parametrize("shown", [True, False])
def test_a_page_with_no_case_always_says_why_not(shown):
    [step] = followed({}, ioc=IOC, answer={"shown": shown, "can": False, "why": "not an IOC"})  # fmt: skip
    assert not step["button"] and "not an IOC" in step["why"] and step["first"] == ""


CAN = {"shown": True, "can": True, "service": "cam", "host": "h", "stops": ""}


@node
def test_a_press_with_no_answer_is_sent_again_as_the_same_press():
    steps = followed({}, ioc=IOC, answer=CAN, press=True, lost=2)
    assert [s["busy"] for s in steps[1:]] == [True, True, False]
    assert "asking again" in steps[1]["refused"]
    last = steps[-1]
    assert len(last["ids"]) == 3 and len(set(last["ids"])) == 1
    assert last["href"] == "/cases/new" and last["store"] == {}


@node
def test_a_press_never_answered_is_kept_for_the_next_look():
    last = followed({}, ioc=IOC, answer=CAN, press=True, lost=99)[-1]
    assert not last["busy"] and "reload" in last["refused"] and last["href"] == ""
    assert last["store"] == {"restart h/cam": last["ids"][0]}


@node
def test_the_page_finds_the_restart_whose_answer_was_lost():
    [step] = followed({}, ioc=IOC, answer=CAN, kept="ab" * 16, began=True)
    assert step["href"] == f"/cases/{'ab' * 16}" and step["store"] == {}
    assert not step["button"]


@node
def test_a_press_that_began_nothing_is_offered_again_under_its_id():
    before, after = followed({}, ioc=IOC, answer=CAN, kept="ab" * 16, press=True)
    assert before["button"] and before["href"] == ""
    assert after["ids"] == ["ab" * 16] and after["href"] == "/cases/new"
