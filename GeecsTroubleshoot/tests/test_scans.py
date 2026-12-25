"""A case about one scan: picked by its day and number, read from its folder's real report."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest
from conftest import PORTAL, SCANNER, finished, report
from geecs_data_utils.scan_report import render, scan_report
from geecs_web_theme.testing import node_available
from test_cases import click, entries, texts

DAY, T0 = "2026-12-08", dt.datetime(2026, 12, 8, 15, 0, 0)
Q = "?experiment=Lab"


def line(at: float, level: str, name: str, text: str) -> str:
    stamp = f"{T0 + dt.timedelta(seconds=at):%Y-%m-%d %H:%M:%S}.000"
    return f"{stamp} {level} {name} [t] scan=Scan011 - {text}"


def fires(gaps: list[float], **odd: dict) -> list[dict]:
    """A row per fire, ``gaps`` apart; ``odd``: what differs in the row ``r<n>``."""
    rows, at = [], 0.0
    for n, gap in enumerate([0.0, *gaps], start=1):
        at += gap
        row = {"shot_index": n, "attempt": 1, "fire_stamp": (T0 + dt.timedelta(seconds=1 + at)).timestamp(), "slowest_device": "U_Cam1", "slowest_s": 0.9, "after_pause": False, "complete": True, "missing": "", "interrupted": False, "bin_number": 1}  # fmt: skip
        rows.append(row | odd.get(f"r{n}", {}))
    return rows


def answer(root: Path, end: str = "success", rows: list[dict] | None = None, log: tuple[str, ...] = (), after: str = "", whole: str | None = None) -> dict:  # fmt: skip
    """What the Data Portal says of a scan with this folder."""
    folder = root / "share" / "Scan011"
    folder.mkdir(parents=True)
    (folder / "ScanInfoScan011.ini").write_text(f'[Scan Info]\nScan No = 11\nScan Parameter = "Shotnumber"\nStart = 0.0\nEnd = 0.0\nStep size = 0.0\nShots per step = 20\nScanEndInfo = "{end}"\nPlan = "count"\n')  # fmt: skip
    first = line(0, "INFO", "geecs_bluesky.callbacks.scan_log", "scan Scan011: starting")  # fmt: skip
    text = "\n".join([first, *log]) + "\n" + after
    (folder / "scan.log").write_text(text if whole is None else whole)
    if rows:
        pd.DataFrame(rows).to_parquet(folder / "ScanDataScan011-primary.parquet")
    found = scan_report(folder)
    # the portal answers pydantic's own JSON, where a number that is none is null
    return {"report": json.loads(found.model_dump_json()), "text": render(found)}


def one(facility, serve, problem: str = "not-sure", **folder) -> dict:
    """The case of scan 11, checked and posted."""
    facility.answers[f"{PORTAL}/api/scan/{DAY}/11/report{Q}"] = answer(facility.root, **folder)  # fmt: skip
    client = serve()
    sent = report(client, "scan", "lab", problem, scan=f"{DAY}/11")
    assert sent.status_code == 201, sent.text
    return finished(client, sent.json()["id"])


def test_a_failed_scan_is_told_in_its_own_words(facility, serve):
    log = (line(1, "ERROR", "geecs_bluesky.motor", "set m2 failed: MotorLimitsError: 8.0 *is* out"),)  # fmt: skip
    case = one(facility, serve, "failed", end="fail: MotorLimitsError: 8.0 *is* out", log=log)  # fmt: skip
    found = texts(case)
    assert found["scan_end"] == ("problem", "It failed: MotorLimitsError: 8.0 *is* out")
    assert found["scan_shots"][0] == "unknown"
    assert found["scan_log"] == ("problem", "Errors in its log: set m2 failed: MotorLimitsError: 8.0 *is* out")  # fmt: skip
    assert "scan_time" not in found and "devices" in found
    assert case["title"] == "Lab scan 11 of Dec 8, 2026"
    assert case["scan_url"] == f"https://door.test/portal/run/jump/{DAY}?prefer=11&experiment=Lab"  # fmt: skip
    [entry] = entries(facility)
    assert r"8.0 \*is\* out" in entry["body_md"] and "scan 11 of Dec 8" in entry["body_md"]  # fmt: skip
    assert "scan" in entry["tags"]
    # the whole report is with the case, for who looks closer, and not in the post
    assert any("MotorLimitsError" in s for f in case["findings"] for s in f["lines"])
    assert "Not read:" not in entry["body_md"]


def test_a_slow_scan_says_where_its_time_went(facility, serve):
    found = texts(one(facility, serve, "slow", rows=fires([1.0] * 8 + [2.0] * 4)))
    state, text = found["scan_time"]
    assert state == "problem"
    assert text == "16 s from its first shot to its last, 1.00 s for an ordinary one. Lost: 4 s, most to a later trigger than usual, after U_Cam1 was last (4 s)"  # fmt: skip
    assert found["scan_slowest"][0] == "ok" and "U_Cam1 was the last to deliver in 13 of 13 shots, 0.90 s after the scanner asked" in found["scan_slowest"][1]  # fmt: skip
    assert found["scan_shots"] == ("ok", "13 complete shots of 20 planned")


def test_a_quick_scan_with_one_step_lost_nothing(facility, serve):
    rows = fires([1.0] * 5 + [9.0] + [1.0] * 5, **{f"r{n}": {"bin_number": 2} for n in range(7, 13)})  # fmt: skip
    assert texts(one(facility, serve, rows=rows))["scan_time"] == ("ok", "19 s from its first shot to its last, 1.00 s for an ordinary one")  # fmt: skip


@pytest.mark.parametrize(("lost", "state"), [(1, "ok"), (3, "problem")])
def test_a_dropped_frame_is_ordinary_and_many_are_not(facility, serve, lost, state):
    odd = {f"r{n}": {"complete": False, "missing": "u_cam2"} for n in range(2, 2 + lost)}  # fmt: skip
    found = texts(one(facility, serve, "data", rows=fires([1.0] * 39, **odd)))
    assert found["scan_shots"][0] == state
    assert f"{lost} of 40 tries lack a device's record: u_cam2 ({lost})" in found["scan_shots"][1]  # fmt: skip


def checked(level: str, device: str, n: int, extra: int, none: int) -> str:
    """A line of the scanner's check of a camera's file; it warns of any extra."""
    return f"2026-12-08 15:36:08 {level} stack check: {device}: {n} of 40 frame(s) in {device.upper()}.h5 assigned to a shot-table row — {extra} extra(s), 0 row(s) flagged, {none} row(s) with no frame\n"  # fmt: skip


def test_the_one_bad_file_among_good_ones_is_named(facility, serve):
    after = checked("INFO", "uc_a", 40, 0, 0) + checked("INFO", "uc_b", 40, 0, 0) + checked("WARNING", "uc_odd", 3, 37, 37)  # fmt: skip
    state, text = texts(one(facility, serve, "data", after=after))["scan_files"]
    assert state == "problem"
    assert text.startswith("Files that do not fit the shots: uc_odd: 3 of 40") and "uc_a" not in text  # fmt: skip


def test_a_bad_file_is_told_from_those_a_frame_off_whichever_comes_first(facility, serve):  # fmt: skip
    after = checked("WARNING", "uc_odd", 3, 37, 37) + checked("WARNING", "uc_b", 39, 1, 1)  # fmt: skip
    case = one(facility, serve, "data", after=after)
    files = {f["state"]: f["text"] for f in case["findings"] if f["check"] == "scan_files"}  # fmt: skip
    assert "uc_odd" in files["problem"] and "uc_b" not in files["problem"]
    assert files["ok"].endswith("in the files of uc_b")


def test_a_frame_off_is_usual_and_a_missing_folder_is_not(facility, serve):
    found = texts(one(facility, serve, "data", after=checked("WARNING", "uc_a", 39, 1, 1)))  # fmt: skip
    assert found["scan_files"][0] == "ok" and "uc_a" in found["scan_files"][1]


def test_a_device_with_no_folder_of_files_is_a_problem(facility, serve):
    after = "2026-12-08 15:36:08 WARNING native files check: U_Spec: native directory /x/U_Spec missing but 40 row(s)\n"  # fmt: skip
    found = texts(one(facility, serve, "data", after=after))
    assert found["scan_files"][0] == "problem" and "U_Spec" in found["scan_files"][1]


STACK, NATIVE = "stack check", "native files check"


@pytest.mark.parametrize(
    ("kind", "message", "state"),
    [
        (STACK, "3450 of 3600 frame(s) in A.h5 assigned to a shot-table row — 150 extra(s), 0 row(s) flagged, 150 row(s) with no frame", "problem"),
        (STACK, "40 of 41 frame(s) in A.h5 assigned to a shot-table row — 1 extra(s), 0 row(s) flagged, 30 row(s) with no frame; 30 row(s) share a witness stamp the counters cannot order (30 frame(s) held back, not guessed)", "ok"),
        (STACK, "41 frame(s) in A.h5, 40 referenced by the stream's datums — MISMATCH", "ok"),
        (STACK, "20 frame(s) in A.h5 but 40 row(s) own a frame", "problem"),
        (STACK, "1 of 40 frame(s) in A.h5 do not carry their row's stamp (first at index 3)", "problem"),
        (STACK, "A.h5 not finalized within 15 s; not checked", "unknown"),
        (NATIVE, "39 of 40 row(s) have a native file in A/ — MISMATCH (1 row(s) without a file, 0 file stamp(s) with no row); 9 file(s) after its last event (saved between)", "ok"),
        (NATIVE, "10 of 40 row(s) have a native file in A/ — MISMATCH (30 row(s) without a file, 0 file stamp(s) with no row)", "problem"),
    ],
)  # fmt: skip
def test_each_line_of_the_scanners_file_check_is_judged_by_its_counts(facility, serve, kind, message, state):  # fmt: skip
    after = f"2026-12-08 15:36:08 WARNING {kind}: uc_a: {message}\n"
    found = texts(one(facility, serve, "data", after=after, rows=fires([1.0] * 39)))
    assert found["scan_files"][0] == state and "uc_a" in found["scan_files"][1]


def test_bad_files_past_the_third_are_counted(facility, serve):
    after = "".join(checked("WARNING", f"uc_{n}", 40 - n, n, n) for n in range(5, 10))
    assert texts(one(facility, serve, after=after))["scan_files"][1].endswith(". And 2 more")  # fmt: skip


def test_an_error_is_a_problem_in_a_finished_scan_too_but_for_the_programs_tidying(facility, serve):  # fmt: skip
    log = (line(1, "ERROR", "asyncio", "Task was destroyed but it is pending!"),)
    assert texts(one(facility, serve, log=log, rows=fires([1.0] * 5)))["scan_log"] == ("ok", "No error in its log")  # fmt: skip


def test_a_failed_write_in_a_finished_scan_is_a_problem(facility, serve):
    log = (line(1, "ERROR", "geecs_bluesky.plans.ecs_dump", "ECS live dump not written"),)  # fmt: skip
    assert texts(one(facility, serve, log=log, rows=fires([1.0] * 5)))["scan_log"] == ("problem", "Errors in its log: ECS live dump not written")  # fmt: skip


def test_one_shot_a_position_with_one_missed_is_no_problem(facility, serve):
    odd = {f"r{n}": {"bin_number": n} for n in range(1, 42)}
    odd["r5"] |= {"complete": False, "missing": "u_cam2"}
    odd["r6"] |= {"bin_number": 5}
    state, text = texts(one(facility, serve, rows=fires([1.0] * 40, **odd)))["scan_time"]  # fmt: skip
    assert state == "ok" and "undisturbed" not in text


def test_a_held_step_costs_what_it_was_held(facility, serve):
    odd = {f"r{n}": {"bin_number": n} for n in range(1, 52)}
    for n in range(5, 51, 5):
        odd[f"r{n}"] |= {"gate_hold_s": 0.5}
    gaps = [5.5 if n % 5 == 0 else 5.0 for n in range(2, 52)]
    state, text = texts(one(facility, serve, rows=fires(gaps, **odd)))["scan_time"]
    assert state == "ok" and "Lost: 5 s, most to the shot gate's hold (5 s)" in text


def test_a_devices_missed_shots_are_not_told_again_as_its_files(facility, serve):
    odd = {f"r{n}": {"complete": False, "missing": "UC_A"} for n in (50, 90, 130, 170)}
    after = "".join(checked("WARNING", n, 40, 1, 5) for n in ("uc_a", "uc_a-interpspec", "uc_ab"))  # fmt: skip
    case = one(facility, serve, after=after, rows=fires([1.0] * 200, **odd))
    files = {f["state"]: f["text"] for f in case["findings"] if f["check"] == "scan_files"}  # fmt: skip
    assert files["ok"].endswith("in the files of uc_a, uc_a-interpspec")
    assert "shots: uc_ab: 40" in files["problem"]


def test_a_scan_of_long_ago_is_not_asked_after(facility, serve):
    facility.answers[f"{SCANNER}/api/progress"] = {"available": False}
    facility.answers[f"{PORTAL}/api/scan/{DAY}/11/report{Q}"] = answer(facility.root, end="")  # fmt: skip
    client = serve(now=lambda: dt.datetime(2026, 12, 24, 9).astimezone())
    case = finished(client, report(client, "scan", "lab", "stuck", scan=f"{DAY}/11").json()["id"])  # fmt: skip
    assert "never finished" in texts(case)["scan_end"][1]


def test_under_a_second_lost_in_a_short_scan_is_nothing(facility, serve):
    state, text = texts(one(facility, serve, rows=fires([0.2] * 6 + [0.7])))["scan_time"]  # fmt: skip
    assert (state, text) == ("ok", "2 s from its first shot to its last, 0.20 s for an ordinary one")  # fmt: skip


def test_a_scan_with_no_undisturbed_shot_says_what_held_each(facility, serve):
    odd = {f"r{n}": {"complete": False, "missing": "u_cam2"} for n in range(1, 7)}
    found = texts(one(facility, serve, rows=fires([3.0] * 5, **odd)))
    assert found["scan_time"] == ("problem", "15 s from its first shot to its last, and none followed the one before undisturbed: no record from u_cam2 (15 s)")  # fmt: skip
    assert found["scan_shots"][0] == "problem"


def test_shots_with_no_time_are_not_judged(facility, serve):
    rows = fires([1.0] * 5, r3={"fire_stamp": float("nan")})
    assert texts(one(facility, serve, rows=rows))["scan_time"][0] == "unknown"


@pytest.mark.parametrize(
    ("progress", "state", "says"),
    [
        ({"scan_number": 11, "state": "running", "shots_done": 5, "waiting_on": "U_Cam1"}, "ok", "Scan 11 is running: 5 of 20 shots"),
        ({"scan_number": 11, "state": "paused", "shots_done": 5}, "problem", "paused"),
        ({"scan_number": 12, "state": "running"}, "problem", "never finished"),
        ({"scan_number": 11, "state": "aborted"}, "problem", "never finished"),
        ({"scan_number": 11, "state": "running", "day": "2026-12-09"}, "problem", "never finished"),
        ({"available": False, "detail": "no word from the worker"}, "unknown", "not known: no word from the worker"),
        ({"scan_number": None, "state": None}, "unknown", "whether it still runs is not known"),
        (None, "unknown", "whether it still runs is not known"),
    ],
)  # fmt: skip
def test_a_scan_with_no_end_is_running_or_was_lost(facility, serve, progress, state, says):  # fmt: skip
    now = dt.datetime(2026, 12, 8, 15, 5).astimezone()
    facility.answers[f"{PORTAL}/api/scan/{DAY}/11/report{Q}"] = answer(facility.root, end="")  # fmt: skip
    if progress is None:
        del facility.answers[f"{SCANNER}/api/progress"]
    else:
        facility.answers[f"{SCANNER}/api/progress"] = {"available": True, "day": DAY, "planned_total": 20, "updated_at": now.timestamp()} | progress  # fmt: skip
    client = serve(now=lambda: now)
    case = finished(client, report(client, "scan", "lab", "stuck", scan=f"{DAY}/11").json()["id"])  # fmt: skip
    found = texts(case)["scan_end"]
    assert found[0] == state and says in found[1]
    # the answer told is the one whose scan was compared: a second could be the next scan's
    assert facility.sent.count(("GET", f"{SCANNER}/api/progress")) == 1


@pytest.mark.parametrize("whole", ["", "not a line of a log\n"])
def test_a_log_that_cannot_be_read_is_not_a_log_without_errors(facility, serve, whole):  # fmt: skip
    state, text = texts(one(facility, serve, whole=whole))["scan_log"]
    assert state == "unknown" and "no line that can be read" in text


def test_a_case_from_before_its_problem_went_is_still_checked_and_posted(facility, serve):  # fmt: skip
    from geecs_troubleshoot.models import Case, Finding, Subject
    from geecs_troubleshoot.store import Store

    store = Store(facility.settings().state_dir / "cases.db")
    for id, more in (("a", {}), ("b", {"status": "checked", "findings": [Finding(check="scan", state="ok", text="as it was")]})):  # fmt: skip
        store.save(Case(id=id, subject=Subject(kind="scanner", name="lab"), problem="failed", scan="u1", experiment="Lab", reporter="Ada", created_at=dt.datetime.now().astimezone(), **more))  # fmt: skip
    store.close()
    client = serve()
    assert finished(client, "a")["findings"] and finished(client, "b")["entry_id"]
    assert len(entries(facility)) == 2


def test_a_portal_that_is_down_is_not_a_fault_of_the_scan(facility, serve):
    client = serve()
    case = finished(client, report(client, "scan", "lab", "failed", scan=f"{DAY}/11").json()["id"])  # fmt: skip
    ours = [f for f in case["findings"] if f["check"].startswith("scan_")]
    assert ours and {f["state"] for f in ours} == {"unknown"}
    assert client.get("/api/scans/lab").status_code == 502


def test_a_scan_is_named_by_a_day_and_a_number(serve):
    client = serve()
    for scan in (None, "11", "2026-13-01/11", f"{DAY}/0", f"{DAY}/x", f"{DAY}/../11"):
        assert report(client, "scan", "lab", "failed", scan=scan).status_code == 422
    assert report(client, "scanner", "lab", "stuck", scan=f"{DAY}/11").status_code == 422  # fmt: skip
    assert report(client, "scan", "nowhere", "failed", scan=f"{DAY}/11").status_code == 404  # fmt: skip


def runs(*rows: tuple[int | None, str]) -> dict:
    return {"runs": [{"scan_number": n, "time": "15:46", "running": not end, "exit_status": end, "shots": 100, "shots_taken": 38, "description": "count"} for n, end in rows]}  # fmt: skip


def test_the_last_day_with_a_scan_is_listed_first(facility, serve):
    now = dt.datetime(2026, 12, 9, 9, 0).astimezone()
    facility.answers[f"{PORTAL}/api/day/2026-12-09{Q}"] = runs()
    facility.answers[f"{PORTAL}/api/day/{DAY}{Q}"] = runs((12, ""), (11, "fail"), (None, "success"))  # fmt: skip
    client = serve(now=lambda: now)
    found = client.get("/api/scans/lab").json()
    assert found["day"] == DAY
    assert [(s["id"], s["note"]) for s in found["scans"]] == [(f"{DAY}/12", "15:46 · not finished · 38 shots · count"), (f"{DAY}/11", "15:46 · failed · 38 shots · count")]  # fmt: skip
    assert client.get("/api/scans/lab?day=2026-12-09").json() == {"day": "2026-12-09", "scans": []}  # fmt: skip


@pytest.mark.skipif(not node_available(), reason="node is not installed")
def test_a_scan_is_picked_on_the_page_and_its_address_finds_it_again(facility, serve):
    facility.answers[f"{PORTAL}/api/day/{DAY}{Q}"] = runs((12, "success"), (11, "fail"))
    client = serve()
    lists = client.get("/api/subjects").json()
    scans = client.get(f"/api/scans/lab?day={DAY}").json()
    page = click(lists, [("kinds", "A scan"), ("scans", "Scan 11"), ("problems", "It took too long")], scans)  # fmt: skip
    assert page["need"] == "" and page["sent"]["scan"] == f"{DAY}/11"
    assert page["address"] == f"/scan/lab/slow?day={DAY}&scan=11"
    assert client.post("/api/cases", json=page["sent"]).status_code == 201
    again = click(lists, [], scans, kind="scan", name="lab", problem="slow", search=f"?day={DAY}&scan=11")  # fmt: skip
    assert again["sent"] == page["sent"]
    # a number that the day does not have is not sent
    gone = click(lists, [], scans, kind="scan", name="lab", problem="slow", search=f"?day={DAY}&scan=99")  # fmt: skip
    assert (gone["need"], gone["sent"]) == ("Pick the scan", None)
