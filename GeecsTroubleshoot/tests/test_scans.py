"""A case about one scan: picked by its day and number, read from its folder's real report."""

from __future__ import annotations

import datetime as dt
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


def answer(root: Path, end: str = "success", rows: list[dict] | None = None, log: tuple[str, ...] = (), after: str = "") -> dict:  # fmt: skip
    """What the Data Portal says of a scan with this folder."""
    folder = root / "share" / "Scan011"
    folder.mkdir(parents=True)
    (folder / "ScanInfoScan011.ini").write_text(f'[Scan Info]\nScan No = 11\nScan Parameter = "Shotnumber"\nStart = 0.0\nEnd = 0.0\nStep size = 0.0\nShots per step = 20\nScanEndInfo = "{end}"\nPlan = "count"\n')  # fmt: skip
    first = line(0, "INFO", "geecs_bluesky.callbacks.scan_log", "scan Scan011: starting")  # fmt: skip
    (folder / "scan.log").write_text("\n".join([first, *log]) + "\n" + after)
    if rows:
        pd.DataFrame(rows).to_parquet(folder / "ScanDataScan011-primary.parquet")
    found = scan_report(folder)
    return {"report": found.model_dump(mode="json"), "text": render(found)}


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
    assert found["scan_slowest"][0] == "ok" and "U_Cam1 was the last to deliver in 13 of 13 shots, 0.90 s after" in found["scan_slowest"][1]  # fmt: skip
    assert found["scan_shots"] == ("ok", "13 complete shots of 20 planned")


def test_a_quick_scan_with_one_step_lost_nothing(facility, serve):
    rows = fires([1.0] * 5 + [9.0] + [1.0] * 5, **{f"r{n}": {"bin_number": 2} for n in range(7, 13)})  # fmt: skip
    assert texts(one(facility, serve, rows=rows))["scan_time"] == ("ok", "19 s from its first shot to its last, 1.00 s for an ordinary one")  # fmt: skip


@pytest.mark.parametrize(("lost", "state"), [(1, "ok"), (3, "problem")])
def test_a_dropped_frame_is_ordinary_and_many_are_not(facility, serve, lost, state):
    odd = {f"r{n}": {"complete": False, "missing": "u_cam2"} for n in range(2, 2 + lost)}  # fmt: skip
    found = texts(one(facility, serve, "data", rows=fires([1.0] * 39, **odd)))
    assert found["scan_shots"][0] == state
    assert f"{lost} of 40 times the trigger fired and a device gave no record: u_cam2 ({lost})" in found["scan_shots"][1]  # fmt: skip


def test_a_file_unlike_the_others_is_named(facility, serve):
    check = "2026-12-08 15:36:08 WARNING stack check: {}: {} of 38 frame(s) in {}.h5 assigned\n"  # fmt: skip
    after = "".join(check.format(d, n, d.upper()) for d, n in (("uc_a", 38), ("uc_b", 38), ("uc_odd", 3)))  # fmt: skip
    found = texts(one(facility, serve, "data", after=after))
    assert found["scan_files"][0] == "problem"
    assert found["scan_files"][1].startswith("Files unlike the others: uc_odd: 3 of 38")


def test_a_file_that_lacks_the_one_missed_shot_is_told_once(facility, serve):
    check = "2026-12-08 15:36:08 WARNING stack check: {}: {} of 40 frame(s) in {}.h5 assigned\n"  # fmt: skip
    after = "".join(check.format(d, n, d.upper()) for d, n in (("uc_a", 40), ("uc_b", 40), ("u_cam2", 39)))  # fmt: skip
    rows = fires([1.0] * 39, r2={"complete": False, "missing": "u_cam2"})
    found = texts(one(facility, serve, "data", rows=rows, after=after))
    assert (found["scan_shots"][0], found["scan_files"][0]) == ("ok", "ok")


@pytest.mark.parametrize(
    ("progress", "state", "says"),
    [
        ({"scan_number": 11, "state": "running", "shots_done": 5, "waiting_on": "U_Cam1"}, "ok", "Scan 11 is running: 5 of 20 shots"),
        ({"scan_number": 11, "state": "paused", "shots_done": 5}, "problem", "paused"),
        ({"scan_number": 12, "state": "running"}, "problem", "never finished"),
        ({"scan_number": 11, "state": "aborted"}, "problem", "never finished"),
        (None, "unknown", "whether it still runs is not known"),
    ],
)  # fmt: skip
def test_a_scan_with_no_end_is_running_or_was_lost(facility, serve, progress, state, says):  # fmt: skip
    now = dt.datetime(2026, 12, 8, 15, 5).astimezone()
    facility.answers[f"{PORTAL}/api/scan/{DAY}/11/report{Q}"] = answer(facility.root, end="")  # fmt: skip
    if progress is None:
        del facility.answers[f"{SCANNER}/api/progress"]
    else:
        facility.answers[f"{SCANNER}/api/progress"] = {"available": True, "planned_total": 20, "updated_at": now.timestamp()} | progress  # fmt: skip
    client = serve(now=lambda: now)
    case = finished(client, report(client, "scan", "lab", "stuck", scan=f"{DAY}/11").json()["id"])  # fmt: skip
    found = texts(case)["scan_end"]
    assert found[0] == state and says in found[1]


def test_yesterdays_number_is_not_the_scan_that_runs_now(facility, serve):
    now = dt.datetime(2026, 12, 11, 15, 5).astimezone()
    facility.answers[f"{SCANNER}/api/progress"] = {"available": True, "scan_number": 11, "state": "running"}  # fmt: skip
    facility.answers[f"{PORTAL}/api/scan/{DAY}/11/report{Q}"] = answer(facility.root, end="")  # fmt: skip
    client = serve(now=lambda: now)
    case = finished(client, report(client, "scan", "lab", "stuck", scan=f"{DAY}/11").json()["id"])  # fmt: skip
    assert "never finished" in texts(case)["scan_end"][1]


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
    assert [(s["id"], s["note"]) for s in found["scans"]] == [(f"{DAY}/12", "15:46 · running · 38 shots · count"), (f"{DAY}/11", "15:46 · failed · 38 shots · count")]  # fmt: skip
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
