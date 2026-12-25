"""What ``geecs-scan-report`` says of a scan's folder."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from geecs_data_utils.scan_report import headline, main, render, scan_report, shot_rows  # fmt: skip

T0 = datetime(2026, 12, 8, 15, 0, 0)
ENGINE = "[bluesky-run-engine] scan=Scan008 -"


def _line(at: float, level: str, name: str, text: str) -> str:
    stamp = (T0 + timedelta(seconds=at)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return f"{stamp} {level} {name} {ENGINE} {text}"


def _missed(at: float, device: str, attempt: int = 1) -> str:
    return _line(at, "WARNING", "geecs_bluesky.plans.on_demand", f"shot {attempt} of 3 incomplete: no record from {device}")  # fmt: skip


def _scan(tmp_path: Path, *lines: str, end: str = "success", shots: int = 4, rows: list[dict] | None = None, until: float = 60) -> Path:  # fmt: skip
    folder = tmp_path / "Scan008"
    folder.mkdir()
    (folder / "ScanInfoScan008.ini").write_text(
        f'[Scan Info]\nScan No = 8\nScan Parameter = "Shotnumber"\nStart = 0.0\nEnd = 0.0\nStep size = 0.0\nShots per step = {shots}\nScanEndInfo = "{end}"\nPlan = "count"\n'
    )
    log = [
        _line(0, "INFO", "geecs_bluesky.callbacks.scan_log", "scan Scan008: starting"),
        *lines,
        _line(until, "INFO", "geecs_bluesky.callbacks.scan_log", f"scan log: finished ({end})"),
    ]  # fmt: skip
    (folder / "scan.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    if rows is not None:
        pd.DataFrame(rows).to_parquet(folder / "ScanDataScan008-primary.parquet")
    return folder


def _fire(n: int, at: float, **more) -> dict:
    row = {"shot_index": n, "attempt": 1, "fire_stamp": (T0 + timedelta(seconds=at)).timestamp(), "slowest_device": "UC_A", "slowest_s": 0.9, "after_pause": False, "complete": True, "missing": "", "interrupted": False, "bin_number": 1}  # fmt: skip
    return row | more


def test_a_slow_camera_is_named_with_its_time(tmp_path):
    """The question of 2026-12-08: every shot took two periods, for one camera."""
    rows = [_fire(n, 2.0 * n, slowest_device="UC_Slow", slowest_s=1.88) for n in range(1, 5)]  # fmt: skip
    r = scan_report(_scan(tmp_path, rows=rows))
    assert (r.outcome, r.complete_shots, r.planned_shots) == ("success", 4, 4)
    assert r.median_gap_s == pytest.approx(2.0)
    assert [(s.device, s.shots) for s in r.slowest] == [("UC_Slow", 4)]
    assert r.before_first_fire_s == pytest.approx(2.0)
    assert "4  UC_Slow: 1.88 s after the fire" in render(r)


def test_the_time_between_fires_goes_to_what_it_waited_for(tmp_path):
    """A gap is explained by the row before it, a pause or a hold by the row after."""
    rows = [
        _fire(1, 1),
        _fire(2, 2),
        _fire(3, 3, complete=False, missing="uc_b"),
        _fire(4, 6, attempt=2),
        _fire(5, 8, bin_number=2),
        _fire(6, 38, bin_number=2, after_pause=True),
        _fire(7, 43, bin_number=2, gate_hold_s=4.0),
    ]
    r = scan_report(_scan(tmp_path, rows=rows, shots=6))
    assert {w.cause: round(w.total_s) for w in r.waits} == {
        "a pause": 30,
        "the shot gate's hold": 5,
        "no record from uc_b": 3,
        "a step to the next position": 2,
        "an ordinary shot": 2,
    }
    assert (r.fires, r.complete_shots, r.missing) == (7, 6, {"uc_b": 1})


def test_a_camera_that_is_late_now_and_then_is_named(tmp_path):
    """Scan 11 of 2026-12-08 lost 12 % of its time so, at a median of 1.01 s a shot."""
    at, rows = 0.0, []
    for n in range(1, 21):
        late = n % 5 == 0
        rows.append(_fire(n, at, **({"slowest_device": "UC_Late", "slowest_s": 1.7} if late else {})))  # fmt: skip
        at += 2.0 if late else 1.0
    r = scan_report(_scan(tmp_path, rows=rows, shots=20))
    assert r.median_gap_s == pytest.approx(1.0)
    assert {w.cause: (w.gaps, round(w.total_s)) for w in r.waits} == {
        "an ordinary shot": (16, 16),
        "a later trigger than usual, after UC_Late was last": (3, 6),
    }


def test_a_scan_stopped_from_a_pause_is_not_called_a_success(tmp_path):
    """The scanner records it as one."""
    state = "Change state on <RunEngine object at 0x7ad4b8ca0a50> from 'a' -> "
    folder = _scan(
        tmp_path,
        _line(5, "ERROR", "geecs_bluesky.plans.on_demand", "pausing the run: 2 shots in a row exhausted their refires (no record from U_PS)"),
        _line(5, "INFO", "bluesky.RE.state", state + "'paused'"),
        _line(9, "INFO", "bluesky.RE.state", state + "'stopping'"),
        rows=[_fire(1, 1, complete=False, missing="u_ps")],
        shots=100,
    )  # fmt: skip
    r = scan_report(folder)
    assert (r.outcome, r.stopped, r.pauses) == ("success", True, 1)
    assert headline(r).startswith("Scan008  stopped early, 0 of 100 shots, 1 missed")
    assert r.pause_reasons == ["2 shots in a row exhausted their refires (no record from U_PS)"]  # fmt: skip


def test_a_sweep_gives_its_positions_and_no_planned_total(tmp_path):
    """Its ScanInfo names the first variable's first step: a grid of 1050 shots read as 50."""
    folder = _scan(tmp_path, rows=[_fire(1, 1), _fire(2, 2, bin_number=2)])
    ini = folder / "ScanInfoScan008.ini"
    ini.write_text(ini.read_text().replace("Shotnumber", "U_Hexapod xpos"))
    r = scan_report(folder)
    assert (r.planned_shots, r.positions) == (None, 2)
    assert headline(r) == "Scan008  success, 2 shots at 2 positions, 1.00 s a shot"


def test_an_optimize_run_has_no_planned_total(tmp_path):
    """Its ScanInfo looks like a count's, with the shots of one iteration."""
    folder = _scan(tmp_path, rows=[_fire(n, n, bin_number=n) for n in (1, 2, 3)], shots=1)  # fmt: skip
    ini = folder / "ScanInfoScan008.ini"
    ini.write_text(ini.read_text().replace('"count"', '"optimize"'))
    r = scan_report(folder)
    assert (r.planned_shots, r.positions) == (None, 3)


def test_two_devices_are_never_one_line(tmp_path):
    """A digit in a name tells devices apart; a number standing alone does not."""
    r = scan_report(
        _scan(
            tmp_path,
            _missed(1, "UC_Amp2"),
            _missed(2, "UC_Amp4"),
            _missed(3, "UC_Amp2", attempt=2),
        )
    )
    assert [(g.count, g.message[-7:]) for g in r.log] == [(2, "UC_Amp2"), (1, "UC_Amp4")]  # fmt: skip


def test_a_failed_scan_gives_its_reason_and_the_error_behind_it(tmp_path):
    """And says that nothing is known of its shots."""
    folder = _scan(
        tmp_path,
        _line(1, "ERROR", "bluesky", "Run aborted"),
        "Traceback (most recent call last):",
        '  File "x.py", line 1, in f',
        "bluesky.utils.FailedStatus: TimeoutError: uc_a-driver-acquire",
        end="fail: TimeoutError: uc_a-driver-acquire",
    )
    r = scan_report(folder)
    assert (r.outcome, r.reason) == ("failed", "TimeoutError: uc_a-driver-acquire")
    assert r.log[0].error == "bluesky.utils.FailedStatus: TimeoutError: uc_a-driver-acquire"  # fmt: skip
    assert r.complete_shots is None
    assert "no shot table" in r.not_read[0]


def test_one_message_with_two_errors_is_two_lines(tmp_path):
    """The second error is not hidden behind the first; a repeat of either is counted."""
    lines = []
    errors = ("ValueError: 3 bad values", "KeyError: 'centroid_x'", "ValueError: 5 bad values")  # fmt: skip
    for at, error in enumerate(errors, start=1):
        lines += [
            _line(at, "WARNING", "geecs_bluesky.optimization.measurements", "measurement m: analysis failed"),
            "Traceback (most recent call last):",
            error,
        ]  # fmt: skip
    r = scan_report(_scan(tmp_path, *lines))
    assert [(g.count, g.error) for g in r.log] == [(2, errors[0]), (1, errors[1])]
    assert "KeyError: 'centroid_x'" in render(r)


def test_the_same_check_of_many_cameras_is_one_line(tmp_path):
    """And the one whose counts differ is a line of its own."""
    folder = _scan(tmp_path)
    with (folder / "scan.log").open("a", encoding="utf-8") as log:
        for name in ("uc_a", "uc_b", "uc_c"):
            log.write(f"2026-12-08 15:36:08 WARNING stack check: {name}: 37 of 38 frame(s) in {name.upper()}.h5 assigned\n")  # fmt: skip
        log.write("2026-12-08 15:36:09 WARNING stack check: uc_odd: 3 of 38 frame(s) in UC_ODD.h5 assigned\n")  # fmt: skip
    r = scan_report(folder)
    assert [(g.message, g.files_of) for g in r.log] == [
        ("37 of 38 frame(s) assigned", ["uc_a", "uc_b", "uc_c"]),
        ("3 of 38 frame(s) assigned", ["uc_odd"]),
    ]
    assert "uc_odd" in render(r)
    assert r.ended == T0 + timedelta(seconds=60)


def test_a_fly_run_and_an_older_table_are_read_as_far_as_they_go(tmp_path):
    """No fires in the one, no row per fire in the other."""
    ticks = [{k: v for k, v in _fire(n, n).items() if k not in ("fire_stamp", "slowest_device", "slowest_s", "after_pause")} for n in (1, 2)]  # fmt: skip
    folder = _scan(tmp_path, rows=ticks)
    r = scan_report(folder)
    assert (r.complete_shots, r.waits, r.slowest) == (2, [], [])
    pd.DataFrame({"time": [1.0]}).to_parquet(folder / "ScanDataScan008-primary.parquet")
    assert "no row per fire" in scan_report(folder).not_read[0]


def test_an_empty_folder_says_what_it_lacks_and_stays_empty(tmp_path):
    """A reader never brings anything into a scan's folder."""
    folder = tmp_path / "Scan008"
    folder.mkdir()
    r = scan_report(folder)
    assert (r.outcome, len(r.not_read)) == ("unknown", 3)
    assert list(folder.iterdir()) == []
    with pytest.raises(FileNotFoundError):
        scan_report(tmp_path / "Scan009")
    assert not (tmp_path / "Scan009").exists()


def test_the_command_prints_a_scan_a_day_or_json(tmp_path, capsys):
    """A day's folder gives a line for each scan."""
    folder = _scan(tmp_path, rows=[_fire(1, 1), _fire(2, 2)], shots=2)
    assert main([str(tmp_path)]) == 0
    assert capsys.readouterr().out == "Scan008  success, 2 of 2 shots, 1.00 s a shot\n"
    assert main([str(folder), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["complete_shots"] == 2
    assert main([str(tmp_path / "gone")]) == 1
    assert "no folder" in capsys.readouterr().err


def test_a_date_and_a_number_name_the_folder(tmp_path, monkeypatch, capsys):
    """And where the data or the experiment is not known, it says so."""
    from geecs_data_utils import scan_paths

    day = tmp_path / "Y2026" / "12-Dec" / "26_1208" / "scans"
    day.mkdir(parents=True)
    _scan(day)
    asked = {}

    def folder(experiment, day=None):
        asked.update(experiment=experiment, day=str(day))
        return scan_paths_day

    scan_paths_day = day
    monkeypatch.setattr(scan_paths, "daily_scan_folder", folder)
    assert main(["--date", "2026-12-08", "--scan", "8", "--experiment", "E"]) == 0
    assert capsys.readouterr().out.startswith("Scan008  success")
    assert asked == {"experiment": "E", "day": "2026-12-08"}
    scan_paths_day = None
    assert main(["--scan", "8"]) == 1
    assert "no experiment is given" in capsys.readouterr().err


def test_the_shot_rows_are_the_shots_own_columns(tmp_path):
    more = {"uc_a-baseline": 0.0, "ts_complete": 1.0}
    folder = _scan(tmp_path, rows=[_fire(1, 1, **more), *(_fire(2, 2, fire_stamp=float(t), **more) for t in ("nan", "inf"))])  # fmt: skip
    rows = shot_rows(folder)
    assert not {"uc_a-baseline", "ts_complete"} & set(rows)
    assert datetime.fromisoformat(rows["fired_at"][0]) == (T0 + timedelta(seconds=1)).astimezone()  # fmt: skip
    assert list(rows["fired_at"][1:]) == [None, None]


def test_a_table_without_fires_is_an_older_scans(tmp_path):
    folder = _scan(tmp_path, rows=[{"time": 1.0}])
    with pytest.raises(FileNotFoundError, match="an older scan"):
        shot_rows(folder)


def test_no_shot_table_is_said(tmp_path):
    with pytest.raises(FileNotFoundError, match="written when a scan ends"):
        shot_rows(_scan(tmp_path))
