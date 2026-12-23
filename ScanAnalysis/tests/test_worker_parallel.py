"""The analysis worker with several tasks at once: real child processes, real queue.

A fake analyzer (``spawned/logged_analyzer.py``) appends ``start``/``end`` lines to one log (``O_APPEND``, so
the lines are in the order they happened, whichever process wrote them) and
can hold until the test lets it go. Overlap and order are read from that log
and from the job's records, never from a clock.
"""

from __future__ import annotations

import importlib
import multiprocessing.context
import os
import pickle
import signal
import sys
import threading
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from geecs_data_utils import ScanPaths, ScanTag
from geecs_data_utils.data.sfile import sfile_path_for_scan
from geecs_data_utils.testing import process_gone, write_closed, write_sfile
from geecs_schemas.analysis import AnalysisRecipe

from scan_analysis.core_analyzer import CoreScanAnalyzer
from scan_analysis.route_compare import compare_snapshots, snapshot_analysis_tree
from scan_analysis.task_queue import read_statuses
from scan_analysis.worker import JobSpec, Worker, jobs, processes

# A spawned process imports the analyzer's module by name, and this one has
# none under pytest's importlib mode. The parent's sys.path travels with it.
sys.path.append(str(Path(__file__).parent / "spawned"))
logged_analyzer = importlib.import_module("logged_analyzer")
LoggedAnalyzer = logged_analyzer.LoggedAnalyzer

SPEC = JobSpec(day=date(2026, 3, 10), group="g", experiment="Test")


def scan_folder(base: Path, n: int) -> Path:
    tag = ScanTag(year=2026, month=3, day=10, number=n, experiment="Test")
    return ScanPaths.get_scan_folder_path(tag=tag, base_directory=base)


def events(base: Path, *kinds) -> list[list[str]]:
    path = base / "log"
    lines = path.read_text().splitlines() if path.exists() else []
    return [w for w in map(str.split, lines) if w[0] in kinds]


def overlaps(base: Path) -> set[frozenset[str]]:
    """Every pair of tasks that ran at the same moment."""
    running: set[str] = set()
    pairs = set()
    for kind, name, *_ in events(base, "start", "end"):
        if kind == "start":
            pairs |= {frozenset((name, other)) for other in running}
            running.add(name)
        else:
            running.discard(name)
    return pairs


def wait_for(condition, timeout=60.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "condition not met"
        time.sleep(0.02)


@pytest.fixture()
def begin(tmp_path, monkeypatch):
    """Submit a job over closed scans to a parallel worker: ``(worker, job)``."""
    started = []

    def go(analyzers, *, scans=(1, 2), cap=4, tasks=4, base=tmp_path, **seams):
        for n in scans:
            folder = scan_folder(base, n)
            folder.mkdir(parents=True, exist_ok=True)  # fixture acquisition
            if not sfile_path_for_scan(folder).exists():
                write_closed(folder)
        monkeypatch.setattr(jobs, "host_worker_cap", lambda: cap)
        worker = Worker(
            base / "configs",
            default_experiment="Test",
            base_directory=base,
            loader=lambda group, config_dir: analyzers,
            tasks_at_once=tasks,
            **seams,
        )
        worker.start()
        started.append(worker)
        return worker, worker.submit(SPEC)

    yield go
    (tmp_path / "release").touch()
    for worker in started:
        worker.stop(0)


def leave_one_task_per_scan(base: Path, ids: str) -> None:
    """Scan 1 has only the first analyzer left to run, scan 2 the second, ..."""
    for n, left in enumerate(ids, 1):
        folder = scan_folder(base, n) / "analysis_status"
        folder.mkdir(parents=True)  # fixture acquisition
        for k in ids.replace(left, ""):
            (folder / f"{k}.yaml").write_text(f"analyzer_id: {k}\nstate: done\n")


def finish(base: Path, job) -> dict[str, int]:
    """Let every held task go; the finished job's counts."""
    (base / "release").touch()
    wait_for(lambda: job.state not in ("queued", "running"))
    return job.counts()


def started(base: Path, n: int) -> list[str]:
    """The first *n* tasks to start, once they have."""
    wait_for(lambda: len(events(base, "start")) >= n)
    return [e[1] for e in events(base, "start")]


def test_two_scans_run_at_once_and_one_scans_tasks_in_order(tmp_path, begin):
    first, second = (
        LoggedAnalyzer("B", tmp_path, act="hold"),
        LoggedAnalyzer("A", tmp_path),
    )
    _, job = begin([first, second])
    assert sorted(started(tmp_path, 2)) == ["1B", "2B"]  # both held: at once
    assert job.counts() == {"running": 2, "queued": 2}  # room for four
    assert finish(tmp_path, job) == {"done": 4}
    order = [e[1] for e in events(tmp_path, "start")]
    for scan in "12":
        assert frozenset((f"{scan}A", f"{scan}B")) not in overlaps(tmp_path)
        assert order.index(f"{scan}B") < order.index(f"{scan}A")
    states = {s.analyzer_id: s.state for s in read_statuses(scan_folder(tmp_path, 1))}
    assert states == {"A": "done", "B": "done"}


def test_one_core_tasks_fill_the_cap_and_the_next_waits(tmp_path, begin):
    _, job = begin([LoggedAnalyzer("A", tmp_path, act="hold")], scans=(1, 2, 3), cap=2)
    assert sorted(started(tmp_path, 2)) == ["1A", "2A"]
    assert job.counts() == {"running": 2, "queued": 1}
    assert finish(tmp_path, job) == {"done": 3}
    kinds = [e[0] for e in events(tmp_path, "start", "end")]
    assert "end" in kinds[:3]  # the third started only after one ended


def test_a_task_claiming_the_whole_cap_runs_alone_and_is_held_to_it(
    tmp_path, begin, monkeypatch
):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    small = LoggedAnalyzer("S", tmp_path, act="hold")
    wide = LoggedAnalyzer("W", tmp_path, workers_requested=16, act="hold")
    last = LoggedAnalyzer("Z", tmp_path)
    leave_one_task_per_scan(tmp_path, "SWZ")
    _, job = begin([small, wide, last], scans=(1, 2, 3), cap=3)
    assert started(tmp_path, 1) == ["1S"]
    # 2W waits for cores, and 3Z does not overtake it though one is free
    assert job.counts() == {"running": 1, "queued": 2}
    assert finish(tmp_path, job) == {"done": 3}
    assert overlaps(tmp_path) == set()
    assert [e[1] for e in events(tmp_path, "start")] == ["1S", "2W", "3Z"]
    assert [e[3] for e in events(tmp_path, "start")] == ["1", "3", "1"]
    # and one core is one: no compute library takes them all
    assert {e[4] for e in events(tmp_path, "start")} == {"1"}


def test_one_task_at_a_time_per_service(tmp_path, begin):
    frog = LoggedAnalyzer("F", tmp_path, act="hold", service="frog")
    plain = LoggedAnalyzer("P", tmp_path, act="hold")
    _, job = begin([frog, plain], scans=(1, 2, 3))
    # 2F and 3F wait for the service, and 2P and 3P behind them in their scans
    assert started(tmp_path, 1) == ["1F"]
    assert job.counts() == {"running": 1, "queued": 5}
    assert finish(tmp_path, job) == {"done": 6}
    for pair in ({"1F", "2F"}, {"1F", "3F"}, {"2F", "3F"}):
        assert frozenset(pair) not in overlaps(tmp_path)


def test_a_task_needing_no_service_runs_beside_one_that_does(tmp_path, begin):
    class_of = {"F": "frog", "G": "frog", "P": None}
    analyzers = [
        LoggedAnalyzer(k, tmp_path, act="hold", service=v) for k, v in class_of.items()
    ]
    leave_one_task_per_scan(tmp_path, "FGP")
    _, job = begin(analyzers, scans=(1, 2, 3))
    assert sorted(started(tmp_path, 2)) == ["1F", "3P"]
    assert job.counts() == {"running": 2, "queued": 1}
    assert finish(tmp_path, job) == {"done": 3}
    assert frozenset(("1F", "2G")) not in overlaps(tmp_path)


def test_a_later_priority_waits_for_every_scan(tmp_path, begin, monkeypatch):
    """A recipe that reads an earlier scan's output finds it, as one at a time."""
    looks = []

    def looked(*args, **kwargs):
        looks.append(task := processes.next_task(*args, **kwargs))
        return task

    monkeypatch.setattr(jobs, "next_task", looked)
    stack = LoggedAnalyzer("S", tmp_path, priority=1, act={3: "hold"})
    reader = LoggedAnalyzer("H", tmp_path, priority=2, needs="3S")
    _, job = begin([stack, reader], scans=(3, 4), tasks=2)
    wait_for(lambda: job.counts().get("done") == 1)  # 4S; 3S is held
    seen = len(looks)
    wait_for(lambda: len(looks) >= seen + 2)  # 4H had its chance to start
    assert job.counts() == {"done": 1, "running": 1, "queued": 2}
    assert finish(tmp_path, job) == {"done": 4}


def test_a_cancel_starts_nothing_more_and_lets_the_running_finish(tmp_path, begin):
    analyzer = LoggedAnalyzer("A", tmp_path, act="hold")
    worker, job = begin([analyzer], scans=(1, 2, 3, 4), tasks=2)
    started(tmp_path, 2)
    worker.cancel(job.id)
    assert finish(tmp_path, job) == {"done": 2, "cancelled": 2}
    assert job.state == "cancelled"
    assert len(events(tmp_path, "start")) == len(events(tmp_path, "end")) == 2


def test_a_cancel_while_a_task_is_starting_starts_no_other(
    tmp_path, begin, monkeypatch
):
    launched, resume = threading.Event(), threading.Event()
    start = processes.Task.start

    def slow_start(task, *args):
        start(task, *args)
        launched.set()
        assert resume.wait(60)

    monkeypatch.setattr(processes.Task, "start", slow_start)
    worker, job = begin([LoggedAnalyzer("A", tmp_path)])
    assert launched.wait(60)
    worker.cancel(job.id)  # returns with one task started and a slot free
    resume.set()
    assert finish(tmp_path, job) == {"done": 1, "cancelled": 1}
    assert len(events(tmp_path, "start")) == 1


@pytest.mark.parametrize("act", ["hold", "stubborn"])
def test_a_stop_leaves_no_process_and_requeues_its_tasks(
    tmp_path, begin, monkeypatch, act
):
    if act == "stubborn":
        monkeypatch.setattr(processes, "END_SECONDS", 0.3)
    analyzer = LoggedAnalyzer("A", tmp_path, act=act)
    worker, job = begin([analyzer], scans=(1, 2, 3), tasks=2)
    started(tmp_path, 2)
    if act == "stubborn":
        wait_for(lambda: len(events(tmp_path, "helper")) == 2)
    worker.stop(timeout=0.1)
    assert not worker._thread.is_alive()
    pids = [int(e[2]) for e in events(tmp_path, "start", "helper")]
    assert all(process_gone(pid) for pid in pids)
    assert events(tmp_path, "end") == []
    assert job.counts() == {"cancelled": 3}
    for n in (1, 2):  # the claim is released: the next job runs it at once
        assert [s.state for s in read_statuses(scan_folder(tmp_path, n))] == ["queued"]
        assert not list(scan_folder(tmp_path, n).glob("analysis_status/*.claim"))


@pytest.mark.parametrize("stopping", [True, False])
def test_a_sigterm_to_the_tasks_is_a_stop_only_when_the_worker_stops(
    tmp_path, begin, monkeypatch, stopping
):
    """systemd's default signals the tasks with the worker, whose stop comes after."""
    if not stopping:
        monkeypatch.setattr(jobs, "STOP_NOTICE_SECONDS", 0.1)
    analyzer = LoggedAnalyzer("A", tmp_path, act="hold")
    worker, job = begin([analyzer], scans=(1, 2, 3), tasks=2)
    started(tmp_path, 2)
    for event in events(tmp_path, "start"):
        os.kill(int(event[2]), signal.SIGTERM)
        assert process_gone(int(event[2]))
    if stopping:
        worker.stop(timeout=20)
        assert job.counts() == {"cancelled": 3}
    else:
        assert finish(tmp_path, job) == {"failed": 2, "done": 1}
    (row,) = read_statuses(scan_folder(tmp_path, 1))
    assert row.state == ("queued" if stopping else "failed")


def test_a_status_the_task_wrote_itself_stands(tmp_path, begin):
    _, job = begin([LoggedAnalyzer("A", tmp_path, act="die_after")])
    assert finish(tmp_path, job) == {"done": 2}
    assert [s.state for s in read_statuses(scan_folder(tmp_path, 1))] == ["done"]


def test_a_child_that_dies_is_one_failed_task(tmp_path, begin):
    dies = LoggedAnalyzer("D", tmp_path, act="die", priority=1)
    _, job = begin([dies, LoggedAnalyzer("A", tmp_path, priority=2)])
    assert finish(tmp_path, job) == {"failed": 2, "done": 2}
    assert job.state == "done"
    failed = next(t for t in job.tasks if t.state == "failed")
    assert "SIGKILL" in failed.error
    folder = scan_folder(tmp_path, failed.scan)
    row = next(s for s in read_statuses(folder) if s.analyzer_id == "D")
    assert (row.state, row.error) == ("failed", failed.error)
    assert not list(folder.glob("analysis_status/*.claim"))


@pytest.mark.parametrize("loop_fails", [False, True])
def test_a_start_without_file_handles_is_one_failed_task(
    tmp_path, begin, monkeypatch, loop_fails
):
    # the scan whose start fails: listed before the running one, or after it
    bad, good = (1, 2) if loop_fails else (2, 1)
    pipe, calls = multiprocessing.context.BaseContext.Pipe, []

    def one_fails(self, duplex=True):
        calls.append(duplex)
        if len(calls) == bad:
            raise OSError(24, "Too many open files")
        return pipe(self, duplex)

    def failing_wait(*args):
        started(tmp_path, 1)
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(multiprocessing.context.BaseContext, "Pipe", one_fails)
    if loop_fails:
        monkeypatch.setattr(jobs, "wait", failing_wait)
    _, job = begin([LoggedAnalyzer("A", tmp_path, act="hold")])
    assert started(tmp_path, 1) == [f"{good}A"]
    if loop_fails:  # the held task is ended, not waited for
        wait_for(lambda: job.state == "failed")
        assert job.counts() == {"failed": 1, "cancelled": 1}
        assert events(tmp_path, "end") == []
    else:
        assert finish(tmp_path, job) == {"failed": 1, "done": 1}
        assert job.state == "done"
    (row,) = read_statuses(scan_folder(tmp_path, bad))
    assert row.state == "failed" and "Too many open files" in row.error
    assert process_gone(int(events(tmp_path, "start")[0][2]))


def test_a_very_long_error_ends_its_task_and_is_cut(tmp_path, begin):
    analyzer = LoggedAnalyzer("A", tmp_path)
    _, job = begin([analyzer], runner=logged_analyzer.loud_runner)
    assert finish(tmp_path, job) == {"failed": 1, "done": 1}
    error = job.tasks[0].error
    assert error.startswith("RuntimeError: xxx")
    assert "cut" in error[-60:] and len(error) < 5000


def test_a_real_recipe_crosses_to_its_process_and_names_its_claim():
    def analyzer(measure: dict, workers: int) -> CoreScanAnalyzer:
        document = {
            "device": "Camera",
            "input": {"kind": "camera"},
            "measure": measure,
            "scan": {"workers": workers},
        }
        built = CoreScanAnalyzer(
            AnalysisRecipe.model_validate(document), id="A", priority=1
        )
        return pickle.loads(pickle.dumps(built))

    beam, frog = analyzer({"kind": "beam"}, 6), analyzer({"kind": "frog"}, 1)
    assert (beam.workers_requested, beam.service) == (6, None)
    assert (frog.workers_requested, frog.service) == (1, "frog")


def test_a_real_recipe_writes_the_same_outputs_in_a_process(tmp_path, begin):
    document = {
        "device": "Camera",
        "input": {"kind": "camera", "file_tail": ".npy"},
        "measure": {"kind": "beam"},
        "figure": {"fig": {"dpi": 30}},
        "summaries": [{"kind": "average"}],
    }
    trees = []
    for tasks in (1, 2):
        base = tmp_path / str(tasks)
        for n in (1, 2):
            scan = scan_folder(base, n)
            (scan / "Camera").mkdir(parents=True)  # fixture acquisition
            y, x = np.mgrid[:24, :24]
            for shot in (1, 2, 3):
                image = 200 * np.exp(-((x - 6 - shot * n) ** 2 + (y - 12) ** 2) / 8)
                np.save(scan / "Camera" / f"Scan{n:03d}_Camera_{shot:03d}.npy", image)
            write_closed(scan)
            info = scan / f"ScanInfoScan{n:03d}.ini"
            info.write_text(
                f'[Scan Info]\nScan No = "{n}"\nScan Parameter = "noscan"\n'
            )
            os.utime(info, (time.time() - 60,) * 2)
            write_sfile(scan, pd.DataFrame({"Shotnumber": [1, 2, 3], "Bin #": 1}))
        recipe = AnalysisRecipe.model_validate(document)
        analyzer = CoreScanAnalyzer(recipe, id="Camera", priority=1)
        _, job = begin([analyzer], tasks=tasks, base=base)
        assert finish(base, job) == {"done": 2}
        trees.append(snapshot_analysis_tree(scan.parent.parent / "analysis"))
    in_turn, side_by_side = trees
    assert "Camera_x_CoM" in in_turn["s2.txt"][1].columns
    assert {Path(name).suffix for name in in_turn} >= {".h5", ".png", ".txt"}
    assert sorted(in_turn) == sorted(side_by_side)
    assert compare_snapshots(in_turn, side_by_side, average_ulps=0) == []
