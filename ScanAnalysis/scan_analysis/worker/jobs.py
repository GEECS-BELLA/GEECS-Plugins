"""The analysis worker's jobs: one analysis group over one day's scans.

A job is a request — *run group G over day D (or some of its scans), and
redo finished tasks or not* — expanded into the task queue's worklist
(:func:`scan_analysis.task_queue.build_worklist`) when it starts, and run
task by task through :func:`~scan_analysis.task_queue.run_task`,
which claims the task, writes its status record
(``scans/ScanNNN/analysis_status/<analyzer>.yaml``) and runs the analyzer.
So a finished task is skipped by the next job unless it asks to redo, two
workers never run one task twice, and every other reader of those records
(MCP, the portal) sees the same states.

Jobs run in submission order on one thread; a cancel takes effect between
tasks (an analyzer already running finishes).  The job list lives in memory
— the status records on the share are the durable result.

A job's tasks run one after another on that thread, or, with
``tasks_at_once`` above 1, each in a process of its own beside others
(:mod:`scan_analysis.worker.processes` has the rule for what may run
together).

A **watch** (:class:`WatchSpec`, :meth:`Worker.watch`) is the automatic-analysis
runner on this queue: every few seconds it plans its group (the ticked
analyzers only) over its day's closed scans from a start scan on, and when
that plan has tasks it submits them as a job — so each scan is analysed
once it closes, a finished task is never redone, and the watch's jobs line
up with any other job.  One watch at a time; it lives until stopped, and a
day whose ``scans/`` folder does not exist yet is waited for, not an error.

A scan still being recorded is left out: only a settled scan is analysed
(:func:`geecs_data_utils.data.sfile.scan_is_settled`, read off the
scanner's own files and the s-file's existence, never its time) — a task
run over a half-written table, or before the s-file exists, would be
recorded done and never looked at again.  Nothing here creates a scan folder; the day's ``scans/`` folder is
listed, never made.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import itertools
import logging
import queue
import re
import signal
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from multiprocessing.connection import wait
from pathlib import Path
from typing import Callable, Optional

from geecs_data_utils import ScanPaths, ScanTag
from geecs_data_utils.data.sfile import scan_is_settled

from scan_analysis.core_workers import host_worker_cap
from scan_analysis.task_queue import (
    analyzer_task_id,
    build_worklist,
    claim_owner,
    load_analyzers_from_config,
    read_statuses,
    run_task,
    settle_task,
)
from scan_analysis.worker.processes import END_SECONDS, Task, end_tasks, next_task

logger = logging.getLogger(__name__)

__all__ = [
    "Job",
    "JobSpec",
    "TaskRecord",
    "Watch",
    "WatchSpec",
    "Worker",
    "day_scan_tags",
]

#: How often a watch looks for newly closed scans (seconds).
WATCH_POLL_SECONDS = 5.0

#: How often a job running tasks in processes looks for a cancel or a stop (seconds).
TASK_POLL_SECONDS = 0.5

#: How long a task ended by SIGTERM waits for the worker's own stop (seconds):
#: systemd can signal both at once, and the worker's comes through its server.
STOP_NOTICE_SECONDS = 5.0

#: Job states.  ``queued`` → ``running`` → ``done`` | ``cancelled`` | ``failed``
#: (``failed`` is the job itself — an unknown group, a missing day — never a task).
JOB_ACTIVE = ("queued", "running")

_SCAN_FOLDER = re.compile(r"Scan(\d+)")


def day_scan_tags(
    day: date, experiment: str, *, base_directory: Optional[Path] = None
) -> list[ScanTag]:
    """Every ``ScanNNN`` folder of *day*, as scan tags, by number.

    Raises ``FileNotFoundError`` when the day has no ``scans/`` folder.
    Lists only; never creates.
    """
    probe = ScanTag(
        year=day.year, month=day.month, day=day.day, number=1, experiment=experiment
    )
    scans = ScanPaths.get_scan_folder_path(
        tag=probe, base_directory=base_directory
    ).parent
    if not scans.is_dir():
        raise FileNotFoundError(f"no scans folder for {day.isoformat()} ({scans})")
    numbers = sorted(
        int(m.group(1))
        for p in scans.iterdir()
        if p.is_dir() and (m := _SCAN_FOLDER.fullmatch(p.name))
    )
    return [
        ScanTag(
            year=day.year, month=day.month, day=day.day, number=n, experiment=experiment
        )
        for n in numbers
    ]


def release_memory() -> None:
    """Hand a finished task's freed memory back to the OS (glibc only)."""
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):  # no glibc: macOS, Windows
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@dataclass(frozen=True)
class JobSpec:
    """What a job asks for."""

    day: date
    group: str
    experiment: str
    scans: Optional[tuple[int, ...]] = None
    redo: bool = False
    #: the group's analyzers to run, by id; ``None`` runs every member
    analyzers: Optional[tuple[str, ...]] = None
    #: only scans numbered this or higher
    from_scan: int = 0
    #: who asked: ``batch`` (a person) or ``watch`` (the watch)
    origin: str = "batch"


@dataclass(frozen=True)
class WatchSpec:
    """What a watch asks for: a group's ticked analyzers on a day's new scans."""

    day: date
    group: str
    experiment: str
    analyzers: Optional[tuple[str, ...]] = None
    from_scan: int = 0

    def job(self) -> JobSpec:
        """The job one look submits."""
        return JobSpec(
            day=self.day,
            group=self.group,
            experiment=self.experiment,
            analyzers=self.analyzers,
            from_scan=self.from_scan,
            origin="watch",
        )


@dataclass
class Watch:
    """The running watch and what it has done."""

    spec: WatchSpec
    started: float = field(default_factory=time.time)
    last_check: Optional[float] = None
    #: why the last look found nothing to do, if it was not just "all done"
    note: Optional[str] = None
    jobs: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        """The wire shape of the watch."""
        return {
            "day": self.spec.day.isoformat(),
            "group": self.spec.group,
            "experiment": self.spec.experiment,
            "analyzers": list(self.spec.analyzers)
            if self.spec.analyzers is not None
            else None,
            "from_scan": self.spec.from_scan,
            "started": self.started,
            "last_check": self.last_check,
            "note": self.note,
            "jobs": list(self.jobs),
        }


@dataclass
class TaskRecord:
    """One (scan, analyzer) task of a job and how it ended."""

    scan: int
    analyzer: str
    #: ``queued`` | ``running`` | ``done`` | ``no_data`` | ``failed`` |
    #: ``skipped`` (another runner held it) | ``cancelled``
    state: str = "queued"
    error: Optional[str] = None
    seconds: Optional[float] = None

    def to_json(self) -> dict:
        """The wire shape of one task."""
        return {
            "scan": self.scan,
            "analyzer": self.analyzer,
            "state": self.state,
            "error": self.error,
            "seconds": self.seconds,
        }


@dataclass
class Job:
    """A submitted job and its progress."""

    id: str
    spec: JobSpec
    state: str = "queued"
    error: Optional[str] = None
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    tasks: list[TaskRecord] = field(default_factory=list)
    #: scans left out because they are still being recorded
    open_scans: list[int] = field(default_factory=list)
    #: tasks the worklist left out because they already finished
    already_done: int = 0
    cancel_requested: bool = False

    def counts(self) -> dict[str, int]:
        """Tasks per state."""
        out: dict[str, int] = {}
        for task in self.tasks:
            out[task.state] = out.get(task.state, 0) + 1
        return out

    def to_json(self, *, with_tasks: bool = True) -> dict:
        """The wire shape of the job (its task list unless ``with_tasks=False``)."""
        current = next((t for t in self.tasks if t.state == "running"), None)
        body = {
            "id": self.id,
            "day": self.spec.day.isoformat(),
            "group": self.spec.group,
            "experiment": self.spec.experiment,
            "scans": list(self.spec.scans) if self.spec.scans is not None else None,
            "redo": self.spec.redo,
            "analyzers": list(self.spec.analyzers)
            if self.spec.analyzers is not None
            else None,
            "from_scan": self.spec.from_scan,
            "origin": self.spec.origin,
            "state": self.state,
            "error": self.error,
            "created": self.created,
            "started": self.started,
            "finished": self.finished,
            "total": len(self.tasks),
            "counts": self.counts(),
            "current": current.to_json() if current else None,
            "open_scans": self.open_scans,
            "already_done": self.already_done,
            "cancel_requested": self.cancel_requested,
        }
        if with_tasks:
            body["tasks"] = [t.to_json() for t in self.tasks]
        return body


def _cancel_queued(job: Job) -> None:
    for record in job.tasks:
        if record.state == "queued":
            record.state = "cancelled"


#: ``loader(group, config_dir=...) -> [analyzer]`` — the task queue's own loader by default.
AnalyzerLoader = Callable[..., list]
#: ``runner(priority, tag, analyzer, base_directory=...) -> state | None`` — ``run_task`` by default.
TaskRunner = Callable[..., Optional[str]]


class Worker:
    """Runs jobs, one at a time, on its own thread.

    Parameters
    ----------
    config_dir : Path
        The analysis configs tree (``scan_analysis_configs``): its groups
        name the analyzers a job runs.
    default_experiment : str
        The experiment a job names when it gives none.
    base_directory : Path, optional
        The data root; default the configured one (``config.ini``).
    loader, runner : callable, optional
        Seams for tests: how a group becomes analyzers, how one task runs.
    tasks_at_once : int, optional
        How many of a job's tasks may run side by side, each in its own
        process, within the host's worker cap. 1 (the default) runs them one
        after another in this process.
    """

    def __init__(
        self,
        config_dir: Path,
        *,
        default_experiment: str,
        base_directory: Optional[Path] = None,
        loader: AnalyzerLoader = load_analyzers_from_config,
        runner: TaskRunner = run_task,
        tasks_at_once: int = 1,
    ) -> None:
        if tasks_at_once < 1:
            raise ValueError(f"tasks_at_once must be 1 or more, not {tasks_at_once}")
        self.tasks_at_once = tasks_at_once
        self.config_dir = Path(config_dir)
        self.default_experiment = default_experiment
        self.base_directory = base_directory
        self._loader = loader
        self._runner = runner
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._ids = itertools.count(1)
        self._thread: Optional[threading.Thread] = None
        self._stopping = False
        #: set once a stop has waited long enough: the tasks' processes are ended
        self._ending = False
        self._watch: Optional[Watch] = None
        self._watch_wake = threading.Event()
        self._watch_thread: Optional[threading.Thread] = None
        #: seconds between a watch's looks (tests shorten it)
        self.watch_poll_seconds = WATCH_POLL_SECONDS

    # ------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Start the job thread (idempotent)."""
        if self._thread is None or not self._thread.is_alive():
            self._stopping = self._ending = False
            self._thread = threading.Thread(
                target=self._loop, name="analysis-worker", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        """Stop the watch, cancel every job and stop the thread after the running tasks.

        A task longer than *timeout* is abandoned on this process's thread;
        one in a process of its own is ended and its record put back to
        ``queued``.
        """
        self.unwatch()
        self._stopping = True
        with self._lock:
            for job in self._jobs.values():
                if job.state in JOB_ACTIVE:
                    job.cancel_requested = True
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout)
            if self.tasks_at_once > 1 and self._thread.is_alive():
                self._ending = True
                # a data share that hangs must not hold the stop for good
                self._thread.join(2 * END_SECONDS)

    # ------------------------------------------------------------ requests

    def submit(self, spec: JobSpec) -> Job:
        """Queue a job; it runs after the ones before it."""
        with self._lock:
            job = Job(id=f"j{next(self._ids)}", spec=spec)
            self._jobs[job.id] = job
        self._queue.put(job.id)
        return job

    def jobs(self) -> list[Job]:
        """Every job, newest first."""
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def get(self, job_id: str) -> Optional[Job]:
        """One job by id, or ``None``."""
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Optional[Job]:
        """Ask a job to stop: before its next task, or before it starts."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.state in JOB_ACTIVE:
                job.cancel_requested = True
            return job

    def watch(self, spec: WatchSpec) -> Watch:
        """Start watching (replacing any watch); the first look is at once."""
        # the group must load now, so a typo is the caller's error, not a silent watch
        self._loader(spec.group, config_dir=self.config_dir)
        with self._lock:
            self._watch = Watch(spec=spec)
            watch = self._watch
        if self._watch_thread is None or not self._watch_thread.is_alive():
            self._watch_thread = threading.Thread(
                target=self._watch_loop, name="analysis-watch", daemon=True
            )
            self._watch_thread.start()
        self._watch_wake.set()
        return watch

    def unwatch(self) -> Optional[Watch]:
        """Stop watching (its jobs already queued still run); the watch that was."""
        with self._lock:
            watch, self._watch = self._watch, None
        self._watch_wake.set()
        return watch

    def watching(self) -> Optional[Watch]:
        """The current watch, or ``None``."""
        with self._lock:
            return self._watch

    def plan(self, spec: JobSpec) -> Job:
        """What a job would run now, without running it (a job never queued)."""
        job = Job(id="plan", spec=spec)
        self._expand(job)
        return job

    def groups(self) -> list[dict]:
        """The configs tree's loadable groups: ``id`` (``PW/frog_only``), name, members.

        Each file once, by its path under ``groups/`` (unique, unlike the
        stem), validated and resolved as a run would load it; a group that
        would fail is left out with a log line.
        """
        from scan_analysis.config import discover_groups, load_analysis_group

        try:
            index = discover_groups(self.config_dir)
        except (FileNotFoundError, OSError):
            return []
        groups_dir = self.config_dir / "groups"
        out = []
        for path in sorted(set(index.values()), key=str):
            try:
                group = load_analysis_group(path, config_dir=self.config_dir)
            # one bad group must not hide the rest (the portal's catalog rule)
            except (ValueError, KeyError, OSError) as exc:
                logger.info("group %s not loadable: %s", path, exc)
                continue
            out.append(
                {
                    "id": Path(path).relative_to(groups_dir).with_suffix("").as_posix(),
                    "name": group.name,
                    "description": group.description or "",
                    "members": [r.id for r in group.analyzers],
                }
            )
        return out

    # ------------------------------------------------------------ the watch

    def _watch_loop(self) -> None:
        while not self._stopping:
            watch = self.watching()
            if watch is None:
                return
            try:
                self._look(watch)
            except Exception as exc:  # a look's failure is its note (logged)
                logger.exception("watch look failed")
                watch.note = f"{type(exc).__name__}: {exc}"
            self._watch_wake.wait(self.watch_poll_seconds)
            self._watch_wake.clear()

    def _look(self, watch: Watch) -> None:
        """One look: submit the watch's open work, unless a job of it is still pending."""
        watch.last_check = time.time()
        with self._lock:
            pending = any(
                self._jobs[j].state in JOB_ACTIVE for j in watch.jobs if j in self._jobs
            )
        if pending:
            return  # its next look picks up whatever closed meanwhile
        try:
            plan = self.plan(watch.spec.job())
        except FileNotFoundError:
            watch.note = f"waiting for {watch.spec.day.isoformat()}'s scans folder"
            return
        watch.note = None
        if plan.tasks and self.watching() is watch:
            job = self.submit(watch.spec.job())
            watch.jobs.append(job.id)

    # ------------------------------------------------------------ the thread

    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None or self._stopping:
                return
            job = self.get(job_id)
            if job is None:
                continue
            try:
                self._run(job)
            except Exception as exc:  # a job's failure is its record (logged)
                logger.exception("job %s failed", job.id)
                job.error = f"{type(exc).__name__}: {exc}"
                job.state = "failed"
                job.finished = time.time()

    def _expand(self, job: Job) -> list[tuple]:
        """The job's worklist; fills its tasks, open scans and done count."""
        spec = job.spec
        tags = day_scan_tags(
            spec.day, spec.experiment, base_directory=self.base_directory
        )
        if spec.scans is not None:
            wanted = set(spec.scans)
            tags = [t for t in tags if t.number in wanted]
        tags = [t for t in tags if t.number >= spec.from_scan]
        closed = []
        for tag in tags:
            folder = ScanPaths.get_scan_folder_path(
                tag=tag, base_directory=self.base_directory
            )
            if scan_is_settled(folder):
                closed.append(tag)
            else:
                job.open_scans.append(tag.number)
        analyzers = self._loader(spec.group, config_dir=self.config_dir)
        if spec.analyzers is not None:
            ticked = set(spec.analyzers)
            analyzers = [a for a in analyzers if analyzer_task_id(a) in ticked]
        work = build_worklist(
            closed,
            analyzers,
            base_directory=self.base_directory,
            rerun_completed=spec.redo,
            rerun_failed=spec.redo,
        )
        job.tasks = [
            TaskRecord(scan=tag.number, analyzer=analyzer_task_id(a))
            for _, tag, a in work
        ]
        job.already_done = len(closed) * len(analyzers) - len(work)
        return work

    def _run(self, job: Job) -> None:
        if job.cancel_requested:
            job.state = "cancelled"
            job.finished = time.time()
            return
        job.state = "running"
        job.started = time.time()
        work = self._expand(job)
        if self.tasks_at_once > 1:
            self._run_side_by_side(job, work)
        else:
            self._run_in_turn(job, work)
        job.state = "cancelled" if job.cancel_requested else "done"
        job.finished = time.time()

    def _run_in_turn(self, job: Job, work: list[tuple]) -> None:
        """The job's tasks one after another, on this thread."""
        for (priority, tag, analyzer), record in zip(work, job.tasks):
            if job.cancel_requested:
                _cancel_queued(job)
                break
            record.state = "running"
            began = time.monotonic()
            try:
                state = self._runner(
                    priority, tag, analyzer, base_directory=self.base_directory
                )
            # run_task records its own failures; a seam might raise instead
            except Exception as exc:
                logger.exception("task Scan%03d %s raised", tag.number, record.analyzer)
                state, record.error = "failed", f"{type(exc).__name__}: {exc}"
            self._ended(record, tag, state, began)
            release_memory()

    def _run_side_by_side(self, job: Job, work: list[tuple]) -> None:
        """The job's tasks in processes, as many at once as the start rule lets."""
        cap = host_worker_cap()
        waiting = [Task(*item, record, cap) for item, record in zip(work, job.tasks)]
        running: list[Task] = []
        try:
            while waiting or running:
                if job.cancel_requested:
                    _cancel_queued(job)
                    waiting.clear()
                if self._ending:
                    break
                while task := self._admit(job, waiting, running, cap):
                    task.start(self._runner, self.base_directory)
                started = [t.process.sentinel for t in running if t.process.pid]
                wait(started, TASK_POLL_SECONDS)
                for task in running:
                    task.result()  # taken now: a full pipe would keep it alive
                for task in [t for t in running if not t.process.is_alive()]:
                    running.remove(task)
                    self._collect(task)
        finally:  # a stop, or this loop's own failure: no process outlives it
            end_tasks(running)
            for task in running:
                self._collect(task, ended=True)

    def _admit(
        self, job: Job, waiting: list[Task], running: list[Task], cap: int
    ) -> Optional[Task]:
        """The next task to start, now ``running``; none once a cancel has returned."""
        with self._lock:  # the one a cancel takes
            if job.cancel_requested or self._ending:
                return None
            task = next_task(waiting, running, slots=self.tasks_at_once, cap=cap)
            if task is not None:
                waiting.remove(task)
                running.append(task)
                task.record.state = "running"
            return task

    def _collect(self, task: Task, *, ended: bool = False) -> None:
        """An ended process's outcome into its record (``ended``: by a stop)."""
        answer = task.result()
        if answer is None:
            # one that never got a process failed, whatever ended the others
            ended = bool(task.process.pid) and (
                ended or self._ended_with_the_worker(task)
            )
            # the process left its status record unwritten: write it here
            answer = ("cancelled", None) if ended else ("failed", task.death())
            name = task.record.analyzer
            logger.warning(
                "Scan%03d %s: %s", task.tag.number, name, answer[1] or "ended"
            )
            folder = ScanPaths.get_scan_folder_path(
                tag=task.tag, base_directory=self.base_directory
            )
            try:
                stood = settle_task(
                    folder,
                    name,
                    priority=task.priority,
                    owner=claim_owner(task.process.pid),
                    state="queued" if ended else "failed",
                    error=answer[1],
                )
                answer = (stood, None) if stood else answer
            except OSError:
                logger.exception("Scan%03d %s: not recorded", task.tag.number, name)
        state, task.record.error = answer
        self._ended(task.record, task.tag, state, task.began)

    def _ended_with_the_worker(self, task: Task) -> bool:
        """Whether SIGTERM ended the task as part of the worker's own stop."""
        if task.process.exitcode not in (-signal.SIGTERM, 128 + signal.SIGTERM):
            return False
        deadline = time.monotonic() + STOP_NOTICE_SECONDS
        while not self._stopping and time.monotonic() < deadline:
            time.sleep(0.05)
        return self._stopping

    def _ended(
        self, record: TaskRecord, tag: ScanTag, state: Optional[str], began: float
    ) -> None:
        """Close a task's record with how it ended."""
        record.seconds = round(time.monotonic() - began, 1)
        if state == "failed" and record.error is None:
            record.error = self._recorded_error(tag, record.analyzer)
        record.state = state or "skipped"

    def _recorded_error(self, tag: ScanTag, analyzer_id: str) -> Optional[str]:
        """The failed task's error, as its status record holds it."""
        folder = ScanPaths.get_scan_folder_path(
            tag=tag, base_directory=self.base_directory
        )
        for status in read_statuses(folder):
            if status.analyzer_id == analyzer_id:
                return status.error
        return None
