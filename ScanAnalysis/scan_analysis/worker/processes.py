"""One worklist task in a process of its own, and which task may start next.

Every task gets a fresh process, which ends with it: a figure is drawn by
one thread of that process, its memory goes back to the operating system
whole, and one killed for its memory takes no other task with it. The
analyzer travels pickled, as the job loaded it, so a recipe edited mid-job
changes nothing until the next one.

:func:`next_task` is the whole start rule: a priority starts only once every
scan's tasks of the lower numbers have ended, as when they run in turn, so a
recipe that reads another scan's output goes in a later priority than the one
that writes it (tasks of equal priority have no order across scans); one
scan's tasks never overlap and keep their worklist order; one task at a time
uses a service; and the cores the running tasks claim sum to no more than the
host's cap.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from geecs_analysis.engine.stream import START_METHOD, one_compute_thread
from geecs_data_utils import ScanTag

from scan_analysis.core_workers import MIN_UNITS_FOR_POOL, effective_workers

if TYPE_CHECKING:
    from scan_analysis.worker.jobs import TaskRecord

logger = logging.getLogger(__name__)

__all__ = ["END_SECONDS", "Task", "end_tasks", "next_task"]

#: How long an ended task's process may take to unwind (stop its pool and any
#: vendor program, release its claim) before it is killed. With
#: ``geecs_analysis_worker.app.STOP_SECONDS`` it stays under the unit's
#: ``TimeoutStopSec``.
END_SECONDS = 5.0

#: The most characters of an error a task's process sends back.
ERROR_CHARACTERS = 2000


@dataclass(eq=False)
class Task:
    """One (scan, analyzer) task: what it claims and, once started, its process."""

    priority: int
    tag: ScanTag
    analyzer: object
    record: "TaskRecord"
    #: the host's worker cap, which bounds the claim
    cap: int

    @property
    def claim(self) -> int:
        """The cores it holds while it runs: its recipe's request under the cap.

        A scan too small for a pool is not known before it is read, so its
        task claims the request all the same.
        """
        requested = getattr(self.analyzer, "workers_requested", 1)
        return effective_workers(requested, MIN_UNITS_FOR_POOL, cap=self.cap)

    @property
    def service(self) -> Optional[str]:
        """The external program its measure runs, or ``None``."""
        return getattr(self.analyzer, "service", None)

    def start(self, runner: Callable, base_directory: Optional[Path]) -> None:
        """Start the task's process; one that cannot start has died (:meth:`death`)."""
        context = multiprocessing.get_context(START_METHOD)
        name = f"Scan{self.tag.number:03d} {self.record.analyzer}"
        self.process = context.Process(name=name)  # replaced by one that can start
        self._answer = answer = None
        self.began = time.monotonic()
        self._refused: Optional[str] = None
        self._sent: Optional[tuple] = None
        try:
            self._answer, answer = context.Pipe(duplex=False)
            args = (answer, runner, self.priority, self.tag, self.analyzer)
            args += (base_directory, self.claim, logger.getEffectiveLevel())
            self.process = context.Process(target=_task_main, args=args, name=name)
            # a claim of one is one core: no compute library takes them all
            with one_compute_thread():
                self.process.start()
        except Exception as exc:  # unpicklable, or out of processes or handles
            logger.exception("%s: no process", self.process.name)
            self._refused = f"the task's process did not start: {exc}"
        finally:
            if answer is not None:
                answer.close()

    def result(self) -> Optional[tuple[Optional[str], Optional[str]]]:
        """The ``(state, error)`` the process sent; ``None`` if it has sent none."""
        with contextlib.suppress(EOFError, OSError):
            if self._answer and self._sent is None and self._answer.poll():
                self._sent = self._answer.recv()
        return self._sent

    def death(self) -> str:
        """Why a process that gave no result ended."""
        code = self.process.exitcode
        if self._refused or code >= 0:
            return self._refused or f"the task's process exited ({code}) with no result"
        name = signal.Signals(-code).name
        hint = " (out of memory?)" if name == "SIGKILL" else ""
        return f"the task's process was killed by {name}{hint}"


def next_task(
    waiting: Sequence[Task], running: Sequence[Task], *, slots: int, cap: int
) -> Optional[Task]:
    """The first waiting task that may start beside the running ones, or ``None``.

    *waiting* is in worklist order, lowest priority number first. A task
    behind its own scan's, or behind a service in use, is passed over
    with the rest of its scan. One that only lacks cores is not: nothing
    after it starts first, so a task claiming the whole cap gets its turn.
    """
    if len(running) >= slots:
        return None
    scans = {task.tag.number for task in running}
    services = {task.service for task in running} - {None}
    priority = min((task.priority for task in (*running, *waiting)), default=0)
    for task in waiting:
        if task.priority > priority:
            return None
        if task.tag.number in scans:
            continue
        if task.service in services:
            scans.add(task.tag.number)
            continue
        if sum(r.claim for r in running) + task.claim > cap:
            return None
        return task
    return None


def end_tasks(tasks: Sequence[Task]) -> None:
    """End every task's process: asked first, then killed with all it started."""
    tasks = [task for task in tasks if task.process.pid]  # one may never have started
    for task in tasks:
        task.process.terminate()
    deadline = time.monotonic() + END_SECONDS
    for task in tasks:
        task.process.join(max(0.0, deadline - time.monotonic()))
    for task in tasks:
        if task.process.is_alive():
            # listed first: once the parent is gone they are nobody's children
            started = _descendants(task.process.pid)
            task.process.kill()
            for pid in started:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
        task.process.join()


def _descendants(pid: int) -> list[int]:
    """Every process started under *pid*, a session of its own included (POSIX)."""
    try:
        listing = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True
        ).stdout
    except OSError:  # no ps (Windows): the task's process alone
        return []
    pairs = [tuple(map(int, line.split())) for line in listing.splitlines()]
    found = [pid]
    for parent in found:
        found.extend(child for child, of in pairs if of == parent)
    return found[1:]


# ------------------------------------------------------- in the task's process


def _task_main(
    answer,
    runner: Callable,
    priority: int,
    tag: ScanTag,
    analyzer: object,
    base_directory: Optional[Path],
    claim: int,
    level: int,
) -> None:
    """Run the one task and send its ``(state, error)``."""
    # Ctrl-C reaches the whole terminal group; the worker decides what ends.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Unwound, not cut: the pool, a vendor program and the claim are let go.
    signal.signal(signal.SIGTERM, _exit_on_signal)
    import matplotlib

    matplotlib.use("Agg")
    label = multiprocessing.current_process().name.replace("%", "%%")
    logging.basicConfig(
        level=level,
        format=f"%(asctime)s %(levelname)s %(name)s: [{label}] %(message)s",
    )
    analyzer.worker_cap = claim
    try:
        answered = runner(priority, tag, analyzer, base_directory=base_directory), None
    # run_task records its own failures; one it could not is the answer
    except Exception as exc:
        logger.exception("the task raised")
        error = f"{type(exc).__name__}: {exc}"
        if len(error) > ERROR_CHARACTERS:
            error = f"{error[:ERROR_CHARACTERS]}... (cut; all of it is in the log)"
        answered = "failed", error
    answer.send(answered)


def _exit_on_signal(signum: int, _frame) -> None:
    raise SystemExit(128 + signum)
