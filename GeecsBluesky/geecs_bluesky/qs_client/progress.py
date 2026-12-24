"""The live-run progress picture every queue client reduces from the streams.

:class:`ProgressStream` consumes the worker's document stream and the
manager's console-output stream on daemon threads and reduces them to one
:class:`RunProgress`: the start document seeds the scan number and the
planned total, row events advance ``shots_done`` (finished shots, never
refires: :class:`_ShotCount`) and the position (the step, its bin and each
scanned motor's readback), the stop document
records the exit, and a failed-move or self-pause console line is the paused
reason.
Clients render that snapshot in their own wire shape.

Best-effort by design.  A zmq socket must never be touched from another
thread (a cross-thread close can abort the process), so the threads live
for the process lifetime and there is no ``stop``; state is guarded by
one lock.  A stream that cannot be set up marks the picture unavailable
with a reason, and the manager poll stays authoritative.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any, Optional

from pydantic import BaseModel, Field

from geecs_bluesky.log_markers import AUTO_PAUSE_LOG_PREFIX

#: Seconds after a pause line during which a row does not prove a resume:
#: the row the plan wrote just before pausing may trail its line.
RESUME_GRACE_S = 3.0

logger = logging.getLogger(__name__)

#: The streams whose events are shots: a run's ``primary`` rows.  Mirrors
#: ``geecs_bluesky.callbacks.ROW_STREAMS``
#: (that package imports the engine); ``tests/test_qs_client_progress.py``
#: pins the two equal.
ROW_STREAMS: tuple[str, ...] = ("primary",)


#: How many of the run's slowest devices :class:`RunProgress` keeps.
SLOWEST_KEPT = 5


class SlowDevice(BaseModel):
    """One required device that the run's shots waited for: the last of them to deliver."""

    device: str
    held: int = Field(description="Rows it was the last required device to deliver")


class AxisPosition(BaseModel):
    """One scanned variable's readback in the latest shot."""

    motor: str = Field(description="The motor's ophyd name, as the start's ``motors``")
    label: str = Field(
        description="Its ``Device Variable`` header (``geecs_scalar_headers``), "
        "else the ophyd name"
    )
    value: Optional[float] = Field(
        default=None, description="Its readback in the latest row; None if unread"
    )


class RunProgress(BaseModel):
    """The latest run as the streams describe it.

    The rate and the devices that held it come from the rows'
    ``fire_stamp``, ``bin_number``, ``gate_hold_s``, ``after_pause``,
    ``interrupted``, ``slowest_device`` and ``slowest_s`` (a strict run's
    shot table; ``None`` / empty for a run without them).  A period is the
    time between two fires of one bin, the gate hold included: the rate is
    the rep rate the run achieved.  None spans a step move, a pause or an
    interrupted row.
    """

    available: bool = False
    detail: str = ""
    run_uid: Optional[str] = None
    scan_number: Optional[int] = None
    scan_folder: Optional[str] = None
    day: Optional[str] = None
    plan_name: Optional[str] = None
    planned_total: Optional[int] = None
    shots_done: int = Field(
        default=0,
        description="Finished shots, the planned total's unit: a strict run's "
        "shots whose last row is in (complete, or out of refires), never a "
        "refire; a run whose rows carry no ``attempt`` counts its rows",
    )
    refires: int = Field(
        default=0,
        description="Rows that fired a shot again (``attempt`` above 1): the "
        "fires beyond the shots, whatever the cause (a required device missed, "
        "or a pause for a fire nothing saw or a device down)",
    )
    state: Optional[str] = None
    exit_status: Optional[str] = None
    paused_reason: Optional[str] = None
    pauses: int = Field(
        default=0,
        description="Times the run paused itself (a pause line, any cause; "
        "never an operator's pause): a pause after a pause still counts",
    )
    updated_at: Optional[float] = None
    current_rate_hz: Optional[float] = Field(
        default=None,
        description=(
            "1 / the latest period: two consecutive fires of one bin, "
            "the gate hold included (the achieved rep rate)"
        ),
    )
    waiting_on: Optional[str] = Field(
        default=None,
        description="The latest shot's last required device to deliver (its "
        "slowest_device; an interrupted row's is skipped)",
    )
    waiting_s: Optional[float] = Field(
        default=None,
        description="Its slowest_s: from the fire put, so up to one trigger "
        "period of waiting for the edge is included",
    )
    worker_s: Optional[float] = Field(
        default=None,
        description="The latest period less its gate hold and the previous row's "
        "wait: the worker's reads, row, collects and any throttle",
    )
    gate_hold_s: Optional[float] = Field(
        default=None,
        description="The latest period's gate hold (its later row's gate_hold_s; "
        "0 when the gate held nothing, None without a gate): the interlock "
        "server's share of the period",
    )
    slowest: list[SlowDevice] = Field(
        default_factory=list,
        description="The devices that delivered last on the most rows, most first",
    )
    num_points: Optional[int] = Field(
        default=None,
        description="The trajectory's positions (start ``num_points``); None for a "
        "run with no ``motors`` (a count's ``num_points`` is its shots)",
    )
    step: Optional[int] = Field(
        default=None,
        description="The position being visited, from 1, in visit order: one more "
        "each time the rows' ``bin_number`` changes; None for a run with no "
        "``motors``",
    )
    bin_number: Optional[int] = Field(
        default=None,
        description="The latest row's bin: its place in the authored order, which a "
        "random or centre-out sweep visits out of order; None for a run with no ``motors``",
    )
    positions: list[AxisPosition] = Field(
        default_factory=list,
        description="Each scanned motor's readback in the latest row, in the "
        "start's ``motors`` order (empty for a motionless run)",
    )


class ProgressStream:
    """Lock-guarded :class:`RunProgress` fed by the document and console streams.

    Feed it from the real streams with :meth:`ensure_started`, or directly
    with :meth:`on_document` / :meth:`on_console_line`.  :meth:`version`
    changes with every update, so a poller can skip unchanged rounds.
    Subclasses extend the two ``on_*`` hooks under the same (reentrant)
    lock.
    """

    def __init__(
        self, clock: Callable[[], float] = time.time, thread_prefix: str = "geecs"
    ) -> None:
        self._lock = threading.RLock()
        self._clock = clock
        self._thread_prefix = thread_prefix
        self._started = False
        self._doc_addr: Optional[str] = None
        self._progress = RunProgress(detail="stream cache not started")
        self._paused_at: Optional[float] = None
        self._rows: set[str] = set()
        self._version = 0
        self._timing = _RowTiming()
        self._where = _RowPosition({})
        self._shots = _ShotCount()

    # ---------------------------------------------------------------- read

    def snapshot(self) -> RunProgress:
        """A copy of the current picture."""
        with self._lock:
            return self._progress.model_copy()

    def version(self) -> int:
        """A counter that changes with every update."""
        with self._lock:
            return self._version

    # ---------------------------------------------------------------- feed

    def mark_available(self, available: bool, detail: str = "") -> None:
        """Record whether the document stream is being consumed."""
        with self._lock:
            self._progress.available = available
            self._progress.detail = detail
            self._version += 1

    def on_document(self, name: str, doc: dict) -> None:
        """Reduce one bluesky document; a malformed one is logged and skipped."""
        with self._lock:
            try:
                self._reduce(name, doc, self._clock())
            except Exception:  # noqa: BLE001 — a bad document must not kill the stream
                logger.debug("progress document ignored", exc_info=True)
            self._version += 1

    def on_console_line(self, text: str, failed_move_prefix: Optional[str]) -> None:
        """Take one console line; a failed-move or self-pause line pauses the picture.

        The plan's own pauses (``AUTO_PAUSE_LOG_PREFIX``, whatever the cause)
        set the state and the reason; an operator's pause writes no line, so
        ``state == "paused"`` here always means the run paused itself.
        """
        with self._lock:
            for prefix in (failed_move_prefix, AUTO_PAUSE_LOG_PREFIX):
                if prefix and prefix in text:
                    reason = text.split(prefix, 1)[1].lstrip(" :-").strip()
                    self._progress.paused_reason = reason or text
                    self._progress.state = "paused"
                    self._progress.pauses += 1
                    self._paused_at = self._clock()
                    break
            self._version += 1

    def _reduce(self, name: str, doc: dict, now: float) -> None:
        if name == "start":
            self._start(doc, now)
        elif name == "descriptor":
            if doc.get("name") in ROW_STREAMS and doc.get("uid"):
                self._rows.add(str(doc["uid"]))
                self._where.describe(doc)
        elif name in ("event", "event_page"):
            if str(doc.get("descriptor")) in self._rows:
                seq = doc.get("seq_num")
                seqs = seq if name == "event_page" else [seq]
                numbers = [_as_int(v) for v in seqs or []]
                counted = [n or 0 for n in numbers]
                data = doc.get("data") or {}
                if counted:
                    self._shots.take(data, max(counted), page=name == "event_page")
                    self._count_rows(now)
                self._timing.take(
                    doc.get("data") or {}, numbers, page=name == "event_page"
                )
                self._timing.write(self._progress)
                self._where.take(doc.get("data") or {}, page=name == "event_page")
                self._where.write(self._progress)
        elif name == "stop":
            self._stop(doc, now)

    def _start(self, doc: dict, now: float) -> None:
        self._rows = set()
        self._paused_at = None
        self._timing = _RowTiming()
        self._where = _RowPosition(doc)
        self._shots = _ShotCount()
        self._progress = RunProgress(
            available=self._progress.available,
            detail=self._progress.detail,
            run_uid=_as_str(doc.get("uid")),
            scan_number=_as_int(doc.get("scan_number")),
            scan_folder=_as_str(doc.get("scan_folder")),
            day=_scan_day(doc.get("scan_tag")),
            plan_name=_as_str(doc.get("plan_name")),
            planned_total=_planned_total(doc),
            # A count's num_points is its shots: positions only when it moves.
            num_points=_as_int(doc.get("num_points")) if doc.get("motors") else None,
            positions=self._where.positions(),
            state="running",
            updated_at=now,
        )

    def _stop(self, doc: dict, now: float) -> None:
        p = self._progress
        run_start = doc.get("run_start")
        if (
            run_start is not None
            and p.run_uid is not None
            and str(run_start) != p.run_uid
        ):
            return  # another run's stop
        status = str(doc.get("exit_status") or "")
        p.exit_status = status
        self._shots.stopped = status == "success"
        self._shots.write(p)
        p.state = "done" if status == "success" else "aborted"
        p.updated_at = now

    def _count_rows(self, now: float) -> None:
        p = self._progress
        self._shots.write(p)
        # A row after the pause proves the operator resumed.  The streams are
        # separate sockets, so the row the plan wrote just before pausing can
        # arrive after the pause line; it lands within moments, while a
        # resume waits for a person, so a row inside the grace resumes nothing.
        if p.state == "paused" and (
            self._paused_at is None or now - self._paused_at >= RESUME_GRACE_S
        ):
            p.state = "running"
            p.paused_reason = None
            self._paused_at = None
        p.updated_at = now

    # ----------------------------------------------------------- real streams

    def ensure_started(self, doc_addr: Optional[str], info_addr: Optional[str]) -> None:
        """Start both consumer threads once (idempotent, never raises).

        The first call's addresses latch for the process lifetime; a later
        call with a different address warns and is ignored.
        """
        with self._lock:
            if self._started:
                if doc_addr and doc_addr != self._doc_addr:
                    logger.warning(
                        "progress stream already consuming %r — new address %r "
                        "ignored (restart the service to re-point streams)",
                        self._doc_addr,
                        doc_addr,
                    )
                return
            self._started = True
            self._doc_addr = doc_addr
            if not doc_addr:
                self._progress.detail = "no document-stream address configured"
                logger.warning(
                    "progress stream not started: no document-stream address "
                    "([qserver] unconfigured?)"
                )
                return
        # On the caller's thread, before any thread starts: bluesky's modules
        # import each other, so two threads first importing it at once (this
        # one, and one importing ophyd_async) deadlock, and the stream is
        # never retried.  What fails here fails again, and is said, in the
        # thread that needs it.
        with contextlib.suppress(Exception):
            importlib.import_module("bluesky.callbacks.zmq")
        logger.info("progress stream consuming document stream %s", doc_addr)
        threading.Thread(
            target=self._run_documents,
            args=(doc_addr,),
            name=f"{self._thread_prefix}-doc-stream",
            daemon=True,
        ).start()
        if info_addr:
            threading.Thread(
                target=self._run_console,
                args=(info_addr,),
                name=f"{self._thread_prefix}-console-stream",
                daemon=True,
            ).start()

    def _run_documents(self, doc_addr: str) -> None:
        try:
            from bluesky.callbacks.zmq import RemoteDispatcher

            dispatcher = RemoteDispatcher(doc_addr)
            dispatcher.subscribe(self.on_document)
            self.mark_available(True, "")
            dispatcher.start()  # blocks for the thread's lifetime
        except Exception as exc:  # noqa: BLE001 — best-effort by design
            logger.warning("document stream at %s unavailable: %s", doc_addr, exc)
            self.mark_available(False, f"document stream unavailable: {exc}")

    def _run_console(self, info_addr: str) -> None:
        try:
            from bluesky_queueserver_api.console_monitor import (
                ConsoleMonitor_ZMQ_Threads,
            )

            from geecs_bluesky.log_markers import FAILED_MOVE_LOG_PREFIX

            monitor = ConsoleMonitor_ZMQ_Threads(
                zmq_info_addr=info_addr,
                zmq_encoding="json",
                poll_timeout=0.5,
                max_msgs=10_000,
                max_lines=1_000,
            )
            monitor.enable()
            while True:
                try:
                    msg = monitor.next_msg(timeout=0.5)
                except Exception:  # noqa: BLE001 — a timeout; poll again
                    continue
                # One message can carry several lines: match per line.
                for raw in str(msg.get("msg", "")).splitlines():
                    line = raw.rstrip()
                    if line:
                        self.on_console_line(line, FAILED_MOVE_LOG_PREFIX)
        except Exception as exc:  # noqa: BLE001 — best-effort by design
            logger.warning("console stream at %s unavailable: %s", info_addr, exc)


def _planned_total(doc: dict) -> Optional[int]:
    """``num_points`` (or ``max_iterations``) × ``shots_per_step`` (default 1)."""
    points = doc.get("num_points") or doc.get("max_iterations")
    if not points:
        return None
    try:
        return int(points) * int(doc.get("shots_per_step") or 1)
    except (TypeError, ValueError):
        return None


def _scan_day(tag: Any) -> Optional[str]:
    """The ISO day from a start document's ``scan_tag``."""
    if not isinstance(tag, dict):
        return None
    try:
        if tag.get("year") and tag.get("month") and tag.get("day"):
            return (
                f"{int(tag['year']):04d}-{int(tag['month']):02d}-{int(tag['day']):02d}"
            )
    except (TypeError, ValueError):
        pass
    return None


class _RowTiming:
    """The run's rate and the devices its shots waited for, from the rows' timing columns.

    Running totals only (a count per device), so a long run costs the same
    per row as a short one.
    """

    def __init__(self) -> None:
        # seq_num, fire, bin, interrupted
        self.prev: tuple[int | None, float, Any, bool] | None = None
        self.period: float | None = None
        self.worker: float | None = None
        self.hold: float | None = None
        self.last_wait: float | None = None
        self.waiting: tuple[str, float] | None = None
        self.held: dict[str, int] = {}

    def take(self, data: dict, seqs: list[int | None], *, page: bool) -> None:
        """One event's ``data`` (or an event page's, columns of lists) and its ``seq_num``."""
        rows = _rows_of(data, page=page)
        for i, row in enumerate(rows):
            self._row(row, seqs[i] if i < len(seqs) else None)

    def _row(self, row: dict, seq: int | None) -> None:
        fired = _finite(row.get("fire_stamp"))
        interrupted = bool(row.get("interrupted"))
        if fired is not None:
            prev = self.prev
            # A period needs the previous fire's row: the feed is
            # best-effort, and a lost row (a pause marker among them) would
            # make the next one span two fires.
            if (
                prev is not None
                and seq is not None
                and prev[0] is not None
                and seq == prev[0] + 1
                and fired > prev[1]
                and row.get("bin_number") == prev[2]
                and not prev[3]
                and not interrupted
                and not row.get("after_pause")
            ):
                # The rate is fire to fire, a gate hold included: the rep
                # rate the run achieved.  The worker's share leaves the hold
                # out (the server's time, not the worker's) and the wait for
                # the previous row's devices; nothing required: all the rest.
                period = fired - prev[1]
                self.period = period
                hold = _finite(row.get("gate_hold_s"))
                self.hold = hold
                self.worker = max(0.0, period - (hold or 0.0) - (self.last_wait or 0.0))
            self.prev = (seq, fired, row.get("bin_number"), interrupted)
        device = row.get("slowest_device")
        delay = _finite(row.get("slowest_s"))
        if interrupted:  # a pause cut the wait: its arrivals say nothing
            self.last_wait = None
            return
        self.last_wait = delay
        if device and delay is not None:
            self.waiting = (str(device), delay)
            self.held[str(device)] = self.held.get(str(device), 0) + 1

    def write(self, progress: RunProgress) -> None:
        """Set the picture's timing fields."""
        progress.current_rate_hz = None if self.period is None else 1.0 / self.period
        progress.worker_s = self.worker
        progress.gate_hold_s = self.hold
        progress.waiting_on, progress.waiting_s = self.waiting or (None, None)
        ranked = sorted(self.held.items(), key=lambda kv: -kv[1])
        progress.slowest = [
            SlowDevice(device=device, held=n) for device, n in ranked[:SLOWEST_KEPT]
        ]


class _ShotCount:
    """Finished shots and refires from the rows' ``attempt`` and ``complete``.

    The planned total counts shots; a strict run writes one row per fire,
    refires included, so counting rows runs past it.  Shots started are the
    rows (the highest ``seq_num``, so a row lost from the best-effort feed is
    healed by the next) less the refire rows seen (``attempt`` above 1); a
    shot is finished once a later row starts the next one or its own row is
    complete.  A shot out of refires shows as finished only when the next
    shot's row arrives: the reducer does not know the plan's refire budget.
    At a ``success`` stop an incomplete last shot counts only when it was
    the last planned one (it ran out of refires): Stop also ends a run in
    ``success``, and the shot it cut is not finished.  Rows without
    ``attempt`` (an older run) are counted one per row.
    """

    def __init__(self) -> None:
        self.refires = 0  # rows with attempt above 1
        self.open = False  # the latest shot's latest row is incomplete
        self.seq = 0  # the highest seq_num: the rows, lost ones included
        self.rows_have_attempt: bool | None = None
        self.stopped = False

    def take(self, data: dict, seq: int, *, page: bool) -> None:
        """One event's ``data`` (or an event page's columns) and its highest ``seq_num``."""
        self.seq = max(self.seq, seq)
        for row in _rows_of(data, page=page):
            attempt = _as_int(row.get("attempt"))
            if attempt is None:
                continue
            self.rows_have_attempt = True
            if attempt > 1:
                self.refires += 1
            self.open = not bool(row.get("complete"))

    def write(self, progress: RunProgress) -> None:
        """Set the picture's ``shots_done`` and ``refires``."""
        if not self.rows_have_attempt:
            progress.shots_done = max(self.seq, progress.shots_done)
            return
        started = max(0, self.seq - self.refires)
        planned = progress.planned_total
        ran_out = self.stopped and planned is not None and started >= planned
        unfinished = 1 if self.open and not ran_out else 0
        progress.shots_done = max(0, started - unfinished)
        progress.refires = self.refires


def _rows_of(data: dict, *, page: bool) -> list[dict]:
    """An event's ``data`` as one row, or an event page's columns as rows."""
    if not page:
        return [data]
    return [dict(zip(data, vals, strict=False)) for vals in zip(*data.values())]


class _RowPosition:
    """Where the run is: the step, its bin and each scanned motor's readback.

    The start's ``motors`` name the scanned devices; the row stream's
    descriptor names each one's column (its hinted field, else the first
    key the device owns).  The step counts the bin changes, so a
    random or centre-out sweep's visits count 1, 2, 3 while their bins jump.
    """

    def __init__(self, start: dict) -> None:
        self.motors = [str(m) for m in start.get("motors") or []]
        headers = start.get("geecs_scalar_headers") or {}
        self.headers: dict[str, str] = (
            {str(k): str(v) for k, v in headers.items()}
            if isinstance(headers, dict)
            else {}
        )
        self.columns: dict[str, str] = {}
        self.values: dict[str, float | None] = {}
        self.step: int | None = None
        self.bin: int | None = None

    def describe(self, descriptor: dict) -> None:
        """Find each motor's column in the row stream's descriptor."""
        keys = descriptor.get("data_keys") or {}
        hints = descriptor.get("hints") or {}
        owned = descriptor.get("object_keys") or {}
        for motor in self.motors:
            fields = (hints.get(motor) or {}).get("fields") or []
            candidates = [*fields, *(owned.get(motor) or [])]
            candidates += [k for k in keys if k == motor or k.startswith(motor + "-")]
            column = next((str(k) for k in candidates if k in keys), None)
            if column is not None:
                self.columns[motor] = column

    def take(self, data: dict, *, page: bool) -> None:
        """One event's ``data`` (or an event page's)."""
        for row in _rows_of(data, page=page):
            number = _as_int(row.get("bin_number"))
            if number is not None and number != self.bin:
                self.bin = number
                self.step = (self.step or 0) + 1
            for motor, column in self.columns.items():
                if column in row:
                    self.values[motor] = _finite(row[column])

    def positions(self) -> list[AxisPosition]:
        """Each motor's latest readback, in the start's order."""
        return [
            AxisPosition(
                motor=motor,
                label=self._label(motor),
                value=self.values.get(motor),
            )
            for motor in self.motors
        ]

    def _label(self, motor: str) -> str:
        """The motor column's header; before the descriptor, its first own header."""
        column = self.columns.get(motor)
        if column in self.headers:
            return self.headers[column]
        for key, header in self.headers.items():
            if key == motor or key.startswith(motor + "-"):
                return header
        return motor

    def write(self, progress: RunProgress) -> None:
        """Set the picture's position fields (none for a run that moves nothing)."""
        if not self.motors:
            return
        progress.step = self.step
        progress.bin_number = self.bin
        progress.positions = self.positions()


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_str(value: Any) -> Optional[str]:
    return str(value) if value else None
