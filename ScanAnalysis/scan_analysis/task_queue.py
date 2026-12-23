"""
Lightweight task queue for scan analysis.

Assumptions:
- Per-scan status files stored under `<scan_folder>/analysis_status/<analyzer_id>.yaml`.
- Worklist sorted by (priority, scan_number).
- Claims are cross-process exclusive since 1.16.0: `run_worklist` passes
  each task through the `try_acquire_claim` gate (an O_EXCL lock file
  beside the status YAML), so concurrent runners — the MCP verb's
  detached workers, a future fleet — never double-run one task; liveness
  stays in the status heartbeat, and a dead holder's lock is broken.

States: queued -> claimed -> done/failed/no_data.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import socket
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import yaml

from geecs_data_utils import ScanPaths, ScanTag
from scan_analysis.base import DataUnavailableWarning
from scan_analysis.config.analysis_group_loader import load_analysis_group
from scan_analysis.config.diagnostic_factory import create_scan_analyzer

logger = logging.getLogger(__name__)

STATUS_DIR_NAME = "analysis_status"
HEARTBEAT_INTERVAL_SECONDS = 30
CLAIM_STALE_AFTER_SECONDS = 180

SFILE_REGEX = re.compile(r"^s(?P<num>\d+)\.txt$", re.IGNORECASE)


def extract_scan_number(filename: str) -> Optional[int]:
    """Return scan number from an s-file name like ``s123.txt``, or None."""
    m = SFILE_REGEX.match(filename)
    return int(m["num"]) if m else None


@dataclass
class TaskStatus:
    """Status record for a single analyzer on a specific scan."""

    analyzer_id: str
    priority: int
    state: str  # queued, claimed, done, failed
    error: Optional[str] = None
    claimed_by: Optional[str] = None
    claimed_at: Optional[str] = None
    last_heartbeat: Optional[str] = None
    display_files: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, object]:
        """Serialize this status to a dict for YAML storage."""
        return {
            "analyzer_id": self.analyzer_id,
            "priority": self.priority,
            "state": self.state,
            "error": self.error,
            "claimed_by": self.claimed_by,
            "claimed_at": self.claimed_at,
            "last_heartbeat": self.last_heartbeat,
            "display_files": self.display_files,
        }

    @staticmethod
    def from_file(path: Path) -> "TaskStatus":
        """Create a TaskStatus from a YAML file on disk."""
        data = yaml.safe_load(path.read_text()) or {}
        return TaskStatus(
            analyzer_id=data.get("analyzer_id", ""),
            priority=int(data.get("priority", 0)),
            state=data.get("state", "queued"),
            error=data.get("error"),
            claimed_by=data.get("claimed_by"),
            claimed_at=data.get("claimed_at"),
            last_heartbeat=data.get("last_heartbeat"),
            display_files=data.get("display_files"),
        )


def _status_dir(scan_folder: Path) -> Path:
    return scan_folder / STATUS_DIR_NAME


def _status_path(scan_folder: Path, analyzer_id: str) -> Path:
    return _status_dir(scan_folder) / f"{analyzer_id}.yaml"


def _require_scan_folder(scan_folder: Path) -> bool:
    """Return True iff ``scan_folder`` is a visible directory.

    The analysis stack is a consumer of scan folders, never a producer. If the
    folder isn't visible we log loudly and bail — *never* auto-create it.
    Silent creation here masks two real failure modes: an upstream timing bug
    where the scanner hasn't written the folder yet, and an SMB/NetApp
    visibility blip that — if we plant an empty directory entry during the
    window — converts a recoverable transient into permanent data loss.
    """
    if not scan_folder.is_dir():
        logger.error(
            "Scan folder %s is not visible; analysis code will not create it. "
            "Skipping write. The next poll cycle will retry if visibility returns.",
            scan_folder,
        )
        return False
    return True


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:  # noqa: BLE001 — unparseable timestamp reads None
        return None


def _is_stale(status: TaskStatus, now: datetime) -> bool:
    if status.state != "claimed":
        return False
    last = _parse_ts(status.last_heartbeat) or _parse_ts(status.claimed_at)
    if last is None:
        return True
    return (now - last).total_seconds() > CLAIM_STALE_AFTER_SECONDS


def claim_is_active(status: TaskStatus, now: Optional[datetime] = None) -> bool:
    """True when *status* is a claimed task whose runner looks alive.

    The public face of the staleness rule (heartbeat/claim age vs
    ``CLAIM_STALE_AFTER_SECONDS``) for external queue clients — e.g. the
    an explicit runner refuses to double-run a task
    another runner is actively working (#686) — so consumers never
    re-derive the timestamp semantics.

    Parameters
    ----------
    status : TaskStatus
        The task status to inspect.
    now : datetime, optional
        Reference time (aware, UTC); defaults to the current time.

    Returns
    -------
    bool
        True for a claimed task with a fresh heartbeat; False for any
        other state, and for a claimed task gone stale (reclaimable).
    """
    return status.state == "claimed" and not _is_stale(
        status, now or datetime.now(timezone.utc)
    )


def analyzer_task_id(analyzer: object) -> str:
    """The status-file id for *analyzer* — THE one derivation.

    Every id-consuming site (init/reset/build/run and external clients
    such as GEECS-MCP) must call this rather than restating the
    fallback chain — mirrored copies of this shape have shipped drift
    before.

    Parameters
    ----------
    analyzer : object
        A ScanAnalyzer-like object (``id``/``device_name`` attributes
        honored, class-name fallback otherwise).

    Returns
    -------
    str
        The id used for ``analysis_status/<id>.yaml``.
    """
    analyzer_id = getattr(analyzer, "id", getattr(analyzer, "device_name", "unknown"))
    return analyzer_id or (
        f"{analyzer.__class__.__name__}_{getattr(analyzer, 'device_name', '')}"
    )


def _claim_lock_path(scan_folder: Path, analyzer_id: str) -> Path:
    return _status_dir(scan_folder) / f"{analyzer_id}.claim"


def _break_stale_lock(lock: Path) -> bool:
    """Break a stale claim lock under a single-breaker sentinel.

    A bare re-stat-then-unlink cannot close the two-breaker race (breaker
    B stats the old stale lock, breaker A unlinks it and creates a fresh
    one, B then unlinks A's *live* lock — both acquire).  So breaking is
    itself exclusive: only the ``O_EXCL`` creator of ``<lock>.breaking``
    may unlink, and it re-checks the lock's age *while holding the
    sentinel* — a lock that became fresh meanwhile is respected.  A
    crashed breaker's sentinel is itself broken by age (the recursion
    grounds here: the sentinel lives milliseconds, so an old one is
    certainly dead, and its breaker only ever removes a *stale* main
    lock).

    Accepted floor (review round 5, do not engineer further): POSIX/SMB
    offer no compare-and-remove primitive over path names, so *any*
    check-then-remove scheme retains a syscall-granularity window in
    which a cleaner acts on a path whose file was just recreated.  Here
    that residue requires a breaker killed inside its milliseconds-wide
    sentinel window, plus 180 s elapsing, plus two independent
    syscall-granularity straddles in cascade — and even then each holder
    re-checks the main lock's age before removing it and final admission
    is the main-lock ``O_EXCL``.  Further rounds of the same pattern
    cannot reach zero; the same class covers the standard unfenced-lease
    hazard (a holder stalling past the heartbeat window can be reclaimed
    and later resume).

    Returns
    -------
    bool
        True when the path is clear for an acquire attempt (the stale
        lock was removed, or was already gone); False when another
        breaker holds the sentinel or the lock turned out to be live.
    """
    sentinel = Path(str(lock) + ".breaking")
    try:
        sentinel_age = time.time() - sentinel.stat().st_mtime
    except OSError:
        pass  # no sentinel — proceed to claim it
    else:
        if sentinel_age <= CLAIM_STALE_AFTER_SECONDS:
            return False  # a live breaker owns this — back off
        # A crashed breaker's leftover.  Removed by ATOMIC RENAME to a
        # unique tombstone, not unlink: a bare check-then-unlink here
        # would repeat the TOCTOU one level up (two cleaners both
        # stat-stale, the slow one unlinking the fast one's *fresh*
        # sentinel — the cascade the round-5 review constructed).  Rename
        # admits exactly one winner; the loser's rename raises and backs
        # off.
        tomb = Path(f"{sentinel}.{os.getpid()}.{time.monotonic_ns()}")
        try:
            sentinel.rename(tomb)
        except OSError:
            return False  # lost the cleanup race — back off
        with contextlib.suppress(OSError):
            tomb.unlink()
    try:
        fd = os.open(str(sentinel), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return False  # lost the sentinel race — back off
    try:
        os.close(fd)
        try:
            lock_age = time.time() - lock.stat().st_mtime
        except OSError:
            return True  # lock already gone — path clear
        if lock_age <= CLAIM_STALE_AFTER_SECONDS:
            return False  # re-acquired while we raced here — respect it
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            return False
        return True
    finally:
        with contextlib.suppress(OSError):
            sentinel.unlink()


def try_acquire_claim(scan_folder: Path, analyzer_id: str, owner: str) -> bool:
    """Atomically acquire the exclusive claim gate for one task.

    The check-then-claim in :func:`run_worklist` used to be a pure race:
    two runners whose worklists both saw ``queued`` would each overwrite
    the status to ``claimed`` and run the same analyzer into the same
    output files (surfaced by the #690 review — the MCP verb spawns
    workers at call time, so near-simultaneous calls hit the window the
    old polling fleet rarely did).  The gate is an ``O_CREAT | O_EXCL``
    lock file at ``analysis_status/<id>.claim`` — exactly the "future
    multi-app can add lock files" extension this module's docstring
    reserved.

    Liveness stays where it always was — the STATUS row's heartbeat: on a
    lock collision the holder counts as alive while
    :func:`claim_is_active` says so, or (covering the instant between
    lock-acquire and the claimed-status write) while the lock file itself
    is younger than ``CLAIM_STALE_AFTER_SECONDS``.  A dead holder's lock
    is broken and the acquire retried once.

    Parameters
    ----------
    scan_folder : Path
        The scan folder (must already exist — never created here).
    analyzer_id : str
        The task id (the status-file stem).
    owner : str
        Identifier written into the lock file (host:pid), for forensics.

    Returns
    -------
    bool
        True when this caller now holds the claim gate; False when a
        live runner holds it (skip the task) or the scan folder is not
        visible.
    """
    if not _require_scan_folder(scan_folder):
        return False
    _status_dir(scan_folder).mkdir(exist_ok=True)
    lock = _claim_lock_path(scan_folder, analyzer_id)
    for attempt in (0, 1):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                f.write(f"{owner} {datetime.now(timezone.utc).isoformat()}\n")
            return True
        except FileExistsError:
            if attempt:
                return False
            status_path = _status_path(scan_folder, analyzer_id)
            if status_path.exists() and claim_is_active(
                TaskStatus.from_file(status_path)
            ):
                return False
            try:
                # No live claim in the status row: alive only if the lock
                # itself is fresh (its holder may not have written the
                # claimed row yet).  mtime vs local clock tolerates the
                # usual cross-machine skew at the 180 s threshold.
                age = time.time() - lock.stat().st_mtime
            except OSError:
                continue  # lock vanished under us — retry the acquire
            if age <= CLAIM_STALE_AFTER_SECONDS:
                return False
            logger.warning(
                "breaking stale claim lock %s (age %.0fs, holder dead)", lock, age
            )
            if not _break_stale_lock(lock):
                return False  # another breaker owns it, or it went live
        except OSError:
            logger.warning("could not create claim lock %s", lock, exc_info=True)
            return False
    return False


def release_claim(scan_folder: Path, analyzer_id: str) -> None:
    """Release the claim gate taken by :func:`try_acquire_claim` (idempotent)."""
    try:
        _claim_lock_path(scan_folder, analyzer_id).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.debug("could not remove claim lock for %s", analyzer_id, exc_info=True)


def claim_owner(pid: Optional[int] = None) -> str:
    """The ``host:pid`` a claim is held under; this process's own by default."""
    return f"{socket.gethostname()}:{os.getpid() if pid is None else pid}"


def settle_task(
    scan_folder: Path,
    analyzer_id: str,
    *,
    priority: int,
    owner: str,
    state: str,
    error: Optional[str] = None,
) -> Optional[str]:
    """Write the record of a task whose process ended without writing it.

    For the runner that started the process and has seen it end. The claim
    *owner* left is released; a task another live runner holds by now is
    left alone. A final state *owner* did write stands, and is returned.
    """
    if not _require_scan_folder(scan_folder):
        return None
    try:
        lock = _claim_lock_path(scan_folder, analyzer_id).read_text()
    except OSError:
        lock = ""
    if not lock.startswith(f"{owner} ") and not try_acquire_claim(
        scan_folder, analyzer_id, claim_owner()
    ):
        return None
    path = _status_path(scan_folder, analyzer_id)
    try:
        if path.exists():
            row = TaskStatus.from_file(path)
            # a final row keeps the name of the runner that wrote it
            if row.claimed_by == owner and row.state in ("done", "no_data", "failed"):
                return row.state
        row = TaskStatus(analyzer_id, priority, state, error=error)
        _write_atomic(path, yaml.safe_dump(row.to_dict()))
    finally:
        release_claim(scan_folder, analyzer_id)
    return None


def _write_atomic(path: Path, content: str) -> None:
    """Write content to path, atomically where the OS supports it.

    On POSIX, uses a temp file + os.replace() so readers always see either the
    old or new file, never a partial write.

    On Windows, writes directly instead: os.replace() requires DELETE permission
    on the destination, which is typically restricted to the file's creator on
    SMB shares. Direct writes only require WRITE permission, which is granted
    more broadly, allowing multiple machines to update the same status file.
    """
    if os.name == "nt":
        path.write_text(content, encoding="utf-8")
        return
    dir_ = path.parent
    fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        os.replace(tmp, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def init_status_for_scan(
    scan_tag: ScanTag,
    analyzers: Iterable,
    *,
    base_directory: Optional[Path] = None,
) -> None:
    """
    Create queued status files for all analyzers in a scan folder if missing.

    Idempotent for existing status files.
    """
    scan_folder = ScanPaths.get_scan_folder_path(
        tag=scan_tag, base_directory=base_directory
    )
    if not _require_scan_folder(scan_folder):
        return
    status_dir = _status_dir(scan_folder)
    status_dir.mkdir(exist_ok=True)

    for analyzer in analyzers:
        analyzer_id = analyzer_task_id(analyzer)
        path = _status_path(scan_folder, analyzer_id)
        if path.exists():
            continue
        ts = TaskStatus(
            analyzer_id=analyzer_id,
            priority=getattr(analyzer, "priority", 100),
            state="queued",
        )
        _write_atomic(path, yaml.safe_dump(ts.to_dict()))


def read_statuses(scan_folder: Path) -> List[TaskStatus]:
    """Read all status files in a scan folder."""
    status_dir = _status_dir(scan_folder)
    if not status_dir.exists():
        return []
    statuses: List[TaskStatus] = []
    for f in status_dir.glob("*.yaml"):
        try:
            statuses.append(TaskStatus.from_file(f))
        except Exception as exc:  # pragma: no cover - log and skip  # noqa: BLE001 — per-file isolation
            logger.warning("Failed to read status %s: %s", f, exc)
    return statuses


def read_day_statuses(
    date_tag: ScanTag,
    *,
    base_directory: Optional[Path] = None,
) -> Dict[int, Dict[str, "TaskStatus"]]:
    """Return all task statuses for every scan discovered on a given day.

    Scans are discovered by looking for s-files under the day's ``analysis/``
    folder.

    Parameters
    ----------
    date_tag : ScanTag
        Identifies the experiment and date to inspect.  The ``number`` field
        is ignored — all scans for the day are returned.
    base_directory : Path, optional
        Root data directory; ``None`` defers to the configured default.

    Returns
    -------
    dict[int, dict[str, TaskStatus]]
        ``{scan_number: {analyzer_id: TaskStatus}}`` sorted by scan number.
    """
    scan_map: Dict[int, Dict[str, TaskStatus]] = {}

    try:
        daily_scans = ScanPaths.get_daily_scan_folder(
            tag=date_tag, base_directory=base_directory
        )
        scan_root = daily_scans.parent / "analysis"
    except Exception as exc:  # noqa: BLE001 — unresolvable root reads empty
        logger.warning("read_day_statuses: could not resolve scan root: %s", exc)
        return scan_map

    if not scan_root.exists():
        return scan_map

    for f in scan_root.iterdir():
        if not f.is_file():
            continue
        num = extract_scan_number(f.name)
        if num is None:
            continue

        tag = ScanTag(
            year=date_tag.year,
            month=date_tag.month,
            day=date_tag.day,
            number=num,
            experiment=date_tag.experiment,
        )
        try:
            scan_folder = ScanPaths.get_scan_folder_path(
                tag=tag, base_directory=base_directory
            )
            statuses = read_statuses(scan_folder)
        except Exception as exc:  # noqa: BLE001 — per-file isolation
            logger.warning(
                "read_day_statuses: could not read statuses for scan %d: %s", num, exc
            )
            statuses = []

        scan_map[num] = {s.analyzer_id: s for s in statuses}

    return dict(sorted(scan_map.items()))


def update_status(
    scan_folder: Path,
    analyzer_id: str,
    *,
    priority: Optional[int] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    claimed_by: Optional[str] = None,
    claimed_at: Optional[str] = None,
    last_heartbeat: Optional[str] = None,
    display_files: Optional[List[str]] = None,
) -> None:
    """Update status file for a given analyzer in a scan folder."""
    if not _require_scan_folder(scan_folder):
        return
    status_dir = _status_dir(scan_folder)
    status_dir.mkdir(exist_ok=True)
    path = _status_path(scan_folder, analyzer_id)
    if path.exists():
        current = TaskStatus.from_file(path)
    else:
        current = TaskStatus(
            analyzer_id=analyzer_id,
            priority=priority or 0,
            state=state or "queued",
        )

    current.priority = priority if priority is not None else current.priority
    current.state = state if state is not None else current.state
    current.error = error if error is not None else current.error
    current.claimed_by = claimed_by if claimed_by is not None else current.claimed_by
    current.claimed_at = claimed_at if claimed_at is not None else current.claimed_at
    current.last_heartbeat = (
        last_heartbeat if last_heartbeat is not None else current.last_heartbeat
    )
    current.display_files = (
        display_files if display_files is not None else current.display_files
    )

    _write_atomic(path, yaml.safe_dump(current.to_dict()))


def reset_status_for_scan(
    scan_tag: ScanTag,
    analyzers: Iterable,
    *,
    base_directory: Optional[Path] = None,
    states_to_reset: tuple[str, ...] = ("done", "failed", "claimed"),
    rerun_only_ids: Optional[Iterable[str]] = None,
    rerun_skip_ids: Optional[Iterable[str]] = None,
) -> None:
    """
    Reset status files to queued for a scan, useful before re-running analyses.

    Parameters
    ----------
    scan_tag : ScanTag
        Target scan to reset.
    analyzers : Iterable
        Analyzer objects to consider (used to derive ids).
    base_directory : Path, optional
        Root directory override.
    states_to_reset : tuple[str, ...]
        Only statuses in this set will be reset to queued.
    rerun_only_ids : Iterable[str], optional
        If provided, only analyzer ids in this set are reset.
    rerun_skip_ids : Iterable[str], optional
        Analyzer ids to skip when resetting.
    """
    only_ids = set(rerun_only_ids) if rerun_only_ids is not None else None
    skip_ids = set(rerun_skip_ids) if rerun_skip_ids is not None else set()
    scan_folder = ScanPaths.get_scan_folder_path(
        tag=scan_tag, base_directory=base_directory
    )
    statuses = {s.analyzer_id: s for s in read_statuses(scan_folder)}
    for analyzer in analyzers:
        analyzer_id = analyzer_task_id(analyzer)
        if analyzer_id in skip_ids:
            continue
        if only_ids is not None and analyzer_id not in only_ids:
            continue
        st = statuses.get(analyzer_id)
        if st and st.state in states_to_reset:
            # When a task is claimed, only reset it if its heartbeat is stale.
            if st.state == "claimed":
                now = datetime.now(timezone.utc)
                if not _is_stale(st, now):
                    # Live claimed task – do not reset to queued.
                    continue
            # A fresh queued record, written directly: update_status treats
            # None as "keep current", so routing the reset through it left
            # the stale error/claimed_by/heartbeat fields on the re-queued
            # row (and the old error then survived onto the rerun's done
            # row).  Only the priority carries over.
            fresh = TaskStatus(
                analyzer_id=analyzer_id, priority=st.priority, state="queued"
            )
            _write_atomic(
                _status_path(scan_folder, analyzer_id),
                yaml.safe_dump(fresh.to_dict()),
            )


def build_worklist(
    scan_tags: Iterable[ScanTag],
    analyzers: Iterable,
    *,
    base_directory: Optional[Path] = None,
    rerun_completed: bool = False,
    rerun_failed: bool = False,
    rerun_only_ids: Optional[Iterable[str]] = None,
    rerun_skip_ids: Optional[Iterable[str]] = None,
) -> List[tuple[int, ScanTag, object]]:
    """
    Build a list of (priority, scan_tag, analyzer) for tasks with state=queued.

    Sorted by (priority, scan number).
    """
    only_ids = set(rerun_only_ids) if rerun_only_ids is not None else None
    skip_ids = set(rerun_skip_ids) if rerun_skip_ids is not None else set()
    work: List[tuple[int, ScanTag, object]] = []
    now = datetime.now(timezone.utc)
    for tag in scan_tags:
        scan_folder = ScanPaths.get_scan_folder_path(
            tag=tag, base_directory=base_directory
        )
        statuses = {s.analyzer_id: s for s in read_statuses(scan_folder)}
        for analyzer in analyzers:
            analyzer_id = analyzer_task_id(analyzer)
            st = statuses.get(analyzer_id)
            include = st is None or st.state == "queued"
            eligible_for_rerun = analyzer_id not in skip_ids and (
                only_ids is None or analyzer_id in only_ids
            )
            # no_data is a finished task too: often a typo in the job, which
            # a redo after the fix must reach
            finished = ("done", "no_data")
            if st and st.state in finished and rerun_completed and eligible_for_rerun:
                include = True
            if st and st.state == "failed" and rerun_failed and eligible_for_rerun:
                include = True
            if st and st.state == "claimed" and eligible_for_rerun:
                include = _is_stale(st, now)
            if include:
                priority = getattr(analyzer, "priority", 100)
                work.append((priority, tag, analyzer))
    return sorted(work, key=lambda item: (item[0], item[1].number))


def run_worklist(
    worklist: List[tuple[int, ScanTag, object]],
    *,
    base_directory: Optional[Path] = None,
    dry_run: bool = False,
) -> None:
    """
    Run analyzers on the given worklist with atomic task claims.

    Updates status files to claimed/done/failed.
    If dry_run=True, skip analyzer execution but update status as done.

    Parameters
    ----------
    worklist : list of (priority, ScanTag, analyzer)
        Tasks to execute, already sorted by priority.
    base_directory : Path, optional
        Root for scan data; defaults to configured base path.
    dry_run : bool
        If True, skip analysis execution but still update status to done.
    """
    for priority, tag, analyzer in worklist:
        run_task(
            priority, tag, analyzer, base_directory=base_directory, dry_run=dry_run
        )


def run_task(
    priority: int,
    tag: ScanTag,
    analyzer: object,
    *,
    base_directory: Optional[Path] = None,
    dry_run: bool = False,
) -> Optional[str]:
    """Run one worklist task under its atomic claim; return its final state.

    The body of :func:`run_worklist`'s loop, callable one task at a time
    (the analysis worker checks for a cancel between tasks).  Returns
    ``"done"``, ``"no_data"`` or ``"failed"``, or ``None`` when another
    live runner holds the claim (the task was skipped).
    """
    scan_folder = ScanPaths.get_scan_folder_path(tag=tag, base_directory=base_directory)
    analyzer_id = analyzer_task_id(analyzer)

    owner = claim_owner()
    final = "failed"
    # The atomic claim gate: exactly one runner passes per task (a
    # loser here means another live runner owns it — skip, never
    # double-run the same analyzer into the same output files).
    if not try_acquire_claim(scan_folder, analyzer_id, owner):
        logger.info(
            "run_worklist: %s on scan %s is claimed by a live runner "
            "(or the folder is not visible); skipping",
            analyzer_id,
            tag,
        )
        return None
    logger.info(
        "run_worklist: claiming scan=%s analyzer=%s priority=%s dry_run=%s",
        tag,
        analyzer_id,
        priority,
        dry_run,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    update_status(
        scan_folder,
        analyzer_id,
        priority=priority,
        state="claimed",
        claimed_by=owner,
        claimed_at=now_iso,
        last_heartbeat=now_iso,
    )
    stop_event = threading.Event()
    hb_thread = threading.Thread(
        target=_heartbeat_updater,
        args=(scan_folder, analyzer_id, priority, stop_event),
        daemon=True,
    )
    hb_thread.start()
    try:
        display_files: Optional[List[str]] = None
        if not dry_run:
            if base_directory is not None:
                # the analyzer reads the scan this status record is for
                analyzer.base_directory = Path(base_directory)
            raw = analyzer.run_analysis(tag)
            if raw:
                display_files = [str(p) for p in raw]
        # Stop heartbeat before writing final status to prevent a race where
        # the heartbeat thread overwrites state="done" back to state="claimed".
        stop_event.set()
        hb_thread.join(timeout=HEARTBEAT_INTERVAL_SECONDS)
        update_status(
            scan_folder,
            analyzer_id,
            priority=priority,
            state="done",
            error=None,
            claimed_by=None,
            claimed_at=None,
            last_heartbeat=None,
            display_files=display_files,
        )
        logger.info(
            "run_worklist: completed scan=%s analyzer=%s priority=%s display_files=%s",
            tag,
            analyzer_id,
            priority,
            display_files,
        )
        final = "done"
    except DataUnavailableWarning:
        # Device did not record data for this scan — expected, not an error.
        stop_event.set()
        hb_thread.join(timeout=HEARTBEAT_INTERVAL_SECONDS)
        update_status(
            scan_folder,
            analyzer_id,
            priority=priority,
            state="no_data",
            error=None,
            claimed_by=None,
            claimed_at=None,
            last_heartbeat=None,
        )
        logger.info("run_worklist: no_data scan=%s analyzer=%s", tag, analyzer_id)
        final = "no_data"
    except Exception as exc:  # pragma: no cover - log failure and continue
        logger.exception("Analyzer %s failed on %s: %s", analyzer_id, tag, exc)
        stop_event.set()
        hb_thread.join(timeout=HEARTBEAT_INTERVAL_SECONDS)
        update_status(
            scan_folder,
            analyzer_id,
            priority=priority,
            state="failed",
            error=str(exc),
            claimed_by=None,
            claimed_at=None,
            last_heartbeat=None,
        )
    finally:
        stop_event.set()  # idempotent safety net
        hb_thread.join(timeout=HEARTBEAT_INTERVAL_SECONDS)  # safe to join twice
        release_claim(scan_folder, analyzer_id)
        analyzer.cleanup()
    return final


def load_analyzers_from_config(
    group_name: str, *, config_dir: Optional[Path] = None
) -> List[object]:
    """Load and instantiate analyzers for an analysis group, sorted by priority.

    Parameters
    ----------
    group_name : str
        Group name from ``scan_analysis_configs/groups/<namespace>/``.
        Either the stem (``"baseline"``) or path-like form
        (``"HTU/baseline"``) when the stem is ambiguous across
        namespaces.
    config_dir : Path, optional
        Root of the scan-analysis configs tree. Falls back to the
        ``scan_analysis_config`` manager's resolved base directory.

    Returns
    -------
    list
        Runnable :class:`ScanAnalyzer` instances in execution order.
    """
    group = load_analysis_group(group_name, config_dir=config_dir)
    analyzers = []
    for r in group.analyzers:
        if getattr(r.diagnostic, "destructive", False):
            # A job that deletes data files never runs from a group: the
            # queue runs unasked, and a destructive job runs only where
            # someone confirmed it (the portal's typed scan number, or the
            # shell). Skipped with a reason, never silently.
            logger.warning(
                "group %s: skipping %s — %r is a destructive job and runs only "
                "on an explicit, confirmed request (the portal or the shell), "
                "never from the queue",
                group_name,
                r.id,
                getattr(r.diagnostic, "kind", r.id),
            )
            continue
        analyzers.append(
            create_scan_analyzer(r.diagnostic, id=r.id, priority=r.priority)
        )
    return analyzers


def _heartbeat_updater(
    scan_folder: Path,
    analyzer_id: str,
    priority: int,
    stop_event: threading.Event,
) -> None:
    while not stop_event.wait(HEARTBEAT_INTERVAL_SECONDS):
        hb = datetime.now(timezone.utc).isoformat()
        update_status(
            scan_folder,
            analyzer_id,
            priority=priority,
            state="claimed",
            last_heartbeat=hb,
        )
