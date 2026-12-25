"""What happened in a scan, from what its folder recorded: how it ended, how fast it ran, what it waited for.

``geecs-scan-report`` prints it for one scan, or a line per scan of a day.
It reads ``ScanInfoScanNNN.ini``, ``scan.log`` and the shot table
(``ScanDataScanNNN-primary.parquet``: one row per fire, with the device
that delivered last; ``GeecsBluesky/EVENT_SCHEMA.md``), so it needs no
hardware and no service. It reads only, and each part that a folder lacks
is left out and named in ``ScanReport.not_read``.

It says what was recorded, never why: why is the ``/scan-issue`` skill's.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field

from geecs_data_utils.data.sfile import (
    run_closed_evidence,
    stream_table_parquet_path_for,
)
from geecs_data_utils.scan_info import (
    ScanInfoRecord,
    classify_end_info,
    end_info_reason,
    parse_scan_folder_name,
    read_scan_info_file,
    scan_folder_name,
)
from geecs_data_utils.scan_log_loader import LogEntry, Severity, load_scan_log

#: A hold for the shot gate shorter than this is no reason for a gap.
HOLD_S = 0.2

#: An ordinary gap this many times the usual one waited for a later trigger.
LATE = 1.5

#: Numbers standing alone, and object addresses: they differ between two
#: lines about one thing. A digit inside a name stays, for ``UC_Amp2`` and
#: ``UC_Amp4`` are two devices.
_VARIES = re.compile(r"\b0x[0-9a-fA-F]+\b|(?<![\w.:-])[-+]?\d+(?:\.\d+)?(?![\w:])")


class LogGroup(BaseModel):
    """Log lines that say the same thing, numbers aside."""

    level: Severity
    logger_name: str
    count: int
    first: datetime
    last: datetime
    message: str = Field(
        description="The first one, as written; a check's without the device"
    )
    files_of: list[str] = Field([], description="The devices whose files a check says this of")  # fmt: skip
    error: Optional[str] = Field(None, description="The last line of its traceback")


class Wait(BaseModel):
    """The time between fires that one cause accounts for."""

    cause: str
    gaps: int
    total_s: float
    median_s: float
    longest_s: float


class Slowest(BaseModel):
    """A device that was the last to deliver."""

    device: str
    shots: int
    median_s: float = Field(description="From the fire until its record was seen")
    longest_s: float


class ScanReport(BaseModel):
    """What one scan's folder recorded."""

    scan: str
    folder: Path
    purpose: Optional[str] = None
    plan: Optional[str] = None
    parameter: Optional[str] = None
    trigger_profile: Optional[str] = None
    started: Optional[datetime] = None
    ended: Optional[datetime] = None
    outcome: str = "unknown"
    reason: Optional[str] = None
    stopped: bool = Field(False, description="Stopped from a pause: the scanner records that as a success")  # fmt: skip
    planned_shots: Optional[int] = Field(None, description="Of a count alone: a sweep's ScanInfo keeps only its first variable's first step")  # fmt: skip
    positions: Optional[int] = Field(None, description="The positions, or an optimizer's bins, with a fire")  # fmt: skip
    complete_shots: Optional[int] = None
    fires: Optional[int] = None
    pauses: int = 0
    pause_reasons: list[str] = []
    before_first_fire_s: Optional[float] = None
    after_last_fire_s: Optional[float] = None
    median_gap_s: Optional[float] = None
    waits: list[Wait] = []
    slowest: list[Slowest] = []
    missing: dict[str, int] = Field({}, description="Fires each required device gave no record for")  # fmt: skip
    log: list[LogGroup] = Field([], description="Warnings and errors, in order")
    not_read: list[str] = []


def group_log(entries: Iterable[LogEntry], level: Severity = Severity.WARNING) -> list[LogGroup]:  # fmt: skip
    """The entries of *level* and above, those that say the same thing as one, in the order they began."""
    groups: dict[tuple[str, str, str, str], LogGroup] = {}
    for e in entries:
        if e.level.level_no < level.level_no:
            continue
        said, device = _VARIES.sub("#", e.message), None
        if e.logger_name.endswith(" check") and (m := re.match(r"(\S+): (.*)", e.message)):  # fmt: skip
            # one line for each device's file: the same counts are one group, others are not
            device, said = m.group(1), re.sub(r" in \S+\.h5", "", m.group(2))
        error = e.traceback.strip().splitlines()[-1].strip() if (e.traceback or "").strip() else None  # fmt: skip
        # one message with two causes is two groups
        key = (e.level.value, e.logger_name, said, _VARIES.sub("#", error or ""))
        if (group := groups.get(key)) is not None:
            group.files_of += [device] if device else []
            group.count += 1
            group.last = e.timestamp
            continue
        groups[key] = LogGroup(level=e.level, logger_name=e.logger_name, count=1, first=e.timestamp, last=e.timestamp, message=said if device else e.message, files_of=[device] if device else [], error=error)  # fmt: skip
    return list(groups.values())


ORDINARY = "an ordinary shot"


def _cause(before: pd.Series, row: pd.Series) -> str:
    """Why the fire *row* came as long after the fire *before* as it did."""
    if row.get("after_pause"):
        return "a pause"
    if (row.get("gate_hold_s") or 0) > HOLD_S:
        return "the shot gate's hold"
    if not before["complete"]:
        return f"no record from {before['missing'] or 'a required device'}"
    if row.get("bin_number") != before.get("bin_number"):
        return "a step to the next position"
    return ORDINARY


def _waits(rows: pd.DataFrame) -> list[Wait]:
    """The time between fires by cause, the most first."""
    gaps = [float(g) for g in rows["fire_stamp"].diff()[1:]]
    causes = [_cause(rows.loc[k - 1], rows.loc[k]) for k in range(1, len(rows))]
    usual = pd.Series([g for g, c in zip(gaps, causes, strict=True) if c == ORDINARY], dtype=float).median()  # fmt: skip
    by_cause: dict[str, list[float]] = {}
    for k, (gap, cause) in enumerate(zip(gaps, causes, strict=True)):
        if cause == ORDINARY and gap > LATE * usual:
            cause = f"a later trigger than usual, after {rows.loc[k].get('slowest_device') or 'some device'} was last"  # fmt: skip
        by_cause.setdefault(cause, []).append(gap)
    found = [Wait(cause=c, gaps=len(g), total_s=sum(g), median_s=pd.Series(g).median(), longest_s=max(g)) for c, g in by_cause.items()]  # fmt: skip
    return sorted(found, key=lambda w: -w.total_s)


def _slowest(rows: pd.DataFrame) -> list[Slowest]:
    """The devices that were last to deliver a complete shot, the most frequent first."""
    whole = rows[rows["complete"].astype(bool) & (rows["slowest_device"] != "")]
    if "interrupted" in whole:  # a pause cut the wait: its times mean nothing
        whole = whole[~whole["interrupted"].astype(bool)]
    by_device = whole.groupby("slowest_device")["slowest_s"]
    found = [Slowest(device=str(name), shots=len(s), median_s=s.median(), longest_s=s.max()) for name, s in by_device]  # fmt: skip
    return sorted(found, key=lambda s: -s.shots)


def _shots(report: ScanReport, table: pd.DataFrame) -> None:
    """Fill in what the shot table says."""
    rows = table.sort_values("shot_index").reset_index(drop=True)
    rows["missing"] = rows["missing"].fillna("")
    report.fires, report.complete_shots = len(rows), int(rows["complete"].sum())
    report.missing = dict(Counter(n for m in rows["missing"] for n in m.split(",") if n).most_common())  # fmt: skip
    if report.planned_shots is None and "bin_number" in rows:
        report.positions = int(rows["bin_number"].nunique())
    if "slowest_device" in rows:
        report.slowest = _slowest(rows)
    if "fire_stamp" not in rows:  # a fly run: the timer's ticks, not fires
        return
    report.waits = _waits(rows)
    if len(rows) > 1:
        report.median_gap_s = float(rows["fire_stamp"].diff().median())
    if len(rows) and report.started and report.ended:
        first, last = (datetime.fromtimestamp(rows["fire_stamp"].iloc[i]) for i in (0, -1))  # fmt: skip
        # two clocks' time zones may differ when the folder is read elsewhere
        if report.started <= first and last <= report.ended:
            report.before_first_fire_s = (first - report.started).total_seconds()
            report.after_last_fire_s = (report.ended - last).total_seconds()


def _log(report: ScanReport, entries: list[LogEntry]) -> None:
    """Fill in what ``scan.log`` says."""
    if not entries:
        report.not_read.append("scan.log has no line that can be read")
        return
    report.started, report.log = entries[0].timestamp, group_log(entries)
    states = []
    for e in entries:
        if e.logger_name == "geecs_bluesky.callbacks.scan_log" and e.message.startswith("scan log: "):  # fmt: skip
            report.ended = e.timestamp
        elif e.message.startswith("pausing the run: "):
            report.pause_reasons.append(e.message.removeprefix("pausing the run: "))
        elif m := re.search(r"-> '(\w+)'$", e.message):
            states.append(m.group(1))
    report.pauses = states.count("paused")
    report.stopped = "stopping" in states


def scan_report(folder: Path | str) -> ScanReport:
    """Read *folder* (a ``scans/ScanNNN``).

    Raises
    ------
    FileNotFoundError
        When there is no such folder.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no scan folder {folder}")
    number = parse_scan_folder_name(folder.name)
    name = folder.name if number is None else scan_folder_name(number)
    report = ScanReport(scan=name, folder=folder)

    ini = folder / f"ScanInfo{folder.name}.ini"
    if ini.is_file():
        info = ScanInfoRecord.from_ini(read_scan_info_file(ini))
        report.purpose, report.plan, report.parameter = info.purpose, info.plan, info.parameter  # fmt: skip
        report.trigger_profile = info.trigger_profile
        report.planned_shots = (
            info.planned_shots if info.noscan and info.plan != "optimize" else None
        )
        closed = run_closed_evidence(folder) is not None
        report.outcome = classify_end_info(info.end_info, closed=closed)
        report.reason = end_info_reason(info.end_info)
    else:
        report.not_read.append(f"no {ini.name}")

    try:
        _log(report, load_scan_log(folder))
    except OSError as exc:
        report.not_read.append(f"no scan.log ({type(exc).__name__})")

    path = stream_table_parquet_path_for(folder, "primary")
    try:
        table = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        report.not_read.append(f"no shot table {path.name} ({type(exc).__name__}): nothing here on speed or missed shots")  # fmt: skip
        return report
    if {"shot_index", "complete", "missing"} <= set(table.columns):
        _shots(report, table)
    else:
        report.not_read.append(f"{path.name} has no row per fire: an older scan, or one of another mode")  # fmt: skip
    return report


def shot_rows(folder: Path | str) -> pd.DataFrame:
    """The shot table of *folder*, a row per fire: the columns about the shot.

    ``fired_at`` is the fire's time with its zone. When each value was read,
    and what the devices recorded, are left out: a camera's is not in this
    table anyway. Raises ``FileNotFoundError`` when the folder has no table of
    its fires.
    """
    folder = Path(folder)
    path = stream_table_parquet_path_for(folder, "primary")
    try:
        table = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(f"no shot table {path.name}: it is written when a scan ends") from exc  # fmt: skip
    if not {"fire_stamp", "complete"} <= set(table.columns):
        raise FileNotFoundError(f"{path.name} has no row per fire: an older scan, or one of another mode")  # fmt: skip
    # a device's columns are <device>-<variable>, a shot's own have no such dash
    own = [c for c in table if "-" not in c and not c.startswith("ts_")]
    rows = table[own].copy()
    rows.insert(0, "fired_at", [datetime.fromtimestamp(t).astimezone().isoformat(timespec="milliseconds") if math.isfinite(t) else None for t in rows["fire_stamp"].astype(float)])  # fmt: skip
    return rows


def headline(r: ScanReport) -> str:
    """The scan in one line."""
    ended = "not finished, or its scanner died" if r.outcome == "incomplete" else r.outcome  # fmt: skip
    words = ["stopped early" if r.stopped and r.outcome == "success" else ended]
    if r.complete_shots is not None:
        of = f" of {r.planned_shots}" if r.planned_shots else ""
        at = f" at {r.positions} positions" if r.positions else ""
        words.append(f"{r.complete_shots}{of} shots{at}")
        if again := r.fires - r.complete_shots:
            words.append(f"{again} missed")
    if r.median_gap_s:
        words.append(f"{r.median_gap_s:.2f} s a shot")
    if r.pauses:
        words.append(f"paused {r.pauses}x")
    if r.reason:
        words.append(r.reason)
    return f"{r.scan}  {', '.join(words)}"


def _log_lines(groups: list[LogGroup]) -> list[str]:
    """The log's part of the report."""
    out = ["", "Warnings and errors in scan.log"] if groups else []
    for g in groups:
        out.append(f"  {g.first:%H:%M:%S} {g.level.value} x{g.count} {g.logger_name}: {g.message}")  # fmt: skip
        out += [f"      {more}" for more in (", ".join(g.files_of), g.error) if more]
    return out


def render(r: ScanReport) -> str:
    """The report as text."""
    out = [headline(r), f"  {r.folder}"]
    facts = [("purpose", r.purpose), ("plan", r.plan), ("scanned", r.parameter), ("trigger profile", r.trigger_profile)]  # fmt: skip
    out += [f"  {k}: {v}" for k, v in facts if v]
    if r.started and r.ended:
        out.append(f"  {r.started:%Y-%m-%d %H:%M:%S} to {r.ended:%H:%M:%S}, {(r.ended - r.started).total_seconds():.0f} s")  # fmt: skip
    if r.before_first_fire_s is not None:
        out.append(f"  {r.before_first_fire_s:.1f} s before the first fire, {r.after_last_fire_s:.1f} s after the last")  # fmt: skip
    out += [f"  paused: {p}" for p in r.pause_reasons]
    if r.waits:
        out += ["", "Time between fires, by what it waited for"]
        out += [f"  {w.total_s:7.1f} s  {w.gaps} x {w.median_s:.2f} s (longest {w.longest_s:.1f})  {w.cause}" for w in r.waits]  # fmt: skip
    if r.slowest:
        out += ["", "Last device to deliver, complete shots"]
        out += [f"  {s.shots:5d}  {s.device}: {s.median_s:.2f} s after the fire (longest {s.longest_s:.2f})" for s in r.slowest[:8]]  # fmt: skip
    if r.missing:
        out += ["", "Fires with no record from a required device"]
        out += [f"  {n:5d}  {name}" for name, n in r.missing.items()]
    out += _log_lines(r.log)
    if r.not_read:
        out += ["", *(f"Not read: {n}" for n in r.not_read)]
    return "\n".join(out)


def _scans(day: Path) -> list[Path]:
    """The scan folders of a day's ``scans`` folder, by number."""
    found = [(parse_scan_folder_name(p.name), p) for p in day.iterdir()]
    return [p for n, p in sorted((n, p) for n, p in found if n is not None)]


def _folder(args: argparse.Namespace) -> Path:
    """The folder the arguments name: a scan's, or a day's ``scans``."""
    if args.path:
        return args.path
    from geecs_data_utils.scan_paths import (
        daily_scan_folder,
    )  # reads this machine's config

    day = daily_scan_folder(args.experiment or "", day=args.date)
    if day is None:
        raise FileNotFoundError("the data folder is not set or not mounted, or no experiment is given (~/.config/geecs_python_api/config.ini)")  # fmt: skip
    return day / scan_folder_name(args.scan) if args.scan else day


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: one scan's report, or a day's scans with a line each."""
    parser = argparse.ArgumentParser(prog="geecs-scan-report", description=__doc__.split("\n\n")[0])  # fmt: skip
    parser.add_argument("path", nargs="?", type=Path, help="a scans/ScanNNN folder, or a day's scans folder")  # fmt: skip
    parser.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD (default: today)")  # fmt: skip
    parser.add_argument("--scan", type=int, help="the scan's number (default: every scan of the day)")  # fmt: skip
    parser.add_argument("--experiment", help="default: this machine's own")
    parser.add_argument("--json", action="store_true", help="the report as JSON, one line per scan")  # fmt: skip
    args = parser.parse_args(argv)
    if args.path and (args.date or args.scan or args.experiment):
        parser.error("give a path, or --date, --scan and --experiment")
    try:
        folder = _folder(args)
        if not folder.is_dir():
            raise FileNotFoundError(f"no folder {folder}")
    except FileNotFoundError as exc:
        print(f"geecs-scan-report: {exc}", file=sys.stderr)
        return 1
    one = parse_scan_folder_name(folder.name) is not None
    for f in [folder] if one else _scans(folder):
        report = scan_report(f)
        print(report.model_dump_json() if args.json else (render if one else headline)(report), flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
