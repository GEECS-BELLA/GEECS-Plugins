"""The checks of one scan: what its folder recorded, as the Data Portal reads it.

The report (``geecs_data_utils.scan_report``) says what happened and never
why; here each part of it becomes one line for an operator. All of them read
the same report, once.
"""

from __future__ import annotations

import re
from collections import Counter

from geecs_troubleshoot.checks import Context, named, scanner_progress
from geecs_troubleshoot.models import Finding, day_and_number
from geecs_troubleshoot.reads import Answer, Unread

#: Of a scan's fires, the part with a record missing that is a fault, if it is more than one: a camera drops a frame now and then.
MISSED = 0.05
#: Of its time, the part spent on neither shots nor steps that is a fault.
LOST = 0.10
#: And the part that is told.
TOLD = 0.01
#: Frames that a file may have more or less than shots, or ``MISSED`` of them: one saved as the scan stops, one dropped.
FRAMES = 2
#: The counts of what does not fit, in the scanner's two file checks (GeecsBluesky, ``stack_check.py``).
_OFF = re.compile(r"(\d+) (?:extra|row\(s\) flagged|row\(s\) with no frame|\w+\(s\) without a file|file stamp\(s\) with no)")  # fmt: skip
#: Of its shots, the part for which one device was the last, to name that device alone.
MOSTLY = 0.9
#: The report's own words for the time that a scan is meant to take.
MEANT = ("an ordinary shot", "a step to the next position")
#: Kinds of error quoted, and causes of lost time.
QUOTED = 3


async def _report(ctx: Context) -> Answer:
    assert ctx.case.scan is not None  # a case of this kind has one
    day, number = day_and_number(ctx.case.scan)
    return await ctx.reads.scan_report(ctx.experiment, day, number)


async def _going_on(ctx: Context) -> list[Finding]:
    """The scanner's word on the scan, while it is the one that runs; ``Unread``: it does not say which runs."""
    assert ctx.case.scan is not None
    day, number = day_and_number(ctx.case.scan)
    p = await ctx.reads.scanner(ctx.experiment, "progress")
    if not p.get("available") or p.get("scan_number") is None:
        # also what it says after its own restart, until the next scan begins
        raise Unread(p.get("detail") or "the scanner does not say which scan it is at")
    # numbers begin again each day
    if (p.get("day"), p["scan_number"]) != (day.isoformat(), number) or p.get("state") not in ("running", "paused"):  # fmt: skip
        return []
    return await scanner_progress(ctx)


async def scan_end(ctx: Context) -> list[Finding]:
    """How it ended, or how far it is."""
    body = await _report(ctx)
    r, lines = body["report"], body["text"].splitlines()
    outcome = r["outcome"]
    if outcome == "incomplete":
        try:
            if running := await _going_on(ctx):
                return [f.model_copy(update={"check": "scan_end", "lines": lines}) for f in running]  # fmt: skip
        except Unread as exc:
            return [Finding(check="scan_end", state="unknown", text=f"It has not finished, and whether it still runs is not known: {exc}", lines=lines)]  # fmt: skip
        return [Finding(check="scan_end", state="problem", text="It never finished: the scanner stopped or lost it before the end", lines=lines)]  # fmt: skip
    if outcome == "success" and r["stopped"]:
        text = "It was paused, and then stopped by hand before its end"
    else:
        text = {"success": "It ran to its end", "failed": "It failed", "aborted": "It was aborted"}.get(outcome, "How it ended is not recorded")  # fmt: skip
    if r["reason"]:
        text += f": {r['reason']}"
    state = {"success": "ok", "failed": "problem", "aborted": "problem"}.get(outcome, "unknown")  # fmt: skip
    return [Finding(check="scan_end", state=state, text=text, lines=lines)]


async def scan_missed(ctx: Context) -> list[Finding]:
    """The shots it has, those with a record missing, and which device's."""
    r = (await _report(ctx))["report"]
    paused = [f"The scan paused itself: {why}" for why in r["pause_reasons"]]
    if r["fires"] is None:
        if r["outcome"] == "incomplete":
            text = "Its shots are not known: their table is written when a scan ends"
        else:
            text = "It has no table of its shots, so it took none, or an older scanner took it"  # fmt: skip
        return [Finding(check="scan_shots", state="problem" if paused else "unknown", text=". ".join([text, *paused]))]  # fmt: skip
    of = f" of {r['planned_shots']} planned" if r["planned_shots"] else ""
    text = f"{r['complete_shots']} complete shots{of}"
    lost = r["fires"] - r["complete_shots"]
    if lost:
        names = named([f"{name} ({n})" for name, n in r["missing"].items()])
        text += f". {lost} of {r['fires']} tries lack a device's record: {names or 'the table does not say whose'}"  # fmt: skip
    many = lost > 1 and lost > MISSED * r["fires"]
    bad = bool(paused) or not r["complete_shots"] or many
    return [Finding(check="scan_shots", state="problem" if bad else "ok", text=". ".join([text, *paused]))]  # fmt: skip


async def scan_time(ctx: Context) -> list[Finding]:
    """Where its time went, and the device that the shots waited for."""
    r = (await _report(ctx))["report"]
    waits = r["waits"]
    if not waits:
        return []
    if any(w["total_s"] is None for w in waits):
        raise Unread("some of its shots have no time")
    total = sum(w["total_s"] for w in waits)
    text = f"{total:.0f} s from its first shot to its last"
    held = [w for w in waits if w["cause"] not in MEANT]
    ordinary = next((w for w in waits if w["cause"] == MEANT[0]), None)
    if (
        ordinary is None
    ):  # nothing to compare with: each cause has the whole of its time
        if held:
            text += f", and none followed the one before undisturbed: {_most({w['cause']: w['total_s'] for w in held})}"  # fmt: skip
        return [Finding(check="scan_time", state="problem" if held else "ok", text=text)]  # fmt: skip
    usual = ordinary["median_s"]
    # what each cause cost beyond the shot that it held up
    cost = {w["cause"]: w["total_s"] - w["gaps"] * usual for w in held}
    lost = sum(cost.values())
    text += f", {usual:.2f} s for an ordinary one"
    if told := lost >= 1 and lost > TOLD * total:
        text += f". Lost: {lost:.0f} s, most to {_most(cost)}"
    found = [Finding(check="scan_time", state="problem" if told and lost > LOST * total else "ok", text=text)]  # fmt: skip
    if slowest := _slowest(r):
        found.append(slowest)
    return found


def _most(cost: dict[str, float]) -> str:
    """The dearest causes, with their seconds."""
    most = sorted(cost, key=lambda c: -cost[c])[:QUOTED]
    return "; ".join(f"{c} ({cost[c]:.0f} s)" for c in most)


def _slowest(r: Answer) -> Finding | None:
    """The device that nearly every shot waited for.

    Whether that made the scan slow is not judged: its trigger's rate is not
    recorded, and the time counts from the scanner's word to fire, so it holds
    the wait for the trigger too (``GeecsBluesky/EVENT_SCHEMA.md``, ``slowest_s``).
    """
    shots = sum(s["shots"] for s in r["slowest"])
    if not shots or (first := r["slowest"][0])["shots"] < MOSTLY * shots or first["median_s"] is None:  # fmt: skip
        return None
    text = f"{first['device']} was the last to deliver in {first['shots']} of {shots} shots, {first['median_s']:.2f} s after the scanner asked for the shot (the wait for the trigger is in that)"  # fmt: skip
    return Finding(check="scan_slowest", state="ok", text=text)


async def scan_files(ctx: Context) -> list[Finding]:
    """The devices whose files do not fit the shots. The report has only those that the scanner's own check warns of."""
    r = (await _report(ctx))["report"]
    said = [g for g in r["log"] if g["files_of"]]
    if not said:
        return []
    usual = max(FRAMES, MISSED * (r["fires"] or 0))
    bad, few = [], []
    for g in said:
        off = [int(n) for n in _OFF.findall(g["message"])]
        if off and max(off) <= usual:
            few += g["files_of"]
        else:
            bad.append(f"{named(g['files_of'])}: {g['message']}")
    texts = [f"Files that do not fit the shots: {'; '.join(bad[:QUOTED])}"] if bad else []  # fmt: skip
    if few:
        texts.append(f"A frame or so more or less than shots, which is usual, in the files of {named(few)}")  # fmt: skip
    return [Finding(check="scan_files", state="problem" if bad else "ok", text=". ".join(texts))]  # fmt: skip


async def scan_log(ctx: Context) -> list[Finding]:
    """The errors in its log: a problem in a scan that did not run to its end, since healthy ones print some too."""
    r = (await _report(ctx))["report"]
    if any(n.startswith("no scan.log") for n in r["not_read"]):
        raise Unread("the scan has no log")
    levels = Counter(g["level"] for g in r["log"])
    errors = [g for g in r["log"] if g["level"] in ("ERROR", "CRITICAL")]
    if not errors:
        more = f"; {n} kind{'' if n == 1 else 's'} of warning" if (n := levels["WARNING"]) else ""  # fmt: skip
        return [Finding(check="scan_log", state="ok", text=f"No error in its log{more}")]  # fmt: skip
    said = [g["message"] + (f" ({g['error']})" if g["error"] else "") + (f", {g['count']} times" if g["count"] > 1 else "") for g in errors]  # fmt: skip
    more = f". And {len(said) - QUOTED} more" if len(said) > QUOTED else ""
    whole = r["outcome"] == "success" and not r["stopped"]
    text = "Errors in its log" + (", though it ran to its end" if whole else "")
    return [Finding(check="scan_log", state="ok" if whole else "problem", text=f"{text}: {'; '.join(said[:QUOTED])}{more}")]  # fmt: skip
