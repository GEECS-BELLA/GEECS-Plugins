"""The checks of one scan: what its folder recorded, as the Data Portal reads it.

The report (``geecs_data_utils.scan_report``) says what happened and never
why; here each part of it becomes one line for an operator. All of them read
the same report, once.
"""

from __future__ import annotations

from collections import Counter

from geecs_troubleshoot.checks import Context, named, scanner_progress
from geecs_troubleshoot.models import Finding, day_and_number
from geecs_troubleshoot.reads import Answer, Unread

#: Of a scan's fires, the part with a record missing that is a fault: a camera drops a frame now and then.
MISSED = 0.05
#: Of its time, the part spent on neither shots nor steps that is a fault.
LOST = 0.10
#: And the part that is told.
TOLD = 0.01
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
    """The scanner's word on the scan, while it is the one that runs."""
    assert ctx.case.scan is not None
    day, number = day_and_number(ctx.case.scan)
    p = await ctx.reads.scanner(ctx.experiment, "progress")
    # numbers begin again each day; one that began before midnight may still run
    recent = (ctx.now.date() - day).days in (0, 1)
    if not recent or p.get("scan_number") != number or p.get("state") not in ("running", "paused"):  # fmt: skip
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
    """The shots it has, those it had to repeat or give up, and which device was missing."""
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
        text += f". {lost} of {r['fires']} times the trigger fired and a device gave no record: {names}"  # fmt: skip
    bad = bool(paused) or not r["complete_shots"] or lost > MISSED * r["fires"]
    return [Finding(check="scan_shots", state="problem" if bad else "ok", text=". ".join([text, *paused]))]  # fmt: skip


async def scan_time(ctx: Context) -> list[Finding]:
    """Where its time went, and the device that the shots waited for."""
    r = (await _report(ctx))["report"]
    waits = r["waits"]
    if not waits:
        return []
    total = sum(w["total_s"] for w in waits)
    ordinary = next((w for w in waits if w["cause"] == MEANT[0]), None)
    usual = ordinary["median_s"] if ordinary else 0.0
    # what each cause cost beyond the shot that it held up
    cost = {w["cause"]: w["total_s"] - w["gaps"] * usual for w in waits if w["cause"] not in MEANT}  # fmt: skip
    lost = sum(cost.values())
    text = f"{total:.0f} s from its first shot to its last"
    if ordinary:
        text += f", {usual:.2f} s for an ordinary one"
    if lost >= 1 and lost > TOLD * total:
        most = sorted(cost, key=lambda c: -cost[c])[:QUOTED]
        text += f". Lost: {lost:.0f} s, most to " + "; ".join(f"{c} ({cost[c]:.0f} s)" for c in most)  # fmt: skip
    found = [Finding(check="scan_time", state="problem" if lost > LOST * total else "ok", text=text)]  # fmt: skip
    if slowest := _slowest(r, usual):
        found.append(slowest)
    return found


def _slowest(r: Answer, usual: float) -> Finding | None:
    """The device that nearly every shot waited for. Whether that made the scan slow is not judged: its trigger's rate is not recorded."""
    shots = sum(s["shots"] for s in r["slowest"])
    if not shots or not usual or (first := r["slowest"][0])["shots"] < MOSTLY * shots or first["median_s"] is None:  # fmt: skip
        return None
    text = f"{first['device']} was the last to deliver in {first['shots']} of {shots} shots, {first['median_s']:.2f} s after the trigger. If the trigger is faster than one every {usual:.2f} s, it is what holds the scan up"  # fmt: skip
    return Finding(check="scan_slowest", state="ok", text=text)


async def scan_files(ctx: Context) -> list[Finding]:
    """The devices whose files hold another number of frames than most."""
    r = (await _report(ctx))["report"]
    said = [g for g in r["log"] if g["files_of"]]
    if not said:
        return []
    most = max(said, key=lambda g: len(g["files_of"]))
    # one that missed a shot differs for that, and ``scan_missed`` tells it
    told = {name.lower() for name in r["missing"]}
    odd = []
    for g in said:
        names = [n for n in g["files_of"] if n.lower() not in told]
        if g is not most and g["logger_name"] == most["logger_name"] and names:
            odd.append(f"{named(names)}: {g['message']}")
    n = len(most["files_of"])
    text = f"The files of {n} device{'' if n == 1 else 's'} say the same: {most['message'].partition(' — ')[0]}"  # fmt: skip
    if odd:
        text = f"Files unlike the others: {'; '.join(odd[:QUOTED])}. {text}"
    return [Finding(check="scan_files", state="problem" if odd else "ok", text=text)]


async def scan_log(ctx: Context) -> list[Finding]:
    """The errors in its log."""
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
    return [Finding(check="scan_log", state="problem", text="Errors in its log: " + "; ".join(said[:QUOTED]) + more)]  # fmt: skip
