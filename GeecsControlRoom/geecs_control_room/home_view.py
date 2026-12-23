"""What the home draws, from the home file and the sources' answers. Pure."""

from __future__ import annotations

import datetime as dt
from typing import Any, Optional
from urllib.parse import quote

from geecs_control_room.home_site import Experiment, Site
from geecs_control_room.home_sources import Answer

#: Worst first: the order of "Needs attention" and of a room's one colour.
_RANK = {"failed": 0, "degraded": 1, "unknown": 2, "ok": 3, "queued": 4}
#: The place of a device no room lists.
UNPLACED = "unplaced"
#: In an unknown device's cause, the words that make it a fault rather than a value that has not come.
_FAULTS = ("error", "not answering", "unreachable")


def _is_bad(row: Answer) -> bool:
    if row["alarm"] or row["word"] not in ("live", "unknown", "not read"):
        return True
    # the cause is "<word>: <roles>; ...": the word decides, a role may be named "error"
    parts = [p.removeprefix("heartbeat ") for p in row["cause"].split("; ")]
    return row["word"] == "unknown" and any(p.startswith(_FAULTS) for p in parts)


def _worst(kits: list[str]) -> str:
    return min(kits, key=lambda k: _RANK.get(k, 2), default="unknown")


def device_view(site: Site, exp: Experiment, answer: Optional[Answer], today: dt.date, here: bool) -> dict[str, Any]:  # fmt: skip
    """One experiment's devices: the rows, those needing attention, the dormant ones and the rooms.

    A dormant device is off on purpose: it counts nowhere, and is flagged when
    it is on after all or its review date has passed. An ``unsure`` one has
    no value yet or alarms that were not read: while there is one, nothing
    here says all is well; nor while the list itself has a ``problem`` or is
    empty.
    """
    if answer is None:
        return {"state": "none"}
    if not answer["ok"]:
        state = "reading" if answer.get("reading") else "unread"
        return {"state": state, "detail": answer["detail"]}
    listed: dict[str, Answer] = answer["rows"]
    names = list(listed) if exp.devices == "all" else list(exp.devices)
    # a dormant device's registry entry may be gone; it is still listed here
    names += [n for n in exp.dormant if n not in names]
    place = {d: r for r in site.rooms for d in r.devices}
    rows, dormant = [], []
    for name in sorted(names, key=str.lower):
        row = dict(listed.get(name) or {"name": name, "word": "not listed", "kit": "unknown", "family": "", "kind": None, "cause": "its Control Room does not list it", "alarm": False, "unread": False})  # fmt: skip
        room = place.get(name)
        row |= {"room": room.id if room else UNPLACED, "place": room.title if room else "Not placed"}  # fmt: skip
        # this Control Room's own page: a path without its leading slash
        if (exp.control_room_url or here) and row["kind"]:
            row["url"] = f"{'' if here else exp.control_room_url + '/'}device/{quote(row['kind'], safe='')}/{quote(name, safe='')}"  # fmt: skip
        if (rest := exp.dormant.get(name)) is not None:
            on, overdue = (
                row["word"] in ("live", "error") or row["alarm"],
                rest.review < today,
            )
            dormant.append({"name": name, "why": rest.why, "review": rest.review.isoformat(), "overdue": overdue, "on": on})  # fmt: skip
            row |= {"word": "dormant", "kit": "queued", "cause": rest.why, "alarm": False}  # fmt: skip
        rows.append(row)
    active = [r for r in rows if r["kit"] != "queued"]
    bad = [r for r in active if _is_bad(r)]
    unsure = [r for r in active if not _is_bad(r) and (r["word"] == "unknown" or r["unread"])]  # fmt: skip
    bad.sort(key=lambda r: (_RANK.get(r["kit"], 2), r["name"].lower()))
    return {
        "state": "ok",
        "silent": answer["silent"],
        "problem": answer["problem"],
        "rows": rows,
        "attention": bad,
        "unsure": [r["name"] for r in unsure],
        "worst": _verdict(bad, unsure, bool(active) and not answer["problem"]),
        "dormant": dormant,
        "live": sum(r["word"] == "live" for r in active),
        "total": len(active),
        "rooms": _rooms(site, active, bad, unsure, not answer["problem"]),
    }


def _verdict(bad: list[Answer], unsure: list[Answer], whole: bool = True) -> str:
    """The one colour; ``whole``: the list is known to be complete."""
    if bad:
        return _worst([r["kit"] for r in bad])
    return "ok" if whole and not unsure else "unknown"


def _rooms(site: Site, active: list[Answer], bad: list[Answer], unsure: list[Answer], whole: bool) -> list[Answer]:  # fmt: skip
    """The rooms holding any of these devices, in the file's order, the unplaced last."""
    places = [(r.id, r.title, r.spans) for r in site.rooms]
    if places:
        places.append((UNPLACED, "Not placed", False))
    out = []
    for room, title, spans in places:
        if not (total := sum(r["room"] == room for r in active)):
            continue
        here = [r for r in bad if r["room"] == room]
        open_ = [r for r in unsure if r["room"] == room]
        out.append({"id": room, "title": title, "spans": spans, "total": total, "bad": len(here), "unsure": len(open_), "kit": _verdict(here, open_, whole)})  # fmt: skip
    return out


def experiment_view(site: Site, exp: Experiment, run: Optional[Answer], devices: Optional[Answer], today: dt.date, here: bool = False) -> dict[str, Any]:  # fmt: skip
    """One experiment: its run, its links and its devices."""
    return {
        "id": exp.id,
        "title": exp.title,
        "run": run,
        "links": [link.model_dump() for link in exp.links],
        "screens": [link.model_dump() for link in exp.screens],
        "devices": device_view(site, exp, devices, today, here),
    }


#: A status older than this says what was, not what is.
STALE_S = 300
#: The same for the list of what should run, which changes by the day.
WANTED_STALE_S = 3600
#: A service's state in the status file, as a colour; a word not here is unknown.
_SERVICE_KIT = {"running": "ok", "restarting": "degraded", "stopped": "failed", "bench": "queued", "unlisted": "degraded", "dormant": "queued"}  # fmt: skip


def systems_view(site: Site, answer: Optional[Answer], now: dt.datetime) -> dict[str, Any]:  # fmt: skip
    """Each host's services, wanted against running, those needing attention first.

    A stopped service named after a dormant device (``U_Box``: ``u-box``) is
    off on purpose. Nothing is ``ok`` in a status that is old, nor on a host
    that was not read. The whole is ``ok`` only when every service's state is a
    known one and the list of what should run is recent (``wanted_old``).
    """
    if answer is None:
        return {"state": "none"}
    if not answer["ok"]:
        return {"state": "unread", "detail": answer["detail"]}
    asleep = {n.lower().replace("_", "-") for e in site.experiments for n in e.dormant}
    stale = not -STALE_S <= (now - answer["checked"]).total_seconds() <= STALE_S
    listed_at = answer["wanted_at"]
    # never fetched, or no time given, is no recent list
    wanted_old = listed_at is None or not -STALE_S <= (now - listed_at).total_seconds() <= WANTED_STALE_S  # fmt: skip
    hosts, bad, unsure, running, wanted = [], [], [], 0, 0
    for host in answer["hosts"]:
        services = []
        for s in host["services"] if host["ok"] else []:
            word = "dormant" if s["state"] == "stopped" and s["name"] in asleep else s["state"]  # fmt: skip
            kit = "unknown" if stale else _SERVICE_KIT.get(word, "unknown")
            services.append(s | {"state": word, "kit": kit})
            if kit in ("failed", "degraded"):
                bad.append(s | {"state": word, "kit": kit, "host": host["host"]})
            elif kit == "unknown":
                unsure.append(s)
        listed = [s for s in services if s["state"] in ("running", "restarting", "stopped")]  # fmt: skip
        live = sum(s["state"] == "running" for s in listed)
        if not host["ok"]:
            kit = "unknown" if stale else "failed"
        else:
            kit = _worst([s["kit"] for s in services]) if services else "queued"
        running, wanted = running + live, wanted + len(listed)
        hosts.append({"host": host["host"], "ok": host["ok"], "error": host["error"], "kit": kit, "running": live, "wanted": len(listed), "services": services})  # fmt: skip
    unread = [h["host"] for h in hosts if not h["ok"]]
    bad.sort(key=lambda s: (_RANK[s["kit"]], s["host"], s["name"]))
    worst = "unknown" if stale else "failed" if unread else _verdict(bad, unsure)
    if worst == "ok" and (wanted_old or not wanted):
        worst = "unknown"
    up = [s for h in hosts for s in h["services"] if s["state"] == "running"]
    return {"state": "ok", "checked": answer["checked"].isoformat(), "stale": stale, "hosts": hosts, "attention": bad, "unread": unread, "worst": worst, "running": running, "wanted": wanted, "wanted_old": wanted_old, "wanted_at": listed_at and listed_at.isoformat(), "behind": sum(s["behind"] is True for s in up), "behind_unknown": sum(s["behind"] is None for s in up)}  # fmt: skip
