"""What the page draws, from the site file and the sources' answers. Pure."""

from __future__ import annotations

import datetime as dt
from typing import Any, Optional
from urllib.parse import quote

from geecs_home.site import Experiment, Site
from geecs_home.sources import Answer

#: Worst first: the order of "Needs attention" and of a room's one colour.
_RANK = {"failed": 0, "degraded": 1, "unknown": 2, "ok": 3, "queued": 4}
#: The place of a device no room lists.
UNPLACED = "unplaced"
#: In an unknown device's cause, the words that make it a fault rather than a value that has not come.
_FAULTS = ("error", "not answering", "unreachable")


def _is_bad(row: Answer) -> bool:
    if row["alarm"] or row["word"] not in ("live", "unknown"):
        return True
    # the cause is "<word>: <roles>; ...": the word decides, a role may be named "error"
    parts = [p.removeprefix("heartbeat ") for p in row["cause"].split("; ")]
    return row["word"] == "unknown" and any(p.startswith(_FAULTS) for p in parts)


def _worst(kits: list[str]) -> str:
    return min(kits, key=lambda k: _RANK.get(k, 2), default="unknown")


def device_view(site: Site, exp: Experiment, answer: Optional[Answer], today: dt.date) -> dict[str, Any]:  # fmt: skip
    """One experiment's devices: the rows, those needing attention, the dormant ones and the rooms.

    A dormant device is off on purpose: it counts nowhere, and is flagged when
    it is on after all or its review date has passed. An ``unsure`` one has
    no value yet or alarms that were not read: while there is one, nothing
    here says all is well.
    """
    if answer is None:
        return {"state": "none"}
    if not answer["ok"]:
        state = "reading" if answer.get("reading") else "unread"
        return {"state": state, "detail": answer["detail"]}
    listed: dict[str, Answer] = answer["rows"]
    names = list(listed) if exp.devices == "all" else exp.devices
    if (
        exp.devices == "all"
    ):  # a dormant device's registry entry is gone; it is still listed here
        names += [n for n in exp.dormant if n not in listed]
    place = {d: r for r in site.rooms for d in r.devices}
    rows, dormant = [], []
    for name in sorted(names, key=str.lower):
        row = dict(listed.get(name) or {"name": name, "word": "not listed", "kit": "unknown", "family": "", "kind": None, "ioc": None, "cause": "its Control Room does not list it", "alarm": False, "unread": False})  # fmt: skip
        room = place.get(name)
        row |= {"room": room.id if room else UNPLACED, "place": room.title if room else "Not placed"}  # fmt: skip
        if exp.control_room_url and row["kind"]:
            row["url"] = f"{exp.control_room_url}/device/{quote(row['kind'], safe='')}/{quote(name, safe='')}"  # fmt: skip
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
        "rows": rows,
        "attention": bad,
        "unsure": [r["name"] for r in unsure],
        "worst": _verdict(bad, unsure),
        "dormant": dormant,
        "live": sum(r["word"] == "live" for r in active),
        "total": len(active),
        "rooms": _rooms(site, active, bad, unsure),
    }


def _verdict(bad: list[Answer], unsure: list[Answer]) -> str:
    return _worst([r["kit"] for r in bad]) if bad else "unknown" if unsure else "ok"


def _rooms(site: Site, active: list[Answer], bad: list[Answer], unsure: list[Answer]) -> list[Answer]:  # fmt: skip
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
        out.append({"id": room, "title": title, "spans": spans, "total": total, "bad": len(here), "unsure": len(open_), "kit": _verdict(here, open_)})  # fmt: skip
    return out


def experiment_view(site: Site, exp: Experiment, run: Optional[Answer], devices: Optional[Answer], today: dt.date) -> dict[str, Any]:  # fmt: skip
    """One experiment: its run, its links and its devices."""
    return {
        "id": exp.id,
        "title": exp.title,
        "run": run,
        "links": [link.model_dump() for link in exp.links],
        "screens": [link.model_dump() for link in exp.screens],
        "devices": device_view(site, exp, devices, today),
    }
