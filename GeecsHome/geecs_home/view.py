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


def _worst(kits: list[str]) -> str:
    return min(kits, key=lambda k: _RANK.get(k, 2), default="unknown")


def device_view(site: Site, exp: Experiment, answer: Optional[Answer], today: dt.date) -> dict[str, Any]:  # fmt: skip
    """One experiment's devices: the rows, those needing attention, the dormant ones and the rooms.

    A dormant device is off on purpose: it counts nowhere and needs attention
    only when it is live after all, or its review date has passed.
    """
    if answer is None:
        return {"state": "none"}
    if not answer["ok"]:
        return {"state": "unread", "detail": answer["detail"]}
    listed: dict[str, Answer] = answer["rows"]
    names = list(listed) if exp.devices == "all" else exp.devices
    if (
        exp.devices == "all"
    ):  # a dormant device's registry entry is gone; it is still listed here
        names += [n for n in site.dormant if n not in listed]
    place = {d: r for r in site.rooms for d in r.devices}
    rows, dormant = [], []
    for name in sorted(names, key=str.lower):
        row = dict(listed.get(name) or {"name": name, "word": "not listed", "kit": "unknown", "family": "", "kind": None, "ioc": None, "cause": "its Control Room does not list it", "alarm": False})  # fmt: skip
        room = place.get(name)
        row |= {"room": room.id if room else UNPLACED, "place": room.title if room else "Not placed"}  # fmt: skip
        if exp.control_room_url and row["kind"]:
            row["url"] = f"{exp.control_room_url}/device/{quote(row['kind'], safe='')}/{quote(name, safe='')}"  # fmt: skip
        if (rest := site.dormant.get(name)) is not None:
            live, overdue = row["word"] == "live", rest.review < today
            dormant.append({"name": name, "why": rest.why, "review": rest.review.isoformat(), "overdue": overdue, "live": live})  # fmt: skip
            row |= {"word": "dormant", "kit": "queued", "cause": rest.why, "alarm": False}  # fmt: skip
        rows.append(row)
    active = [r for r in rows if r["kit"] != "queued"]
    # "unknown" is no value yet (a loop at rest, an analysis with no light): said, not raised
    quiet = [r for r in active if r["word"] == "unknown" and not r["alarm"]]
    bad = [r for r in active if r["alarm"] or r["word"] not in ("live", "unknown")]
    bad.sort(key=lambda r: (_RANK.get(r["kit"], 2), r["name"].lower()))
    return {
        "state": "ok",
        "rows": rows,
        "attention": bad,
        "quiet": [r["name"] for r in quiet],
        "worst": _worst([r["kit"] for r in bad]) if bad else "ok",
        "dormant": dormant,
        "live": sum(r["word"] == "live" for r in active),
        "total": len(active),
        "rooms": _rooms(site, active, bad, quiet),
    }


def _rooms(site: Site, active: list[Answer], bad: list[Answer], quiet: list[Answer]) -> list[Answer]:  # fmt: skip
    """The rooms holding any of these devices, in the file's order, the unplaced last."""
    places = [(r.id, r.title, r.spans) for r in site.rooms]
    if places:
        places.append((UNPLACED, "Not placed", False))
    out = []
    for room, title, spans in places:
        if not (total := sum(r["room"] == room for r in active)):
            continue
        here = [r for r in bad if r["room"] == room]
        out.append({"id": room, "title": title, "spans": spans, "total": total, "bad": len(here), "quiet": sum(r["room"] == room for r in quiet), "kit": _worst([r["kit"] for r in here]) if here else "ok"})  # fmt: skip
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
