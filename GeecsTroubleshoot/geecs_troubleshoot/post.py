"""The logbook post of a case: its text, and the one write this service makes."""

from __future__ import annotations

import datetime as dt
import re
from typing import Optional

import httpx
from geecs_schemas.log_entry import EntryCreate

from geecs_troubleshoot.models import Case, Restart, day_and_number
from geecs_troubleshoot.paths import problem_title
from geecs_troubleshoot.settings import Experiment

TIMEOUT_S = 10.0
#: The logbook may be on another machine, its clock a little behind.
CLOCKS_APART = dt.timedelta(minutes=10)
_WORDS = {"ok": "ok", "problem": "**problem**", "unknown": "not checked"}
#: Another service's words are text here: no markdown, and no ``#tag`` the logbook would file the post under.
_MARKS = re.compile(r"([\\`*_\[\]<>|~])")


class NotPosted(Exception):
    """The logbook did not take the entry; the text says why, ``refused`` that it answered with a refusal."""

    def __init__(self, why: str, refused: bool = False) -> None:
        super().__init__(why)
        self.refused = refused


def plain(text: str) -> str:
    """``text`` as one line that markdown and the logbook's tag scan leave alone."""
    return _MARKS.sub(r"\\\1", " ".join(text.split())).replace("#", "&#35;")


def tag(name: str) -> str:
    """A subject's tag: the logbook's alphabet, 32 characters at most, a letter first; empty when nothing is left."""
    word = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).lstrip("-_0123456789")[:32]
    return word.rstrip("-")


def subject_title(case: Case) -> str:
    """The subject as people name it."""
    if case.subject.kind == "scanner":
        return f"{case.experiment} scanner"
    if case.subject.kind == "scan" and case.scan:
        day, number = day_and_number(case.scan)
        return f"{case.experiment} scan {number} of {day:%b} {day.day}, {day.year}"
    if case.subject.kind == "ioc":
        host, _, service = case.subject.name.partition("/")
        return service if host == "services" else f"{service} on {host}"
    return case.subject.name


def body(case: Case, browser_url: str = "") -> str:
    """The post. Its last line holds the case id, which is how a post is found again."""
    picked = problem_title(case.subject.kind, case.problem)
    kind = case.subject.kind
    name = kind if kind in ("scanner", "scan") else case.subject.name.split("/")[-1]
    tags = " ".join(f"#{t}" for t in ("troubleshoot", tag(name)) if t)
    lines = [f"**{plain(subject_title(case))}: {picked}**", ""]
    for f in case.findings:
        as_of = f" (as of {f.as_of.astimezone():%H:%M})" if f.as_of else ""
        lines.append(f"- {_WORDS[f.state]}: {plain(f.text)}{as_of}")
    if not case.findings:
        lines.append("- not checked: nothing here watches it")
    where = f"[Case {case.id}]({browser_url}/cases/{case.id})" if browser_url else f"Case {case.id}"  # fmt: skip
    lines += ["", "What fixed it: ", "", f"{tags} · {where}"]
    return "\n".join(lines)


_CAME = {
    "done": "restarted",
    "no_camera": "**restarted, and refused by its camera**",
    "not_ready": "restarted, not finished starting",
    "failed": "**could not be restarted**",
    "unknown": "**no answer: it may or may not have been restarted**",
}


def restart_mark(case: Case, n: int) -> str:
    """What only the post of this restart says; ``Case <id>`` is the case's own."""
    return f"Restart {n + 1} of case {case.id}"


def restart_body(case: Case, n: int, browser_url: str = "") -> str:
    """The post of the case's restart ``n``: who, what came of it, and the subject after."""
    r = case.restarts[n]
    lines = [f"**{plain(r.service)} on {plain(r.host)}: {_CAME[r.state]}** at {r.at.astimezone():%H:%M}, from the page", ""]  # fmt: skip
    if r.state != "done" and r.text:
        lines.append(f"- {plain(r.text)}")
    lines += [f"- after: {_WORDS[f.state]}: {plain(f.text)}" for f in r.after]
    mark = restart_mark(case, n)
    where = f"[{mark}]({browser_url}/cases/{case.id})" if browser_url else mark
    tags = " ".join(f"#{t}" for t in ("troubleshoot", "restart", tag(r.service)) if t)
    return "\n".join([*lines, "", f"{tags} · {where}"])


class Logbook:
    """A client of the logbooks: find an entry, create one. It edits and deletes nothing."""

    def __init__(self, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self._client = httpx.AsyncClient(transport=transport, timeout=TIMEOUT_S)

    async def aclose(self) -> None:
        """Close the client."""
        await self._client.aclose()

    async def _json(self, method: str, url: str, **kw: object) -> object:
        try:
            response = await self._client.request(method, url, **kw)  # type: ignore[arg-type]
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise NotPosted(
                f"the logbook answered {status}", 400 <= status < 500
            ) from exc
        except httpx.HTTPError as exc:
            raise NotPosted(f"the logbook did not answer ({type(exc).__name__})") from exc  # fmt: skip
        except ValueError as exc:
            raise NotPosted("the logbook's answer could not be read") from exc

    async def find(self, exp: Experiment, mark: str, since: dt.datetime) -> Optional[str]:  # fmt: skip
        """The id of the entry that says ``mark`` if an earlier try made one, deleted since or not.

        Read from the logbook's change feed, page by page to its end: its other
        listings stop at a number of entries, so what they leave out may exist.
        """
        params = {"book": "ops", "since": (since - CLOCKS_APART).isoformat()}
        while True:
            page = await self._json("GET", f"{exp.logbook_url}/api/entries", params=params)  # fmt: skip
            if not isinstance(page, dict) or not isinstance(page.get("entries"), list):
                raise NotPosted("the logbook's answer could not be read")
            for e in page["entries"]:
                if mark in e.get("body_md", ""):
                    return str(e["entry_id"])
            if not (cursor := page.get("next_cursor")):
                return None
            params = {"book": "ops", "cursor": cursor}

    async def post(self, exp: Experiment, case: Case, browser_url: str = "") -> str:
        """Create the case's entry in the operations book, once."""
        return await self._create(exp, case, f"Case {case.id}", case.created_at, case.post_by or case.reporter, body(case, browser_url))  # fmt: skip

    async def post_restart(self, exp: Experiment, case: Case, n: int, browser_url: str = "") -> str:  # fmt: skip
        """Create the entry of the case's restart ``n``, once."""
        r: Restart = case.restarts[n]
        return await self._create(exp, case, restart_mark(case, n), r.at, r.by, restart_body(case, n, browser_url))  # fmt: skip

    async def _create(self, exp: Experiment, case: Case, mark: str, at: dt.datetime, author: str, text: str) -> str:  # fmt: skip
        """Create the one entry that says ``mark``: a create whose answer was lost is found, not repeated."""
        if found := await self.find(exp, mark, at):
            return found
        devices = [case.subject.name] if case.subject.kind == "device" else []
        entry = EntryCreate(
            day=f"{at.astimezone():%Y-%m-%d}",
            book="ops",
            author=author,
            body_md=text,
            template="troubleshoot",
            payload={"kind": "problem", "devices": devices},
        )
        made = await self._json("POST", f"{exp.logbook_url}/api/entries", json=entry.model_dump())  # fmt: skip
        if not isinstance(made, dict) or not made.get("entry_id"):
            raise NotPosted("the logbook gave no entry")
        return str(made["entry_id"])
