"""A case: what was picked, what the checks found, and where it was posted."""

from __future__ import annotations

import datetime as dt
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["device", "ioc", "scanner", "scan"]
#: The ``problem`` of a case that nobody reported: a restart pressed on its own.
ONLY_RESTART = "restart"


def named(value: str) -> str:
    """A person's name on one line; none is refused."""
    if not (name := " ".join(value.split())):
        raise ValueError("a name is needed")
    return name


def day_and_number(scan: str) -> tuple[dt.date, int]:
    """A scan's day and number from ``2026-12-08/11``; ``ValueError``: it is not one."""
    day, _, number = scan.partition("/")
    if not re.fullmatch(r"[1-9]\d{0,4}", number, re.ASCII):
        raise ValueError("not a scan's day and number")
    return dt.date.fromisoformat(day), int(number)


class Subject(BaseModel):
    """What has the problem.

    ``name`` is a device's GEECS name, ``<host>/<service>`` for an IOC
    (``services/<title>`` for a shared service), an experiment's id for its
    scanner, and for a scan, which the case's ``scan`` names.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Kind
    name: str = Field(min_length=1, max_length=120)
    #: A device's experiment id, where two experiments may have the same name.
    experiment: str = Field("", max_length=120)


class Finding(BaseModel):
    """One check's answer.

    ``unknown`` means it could not be checked, and never stands for a fault or
    for its absence. ``as_of`` is the source's own time where it gives one;
    ``None``: read at the check.
    """

    check: str
    state: Literal["ok", "problem", "unknown"]
    text: str
    as_of: Optional[dt.datetime] = None
    #: The source's own lines behind the text: kept with the case, never posted.
    lines: list[str] = []


class Restart(BaseModel):
    """One restart of the case's IOC: who pressed, what came of it, and how the subject was after."""

    by: str
    at: dt.datetime
    host: str
    service: str
    #: ``unknown``: no answer came, so it may have happened. ``refused``: nothing was touched.
    #: ``no_camera``: restarted, and its camera would not have it.
    state: Literal["restarting", "done", "no_camera", "not_ready", "failed", "refused", "unknown"] = "restarting"  # fmt: skip
    text: str = ""
    #: The outcome is known, and the subject is being read.
    looking: bool = False
    after: list[Finding] = []
    entry_id: Optional[str] = None
    #: As the case's own.
    post_problem: str = ""
    post_refused: bool = False

    @property
    def over(self) -> bool:
        """Whether there is nothing more to wait for."""
        return self.state != "restarting" and not self.looking

    @property
    def owed(self) -> bool:
        """Whether the logbook does not have it yet; one that touched nothing is not told there."""
        return self.state != "refused" and self.entry_id is None


class Case(BaseModel):
    """One report, its evidence and its post."""

    id: str
    subject: Subject
    problem: str
    #: The scan picked, for a case about one: its day and number, ``2026-12-08/11``.
    scan: Optional[str] = None
    experiment: str
    reporter: str
    created_at: dt.datetime
    status: Literal["checking", "checked"] = "checking"
    findings: list[Finding] = []
    #: Who pressed to post it, and when; ``None``: nobody has, and it is not posted.
    post_by: Optional[str] = None
    post_at: Optional[dt.datetime] = None
    entry_id: Optional[str] = None
    #: Why the post is not in the logbook; it is tried again.
    post_problem: str = ""
    #: The logbook answered and would not take it: tried for a day; a silent logbook, until it answers.
    refused: bool = False
    restarts: list[Restart] = []

    @property
    def owed(self) -> bool:
        """Whether the logbook is still to get the report: only once somebody pressed to post it."""
        return self.post_by is not None and self.entry_id is None
