"""A case: what was picked, what the checks found, and where it was posted."""

from __future__ import annotations

import datetime as dt
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["device", "ioc", "scanner"]


class Subject(BaseModel):
    """What has the problem.

    ``name`` is a device's GEECS name, ``<host>/<service>`` for an IOC
    (``services/<title>`` for a shared service), an experiment's id for its
    scanner.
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
    state: Literal["restarting", "checking", "done", "not_ready", "failed", "refused", "unknown"] = "restarting"  # fmt: skip
    text: str = ""
    after: list[Finding] = []
    entry_id: Optional[str] = None

    @property
    def over(self) -> bool:
        """Whether its outcome is known, or known to be lost."""
        return self.state not in ("restarting", "checking")

    @property
    def owed(self) -> bool:
        """Whether the logbook does not have it yet; one that touched nothing is not told there."""
        return self.state != "refused" and self.entry_id is None


class Case(BaseModel):
    """One report, its evidence and its post."""

    id: str
    subject: Subject
    problem: str
    #: The queue item of the scan picked, for a scanner problem about one.
    scan: Optional[str] = None
    experiment: str
    reporter: str
    created_at: dt.datetime
    status: Literal["checking", "checked"] = "checking"
    findings: list[Finding] = []
    entry_id: Optional[str] = None
    #: Why the post is not in the logbook; it is tried again.
    post_problem: str = ""
    #: The logbook answered and would not take it: tried for a day; a silent logbook, until it answers.
    refused: bool = False
    restarts: list[Restart] = []
