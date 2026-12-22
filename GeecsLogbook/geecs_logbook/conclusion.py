"""A scan's conclusion: what the scan taught, shown while the scan is shut.

A conclusion is an ordinary note on the scan whose body carries
``#conclusion``. Nothing marks it but the tag, the same rule as every
other type (``tags``): remove the tag and it is a plain note again. The
scan's head line draws the newest kept one, so a reader skimming a day
of shut scans sees why each was run (the purpose, from ScanInfo) and
what came of it (this, from the store). A draft is not shown; a kept
note counts whoever wrote it, an agent's included (an agent's entry is
posted kept).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional

from geecs_schemas.log_entry import LogEntry

from geecs_logbook.render import summarize
from geecs_logbook.tags import without_tag

#: The tag that makes a scan note its conclusion.
TAG = "conclusion"


@dataclass(frozen=True)
class Conclusion:
    """What a scan's head line shows.

    Attributes
    ----------
    text : str
        The note's first paragraph, without the tag.
    author : str
        Who wrote it.
    created_at : datetime
        When it was written.
    entry_id : str
        The note it comes from.
    more : int
        How many other conclusions the scan has.
    """

    text: str
    author: str
    created_at: datetime
    entry_id: str
    more: int = 0


def conclusion(entries: Iterable[LogEntry]) -> Optional[Conclusion]:
    """The newest kept ``#conclusion`` note among one scan's notes, or None."""
    found = sorted(
        (e for e in entries if TAG in e.tags and e.status != "draft"),
        key=lambda e: e.created_at,
    )
    if not found:
        return None
    e = found[-1]
    return Conclusion(
        text=summarize(without_tag(e.body_md, TAG), limit=240),
        author=e.author,
        created_at=e.created_at,
        entry_id=e.entry_id,
        more=len(found) - 1,
    )
