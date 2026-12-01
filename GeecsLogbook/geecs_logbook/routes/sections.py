"""Copy a day's section forward from the last run that wrote one.

``POST /api/day/{day}/sections/{section}/copy``   copy (201)

The calibrations sheet changes a little from run to run, so a day's
section starts as a copy of the last one and is edited from there. A copy
is a person's act — the logbook creates nothing on its own — and makes
ordinary entries: the copier is their author, each carries its own copy of
every attachment (so the day's mirror folder stands alone on the share),
and its body opens with a permalink to the entry it came from. Registered
only when a store exists.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException
from geecs_schemas.log_entry import Attachment, LogEntry, Section
from pydantic import BaseModel, Field

from geecs_logbook.mirror import attachment_link
from geecs_logbook.routes._common import Context, parse_day
from geecs_logbook.store import new_entry_id

logger = logging.getLogger(__name__)

#: The provenance line a copy opens with. A copy of a copy drops its
#: source's line rather than stacking one per run.
_PROVENANCE = re.compile(
    r"\ACopied from \[\d{4}-\d{2}-\d{2}\]\(entry/[0-9a-f]{6,64}\)\.\n+"
)


class SectionCopy(BaseModel):
    """Who is copying, and optionally from which day."""

    author: str = Field(min_length=1, max_length=120)
    from_day: Optional[str] = Field(
        None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Copy from this day; default: the latest earlier day with one.",
    )


def provenance(source: LogEntry) -> str:
    """The line a copy of ``source`` opens with."""
    return f"Copied from [{source.day}](entry/{source.entry_id}).\n\n"


def register(router: APIRouter, ctx: Context) -> None:
    """Add the section copy route to ``router``. Requires a store."""
    store, blobs = ctx.store, ctx.attachments
    assert store is not None and blobs is not None

    @router.post("/api/day/{day}/sections/{section}/copy", status_code=201)
    def _copy(day: str, section: Section, body: SectionCopy) -> list[LogEntry]:
        """Copy ``section``'s entries from the last run into ``day``.

        409 when ``day`` already has entries there (a copy never doubles
        a sheet); 404 when no earlier day has any.
        """
        parse_day(day)
        if any(e.section == section for e in store.for_day(day, book="scans")):
            raise HTTPException(
                status_code=409, detail=f"{day} already has {section} entries"
            )
        source_day = body.from_day or store.latest_section_day(section, day)
        if source_day is None or source_day >= day:
            raise HTTPException(
                status_code=404, detail=f"no earlier day has {section} entries"
            )
        sources = [
            e for e in store.for_day(source_day, book="scans") if e.section == section
        ]
        if not sources:
            raise HTTPException(
                status_code=404, detail=f"{source_day} has no {section} entries"
            )
        return [_copy_one(ctx, src, day, section, body.author) for src in sources]


def _copy_one(
    ctx: Context, src: LogEntry, day: str, section: str, author: str
) -> LogEntry:
    """Make one copy of ``src`` on ``day``: files first, then the row."""
    store, blobs = ctx.store, ctx.attachments
    assert store is not None and blobs is not None
    new_id = new_entry_id()
    text = _PROVENANCE.sub("", src.body_md, count=1)
    copied: list[Attachment] = []
    for a in src.attachments:
        path = blobs.path(src.entry_id, a.filename)
        if path is None:
            logger.warning(
                "copy of %s: attachment %s is missing; its link is left as is",
                src.entry_id,
                a.filename,
            )
            continue
        name = blobs.save(new_id, a.filename, path.read_bytes())
        text = text.replace(
            attachment_link(src, a.filename), f"attachments/{new_id}/{name}"
        )
        copied.append(
            Attachment(
                id=uuid.uuid4().hex[:12],
                filename=name,
                content_type=a.content_type,
                size_bytes=a.size_bytes,
                uploaded_at=datetime.now(timezone.utc),
            )
        )
    entry = store.create(
        day=day,
        author=author,
        body_md=provenance(src) + text,
        section=section,
        template=src.template,
        entry_id=new_id,
    )
    for a in copied:
        entry = store.add_attachment(new_id, a)
    ctx.mirror(new_id)
    logger.info("copied %s (%s) to %s as %s", src.entry_id, src.day, day, new_id)
    return store.get(new_id) or entry
