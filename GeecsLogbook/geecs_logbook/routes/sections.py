"""Start a day's section: copy it from the last run, or import a .docx.

``POST /api/day/{day}/sections/{section}/copy``     copy (201)
``POST /api/day/{day}/sections/{section}/import``   import a .docx (201)

The calibrations sheet changes a little from run to run, so a day's
section starts as a copy of the last one and is edited from there. A copy
is a person's act — the logbook creates nothing on its own — and makes
ordinary entries: the copier is their author, each carries its own copy of
every attachment (so the day's mirror folder stands alone on the share),
and its body opens with a permalink to the entry it came from.

An import is the first sheet's way in: a Word calibration sheet
translated by :mod:`geecs_logbook.docx_import`, its images stored as the
entry's attachments. Both routes refuse a section that already has
entries, so neither can double a sheet. Registered only when a store
exists.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Form, HTTPException, UploadFile
from geecs_schemas.log_entry import Attachment, LogEntry, Section
from pydantic import BaseModel, Field

from geecs_logbook import docx_import
from geecs_logbook.mirror import attachment_link
from geecs_logbook.routes.attachments import MAX_ATTACHMENT_BYTES
from geecs_logbook.routes._common import Context, parse_day
from geecs_logbook.store import new_entry_id

logger = logging.getLogger(__name__)

#: A calibration sheet with its pictures; the store's per-file cap still
#: applies to each image inside it.
MAX_DOCX_BYTES = 50 * 1024 * 1024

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
        _refuse_if_started(ctx, day, section)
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

    @router.post("/api/day/{day}/sections/{section}/import", status_code=201)
    def _import(
        day: str, section: Section, file: UploadFile, author: str = Form(...)
    ) -> LogEntry:
        """Translate an uploaded .docx into one entry in ``day``'s ``section``.

        409 when the section already has entries; 413 over the size cap;
        422 for an empty author or a file that is not a readable .docx.
        """
        parse_day(day)
        author = author.strip()
        if not author or len(author) > 120:
            raise HTTPException(status_code=422, detail="an author is required")
        _refuse_if_started(ctx, day, section)
        data = file.file.read(MAX_DOCX_BYTES + 1)
        if len(data) > MAX_DOCX_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"document over the {MAX_DOCX_BYTES // (1024 * 1024)} MiB cap",
            )
        try:
            translated = docx_import.translate(data)
        except docx_import.DocxError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _import_one(ctx, translated, day, section, author, file.filename)


def _refuse_if_started(ctx: Context, day: str, section: str) -> None:
    """409 when ``day`` already has entries in ``section``."""
    assert ctx.store is not None
    if any(e.section == section for e in ctx.store.for_day(day, book="scans")):
        raise HTTPException(
            status_code=409, detail=f"{day} already has {section} entries"
        )


def _import_one(
    ctx: Context,
    translated: docx_import.Translated,
    day: str,
    section: str,
    author: str,
    filename: Optional[str],
) -> LogEntry:
    """Store a translated document's images, then its entry."""
    store, blobs = ctx.store, ctx.attachments
    assert store is not None and blobs is not None
    new_id = new_entry_id()
    links: list[str] = []
    stored: list[Attachment] = []
    for img in translated.images:
        if len(img.data) > MAX_ATTACHMENT_BYTES:
            logger.warning(
                "import: %s is over the attachment cap; dropped", img.filename
            )
            links.append("")
            continue
        name = blobs.save(new_id, img.filename, img.data)
        links.append(f"attachments/{new_id}/{name}")
        stored.append(
            Attachment(
                id=uuid.uuid4().hex[:12],
                filename=name,
                content_type=img.content_type,
                size_bytes=len(img.data),
                uploaded_at=datetime.now(timezone.utc),
            )
        )
    source = "".join(c for c in (filename or "a .docx") if c.isprintable())[:120]
    # No "imported from" line in the body: it would ride along into every
    # later run's copy. The log line below records the source.
    body = docx_import.fill_images(translated.body_md, links)
    entry = store.create(
        day=day, author=author, body_md=body, section=section, entry_id=new_id
    )
    for a in stored:
        entry = store.add_attachment(new_id, a)
    ctx.mirror(new_id)
    logger.info("imported %s into %s %s as %s", source, day, section, new_id)
    return store.get(new_id) or entry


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
