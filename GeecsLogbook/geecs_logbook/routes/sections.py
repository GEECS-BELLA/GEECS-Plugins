"""Start a day's section: copy it from the last run, or import a .docx.

``POST /api/day/{day}/sections/{section}/copy``     copy (201)
``POST /api/day/{day}/sections/{section}/import``   import a .docx (201)

The calibrations sheet changes a little from run to run, so a day's
section starts as a copy of the last one and is edited from there. A copy
is a person's act — the logbook creates nothing on its own — and makes
ordinary entries: the copier is their author, each carries its own copy of
every attachment (so the day's mirror folder stands alone on the share),
and its body ends with a permalink to the entry it came from (at the end,
so a folded note still shows its own first line, the item's label). Only
**kept** entries are copied: an agent's draft is not part of the sheet
until a person keeps it, and a copy must not keep it for them.

An import is the first sheet's way in: a Word calibration sheet
translated by :mod:`geecs_logbook.docx_import` into one entry per
calibration item, in the sheet's order, each with its own images.

Both write every file first and the rows after, and the first row's
create refuses a section that already has an entry under the store's
write lock (:class:`~geecs_logbook.store.SectionStartedError`): two people
starting the same section at once get one sheet and a 409, and a refused
or failed start leaves no files behind. Registered only when a store
exists.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from fastapi import APIRouter, Form, HTTPException, UploadFile
from geecs_schemas.log_entry import Attachment, LogEntry, Section
from pydantic import BaseModel, Field

from geecs_logbook import docx_import
from geecs_logbook.attachments import AttachmentStore, new_attachment
from geecs_logbook.mirror import attachment_link
from geecs_logbook.routes._common import Context, parse_day
from geecs_logbook.routes.attachments import MAX_ATTACHMENT_BYTES
from geecs_logbook.store import SectionStartedError, new_entry_id

logger = logging.getLogger(__name__)

#: A calibration sheet with its pictures; the store's per-file cap still
#: applies to each image inside it.
MAX_DOCX_BYTES = 50 * 1024 * 1024

#: The provenance line a copy ends with. A copy of a copy drops every
#: such line from its source, wherever an edit has left it, rather than
#: stacking one per run — and the leading form the first cut wrote.
_PROVENANCE = re.compile(
    r"(?m)\n*^\*Copied from \[\d{4}-\d{2}-\d{2}\]\(entry/[0-9a-f]{6,64}\)\.\*[ \t]*$\n*"
    r"|\ACopied from \[\d{4}-\d{2}-\d{2}\]\(entry/[0-9a-f]{6,64}\)\.\n+"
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
    """The line a copy of ``source`` ends with."""
    return f"*Copied from [{source.day}](entry/{source.entry_id}).*"


@dataclass
class _Prepared:
    """One entry-to-be whose files are already in the attachment store."""

    entry_id: str
    body_md: str = ""
    template: str = "blank"
    attachments: list[Attachment] = field(default_factory=list)
    origin: str = ""


def register(router: APIRouter, ctx: Context) -> None:
    """Add the section routes to ``router``. Requires a store."""
    store = ctx.store
    assert store is not None and ctx.attachments is not None

    @router.post("/api/day/{day}/sections/{section}/copy", status_code=201)
    def _copy(day: str, section: Section, body: SectionCopy) -> list[LogEntry]:
        """Copy ``section``'s kept entries from the last run into ``day``.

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
            e
            for e in store.for_day(source_day, book="scans")
            if e.section == section and e.status == "kept"
        ]
        if not sources:
            raise HTTPException(
                status_code=404, detail=f"{source_day} has no kept {section} entries"
            )
        steps = [lambda s=s: _prepare_copy(ctx, s) for s in sources]
        return _commit(ctx, day, section, body.author, _prepare(ctx, steps))

    @router.post("/api/day/{day}/sections/{section}/import", status_code=201)
    def _import(
        day: str, section: Section, file: UploadFile, author: str = Form(...)
    ) -> list[LogEntry]:
        """Translate an uploaded .docx into ``day``'s ``section``, one entry per item.

        409 when the section already has entries; 413 over the size cap;
        422 for an empty author, a file that is not a readable .docx, or
        one with nothing in it to import.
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
            items = docx_import.translate(data)
        except docx_import.DocxError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not items:
            raise HTTPException(status_code=422, detail="nothing in it to import")
        source = "".join(c for c in (file.filename or "a .docx") if c.isprintable())
        steps = [lambda t=t: _prepare_import(ctx, t, source[:120]) for t in items]
        return _commit(ctx, day, section, author, _prepare(ctx, steps))


def _refuse_if_started(ctx: Context, day: str, section: str) -> None:
    """409 early when ``day`` already has entries in ``section``.

    A courtesy that saves writing files for nothing; the binding check is
    the first create's (``require_empty_section``).
    """
    assert ctx.store is not None
    if any(e.section == section for e in ctx.store.for_day(day, book="scans")):
        raise HTTPException(
            status_code=409, detail=f"{day} already has {section} entries"
        )


def _blobs(ctx: Context) -> AttachmentStore:
    assert ctx.attachments is not None
    return ctx.attachments


def _prepare(ctx: Context, steps: list[Callable[[], _Prepared]]) -> list[_Prepared]:
    """Run each preparation; on a storage failure remove what was written."""
    done: list[_Prepared] = []
    try:
        for step in steps:
            # One at a time, kept as it lands: on a failure the ones already
            # written are the ones to remove.
            ready = step()
            done.append(ready)
    except OSError as exc:
        for p in done:
            _blobs(ctx).discard(p.entry_id)
        raise HTTPException(
            status_code=503, detail=f"cannot store the files: {exc}"
        ) from exc
    return done


def _commit(
    ctx: Context, day: str, section: str, author: str, prepared: list[_Prepared]
) -> list[LogEntry]:
    """Create the rows for prepared entries; the first proves the section empty."""
    store = ctx.store
    assert store is not None
    out: list[LogEntry] = []
    for i, p in enumerate(prepared):
        try:
            store.create(
                day=day,
                author=author,
                body_md=p.body_md,
                section=section,
                template=p.template,
                entry_id=p.entry_id,
                require_empty_section=(i == 0),
            )
        except SectionStartedError as exc:
            for q in prepared:
                _blobs(ctx).discard(q.entry_id)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        for a in p.attachments:
            store.add_attachment(p.entry_id, a)
        ctx.mirror(p.entry_id)
        logger.info("%s → %s %s as %s", p.origin, day, section, p.entry_id)
        entry = store.get(p.entry_id)
        assert entry is not None
        out.append(entry)
    return out


def _prepare_copy(ctx: Context, src: LogEntry) -> _Prepared:
    """Copy ``src``'s files under a new id and rewrite its body's links."""
    blobs = _blobs(ctx)
    new = _Prepared(
        entry_id=new_entry_id(),
        template=src.template,
        origin=f"copied {src.entry_id} ({src.day})",
    )
    # Each removed line takes its surrounding blank lines with it and leaves
    # one paragraph break; nothing else in the body is touched (a printout's
    # own blank lines are the author's).
    text = _PROVENANCE.sub("\n\n", src.body_md).strip()
    try:
        for a in src.attachments:
            path = blobs.path(src.entry_id, a.filename)
            if path is None:
                logger.warning(
                    "copy of %s: attachment %s is missing; its link is left as is",
                    src.entry_id,
                    a.filename,
                )
                continue
            name = blobs.save(new.entry_id, a.filename, path.read_bytes())
            text = text.replace(
                attachment_link(src, a.filename), f"attachments/{new.entry_id}/{name}"
            )
            new.attachments.append(new_attachment(name, a.content_type, a.size_bytes))
    except OSError:
        blobs.discard(new.entry_id)
        raise
    new.body_md = f"{text}\n\n{provenance(src)}" if text else provenance(src)
    return new


def _prepare_import(
    ctx: Context, translated: docx_import.Translated, source: str
) -> _Prepared:
    """Store a translated document's images and fill in their links.

    No "imported from" line goes in the body: it would ride along into
    every later run's copy. The service log records the source.
    """
    blobs = _blobs(ctx)
    new = _Prepared(entry_id=new_entry_id(), origin=f"imported {source}")
    links: list[str] = []
    try:
        for img in translated.images:
            if len(img.data) > MAX_ATTACHMENT_BYTES:
                logger.warning("import: %s is over the attachment cap", img.filename)
                links.append("")
                continue
            name = blobs.save(new.entry_id, img.filename, img.data)
            links.append(f"attachments/{new.entry_id}/{name}")
            new.attachments.append(
                new_attachment(name, img.content_type, len(img.data))
            )
    except OSError:
        blobs.discard(new.entry_id)
        raise
    new.body_md = docx_import.fill_images(translated.body_md, links)
    return new
