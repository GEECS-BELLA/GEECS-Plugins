"""The scans book: the day document and its JSON peers.

``GET /``                         redirect to today
``GET /today``                    the same, as a bookmarkable name
``GET /day/{day}``                the day document
``GET /api/day/{day}``            the derived half (scan folders) as JSON
``GET /api/day/{day}/entries``    the commentary half as JSON (both books)
``GET /api/day/{day}/lookup``     first-shot values per scan (``?col=`` repeats)
``GET /api/day/{day}/stamp``      a fingerprint of the page, for the live check (ETag)

The page's own assets are the app's named ``/static`` mount
(:func:`geecs_logbook.app.create_app`), not a route here.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta

from typing import Optional

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from geecs_schemas.log_entry import Book, LogEntry
from geecs_web_theme.web import root_of

from geecs_logbook.conclusion import conclusion
from geecs_logbook.scan_type import claimed_type, type_head
from geecs_logbook.lookup import DayLookup, day_lookup
from geecs_logbook.models import DaySummary
from geecs_logbook.routes.attachments import ATTACHMENT_TYPES
from geecs_logbook.routes._common import (
    Context,
    RenderedEntry,
    api_base,
    entry_base,
    month_url,
    parse_day,
    rail_days,
)


def register(router: APIRouter, ctx: Context) -> None:
    """Add the day routes to ``router``."""

    def grouped(request: Request, day: str) -> dict[str, list[RenderedEntry]]:
        """The scans book's entries for a day, rendered and keyed by anchor."""
        if ctx.store is None:
            return {}
        out: dict[str, list[RenderedEntry]] = {}
        for r in ctx.rendered(request, ctx.store.for_day(day, book="scans")):
            out.setdefault(r.entry.anchor, []).append(r)
        return out

    @router.get("/", response_class=RedirectResponse)
    def _today(request: Request) -> RedirectResponse:
        """Redirect to today's log.

        An absolute Location under the request's prefix, not ``day/…``: a
        relative one resolves against the browser's URL, which is right
        for ``/log/`` and wrong for ``/log`` (what a person types) — that
        one landed at the front door's root.
        """
        return RedirectResponse(
            url=f"{root_of(request)}/day/{date.today().isoformat()}"
        )

    @router.get("/today", response_class=RedirectResponse)
    def _today_named(request: Request) -> RedirectResponse:
        """Redirect to today's log — a name a bookmark or a link can use."""
        return RedirectResponse(
            url=f"{root_of(request)}/day/{date.today().isoformat()}"
        )

    @router.get("/day/{day}", response_class=HTMLResponse)
    def _day_page(
        request: Request,
        day: str,
        snapshot: bool = Query(
            False,
            description="Draw the read-only form snapshot.py saves to the share: "
            "no composers, no live updates, no lookup panel, no calendar",
        ),
    ) -> HTMLResponse:
        """Render the day document."""
        when = parse_day(day)
        # The entries half of the stamp is taken BEFORE the entries are read:
        # a note written in between is then on the page but not in the
        # stamp, so the first poll refetches (harmless). The other order
        # could miss it until the next change.
        entry_mark = _entry_mark(ctx, when)
        summary, share = ctx.shared_day(when)
        stamp = _combine(share, entry_mark)
        ctx.maybe_sync()
        entries = grouped(request, day)
        # Each scan's conclusion, for its head line: drawn while it is shut.
        conclusions = {
            anchor: c
            for anchor, rs in entries.items()
            if anchor.startswith("scan-")
            and (c := conclusion(r.entry for r in rs)) is not None
        }
        # Each scan's type (scan_type.py) and how its plots' post went.
        types, type_heads = _type_heads(ctx, when, entries, summary.scans)
        # The other book's count is the cross-link: "3 ops notes today →".
        ops_count = len(ctx.store.for_day(day, book="ops")) if ctx.store else 0
        # Where an empty Calibrations section can be copied from: the last
        # run that wrote one (routes/sections.py does the copy).
        copy_from = (
            ctx.store.latest_section_day("calibrations", day)
            if ctx.store and not entries.get("calibrations")
            else None
        )
        return ctx.templates.TemplateResponse(
            request=request,
            name="day.html",
            context={
                "summary": summary,
                "experiment": ctx.experiment,
                "rail_days": rail_days(when),
                "today": date.today(),
                "prev_day": when - timedelta(days=1),
                "next_day": when + timedelta(days=1),
                "entries": entries,
                "conclusions": conclusions,
                "type_heads": type_heads,
                # The picker's choices, and whether this page can ask for a
                # post at all (a portal is set; the list may still be empty)
                "scan_types": types if ctx.writable and not snapshot else {},
                "can_post": ctx.type_poster is not None and not snapshot,
                "entry_count": sum(len(v) for v in entries.values()),
                "ops_count": ops_count,
                "copy_from": copy_from,
                "month_url": month_url(request, when),
                "ops_url": month_url(request, when, anchor=True),
                "writable": ctx.writable and not snapshot,
                "snapshot": snapshot,
                "snapshot_at": datetime.now().astimezone() if snapshot else None,
                "api_base": api_base(request),
                # The permalink prefix, for the entry tools and for editor.js
                # to recognise a pasted link. Empty without a store: the
                # route is registered with the write verbs, and a read-only
                # logbook draws neither the tools nor a composer.
                "permalink": entry_base(request)
                if ctx.writable and not snapshot
                else "",
                "accept": ",".join(sorted(ATTACHMENT_TYPES)),
                "seeds": ctx.page_seeds("scans"),
                # The page's own stamp: static/live.js polls the stamp
                # route and refetches the page only when it moves.
                "stamp": stamp,
            },
        )

    @router.get("/api/day/{day}")
    def _day_json(day: str) -> DaySummary:
        """Return one day's derived half as JSON."""
        return ctx.load_day(parse_day(day))

    @router.get("/api/day/{day}/entries")
    def _entries_json(day: str, book: Optional[Book] = None) -> list[LogEntry]:
        """Return one day's commentary as JSON; ``?book=`` narrows to one book."""
        parse_day(day)
        if ctx.store is None:
            return []
        return ctx.store.for_day(day, book=book)

    _register_lookup(router, ctx)
    _register_stamp(router, ctx)


def _register_lookup(router: APIRouter, ctx: Context) -> None:
    """Add the day's variable-lookup route (its own function: ``register`` is at its complexity budget)."""

    @router.get("/api/day/{day}/lookup")
    def _lookup_json(
        response: Response, day: str, col: Optional[list[str]] = Query(default=None)
    ) -> DayLookup:
        """The day's lookup table: every recorded column, and the *col* ones' values.

        No ``col`` means the lists the day's scans recorded (old scans only). Two lines per scan's
        s-file, read only when the page's panel asks.
        """
        response.headers["Cache-Control"] = "no-cache"
        return day_lookup(ctx.load_day(parse_day(day)), col)


class DayStamp(BaseModel):
    """A fingerprint of what one day page shows, for a cheap "has it changed".

    Here rather than in ``models``, which holds derived views of scan
    folders alone: this one covers the day's notes too.

    Attributes
    ----------
    day : date
        The date fingerprinted.
    stamp : str
        A short hash of the day's scan summaries (every derived fact the
        page draws), its entries' mark in both books, and the day an empty
        Calibrations section would copy from. It moves when anything on the
        page would, and is also the response's ETag.
    scans : int
        How many scan folders the day holds.
    entries : int
        How many live entries the day holds, both books.
    """

    day: date
    stamp: str
    scans: int
    entries: int


def _type_heads(
    ctx: Context,
    when: date,
    entries: dict[str, list[RenderedEntry]],
    scans: list,
) -> tuple[dict[str, str], dict]:
    """The portal's types and each typed scan's head row, by anchor.

    A scan is typed by a note or, without one, by the type the scanner
    stamped in its ScanInfo. Empty of types without a portal's poster; a
    claimed type still shows (titled by its stem).
    """
    poster = ctx.type_poster
    types = poster.types() if poster else {}
    posts = poster.posts_for(when.isoformat()) if poster else {}
    heads = {}
    for scan in scans:
        anchor = f"scan-{scan.number:04d}"
        notes = [r.entry for r in entries.get(anchor, [])]
        claim = claimed_type(notes, scan.stamped_type)
        if claim is not None:
            heads[anchor] = type_head(
                claim, types.get(claim.stem), posts.get(scan.number), notes
            )
    return types, heads


def _entry_mark(ctx: Context, when: date) -> tuple[tuple, Optional[str]]:
    """The entries half of a day's stamp: the store's day mark and the Calibrations copy source.

    The page offers "Copy from <day>" on an empty Calibrations section;
    that day is another day's fact, so it is part of the mark too. Keyed by
    the date's ISO form, whatever spelling the URL used.
    """
    if ctx.store is None:
        return (0, 0, 0, None), None
    key = when.isoformat()
    mark = ctx.store.day_mark(key)
    if ctx.type_poster is not None:
        # a post's progress is on the page but in no entry: it moves the stamp too
        mark = (*mark, ctx.type_poster.mark(key))
    return mark, ctx.store.latest_section_day("calibrations", key)


def _combine(share: str, entries: tuple[tuple, Optional[str]]) -> str:
    """The stamp: one short hash of the scans half and the entries half."""
    mark, copy_from = entries
    return hashlib.sha256(f"{share}|{mark}|{copy_from}".encode()).hexdigest()[:20]


def _fingerprint(ctx: Context, when: date, share: str) -> tuple[tuple, str]:
    """The day's entry mark and its full stamp, given the scans half."""
    entries = _entry_mark(ctx, when)
    return entries[0], _combine(share, entries)


def _register_stamp(router: APIRouter, ctx: Context) -> None:
    """Add the day's fingerprint route — the day page's "has anything changed"."""

    @router.get("/api/day/{day}/stamp", response_model=DayStamp)
    def _stamp_json(request: Request, day: str) -> Response:
        """One day's fingerprint: scans (the share, read at most every few seconds) and entries, both books.

        The stamp is also the ETag: a request whose ``If-None-Match``
        names it gets an empty 304. Read only — a day folder that is not
        there is reported as no scans, never created.
        """
        when = parse_day(day)
        share, scans = ctx.share_stamp(when)
        mark, stamp = _fingerprint(ctx, when, share)
        etag = f'"{stamp}"'
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if etag in [
            t.strip() for t in request.headers.get("if-none-match", "").split(",")
        ]:
            return Response(status_code=304, headers=headers)
        body = DayStamp(day=when, stamp=stamp, scans=scans, entries=mark[1])
        return Response(
            body.model_dump_json(), media_type="application/json", headers=headers
        )
