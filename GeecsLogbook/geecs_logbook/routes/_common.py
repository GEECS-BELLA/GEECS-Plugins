"""What every route module shares: the mounted context and small helpers.

The app is assembled from modules (day, month, entries, attachments)
that each take a :class:`Context` and register their routes on an
``APIRouter``. The context carries the things ``create_app`` was given,
the stores it built from them, and the operations more than one module
needs: reading a day off the share, rendering a list of entries, and
mirroring an entry.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
import calendar
import hashlib
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional, Union, cast

from fastapi import HTTPException, Request
from fastapi.templating import Jinja2Templates
from geecs_schemas.log_entry import LogEntry

from geecs_logbook import mirror
from geecs_logbook.attachments import AttachmentStore
from geecs_logbook.models import DaySummary
from geecs_logbook.render import render_markdown, summarize
from geecs_logbook.scan_reader import read_day
from geecs_logbook.scan_type import POSTER
from geecs_logbook.seed_templates import PageSeeds, SeedTemplates
from geecs_logbook.store import NotesStore
from geecs_logbook.type_posts import TypePoster

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = HERE / "templates"
STATIC_DIR = HERE / "static"

#: How many dates the rail offers as quick links, centred on the shown day.
RAIL_SPAN = 15

#: Mirror reconciliation runs opportunistically on page views, at most this
#: often. Cheap when nothing is owed (an indexed query); bounded when the
#: share is down so a broken mount does not add a timeout to every view.
SYNC_INTERVAL_S = 60.0

#: The day page and its live check read the share for a day at most this
#: often, however many viewers are polling it: a day's summary (and the
#: scan half of its stamp) is remembered for this long and shared across
#: requests. The entry half is
#: a store query and is never remembered, so a note shows on the next poll.
SHARE_STAMP_TTL_S = 5.0

#: While a day's re-read is running, polls answer from its last result if
#: that was at most this old when the read began, and wait for the read
#: otherwise. A re-read running longer than this is taken to be hung and
#: polls get a 503, so a mount that blocks without a timeout shows as
#: trouble on the page rather than as a day that stopped changing.
SHARE_STALE_S = 30.0


def summary_digest(summary: DaySummary) -> str:
    """A hash of every derived fact a day page draws for one day's scans."""
    return hashlib.sha256(summary.model_dump_json().encode()).hexdigest()


def _replay(result: object) -> tuple[str, int, DaySummary]:
    """Return a remembered share read, or raise the remembered share failure."""
    if isinstance(result, HTTPException):
        raise HTTPException(status_code=result.status_code, detail=result.detail)
    return cast("tuple[str, int, DaySummary]", result)


@dataclass(frozen=True)
class RenderedEntry:
    """An entry plus its HTML and its one-line summary, for a template."""

    entry: LogEntry
    html: str
    summary: str = ""


@dataclass
class Context:
    """Everything the route modules need, built once by ``create_app``.

    Attributes
    ----------
    experiment : str
        The experiment whose share is read and mirrored to.
    base_directory : Path or str, optional
        Share-root override, for tests.
    store : NotesStore, optional
        The commentary store. ``None`` means a read-only logbook: no entry
        routes, no attachment routes.
    attachments : AttachmentStore, optional
        Uploaded bytes, beside the database. Present exactly when ``store`` is.
    templates : Jinja2Templates
        The page templates, with the logbook's filters installed.
    seeds : SeedTemplates
        The type buttons — seed templates read from the configs checkout.
        Empty when no directory was given.
    type_poster : TypePoster, optional
        The portal's scan types and each scan's last post
        (:mod:`geecs_logbook.type_posts`). ``None`` without ``--portal-url``:
        no type picker, no type verbs.
    """

    experiment: str
    base_directory: Optional[Union[Path, str]]
    store: Optional[NotesStore]
    attachments: Optional[AttachmentStore]
    templates: Jinja2Templates
    seeds: SeedTemplates
    type_poster: Optional[TypePoster] = None
    _last_sync: dict = field(default_factory=lambda: {"at": 0.0})
    _share_stamps: dict = field(default_factory=dict)
    _share_locks: dict = field(default_factory=dict)
    _share_reading: dict = field(default_factory=dict)
    _share_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def writable(self) -> bool:
        """Whether this logbook takes entries."""
        return self.store is not None

    def load_day(self, day: date) -> DaySummary:
        """Read one day off the share, turning share trouble into an honest 503."""
        try:
            return read_day(day, self.experiment, base_directory=self.base_directory)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("reading %s failed", day)
            raise HTTPException(
                status_code=503, detail=f"data share unavailable: {exc}"
            ) from exc

    def share_stamp(self, day: date) -> tuple[str, int]:
        """Return a hash of one day's scan summaries and their count, shared for ``SHARE_STAMP_TTL_S``."""
        digest, count, _ = self._shared(day)
        return digest, count

    def shared_day(self, day: date) -> tuple[DaySummary, str]:
        """Return one day's summary and its digest, from the same shared read as the stamp.

        The day page reads through here, so the refetch every open page
        makes when the stamp moves costs no share read of its own: the poll
        that saw the change has just read the day.
        """
        digest, _, summary = self._shared(day)
        return summary, digest

    def _shared(self, day: date) -> tuple[str, int, DaySummary]:
        """Read one day off the share at most once per ``SHARE_STAMP_TTL_S``, shared across requests.

        The hash covers every derived fact the day page draws (the whole
        :class:`DaySummary`), so a new scan folder, a scan finalising or its
        s-file arriving all move it.

        The share is read for a day at most once per window, however many
        viewers poll: misses for one day are serialised, and a poll that
        arrives while a read is running answers from the last result
        instead of waiting, or waits for the read if that result was older
        than ``SHARE_STALE_S`` when the read began (or there is none). A
        re-read running longer than ``SHARE_STALE_S`` is taken to be hung:
        polls, waiting ones included, get a 503. The window
        starts when the read *ends*, so a slow share does not expire its
        own result; and a failed read is remembered too, so a broken mount
        costs one timeout per window rather than one per poll (the honest
        503 of :meth:`load_day`, raised again for each poll in the window).
        """
        with self._share_lock:
            lock = self._share_locks.setdefault(day, threading.Lock())
            last = self._share_stamps.get(day)
            reading = self._share_reading.get(day)
        now = time.monotonic()
        began = now if reading is None else reading
        young = last is not None and began - last[0] <= SHARE_STALE_S
        # A read already running for this day: answer from a young last result
        # rather than queue behind it, so polls do not pile up on a hung mount.
        # An old one waits, but only until the read counts as hung.
        wait = 0.0 if young else max(0.0, began + SHARE_STALE_S - now)
        if not lock.acquire(timeout=-1 if last is None else wait):
            if not young or now - began > SHARE_STALE_S:
                raise HTTPException(
                    status_code=503,
                    detail="data share unavailable: a read of this day has not returned",
                )
            return _replay(last[1])
        try:
            hit = self._share_stamps.get(day)
            if hit is not None and time.monotonic() - hit[0] < SHARE_STAMP_TTL_S:
                return _replay(hit[1])
            with self._share_lock:
                self._share_reading[day] = time.monotonic()
            try:
                summary = self.load_day(day)
                result: object = (summary_digest(summary), len(summary.scans), summary)
            except HTTPException as exc:
                result = exc
            done = time.monotonic()
            with self._share_lock:
                self._share_reading.pop(day, None)
                self._share_stamps[day] = (done, result)
                # Keep the memo to the days being watched, not every day asked.
                # A day whose read is still running is being watched: its
                # memo and lock stay, or polls would pile up behind a second read.
                for old, v in list(self._share_stamps.items()):
                    held = self._share_locks.get(old)
                    if done - v[0] > 60.0 and not (held and held.locked()):
                        self._share_stamps.pop(old, None)
                        self._share_locks.pop(old, None)
            return _replay(result)
        finally:
            lock.release()

    def maybe_sync(self) -> None:
        """Pay the store's mirror debt, at most every ``SYNC_INTERVAL_S``."""
        if self.store is None:
            return
        now = time.monotonic()
        if now - self._last_sync["at"] < SYNC_INTERVAL_S:
            return
        self._last_sync["at"] = now
        try:
            written, deferred = mirror.sync(
                self.store, self.experiment, self.base_directory, self.attachments
            )
            if written or deferred:
                logger.info("mirror sync: %d written, %d deferred", written, deferred)
        except Exception:
            logger.exception("mirror sync failed")

    def rendered(
        self, request: Request, entries: Iterable[LogEntry]
    ) -> list[RenderedEntry]:
        """Render entries' bodies for a page, attachment links pointed at us."""
        if self.store is None:
            return []
        base = attachment_base(request)
        refs = entry_base(request)
        return [
            RenderedEntry(
                e,
                render_markdown(e.body_md, attachment_base=base, entry_base=refs),
                summarize(e.body_md),
            )
            for e in entries
        ]

    def page_seeds(self, book: str) -> PageSeeds:
        """What a page needs to draw type buttons and label stored entries."""
        return self.seeds.for_page(book)

    def mirror(self, entry_id: str) -> None:
        """Try to land one entry on the share; defer quietly if it cannot."""
        assert self.store is not None
        try:
            mirror.mirror_one(
                self.store,
                entry_id,
                self.experiment,
                self.base_directory,
                self.attachments,
            )
        except mirror.MirrorUnavailable as exc:
            logger.info("mirror deferred for %s: %s", entry_id, exc)
            self.store.mark_deferred(entry_id)
        except Exception:
            logger.exception("mirror failed for %s; deferred", entry_id)
            self.store.mark_deferred(entry_id)


# --------------------------------------------------------------- helpers


def parse_day(raw: str) -> date:
    """Parse a ``YYYY-MM-DD`` path segment, or 400."""
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"day must be YYYY-MM-DD, got {raw!r}"
        ) from exc


def parse_month(raw: str) -> date:
    """Parse a ``YYYY-MM`` path segment into its first day, or 400."""
    try:
        if not re.fullmatch(r"\d{4}-\d{2}", raw):  # strptime takes "2026-9"
            raise ValueError(raw)
        first = datetime.strptime(raw, "%Y-%m").date()
        if not 1 < first.year < 9999:  # prev/next month must exist too
            raise ValueError(raw)
        return first
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"month must be YYYY-MM, got {raw!r}"
        ) from exc


def month_last_day(first: date) -> date:
    """Return the last date of the month ``first`` starts."""
    return first.replace(day=calendar.monthrange(first.year, first.month)[1])


def month_step(first: date, months: int) -> date:
    """Return the first day of the month ``months`` away from ``first``."""
    index = first.year * 12 + (first.month - 1) + months
    return date(index // 12, index % 12 + 1, 1)


def rail_days(centre: date) -> list[date]:
    """Return the dates offered as quick links in the rail, newest first.

    Centred on the shown date rather than trailing it, so stepping forward
    is as easy as stepping back; the date picker covers anything outside
    this window.
    """
    half = RAIL_SPAN // 2
    return [centre + timedelta(days=half - offset) for offset in range(RAIL_SPAN)]


def initials(name: str) -> str:
    """Two letters for an avatar: first and last word, or the first two."""
    parts = [p for p in str(name).replace(".", " ").split() if p]
    if not parts:
        return "??"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def shown_editor(entry: LogEntry) -> str:
    """Who an entry's "edited by" names: "" for its author or the portal's poster.

    The portal writes a scan type's plots into a note signed by the
    operator and fills its body under the editor ``type-plots``
    (:data:`~geecs_logbook.scan_type.POSTER`): that is the note being
    written, not someone else's edit, so it is not named.
    """
    editor = entry.edited_by or ""
    return "" if editor in (entry.author, POSTER) else editor


def attachment_base(request: Request) -> str:
    """The serving prefix a body's relative ``attachments/…`` links map onto.

    Built from the route's own URL so it is right under any mount prefix
    or reverse-proxy ``root_path``. The relative link already carries the
    entry id and filename, so the base is the route's root.
    """
    full = request.url_for("_attachment", entry_id="X", filename="Y").path
    return full[: -len("/X/Y")]


def entry_base(request: Request) -> str:
    """The permalink prefix a body's relative ``entry/<id>`` links map onto.

    Built from the route's own URL, like :func:`attachment_base`, so a
    cross-reference is right under any mount prefix. The route exists only
    where a store does, which is also the only place a body is rendered.
    """
    full = request.url_for("_permalink", entry_id="X").path
    return full[: -len("/X")]


def api_base(request: Request) -> str:
    """``/api`` under whatever prefix the proxy mounted us at."""
    probe = request.url_for("_entries_json", day="0000-00-00").path
    return probe[: -len("/day/0000-00-00/entries")]


def month_url(request: Request, day: date, *, anchor: bool = False) -> str:
    """The month page holding ``day``; with ``anchor``, its day heading."""
    path = request.url_for("_month_page", month=day.strftime("%Y-%m")).path
    return f"{path}#day-{day.isoformat()}" if anchor else path
