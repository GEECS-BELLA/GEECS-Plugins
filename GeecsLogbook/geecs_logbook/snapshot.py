"""Save each day page as one self-contained HTML file in the logbook tree.

A reader who can reach the data share but not this service (off site, over
the share's own NAT) opens ``{experiment}/logbook/Y/M/D/day.html`` in a
browser and reads the day: the scans, the notes, the images. The file is
drawn by the service itself (``GET /day/{d}?snapshot=1``: no composers, no
live updates, no lookup panel, no calendar) and then made to stand alone:

- every stylesheet and script the page links is inlined, so nothing is
  fetched from the service;
- an attachment link becomes the relative path of the copy the mirror
  already keeps beside the note's markdown, so images resolve from the
  share;
- a link to another day, or a permalink to a note on another day, becomes
  the relative path of that day's ``day.html``, written whether or not that
  file exists yet (a page is redrawn only when its own day changes); a
  link the share cannot serve (an ops note) loses its ``href`` rather than
  pointing at a host the reader cannot reach.

``logbook/index.html`` lists every day with a snapshot, newest first.

The writer runs in the service's process, on a thread, and reads the
service over HTTP like any client (:class:`Snapshotter` takes a ``fetch``
callable so tests pass the app's own test client). Each tick checks a few
days — today, yesterday, every day the change feed says a note moved on
since the writer was built, and every day still owed — and redraws a day
only when its stamp moved. A day not finished (an image not on the share
yet, an error, the share down before it was reached) is owed: written if
it can be, and checked every tick until it is complete. A day with no
scan folder and no scans-book note is not saved (the page draws no ops
notes).

Writes stay in the logbook's own tree: the day root comes from
:func:`geecs_logbook.mirror.logbook_root`, which refuses anything else and
needs the experiment directory to exist first; a directory is made only
under it.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional, Union
from urllib.parse import quote, unquote

from geecs_logbook import _fs, mirror
from geecs_schemas.log_entry import LogEntry

logger = logging.getLogger(__name__)

#: The file each day's snapshot is written to, in the day's logbook folder.
DAY_FILE = "day.html"
#: The listing of every snapshot, at the top of the logbook tree.
INDEX_FILE = "index.html"

#: ``fetch(path, headers) -> (status, body)``: one GET against the service.
Fetch = Callable[[str, dict[str, str]], tuple[int, bytes]]

_STYLESHEET = re.compile(r'<link rel="stylesheet" href="([^"]+)">')
_SCRIPT = re.compile(r'<script src="([^"]+)"(?: defer)?></script>')
#: Attributes that carry a URL into the service (nav.js steps by data-*).
_URL_ATTR = re.compile(
    r'\s(href|src|data-prev|data-next|data-today|data-api|data-entry-base)="([^"]*)"'
)
_DAY_PATH = re.compile(r"/day/(\d{4}-\d{1,2}-\d{1,2})$")
_ENTRY_PATH = re.compile(r"/entry/([0-9a-z]+)$")
_ATTACHMENT_PATH = re.compile(r"/attachments/([0-9a-z]+)/([^/]+)$")


def loopback_url(host: str, port: int) -> str:
    """Where this process answers itself: loopback for a wildcard bind, else the bind."""
    if host in ("", "0.0.0.0"):
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def urllib_fetch(base_url: str, timeout: float = 60.0) -> Fetch:
    """Return a :data:`Fetch` that GETs ``base_url + path`` with the standard library."""

    def fetch(path: str, headers: dict[str, str]) -> tuple[int, bytes]:
        req = urllib.request.Request(base_url + path, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                return res.status, res.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read() or b""

    return fetch


@dataclass
class Snapshotter:
    """Draw days through the service and write them, standalone, to the share.

    Parameters
    ----------
    fetch : Fetch
        One GET against the service; paths are given with ``root``.
    experiment : str
        The experiment whose logbook tree the files go into.
    base_directory : Path or str, optional
        Override the configured data-share root. Used by tests.
    root : str
        The service's mount prefix (``--root-path``), "" at the root.
    backfill_days : int
        How many days before today the first tick checks, besides the
        days the change feed names.
    """

    fetch: Fetch
    experiment: str
    base_directory: Optional[Union[Path, str]] = None
    root: str = ""
    backfill_days: int = 0
    #: The stamp each day was last written at, complete (images present).
    _written: dict[str, str] = field(default_factory=dict)
    #: The change feed's resume point: an aware ISO time, then a cursor.
    #: Taken when the writer is built, so a note edited before the first
    #: tick is in the first tick's feed.
    _since: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    _cursor: Optional[str] = None
    #: Days owed a redraw: written incomplete, failed, or not reached.
    _pending: set[date] = field(default_factory=set)
    _first: bool = True
    _index_owed: bool = False
    _assets: dict[str, str] = field(default_factory=dict)
    _entries: dict[str, Optional[LogEntry]] = field(default_factory=dict)

    # ------------------------------------------------------------ the tick

    def tick(self, today: Optional[date] = None) -> list[str]:
        """Redraw every day worth checking whose stamp moved; return the days written."""
        today = today or date.today()
        days = {today, today - timedelta(days=1)} | self._pending
        if self._first:
            days.update(
                today - timedelta(days=n) for n in range(self.backfill_days + 1)
            )
            self._first = False
        days.update(self._changed_days())
        self._entries.clear()
        self._assets.clear()  # a redeploy may change them; a tick reads each once
        written = []
        order = sorted(days)
        for i, d in enumerate(order):
            try:
                state = self.snapshot_day(d)
            except mirror.MirrorUnavailable as exc:
                # The share is down: every day not reached is still owed.
                logger.info("snapshots deferred from %s: %s", d, exc)
                self._pending.update(order[i:])
                return written
            except Exception:
                logger.exception("snapshot of %s failed", d)
                self._pending.add(d)
                continue
            if state is not None:
                written.append(d.isoformat())
                self._index_owed = self._index_owed or state
        if self._index_owed:
            self.write_index()
            self._index_owed = False
        return written

    def _changed_days(self) -> set[date]:
        """Days on which a note moved since the last tick (the change feed)."""
        days: set[date] = set()
        while True:
            if self._cursor:
                query = f"cursor={quote(self._cursor)}"
            else:
                query = f"since={quote(self._since)}"
            status, body = self.fetch(f"{self.root}/api/entries?{query}", {})
            if status != 200:
                return days
            page = json.loads(body)
            for raw in page["entries"]:
                days.add(date.fromisoformat(raw["day"]))
                self._since = raw["updated_at"]
            self._cursor = page.get("next_cursor")
            if not self._cursor:
                return days

    # ------------------------------------------------------------- one day

    def snapshot_day(self, day: date) -> Optional[bool]:
        """Write one day's snapshot if it changed.

        Returns None when nothing was written (unchanged, or nothing the
        scans book draws), else whether the file is new (the index lists
        it). A day that could not be finished — the service answered an
        error, or an image is not on the share yet — is kept in
        ``_pending`` and checked again every tick until it is.
        """
        key = day.isoformat()
        status, body = self.fetch(f"{self.root}/api/day/{key}/stamp", {})
        if status != 200:
            self._pending.add(day)
            return None
        stamp = json.loads(body)
        if self._written.get(key) == stamp["stamp"] or not self._draws_anything(
            key, stamp
        ):
            self._pending.discard(day)
            return None
        day_root = mirror.logbook_root(day, self.experiment, self.base_directory)
        target = day_root / DAY_FILE
        status, page = self.fetch(f"{self.root}/day/{key}?snapshot=1", {})
        if status != 200:
            self._pending.add(day)
            return None
        missing: list[Path] = []
        text = self._standalone(page.decode("utf-8"), day, day_root, missing)
        is_new = not target.exists()
        # logbook_root checked the experiment directory and the tree's shape:
        # the deepest thing this can make is the day's own logbook folder.
        day_root.mkdir(parents=True, exist_ok=True)
        _fs.replace_with(target, text.encode("utf-8"))
        if missing:
            logger.info(
                "snapshot of %s written with %d image(s) not on the share yet; "
                "redrawn next tick",
                key,
                len(missing),
            )
            self._written.pop(key, None)
            self._pending.add(day)
        else:
            self._written[key] = stamp["stamp"]
            self._pending.discard(day)
        return is_new

    def _draws_anything(self, key: str, stamp: dict) -> bool:
        """A scan folder or a scans-book note: the stamp's entries count both books."""
        if stamp["scans"]:
            return True
        if not stamp["entries"]:
            return False
        status, body = self.fetch(f"{self.root}/api/day/{key}/entries?book=scans", {})
        return status != 200 or bool(json.loads(body))

    # ------------------------------------------------------- making it stand

    def _standalone(
        self, page: str, day: date, day_root: Path, missing: list[Path]
    ) -> str:
        page = _STYLESHEET.sub(lambda m: self._inline(m.group(1), "style"), page)
        page = _SCRIPT.sub(lambda m: self._inline(m.group(1), "script"), page)

        def url_attr(m: re.Match[str]) -> str:
            name, value = m.group(1), html.unescape(m.group(2))
            new = self._link(value, day, day_root, missing)
            if new is None:
                return f' {name}=""' if name.startswith("data-") else ""
            return f' {name}="{html.escape(new, quote=True)}"'

        return _URL_ATTR.sub(url_attr, page)

    def _inline(self, path: str, tag: str) -> str:
        """The asset's text in a ``<style>`` or ``<script>`` element."""
        if path not in self._assets:
            status, body = self.fetch(path, {})
            text = body.decode("utf-8") if status == 200 else ""
            if status != 200:
                logger.warning("snapshot: asset %s answered %s", path, status)
            # The one sequence that would end the element early.
            self._assets[path] = re.sub(rf"</({tag})", r"<\\/\1", text, flags=re.I)
        return f"<{tag}>{self._assets[path]}</{tag}>"

    def _link(
        self, value: str, day: date, day_root: Path, missing: list[Path]
    ) -> Optional[str]:
        """A URL the file can follow from the share, or None to drop it."""
        if not value or value.startswith("#") or re.match(r"[a-z]+:", value):
            return value  # a fragment, or an absolute link off the service
        if not value.startswith("/"):
            return value
        path, _, frag = value.partition("#")
        if self.root and path.startswith(self.root):
            path = path[len(self.root) :]
        if m := _ATTACHMENT_PATH.search(path):
            return self._attachment(m.group(1), unquote(m.group(2)), day_root, missing)
        if m := _ENTRY_PATH.search(path):
            entry = self._entry(m.group(1))
            if entry is None or entry.book != "scans":
                return None
            return self._day_link(
                date.fromisoformat(entry.day), day, f"entry-{entry.entry_id}"
            )
        if m := _DAY_PATH.search(path):
            try:
                other = date.fromisoformat(m.group(1))
            except ValueError:
                return None
            return self._day_link(other, day, frag)
        return None

    def _attachment(
        self, entry_id: str, filename: str, day_root: Path, missing: list[Path]
    ) -> Optional[str]:
        """The mirror's copy of an attachment, relative to this day's folder."""
        entry = self._entry(entry_id)
        if entry is None:
            return None
        owner_root = mirror.logbook_root(
            entry.day, self.experiment, self.base_directory
        )
        file = mirror.entry_dir(entry, owner_root) / mirror.attachment_link(
            entry, filename
        )
        if not file.is_file():
            # Owed only if the service has the bytes for the mirror to copy;
            # a link to a file never uploaded would keep the day owed forever.
            status, _ = self.fetch(
                f"{self.root}/attachments/{entry_id}/{quote(filename)}", {}
            )
            if status == 404:  # an error is not proof: owed, retried
                return None
            missing.append(file)
        return quote(os.path.relpath(file, day_root))

    def _day_link(self, other: date, day: date, frag: str) -> str:
        """``#frag`` on this day, else the relative path of that day's ``day.html``.

        Written whether or not that file exists yet: a page is redrawn only
        when its own day changes, so a link written only to days already
        saved would leave every page with no way forward. The worst a reader
        meets is the share's own "file not found" for a day nobody wrote in.
        """
        tail = f"#{frag}" if frag else ""
        if other == day:
            return tail or DAY_FILE
        here = mirror.logbook_root(day, self.experiment, self.base_directory)
        there = mirror.logbook_root(other, self.experiment, self.base_directory)
        return quote(os.path.relpath(there / DAY_FILE, here)) + tail

    def _entry(self, entry_id: str) -> Optional[LogEntry]:
        if entry_id not in self._entries:
            status, body = self.fetch(f"{self.root}/api/entries/{entry_id}", {})
            self._entries[entry_id] = (
                LogEntry.model_validate_json(body) if status == 200 else None
            )
        return self._entries[entry_id]

    # ----------------------------------------------------------- the index

    def write_index(self) -> Optional[Path]:
        """Rewrite ``logbook/index.html``: every day with a snapshot, newest first."""
        probe = mirror.logbook_root(date.today(), self.experiment, self.base_directory)
        tree = probe.parents[2]
        if not tree.is_dir():
            return None
        days = sorted(tree.glob(f"Y*/*/*/{DAY_FILE}"), reverse=True)
        rows = "\n".join(
            f'<li><a href="{quote(str(p.relative_to(tree)))}">{html.escape(p.parent.name)}</a></li>'
            for p in days
        )
        page = (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            f"<title>Scan Log — {html.escape(self.experiment)}</title></head>\n"
            f"<body><h1>Scan Log — {html.escape(self.experiment)}</h1>\n"
            "<p>Read-only snapshots, saved by the logbook service. Each day is "
            "one file; the live logbook is the record.</p>\n"
            f"<ul>\n{rows}\n</ul></body></html>\n"
        )
        target = tree / INDEX_FILE
        _fs.replace_with(target, page.encode("utf-8"))
        return target


def run_forever(
    snapshotter: Snapshotter, interval_s: float, stop: threading.Event
) -> None:
    """Tick every ``interval_s`` seconds until ``stop`` is set; never raise."""
    while not stop.wait(interval_s):
        try:
            written = snapshotter.tick()
            if written:
                logger.info("snapshots written: %s", ", ".join(written))
        except Exception:
            logger.exception("snapshot tick failed")


def start(
    snapshotter: Snapshotter, interval_s: float
) -> tuple[threading.Thread, threading.Event]:
    """Start the snapshot thread (a daemon: it dies with the service)."""
    stop = threading.Event()
    thread = threading.Thread(
        target=run_forever,
        args=(snapshotter, interval_s, stop),
        name="logbook-snapshot",
        daemon=True,
    )
    thread.start()
    return thread, stop
