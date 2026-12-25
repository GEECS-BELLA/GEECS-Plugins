"""One GEECS DB read, cached until told to forget it."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, Generic, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CachedDbRead(Generic[T]):
    """One GEECS DB read, kept after the first success until :meth:`forget`; a failure is reported, not kept.

    Shared by every DB-backed list (the device list, the scan-log picker), so
    the caching and failure rule exist once: the worker reads the same roster
    at environment open, so each list is read again at a reopen
    (``ScannerService.reopen_environment``), never polled.
    """

    def __init__(self, read: Callable[[Any], T], *, what: str, db: Any = None) -> None:
        self._read = read
        self._what = what
        self._db = db  # the GeecsDb class; tests inject a double
        self._cache: T | None = None
        self._stale = False
        self._lock = threading.Lock()

    def get(self) -> tuple[T | None, str]:
        """``(value, "")``, or why the DB did not answer beside the value kept from before (``None``: none)."""
        with self._lock:
            if self._cache is not None and not self._stale:
                return self._cache, ""
            try:
                db = self._db
                if db is None:
                    from geecs_core.db import GeecsDb

                    db = GeecsDb
                value = self._read(db)
            except Exception as exc:  # noqa: BLE001 — the DB is a remote service; say so, retry next time
                logger.warning("%s unavailable from the GEECS DB: %s", self._what, exc)
                kept = "; showing the list read before" if self._cache is not None else ""  # fmt: skip
                return self._cache, f"GEECS DB: {exc}{kept}"
            self._cache, self._stale = value, False
            return value, ""

    def forget(self) -> None:
        """Read the DB again on the next request; what is kept stands until a read succeeds."""
        with self._lock:
            self._stale = True
