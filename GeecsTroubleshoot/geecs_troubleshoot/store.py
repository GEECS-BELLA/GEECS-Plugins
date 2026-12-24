"""The cases on disk: one SQLite file in the state folder, a case per row as its JSON."""

from __future__ import annotations

import datetime as dt
import logging
import sqlite3
from pathlib import Path
from typing import Optional

from geecs_troubleshoot.models import Case

logger = logging.getLogger(__name__)


class Store:
    """The cases. Called from the event loop alone, so two requests never interleave inside a call."""

    def __init__(self, path: Path) -> None:
        # opened before the event loop starts, which may be another thread's
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, key TEXT NOT NULL, created_at TEXT NOT NULL, open INTEGER NOT NULL, body TEXT NOT NULL)")  # fmt: skip
        self._db.execute("CREATE INDEX IF NOT EXISTS by_key ON cases (key, created_at)")

    def close(self) -> None:
        """Close the file."""
        self._db.close()

    @staticmethod
    def key(case: Case) -> str:
        """What makes two reports the same: the subject, the problem and the scan."""
        return "|".join((case.experiment, case.subject.kind, case.subject.name, case.problem, case.scan or ""))  # fmt: skip

    def save(self, case: Case) -> None:
        """Write the case; it stays ``open`` until it is checked and posted, its restarts too."""
        unfinished = case.status == "checking" or case.entry_id is None or any(r.owed or not r.over for r in case.restarts)  # fmt: skip
        row = (case.id, self.key(case), case.created_at.astimezone(dt.timezone.utc).isoformat(), int(unfinished), case.model_dump_json())  # fmt: skip
        with self._db:
            self._db.execute("INSERT OR REPLACE INTO cases VALUES (?, ?, ?, ?, ?)", row)

    def get(self, id: str) -> Optional[Case]:
        """One case."""
        return self._one("SELECT body FROM cases WHERE id = ?", (id,))

    def same_since(self, case: Case, since: dt.datetime) -> Optional[Case]:
        """The newest case of the same report since then."""
        stamp = since.astimezone(dt.timezone.utc).isoformat()
        return self._one("SELECT body FROM cases WHERE key = ? AND created_at >= ? ORDER BY created_at DESC LIMIT 1", (self.key(case), stamp))  # fmt: skip

    def unfinished(self) -> list[Case]:
        """The cases still to check or to post, oldest first."""
        cases = []
        for id, body in self._db.execute("SELECT id, body FROM cases WHERE open = 1 ORDER BY created_at"):  # fmt: skip
            try:
                cases.append(Case.model_validate_json(body))
            except ValueError:  # an older version's: it must not hold up the rest
                logger.exception("case %s could not be read", id)
        return cases

    def _one(self, sql: str, args: tuple[str, ...]) -> Optional[Case]:
        row = self._db.execute(sql, args).fetchone()
        return Case.model_validate_json(row[0]) if row else None
