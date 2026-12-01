"""The day's named sections: Summary and Calibrations under the Day intro."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_schemas.log_entry import LogEntry
from pydantic import ValidationError

from geecs_logbook import mirror
from geecs_logbook.app import create_app
from geecs_logbook.store import NotesStore

DAY = "2026-09-11"


@pytest.fixture
def store(tmp_path: Path) -> NotesStore:
    return NotesStore(tmp_path / "notes.db")


@pytest.fixture
def writable(share: Path, tmp_path: Path) -> TestClient:
    app = create_app("Undulator", base_directory=share, notes_db=tmp_path / "notes.db")
    return TestClient(app)


class TestSchema:
    """A section is a property of a scans-book day-level entry only."""

    def _entry(self, **kw: object) -> LogEntry:
        base = {
            "entry_id": "abc",
            "day": DAY,
            "author": "a",
            "created_at": "2026-09-11T10:00:00+00:00",
            "updated_at": "2026-09-11T10:00:00+00:00",
        }
        base.update(kw)
        return LogEntry.model_validate(base)

    def test_anchor_is_the_section_name(self) -> None:
        assert self._entry(section="summary").anchor == "summary"
        assert self._entry(section="calibrations").anchor == "calibrations"
        assert self._entry().anchor == "day"

    @pytest.mark.parametrize(
        "kw", [{"scan": 3}, {"after": 2}, {"book": "ops"}], ids=str
    )
    def test_refused_off_a_scans_day(self, kw: dict) -> None:
        with pytest.raises(ValidationError, match="section"):
            self._entry(section="summary", **kw)

    def test_unknown_section_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            self._entry(section="misc")


class TestStore:
    def test_round_trips(self, store: NotesStore) -> None:
        e = store.create(day=DAY, author="a", body_md="x", section="calibrations")
        got = store.get(e.entry_id)
        assert got is not None and got.section == "calibrations"
        assert store.for_day(DAY) == [got]

    def test_refuses_a_section_on_a_scan(self, store: NotesStore) -> None:
        with pytest.raises(ValueError, match="section"):
            store.create(day=DAY, scan=2, author="a", body_md="x", section="summary")

    def test_an_old_file_gains_the_column(self, tmp_path: Path) -> None:
        """A store from before sections opens; its rows are Day intro entries."""
        path = tmp_path / "old.db"
        first = NotesStore(path)
        e = first.create(day=DAY, author="a", body_md="x")
        import sqlite3

        conn = sqlite3.connect(path)
        conn.execute("ALTER TABLE entries DROP COLUMN section")
        conn.commit()
        conn.close()
        again = NotesStore(path)
        got = again.get(e.entry_id)
        assert got is not None and got.section is None and got.anchor == "day"


class TestMirror:
    def test_a_section_has_its_own_folder(self, store: NotesStore, share: Path) -> None:
        root = mirror.logbook_root(DAY, "Undulator", base_directory=share)
        cal = store.create(day=DAY, author="a", body_md="x", section="calibrations")
        summ = store.create(day=DAY, author="a", body_md="x", section="summary")
        assert mirror.entry_path(cal, root).parent == root / "calibrations"
        assert mirror.entry_path(summ, root).parent == root / "summary"
        assert "section: calibrations" in mirror.render(cal)
        written = mirror.write_entry(cal, root)
        assert written.parent == root / "calibrations" and written.is_file()
        assert "logbook" in written.relative_to(share).parts


class TestPage:
    def test_order_intro_summary_calibrations_then_scans(
        self, writable: TestClient
    ) -> None:
        page = writable.get(f"/day/{DAY}").text
        pos = [page.index(s) for s in ("Day intro", ">Summary<", ">Calibrations<")]
        assert pos == sorted(pos)
        first_scan = re.search(r'class="panel scan"', page)
        assert first_scan is not None and pos[-1] < first_scan.start()

    def test_a_section_note_lands_in_its_panel(self, writable: TestClient) -> None:
        r = writable.post(
            "/api/entries",
            json={
                "day": DAY,
                "author": "a",
                "body_md": "beamsplitter 50:50",
                "section": "calibrations",
            },
        )
        assert r.status_code == 201, r.text
        assert r.json()["section"] == "calibrations"
        page = writable.get(f"/day/{DAY}").text
        cal = page.index('id="section-calibrations"')
        assert page.index("beamsplitter 50:50") > cal
        assert page.index('id="section-summary"') < cal
        # The composer in that panel sends its section.
        assert 'data-section="calibrations"' in page

    def test_ops_section_is_a_422(self, writable: TestClient) -> None:
        r = writable.post(
            "/api/entries",
            json={
                "day": DAY,
                "author": "a",
                "body_md": "x",
                "book": "ops",
                "section": "summary",
            },
        )
        assert r.status_code == 422
