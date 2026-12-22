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

    def test_require_empty_section_is_checked_under_the_lock(
        self, store: NotesStore
    ) -> None:
        from geecs_logbook.store import SectionStartedError

        kw = {"day": DAY, "author": "a", "body_md": "x", "section": "calibrations"}
        store.create(**kw, require_empty_section=True)
        with pytest.raises(SectionStartedError):
            store.create(**kw, require_empty_section=True)
        store.create(
            day=DAY,
            author="a",
            body_md="x",
            section="summary",
            require_empty_section=True,
        )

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
        first_scan = re.search(r'<details class="panel scan"', page)
        assert first_scan is not None and pos[-1] < first_scan.start()

    def test_each_section_folds_and_collapse_all_reaches_it(
        self, writable: TestClient
    ) -> None:
        """The sections are <details> (shut until opened), counted, and in Expand All's set."""
        for _ in range(2):
            writable.post(
                "/api/entries",
                json={
                    "day": DAY,
                    "author": "a",
                    "body_md": "x",
                    "section": "calibrations",
                },
            ).raise_for_status()
        page = writable.get(f"/day/{DAY}").text
        for key in ("day", "summary", "calibrations"):
            assert (
                f'<details class="panel daysec section-{key}" id="section-{key}">'
                in page
            )
        cal = page.index('id="section-calibrations"')
        assert page.index('<span class="seccount">2 notes</span>', cal) > cal
        assert "/static/fold.js" in page
        fold = (
            Path(__file__).resolve().parents[1] / "geecs_logbook/static/fold.js"
        ).read_text()
        assert '"details.daysec, details.scan' in fold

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


PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def _cal(client: TestClient, day: str, body: str = "beamsplitter 50:50") -> dict:
    r = client.post(
        "/api/entries",
        json={
            "day": day,
            "author": "R. Op",
            "body_md": body,
            "section": "calibrations",
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


class TestCopyForward:
    """A day's Calibrations start as a copy of the last run's."""

    def test_copies_from_the_latest_earlier_day(self, writable: TestClient) -> None:
        _cal(writable, "2026-09-01", "old")
        src = _cal(writable, "2026-09-08", "beamsplitter 50:50")
        _cal(writable, "2026-09-20", "later, never the source")
        r = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "T. New"}
        )
        assert r.status_code == 201, r.text
        [copy] = r.json()
        assert copy["day"] == DAY and copy["section"] == "calibrations"
        assert copy["author"] == "T. New" and copy["entry_id"] != src["entry_id"]
        assert copy["body_md"] == (
            f"beamsplitter 50:50\n\n*Copied from [2026-09-08](entry/{src['entry_id']}).*"
        )

    def test_a_copy_of_a_copy_carries_one_provenance_line(
        self, writable: TestClient
    ) -> None:
        _cal(writable, "2026-09-08")
        writable.post(
            "/api/day/2026-09-10/sections/calibrations/copy", json={"author": "a"}
        )
        [second] = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        ).json()
        assert second["body_md"].count("Copied from") == 1
        assert second["body_md"].startswith(
            "beamsplitter 50:50\n\n*Copied from [2026-09-10]"
        )

    def test_attachments_are_copied_and_relinked(self, writable: TestClient) -> None:
        src = _cal(writable, "2026-09-08")
        up = writable.post(
            f"/api/entries/{src['entry_id']}/attachments",
            files={"file": ("ghost.png", PNG, "image/png")},
        )
        assert up.status_code == 201, up.text
        link = f"attachments/{src['entry_id']}/ghost.png"
        writable.patch(
            f"/api/entries/{src['entry_id']}",
            json={
                "body_md": f"ghost um/px 5.9\n\n![]({link})",
                "editor": "R. Op",
                "expected_version": 2,
            },
        ).raise_for_status()
        [copy] = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        ).json()
        new_link = f"attachments/{copy['entry_id']}/ghost.png"
        assert new_link in copy["body_md"] and link not in copy["body_md"]
        assert [a["filename"] for a in copy["attachments"]] == ["ghost.png"]
        served = writable.get(f"/{new_link}")
        assert served.status_code == 200 and served.content == PNG

    def test_a_sheet_of_items_is_copied_in_order_and_folds_to_labels(
        self, writable: TestClient
    ) -> None:
        """One note per calibration: the copy keeps the order, and each still folds to its label."""
        from geecs_logbook.render import summarize

        labels = ["Beamsplitter", "1BL Ghost", "HPD"]
        for label in labels:
            _cal(writable, "2026-09-08", f"### {label}\n\nvalue")
        copies = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        ).json()
        assert [summarize(c["body_md"]) for c in copies] == labels
        listed = writable.get(f"/api/day/{DAY}/entries").json()
        assert [e["entry_id"] for e in listed] == [c["entry_id"] for c in copies]

    def test_an_edit_below_the_line_does_not_stack_lines(
        self, writable: TestClient
    ) -> None:
        """An update written after the provenance line still loses the old line."""
        _cal(writable, "2026-09-08", "50:50")
        [first] = writable.post(
            "/api/day/2026-09-10/sections/calibrations/copy", json={"author": "a"}
        ).json()
        writable.patch(
            f"/api/entries/{first['entry_id']}",
            json={
                "body_md": first["body_md"] + "\n\nupdated: 60:40",
                "editor": "a",
                "expected_version": first["version"],
            },
        ).raise_for_status()
        [second] = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        ).json()
        assert second["body_md"].count("Copied from") == 1
        assert second["body_md"].startswith(
            "50:50\n\nupdated: 60:40\n\n*Copied from [2026-09-10]"
        )

    def test_a_printouts_blank_lines_survive_the_copy(
        self, writable: TestClient
    ) -> None:
        body = "### APL\n\n```\n== A ==\nr: 660\n\n\n\n== B ==\nr: 660\n```"
        _cal(writable, "2026-09-08", body)
        writable.post(
            "/api/day/2026-09-10/sections/calibrations/copy", json={"author": "a"}
        )
        [copy] = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        ).json()
        assert copy["body_md"].startswith(body + "\n\n*Copied from [2026-09-10]")

    def test_the_first_cuts_leading_line_is_dropped(self, writable: TestClient) -> None:
        _cal(
            writable,
            "2026-09-08",
            "Copied from [2026-09-01](entry/abcdef123456).\n\n50:50",
        )
        [copy] = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        ).json()
        assert copy["body_md"].startswith("50:50\n\n*Copied from [2026-09-08]")
        assert copy["body_md"].count("Copied from") == 1

    def test_an_agent_draft_is_not_copied(self, writable: TestClient) -> None:
        """A copy must not keep an agent's draft for a person."""
        kept = _cal(writable, "2026-09-08", "kept sheet")
        r = writable.post(
            "/api/entries",
            json={
                "day": "2026-09-08",
                "author": "osprey",
                "body_md": "agent guess",
                "section": "calibrations",
                "kind": "agent_draft",
                "status": "draft",
            },
        )
        assert r.status_code == 201, r.text
        copies = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        ).json()
        assert [c["body_md"].split("\n\n", 1)[0] for c in copies] == ["kept sheet"]
        assert copies[0]["body_md"].endswith(
            f"*Copied from [2026-09-08](entry/{kept['entry_id']}).*"
        )

    def test_only_drafts_is_a_404(self, writable: TestClient) -> None:
        writable.post(
            "/api/entries",
            json={
                "day": "2026-09-08",
                "author": "osprey",
                "body_md": "x",
                "section": "calibrations",
                "kind": "agent_draft",
                "status": "draft",
            },
        ).raise_for_status()
        r = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        )
        assert r.status_code == 404

    def test_refuses_to_double_a_sheet(self, writable: TestClient) -> None:
        _cal(writable, "2026-09-08")
        _cal(writable, DAY)
        r = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        )
        assert r.status_code == 409

    def test_nothing_earlier_is_a_404(self, writable: TestClient) -> None:
        _cal(writable, "2026-09-20")
        r = writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        )
        assert r.status_code == 404

    def test_the_page_offers_the_copy_only_while_empty(
        self, writable: TestClient
    ) -> None:
        assert "data-copy-section" not in writable.get(f"/day/{DAY}").text
        _cal(writable, "2026-09-08")
        page = writable.get(f"/day/{DAY}").text
        assert 'data-from="2026-09-08"' in page and "Copy from 2026-09-08" in page
        writable.post(
            f"/api/day/{DAY}/sections/calibrations/copy", json={"author": "a"}
        )
        assert "data-copy-section" not in writable.get(f"/day/{DAY}").text
