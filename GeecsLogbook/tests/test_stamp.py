"""``GET /api/day/{day}/stamp``: the day page's cheap "has anything changed".

The stamp must move whenever anything the day page draws does — a note
created, edited, kept, deleted, an ops note on the same day, a new scan
folder, a scan finalising — and must not move otherwise, or the page's
live check would re-fetch for nothing. A matching ``If-None-Match`` is an
empty 304. A day with no folder is reported, never created.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_data_utils.testing import make_scan_folder

from geecs_logbook.app import create_app
from geecs_logbook.routes import _common

#: A finalised run's ScanInfo (the fields the reader needs).
SUCCESS_INI = """[Scan Info]
Scan No = {n}
ScanStartInfo = "stamp test"
Scan Parameter = "U_S1H Current"
ScanEndInfo = "success"
"""

DAY = "2026-09-11"
SCANS = ("Undulator", "Y2026", "09-Sep", "26_0911", "scans")


@pytest.fixture(autouse=True)
def _no_share_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the share on every request, so a test sees its own folder change."""
    monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 0.0)


@pytest.fixture
def writable(share: Path, tmp_path: Path) -> TestClient:
    """The app with a notes store."""
    return TestClient(
        create_app("Undulator", base_directory=share, notes_db=tmp_path / "notes.db")
    )


def stamp(client: TestClient, day: str = DAY) -> str:
    """The day's current stamp."""
    r = client.get(f"/api/day/{day}/stamp")
    assert r.status_code == 200, r.text
    assert r.headers["etag"] == f'"{r.json()["stamp"]}"'
    assert r.headers["cache-control"] == "no-cache"
    return r.json()["stamp"]


def post(client: TestClient, **body: object) -> dict:
    """Create an entry on DAY and return it."""
    r = client.post("/api/entries", json={"day": DAY, "author": "a", **body})
    r.raise_for_status()
    return r.json()


def test_it_is_stable_while_nothing_changes(writable: TestClient) -> None:
    """Two reads of an unchanged day agree, and count what is there."""
    a = stamp(writable)
    assert stamp(writable) == a
    body = writable.get(f"/api/day/{DAY}/stamp").json()
    assert body["day"] == DAY and body["entries"] == 0 and body["scans"] >= 1


def test_every_change_to_an_entry_moves_it(writable: TestClient) -> None:
    """Create, edit, keep and delete each move the stamp."""
    seen = {stamp(writable)}
    e = post(writable, body_md="first", kind="agent_analysis", status="draft")
    seen.add(stamp(writable))
    writable.patch(
        f"/api/entries/{e['entry_id']}",
        json={"body_md": "second", "editor": "b", "expected_version": e["version"]},
    ).raise_for_status()
    seen.add(stamp(writable))
    writable.post(
        f"/api/entries/{e['entry_id']}/status", json={"status": "kept"}
    ).raise_for_status()
    seen.add(stamp(writable))
    writable.delete(f"/api/entries/{e['entry_id']}").raise_for_status()
    seen.add(stamp(writable))
    assert len(seen) == 5, "every step must give a new stamp"
    assert writable.get(f"/api/day/{DAY}/stamp").json()["entries"] == 0


def test_an_ops_note_on_the_day_moves_it(writable: TestClient) -> None:
    """The day page shows the ops book's count, so an ops note is a change too."""
    before = stamp(writable)
    post(writable, book="ops", body_md="vacuum")
    assert stamp(writable) != before


def test_another_days_note_does_not(writable: TestClient) -> None:
    """A note on a different day leaves this day's stamp alone."""
    before = stamp(writable)
    writable.post(
        "/api/entries", json={"day": "2026-09-12", "author": "a", "body_md": "x"}
    ).raise_for_status()
    assert stamp(writable) == before


def test_a_new_scan_folder_moves_it(writable: TestClient, share: Path) -> None:
    """A scan landing on the share is a change to the page."""
    before = writable.get(f"/api/day/{DAY}/stamp").json()
    make_scan_folder(
        share.joinpath(*SCANS, "Scan042"), scan_info=SUCCESS_INI.format(n=42)
    )
    after = writable.get(f"/api/day/{DAY}/stamp").json()
    assert after["stamp"] != before["stamp"]
    assert after["scans"] == before["scans"] + 1


def test_a_scan_finalising_moves_it(writable: TestClient, share: Path) -> None:
    """The scanner rewrites ScanInfo in place when a run closes; the page's chip changes."""
    folder = share.joinpath(*SCANS, "Scan043")
    make_scan_folder(folder)
    before = stamp(writable)
    ini = folder / "ScanInfoScan043.ini"
    ini.write_text(SUCCESS_INI.format(n=43))
    assert stamp(writable) != before


def test_a_matching_etag_is_an_empty_304(writable: TestClient) -> None:
    """The client's conditional request costs no body when nothing changed."""
    etag = writable.get(f"/api/day/{DAY}/stamp").headers["etag"]
    r = writable.get(f"/api/day/{DAY}/stamp", headers={"If-None-Match": etag})
    assert r.status_code == 304 and r.content == b""
    assert r.headers["etag"] == etag
    post(writable, body_md="new")
    r = writable.get(f"/api/day/{DAY}/stamp", headers={"If-None-Match": etag})
    assert r.status_code == 200 and r.headers["etag"] != etag


def test_a_day_with_no_folder_is_reported_not_created(
    writable: TestClient, share: Path
) -> None:
    """No folder for the date: zero scans, and the folder still does not exist."""
    body = writable.get("/api/day/2026-09-20/stamp").json()
    assert body["scans"] == 0
    assert not share.joinpath("Undulator", "Y2026", "09-Sep", "26_0920").exists()


def test_a_read_only_logbook_answers_too(share: Path) -> None:
    """With no store the stamp covers the scans alone."""
    client = TestClient(create_app("Undulator", base_directory=share))
    body = client.get(f"/api/day/{DAY}/stamp").json()
    assert body["entries"] == 0 and body["scans"] >= 1


def test_the_share_read_is_shared_between_polls(
    writable: TestClient, share: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Within the memo window a new folder is not seen yet; a note always is."""
    monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 3600.0)
    before = stamp(writable)
    make_scan_folder(
        share.joinpath(*SCANS, "Scan044"), scan_info=SUCCESS_INI.format(n=44)
    )
    assert stamp(writable) == before
    post(writable, body_md="seen at once")
    assert stamp(writable) != before


def test_a_bad_date_is_refused(writable: TestClient) -> None:
    """The date is parsed like every other day route."""
    assert writable.get("/api/day/not-a-day/stamp").status_code in (400, 404, 422)
