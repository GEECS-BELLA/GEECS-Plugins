"""An interscan operation: a note between two scans, drawn open.

It sits between scans, so it reads with every scan shut; the day page
draws it open, marked ``entry-interscan`` for fold.js's Expand/Collapse
all to leave alone. Every other note on the day page is drawn shut. The
row that adds one says "+ interscan operation"; its place names the scan
it follows.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_logbook.app import create_app


@pytest.fixture
def client(share: Path, tmp_path: Path) -> TestClient:
    """A writable logbook over the shared fixture day."""
    return TestClient(
        create_app("Undulator", base_directory=share, notes_db=tmp_path / "n.db")
    )


def post(client: TestClient, **kw) -> str:
    """Write one note on the fixture day and return its id."""
    body = {"day": "2026-09-11", "author": "Ada", **kw}
    r = client.post("/api/entries", json=body)
    r.raise_for_status()
    return r.json()["entry_id"]


def opening_tag(html: str, entry_id: str) -> str:
    """The note's ``<details …>`` tag."""
    m = re.search(rf'<details class="[^"]*"[^>]*\bid="entry-{entry_id}"', html)
    assert m, entry_id
    return html[m.start() : html.index(">", m.end()) + 1]


def test_an_interscan_operation_is_drawn_open_and_marked(client: TestClient) -> None:
    """The note after Scan001 is open with the class; a note on a scan stays shut."""
    gap = post(client, after=1, body_md="Realigned the compressor")
    on = post(client, scan=1, body_md="Looks fine")
    html = client.get("/day/2026-09-11").text
    tag = opening_tag(html, gap)
    assert "entry-interscan" in tag and re.search(r"\sopen[\s>]", tag)
    tag = opening_tag(html, on)
    assert "entry-interscan" not in tag and not re.search(r"\sopen[\s>]", tag)


def test_the_row_says_interscan_operation(client: TestClient) -> None:
    """The between-scans affordance is named for what it holds; the first gap names the scan it precedes."""
    html = client.get("/day/2026-09-11").text
    assert "+ interscan operation" in html
    assert "+ operation before Scan001" in html
    assert "note after" not in html


def test_a_note_before_the_first_scan_is_drawn_open(client: TestClient) -> None:
    """``after=0`` is the gap before Scan001: an interscan operation too."""
    gap = post(client, after=0, body_md="Warmed up the laser")
    tag = opening_tag(client.get("/day/2026-09-11").text, gap)
    assert "entry-interscan" in tag and re.search(r"\sopen[\s>]", tag)
