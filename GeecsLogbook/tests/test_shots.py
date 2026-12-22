"""A scan card's shot count: the shots recorded, not the plan.

The recorded count is the s-file's data rows; the plan
(``num_points × shots_per_step`` from the ScanInfo range) is shown beside
it when the two differ, and alone, marked, until the s-file exists.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_logbook.app import create_app
from geecs_logbook.scan_reader import read_day

DAY = date(2026, 9, 11)


def scans(share: Path) -> Path:
    """The fixture day's scans folder."""
    return share / "Undulator" / "Y2026" / "09-Sep" / "26_0911" / "scans"


def by_number(share: Path) -> dict:
    """The fixture day's summaries by scan number."""
    return {s.number: s for s in read_day(DAY, "Undulator", base_directory=share).scans}


@pytest.fixture
def client(share: Path) -> TestClient:
    """A read-only logbook over the shared fixture day."""
    return TestClient(create_app("Undulator", base_directory=share))


def shots_fact(html: str, number: int) -> str:
    """The text of scan *number*'s Shots fact."""
    block = html[html.index(f'id="Scan{number:03d}"') :]
    m = re.search(r"<dt>Shots</dt>\s*<dd[^>]*>([^<]*)</dd>", block)
    assert m, number
    return m.group(1).strip()


def test_the_summary_carries_both_counts(share: Path) -> None:
    """Scan001's s-file has one row of a planned 5 steps × 2."""
    found = by_number(share)
    assert (found[1].shots_taken, found[1].shots_planned) == (1, 10)
    # Not finalised and no s-file yet: the plan alone.
    assert (found[40].shots_taken, found[40].shots_planned) == (None, 10)
    # A noscan with no range plans its shots per step; this one failed
    # before writing an s-file, so none were recorded.
    assert (found[6].shots_taken, found[6].shots_planned) == (0, 5)


def test_the_card_shows_recorded_and_planned(client: TestClient) -> None:
    """Short of the plan reads "1 of 10 planned"; no s-file reads "10 planned"."""
    html = client.get("/day/2026-09-11").text
    assert shots_fact(html, 1) == "1 of 10 planned"
    assert shots_fact(html, 40) == "10 planned"
    assert shots_fact(html, 6) == "0 of 5 planned"


def test_a_complete_scan_shows_the_count_alone(share: Path, client: TestClient) -> None:
    """When every planned shot was recorded the plan is not repeated.

    The s-file is rewritten in place at the close, so this also pins that
    the count follows the file rather than a cached first read.
    """
    assert by_number(share)[1].shots_taken == 1
    rows = "".join(f"{i}\n" for i in range(1, 11))
    (scans(share) / "Scan001" / "ScanDataScan001.txt").write_text("Shotnumber\n" + rows)
    assert shots_fact(client.get("/day/2026-09-11").text, 1) == "10"
