"""The scan types client against GeecsLogbook's own app, in process.

The logbook is built over a temp share and store, with no portal or with one
that never answers. Every call first matches ``/health``'s ``experiment``.
``geecs_scanner`` never imports the peer.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_scanner.service.scan_types import LogbookScanTypes, RunPost

# An installed peer that fails to import must error, not skip as an absent group.
if importlib.util.find_spec("geecs_logbook") is None:
    pytest.skip("the contract group is not installed: poetry install --with dev,contract", allow_module_level=True)  # fmt: skip

URL = "http://logbook.test"


def _logbook(tmp_path: Path, **portal) -> TestClient:
    from geecs_logbook.app import create_app

    app = create_app("Demo", base_directory=tmp_path, notes_db=tmp_path / "n.db", **portal)  # fmt: skip
    return TestClient(app, base_url=URL)


def _client(logbook: TestClient) -> LogbookScanTypes:
    def call(method, url, body):
        reply = logbook.request(method, url, json=body)
        return reply.status_code, reply.json()

    return LogbookScanTypes(URL, experiment="Demo", identity="scanner", call=call, retry_s=0)  # fmt: skip


@pytest.fixture
def logbook(tmp_path: Path) -> TestClient:
    """A logbook whose portal never answers: its type routes exist all the same."""
    return _logbook(tmp_path, portal_call=lambda *_: (0, None))


def test_the_types_are_read_by_id_and_title(logbook, monkeypatch) -> None:
    monkeypatch.setattr(logbook.app.state.type_poster, "types", lambda: {"ebeam": "Electron beams"})  # fmt: skip
    out = _client(logbook).types()
    assert out.state == "ok", out.detail
    assert [(t.id, t.title) for t in out.types] == [("ebeam", "Electron beams")]


def test_a_logbook_with_no_portal_offers_none(tmp_path: Path) -> None:
    out = _client(_logbook(tmp_path)).types()
    assert (out.state, out.types) == ("unknown", [])


def test_a_typed_scans_post_is_accepted_in_the_operators_name(logbook, tmp_path) -> None:  # fmt: skip
    from geecs_data_utils.testing import make_scan_folder

    scans = tmp_path / "Demo" / "Y2026" / "09-Sep" / "26_0901" / "scans"
    make_scan_folder(scans / "Scan007", scan_info="[Scan Type]\nName = ebeam\n")
    assert _client(logbook).post(RunPost(day="2026-09-01", scan=7, author="ada"))
    post = logbook.app.state.type_poster.posts_for("2026-09-01")[7]
    assert (post.stem, post.author) == ("ebeam", "ada")
