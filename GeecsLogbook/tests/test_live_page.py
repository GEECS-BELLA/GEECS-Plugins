"""What static/live.js needs from the day page, pinned.

live.js merges a refetched day page into the open one block by block, so
every top-level block in ``<main>`` must carry a key, and keys must be
unique; every entries block, composer host and affordance row inside them
must be keyed too. The page carries the stamp it was rendered at, which
must equal the stamp route's answer for the same state, or the first poll
would refetch for nothing (or, worse, never).
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_logbook.app import create_app
from geecs_logbook.routes import _common

DAY = "2026-09-11"
VOID = {
    "input",
    "br",
    "img",
    "meta",
    "link",
    "hr",
    "source",
    "wbr",
    "col",
    "area",
    "base",
    "embed",
    "track",
    "param",
}


class _Main(HTMLParser):
    """Collect <main id=logbook>'s attributes, its direct children and its keyed descendants."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.in_main = False
        self.main_attrs: dict[str, str] = {}
        self.top: list[dict[str, str]] = []
        self.inner: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag == "main" and a.get("id") == "logbook":
            self.in_main, self.depth, self.main_attrs = True, 0, a
            return
        if not self.in_main:
            return
        if self.depth == 0:
            self.top.append({"tag": tag, **a})
        else:
            self.inner.append({"tag": tag, **a})
        if tag not in VOID:
            self.depth += 1

    def handle_endtag(self, tag: str) -> None:
        if not self.in_main or tag in VOID:
            return
        if tag == "main" and self.depth == 0:
            self.in_main = False
            return
        self.depth -= 1


def _key(a: dict[str, str]) -> str:
    """live.js's keyOf, in Python."""
    for attr, prefix in (
        ("id", "#"),
        ("data-block", "b:"),
        ("data-anchor", "a:"),
        ("data-compose-host", "h:"),
        ("data-insert", "i:"),
    ):
        if attr in a:
            return prefix + a[attr]
    return ""


def _parse(html: str) -> _Main:
    p = _Main()
    p.feed(html)
    return p


@pytest.fixture(autouse=True)
def _no_share_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 0.0)


@pytest.fixture
def writable(share: Path, tmp_path: Path) -> TestClient:
    client = TestClient(
        create_app("Undulator", base_directory=share, notes_db=tmp_path / "notes.db")
    )
    for body in (
        {"body_md": "day"},
        {"body_md": "on a scan", "scan": 1},
        {"body_md": "between", "after": 1},
        {"body_md": "cal", "section": "calibrations"},
    ):
        client.post(
            "/api/entries", json={"day": DAY, "author": "a", **body}
        ).raise_for_status()
    return client


@pytest.mark.parametrize("kind", ["writable", "read_only", "empty_day"])
def test_every_top_level_block_is_keyed_once(
    kind: str, writable: TestClient, share: Path
) -> None:
    """No unkeyed or duplicate block at the top of <main>, whatever the day holds."""
    if kind == "writable":
        html = writable.get(f"/day/{DAY}").text
    elif kind == "read_only":
        html = (
            TestClient(create_app("Undulator", base_directory=share))
            .get(f"/day/{DAY}")
            .text
        )
    else:
        html = writable.get("/day/2026-09-20").text
    page = _parse(html)
    keys = [_key(a) for a in page.top]
    assert all(keys), [
        a["tag"] + " " + a.get("class", "") for a in page.top if not _key(a)
    ]
    assert len(keys) == len(set(keys)), keys


def test_entries_blocks_and_composers_are_keyed(writable: TestClient) -> None:
    """Inside the blocks: every entries container, composer host and affordance row has its key."""
    page = _parse(writable.get(f"/day/{DAY}").text)
    every = page.top + page.inner
    entries = [a for a in every if "entries" in a.get("class", "").split()]
    assert entries and all("data-anchor" in a for a in entries)
    anchors = [a["data-anchor"] for a in entries]
    assert len(anchors) == len(set(anchors))
    assert {"day", "calibrations", "scan-0001", "after-0001"} <= set(anchors)
    hosts = [a for a in every if "data-compose-host" in a]
    rows = [a for a in every if "data-insert" in a]
    assert len(hosts) == len(entries) == len(rows)
    notes = [
        a
        for a in every
        if a["tag"] == "details" and "entry" in a.get("class", "").split()
    ]
    assert len(notes) == 4 and all(a.get("id", "").startswith("entry-") for a in notes)


def test_the_page_carries_the_stamp_the_route_gives(writable: TestClient) -> None:
    """The rendered stamp equals the stamp route's for the same state; a change moves both."""
    page = _parse(writable.get(f"/day/{DAY}").text)
    route = writable.get(f"/api/day/{DAY}/stamp").json()["stamp"]
    assert page.main_attrs["data-stamp"] == route
    writable.post(
        "/api/entries", json={"day": DAY, "author": "b", "body_md": "late"}
    ).raise_for_status()
    assert writable.get(f"/api/day/{DAY}/stamp").json()["stamp"] != route
    assert (
        _parse(writable.get(f"/day/{DAY}").text).main_attrs["data-stamp"]
        == (writable.get(f"/api/day/{DAY}/stamp").json()["stamp"])
    )


def test_live_js_loads_between_fold_and_nav(writable: TestClient) -> None:
    """After fold.js (its restore first), before nav.js (a permalink's reveal last)."""
    html = writable.get(f"/day/{DAY}").text
    fold, live, nav = (html.index(f"/static/{n}.js") for n in ("fold", "live", "nav"))
    assert fold < live < nav
    assert (
        'id="live-new"' in html
        and 'id="live-status"' in html
        and 'data-state="paused"' in html
    )


def test_the_rail_scan_list_is_keyed(writable: TestClient) -> None:
    """live.js replaces the rail's scan list whole when a scan lands; it needs the id."""
    assert 'id="rail-scans"' in writable.get(f"/day/{DAY}").text


def test_the_month_page_does_not_go_live(writable: TestClient) -> None:
    """The ops book is left as it is: no stamp, no live.js."""
    html = writable.get("/month/2026-09").text
    assert "live.js" not in html and "data-stamp" not in html
