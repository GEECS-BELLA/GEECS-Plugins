"""The share snapshot: each day page saved as one file that stands alone.

The reader opens ``logbook/Y/M/D/day.html`` from the share, with no
service to ask, so the file has to carry its styles and scripts, find its
images beside the mirrored notes, and link only to what the share holds.
"""

from __future__ import annotations

import re
from urllib.parse import unquote
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_logbook import mirror, snapshot
from geecs_logbook.app import create_app
from geecs_schemas.log_entry import LogEntry

DAY = date(2026, 9, 11)
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


@pytest.fixture
def app(share: Path, tmp_path: Path) -> TestClient:
    return TestClient(
        create_app("Undulator", base_directory=share, notes_db=tmp_path / "notes.db")
    )


def _fetch(client: TestClient) -> snapshot.Fetch:
    def fetch(path: str, headers: dict[str, str]) -> tuple[int, bytes]:
        res = client.get(path, headers=headers, follow_redirects=False)
        return res.status_code, res.content

    return fetch


@pytest.fixture
def snap(app: TestClient, share: Path) -> snapshot.Snapshotter:
    return snapshot.Snapshotter(
        fetch=_fetch(app), experiment="Undulator", base_directory=share
    )


def _note(app: TestClient, body: str = "a note", **extra: object) -> dict:
    payload: dict = {"day": DAY.isoformat(), "author": "S. Barber", "body_md": body}
    payload.update(extra)
    res = app.post("/api/entries", json=payload)
    assert res.status_code == 201, res.text
    return res.json()


def _with_image(app: TestClient, **anchor: object) -> dict:
    entry = _note(app, "figure", **anchor)
    up = app.post(
        f"/api/entries/{entry['entry_id']}/attachments",
        files={"file": ("shot_1.png", PNG, "image/png")},
    )
    assert up.status_code == 201, up.text
    current = app.get(f"/api/entries/{entry['entry_id']}").json()
    edit = app.patch(
        f"/api/entries/{entry['entry_id']}",
        json={
            "editor": "S. Barber",
            "body_md": f"figure\n\n![shot]({up.json()['link']})",
            "expected_version": current["version"],
        },
    )
    assert edit.status_code == 200, edit.text
    return edit.json()


def _root(share: Path, day: date = DAY) -> Path:
    return mirror.logbook_root(day, "Undulator", share)


def _page(share: Path, day: date = DAY) -> str:
    return (_root(share, day) / snapshot.DAY_FILE).read_text()


class TestTheSnapshotRoute:
    """``?snapshot=1`` draws the page with nothing that writes or asks."""

    def test_the_write_and_live_parts_are_gone(
        self, app: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The page switcher's links are front-door addresses the share's
        # readers cannot reach: the live page has them, the copy does not.
        monkeypatch.setenv("GEECS_SURFACES", "Portal=https://door.example/portal")
        assert "geecs-surfaces" in app.get(f"/day/{DAY}").text
        _note(app)
        page = app.get(f"/day/{DAY}?snapshot=1").text
        for gone in (
            "/static/editor.js",
            "/static/live.js",
            "/static/lookup.js",
            'id="daypicker"',
            'id="lookup"',
            'id="drw-lookup"',
            'id="live-status"',
            "data-edit=",
            "Ops book",
            "geecs-surfaces",
        ):
            assert gone not in page, gone
        assert 'id="snapshot-note"' in page
        assert "Read-only: no notes store" not in page

    def test_the_ordinary_page_is_unchanged(self, app: TestClient) -> None:
        page = app.get(f"/day/{DAY}").text
        assert "editor.js" in page and 'id="lookup"' in page
        assert 'id="snapshot-note"' not in page


class TestADay:
    def test_the_file_stands_alone(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        """No stylesheet or script is fetched from the service; none closes early."""
        _note(app)
        assert snap.snapshot_day(DAY) is True
        page = _page(share)
        assert '<link rel="stylesheet"' not in page
        assert not re.search(r"<script src=", page)
        assert "--accent" in page  # theme.css arrived inside the file
        # Every <script> opened is the one closed: an inlined "</script" was escaped.
        assert len(re.findall(r"<script\b", page)) == page.count("</script>")
        assert 'href="/' not in page and 'src="/' not in page

    def test_an_image_resolves_to_the_mirrored_copy(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        entry = _with_image(app, scan=1)
        snap.snapshot_day(DAY)
        page = _page(share)
        srcs = re.findall(r'src="([^"]+)"', page)
        assert srcs, page
        for src in srcs:
            target = (_root(share) / unquote(src)).resolve()
            assert target.is_file(), src
            assert target.read_bytes() == PNG
        assert f"Scan001/attachments/{entry['entry_id']}/" in srcs[0]
        assert snap._written[DAY.isoformat()]

    def test_an_image_not_mirrored_yet_holds_the_stamp(
        self,
        app: TestClient,
        snap: snapshot.Snapshotter,
        share: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The file is written, and redrawn next tick, until the copy lands."""
        entry = _with_image(app)
        record = LogEntry.model_validate(entry)
        copy = mirror.entry_dir(record, _root(share)) / mirror.attachment_link(
            record, "shot_1.png"
        )
        monkeypatch.setattr(
            "geecs_logbook.routes._common.Context.maybe_sync", lambda *a, **k: None
        )
        copy.unlink(missing_ok=True)
        assert snap.snapshot_day(DAY) is not None
        assert DAY.isoformat() not in snap._written
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(PNG)
        assert snap.snapshot_day(DAY) is not None  # redrawn, now complete
        assert DAY.isoformat() in snap._written

    def test_a_link_to_a_file_never_uploaded_does_not_hold_the_day(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        """No bytes anywhere for the mirror to copy: dropped, not owed forever."""
        entry = _note(app, "x")
        current = app.get(f"/api/entries/{entry['entry_id']}").json()
        app.patch(
            f"/api/entries/{entry['entry_id']}",
            json={
                "editor": "S. Barber",
                "body_md": f"![typo](attachments/{entry['entry_id']}/nope.png)",
                "expected_version": current["version"],
            },
        ).raise_for_status()
        snap.snapshot_day(DAY)
        assert DAY not in snap._pending and DAY.isoformat() in snap._written
        assert not re.search(r'(src|href)="[^"]*nope\.png"', _page(share))

    def test_an_unchanged_day_is_not_rewritten(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        _note(app)
        assert snap.snapshot_day(DAY) is True
        file = _root(share) / snapshot.DAY_FILE
        before = file.stat().st_mtime_ns
        assert snap.snapshot_day(DAY) is None
        assert file.stat().st_mtime_ns == before

    def test_a_new_note_redraws_the_day(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        _note(app, "first")
        snap.snapshot_day(DAY)
        _note(app, "the second thought")
        assert snap.snapshot_day(DAY) is False  # rewritten, not new
        assert "the second thought" in _page(share)

    def test_an_empty_day_writes_nothing(
        self, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        empty = date(2026, 9, 12)
        assert snap.snapshot_day(empty) is None
        assert not (_root(share, empty) / snapshot.DAY_FILE).exists()


class TestLinks:
    def test_a_permalink_on_the_same_day_is_a_fragment(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        target = _note(app, "the jet")
        _note(app, f"see [it](entry/{target['entry_id']})")
        snap.snapshot_day(DAY)
        assert f'href="#entry-{target["entry_id"]}"' in _page(share)

    def test_a_permalink_to_another_day_is_that_days_file(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        """Written before that day is saved too: this page is not redrawn when it is."""
        other = date(2026, 9, 10)
        target = _note(app, "yesterday's jet", day=other.isoformat())
        _note(app, f"see [it](entry/{target['entry_id']})")
        snap.snapshot_day(DAY)
        href = f'href="../26_0910/day.html#entry-{target["entry_id"]}"'
        assert href in _page(share)

    def test_an_ops_note_reference_loses_its_link(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        ops = _note(app, "vacuum", book="ops")
        _note(app, f"see [it](entry/{ops['entry_id']})")
        snap.snapshot_day(DAY)
        link = re.search(r"<a[^>]*>it</a>", _page(share))
        assert link and "href" not in link.group(0), link
        assert "../" not in link.group(0)

    def test_day_steps_go_both_ways_before_the_next_day_is_saved(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        """Forward stepping works on a page drawn before tomorrow existed."""
        _note(app)
        snap.snapshot_day(DAY)
        page = _page(share)
        assert 'data-prev="../26_0910/day.html"' in page
        assert 'data-next="../26_0912/day.html"' in page


class TestTheTree:
    def test_directories_are_made_only_under_logbook(
        self,
        app: TestClient,
        snap: snapshot.Snapshotter,
        share: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _note(app, "a day with no scan folder", day="2026-09-20")
        made: list[Path] = []
        real = Path.mkdir

        def spy(self: Path, *a: object, **k: object) -> None:
            made.append(self)
            real(self, *a, **k)

        monkeypatch.setattr(Path, "mkdir", spy)
        snap.snapshot_day(date(2026, 9, 20))
        assert made
        for path in made:
            assert "logbook" in path.relative_to(share / "Undulator").parts, path
            assert "scans" not in path.parts

    def test_an_unmounted_share_writes_nothing(
        self, app: TestClient, tmp_path: Path
    ) -> None:
        _note(app)
        empty = tmp_path / "nowhere"
        empty.mkdir()
        snap = snapshot.Snapshotter(
            fetch=_fetch(app), experiment="Undulator", base_directory=empty
        )
        with pytest.raises(mirror.MirrorUnavailable):
            snap.snapshot_day(DAY)
        assert not any(empty.iterdir())

    def test_the_index_lists_every_saved_day_newest_first(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        _note(app)
        _note(app, "x", day="2026-09-10")
        snap.tick(today=DAY)  # first tick: today and yesterday
        index = (share / "Undulator" / "logbook" / snapshot.INDEX_FILE).read_text()
        links = re.findall(r'href="([^"]+)"', index)
        assert links == [
            "Y2026/09-Sep/26_0911/day.html",
            "Y2026/09-Sep/26_0910/day.html",
        ]

    def test_a_later_tick_follows_the_change_feed(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        snap.tick(today=DAY)
        old = date(2026, 8, 3)
        _note(app, "a late note on an old day", day=old.isoformat())
        assert old.isoformat() in snap.tick(today=DAY)
        assert "a late note" in _page(share, old)

    def test_backfill_reaches_back_on_the_first_tick(
        self, app: TestClient, share: Path
    ) -> None:
        _note(app, "x", day="2026-09-05")
        snap = snapshot.Snapshotter(
            fetch=_fetch(app),
            experiment="Undulator",
            base_directory=share,
            backfill_days=7,
        )
        assert "2026-09-05" in snap.tick(today=DAY)


class TestRetries:
    """A day not finished is checked every tick until it is."""

    def test_an_old_day_with_an_image_not_mirrored_is_redrawn_later(
        self,
        app: TestClient,
        snap: snapshot.Snapshotter,
        share: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Neither today nor yesterday, and gone from the feed after one tick."""
        today = date(2026, 10, 20)
        snap.tick(today=today)
        monkeypatch.setattr(
            "geecs_logbook.routes._common.Context.maybe_sync", lambda *a, **k: None
        )
        monkeypatch.setattr(
            "geecs_logbook.routes._common.Context.mirror", lambda *a, **k: None
        )
        record = LogEntry.model_validate(_with_image(app))
        assert DAY.isoformat() in snap.tick(today=today)
        assert DAY in snap._pending
        copy = mirror.entry_dir(record, _root(share)) / mirror.attachment_link(
            record, "shot_1.png"
        )
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(PNG)
        assert DAY.isoformat() in snap.tick(today=today)
        assert DAY not in snap._pending
        assert snap.tick(today=today) == []

    def test_days_not_reached_while_the_share_is_down_are_kept(
        self,
        app: TestClient,
        snap: snapshot.Snapshotter,
        share: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        today = date(2026, 10, 20)
        snap.tick(today=today)
        _note(app, "late")

        def down(*a: object, **k: object) -> Path:
            raise mirror.MirrorUnavailable("share not mounted")

        real = mirror.logbook_root
        monkeypatch.setattr(mirror, "logbook_root", down)
        assert snap.tick(today=today) == []
        assert DAY in snap._pending
        monkeypatch.setattr(mirror, "logbook_root", real)
        assert DAY.isoformat() in snap.tick(today=today)
        assert (share / "Undulator" / "logbook" / snapshot.INDEX_FILE).is_file()

    def test_a_note_before_the_first_tick_is_in_its_feed(
        self, app: TestClient, snap: snapshot.Snapshotter
    ) -> None:
        """The feed starts when the writer is built, not at its first tick."""
        _note(app, "written during the first interval", day="2026-08-03")
        assert "2026-08-03" in snap.tick(today=DAY)


class TestWhatIsSaved:
    def test_a_day_with_only_ops_notes_is_not_saved(
        self, app: TestClient, snap: snapshot.Snapshotter, share: Path
    ) -> None:
        """The snapshot draws no ops notes, so such a day would be an empty page."""
        quiet = date(2026, 9, 20)
        _note(app, "vacuum", day=quiet.isoformat(), book="ops")
        assert snap.snapshot_day(quiet) is None
        assert not (_root(share, quiet) / snapshot.DAY_FILE).exists()

    @pytest.mark.parametrize(
        ("host", "url"),
        [
            ("0.0.0.0", "http://127.0.0.1:8400"),
            ("::", "http://[::1]:8400"),
            ("::1", "http://[::1]:8400"),
            ("10.0.0.5", "http://10.0.0.5:8400"),
        ],
    )
    def test_the_loopback_url_follows_the_bind(self, host: str, url: str) -> None:
        assert snapshot.loopback_url(host, 8400) == url
