"""``GET /api/day/{day}/stamp``: the day page's cheap "has anything changed".

The stamp must move whenever anything the day page draws does — a note
created, edited, kept, deleted, an ops note on the same day, a new scan
folder, a scan finalising — and must not move otherwise, or the page's
live check would re-fetch for nothing. A matching ``If-None-Match`` is an
empty 304. A day with no folder is reported, never created.
"""

from __future__ import annotations

import threading
import time
from datetime import date
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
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


def test_the_page_and_the_stamp_share_one_read(
    writable: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refetch every open page makes when the stamp moves reads no share of its own."""
    monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 3600.0)
    calls = {"n": 0}
    real = _common.read_day

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(_common, "read_day", counting)
    route = stamp(writable)
    for _ in range(3):
        page = writable.get(f"/day/{DAY}")
        assert page.status_code == 200 and f'data-stamp="{route}"' in page.text
    assert calls["n"] == 1


def test_a_bad_date_is_refused(writable: TestClient) -> None:
    """The date is parsed like every other day route."""
    assert writable.get("/api/day/not-a-day/stamp").status_code in (400, 404, 422)


class TestShareMemo:
    """However many viewers poll, the share is read once per window."""

    @staticmethod
    def slow_context(
        share: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        delay: float,
        fail: bool = False,
    ):
        """An app context whose share read sleeps, counts and optionally fails."""
        # Only the share half is exercised, so no store, templates or seeds.
        ctx = _common.Context(
            experiment="Undulator",
            base_directory=share,
            store=None,
            attachments=None,
            templates=None,
            seeds=None,
        )
        calls = {"n": 0}
        real = ctx.load_day
        lock = threading.Lock()

        def load_day(day):
            with lock:
                calls["n"] += 1
            time.sleep(delay)
            if fail:
                raise HTTPException(
                    status_code=503, detail="data share unavailable: stub"
                )
            return real(day)

        monkeypatch.setattr(ctx, "load_day", load_day)
        return ctx, calls

    def test_concurrent_polls_share_one_read(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ten polls arriving during one slow read wait for it rather than each reading."""
        monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 5.0)
        ctx, calls = self.slow_context(share, monkeypatch, delay=0.3)
        with ThreadPoolExecutor(10) as pool:
            got = list(
                pool.map(lambda _: ctx.share_stamp(date(2026, 9, 11)), range(10))
            )
        assert calls["n"] == 1
        assert len(set(got)) == 1

    def test_a_slow_read_does_not_expire_its_own_answer(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The window starts when the read ends: a read longer than the window is still reused."""
        monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 0.2)
        ctx, calls = self.slow_context(share, monkeypatch, delay=0.3)
        ctx.share_stamp(date(2026, 9, 11))
        ctx.share_stamp(date(2026, 9, 11))
        assert calls["n"] == 1

    def test_a_poll_during_a_reread_answers_at_once(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Once a day has a result, a poll that finds a re-read running returns the last one without waiting."""
        monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 0.0)
        ctx, calls = self.slow_context(share, monkeypatch, delay=0.8)
        day = date(2026, 9, 11)
        first = ctx.share_stamp(day)
        with ThreadPoolExecutor(1) as pool:
            rereading = pool.submit(ctx.share_stamp, day)
            time.sleep(0.1)  # the re-read is under way
            t0 = time.monotonic()
            assert ctx.share_stamp(day) == first
            assert time.monotonic() - t0 < 0.4
            rereading.result()
        assert calls["n"] == 2

    def test_a_hung_reread_becomes_a_503(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Past SHARE_STALE_S a running re-read is taken as hung: polls get a 503, not a frozen day."""
        monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 0.0)
        monkeypatch.setattr(_common, "SHARE_STALE_S", 0.0)
        ctx, _ = self.slow_context(share, monkeypatch, delay=0.5)
        day = date(2026, 9, 11)
        ctx.share_stamp(day)
        with ThreadPoolExecutor(1) as pool:
            rereading = pool.submit(ctx.share_stamp, day)
            time.sleep(0.1)
            with pytest.raises(HTTPException) as err:
                ctx.share_stamp(day)
            assert err.value.status_code == 503
            rereading.result()

    def test_an_old_result_alone_is_no_503(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An old memo with a read only just started is no 503: the poll waits for that read."""
        monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 0.0)
        ctx, _ = self.slow_context(share, monkeypatch, delay=0.5)
        day = date(2026, 9, 11)
        first = ctx.share_stamp(day)
        ctx._share_stamps[day] = (time.monotonic() - 45.0, ctx._share_stamps[day][1])
        with ThreadPoolExecutor(1) as pool:
            rereading = pool.submit(ctx.share_stamp, day)
            time.sleep(0.1)
            assert ctx.share_stamp(day) == first
            rereading.result()

    def test_an_hours_old_failure_is_not_replayed(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A viewer arriving while a day is read again gets that read's result, not an old failure."""
        ctx, _ = self.slow_context(share, monkeypatch, delay=0.0)
        healthy = ctx.load_day
        day = date(2026, 9, 11)
        reading, finish = threading.Event(), threading.Event()

        def broken(day: date) -> None:
            raise HTTPException(status_code=503, detail="stub")

        def slow(day: date):
            reading.set()
            assert finish.wait(5.0)
            return healthy(day)

        monkeypatch.setattr(ctx, "load_day", broken)
        with pytest.raises(HTTPException):
            ctx.share_stamp(day)

        eight_hours_on = SimpleNamespace(monotonic=lambda: time.monotonic() + 8 * 3600)
        monkeypatch.setattr(_common, "time", eight_hours_on)
        monkeypatch.setattr(ctx, "load_day", slow)
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(ctx.share_stamp, day)
            assert reading.wait(5.0)
            second = pool.submit(ctx.share_stamp, day)
            time.sleep(0.05)  # the second viewer has found the read running
            finish.set()
            assert second.result() == first.result()

    def test_a_young_result_does_not_outlive_a_hung_reread(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A young result is replayed while the re-read is young, and is a 503 once the re-read is hung."""
        clock = {"t": 1000.0}
        monkeypatch.setattr(_common, "time", SimpleNamespace(monotonic=lambda: clock["t"]))  # fmt: skip
        ctx, _ = self.slow_context(share, monkeypatch, delay=0.0)
        healthy = ctx.load_day
        day = date(2026, 9, 11)
        reading, finish = threading.Event(), threading.Event()

        def hung(day: date):
            reading.set()
            assert finish.wait(5.0)
            return healthy(day)

        first = ctx.share_stamp(day)
        clock["t"] += 10.0  # the window is over; the result is 10 s old
        monkeypatch.setattr(ctx, "load_day", hung)
        with ThreadPoolExecutor(1) as pool:
            rereading = pool.submit(ctx.share_stamp, day)
            assert reading.wait(5.0)
            assert ctx.share_stamp(day) == first  # the read has only begun
            clock["t"] += 31.0
            try:
                with pytest.raises(HTTPException) as err:
                    ctx.share_stamp(day)  # the read is 31 s old
                assert err.value.status_code == 503
            finally:
                finish.set()
                rereading.result()

    def test_a_running_read_is_not_swept(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Another day's sweep keeps a day whose read is still running, memo and lock."""
        ctx, _ = self.slow_context(share, monkeypatch, delay=0.0)
        watched, other = date(2026, 9, 11), date(2026, 9, 12)
        lock = threading.Lock()
        ctx._share_locks[watched] = lock
        ctx._share_stamps[watched] = (time.monotonic() - 120.0, ("old", 1))
        lock.acquire()  # its re-read is running
        try:
            ctx.share_stamp(other)  # finishes a read and sweeps
            assert watched in ctx._share_stamps and ctx._share_locks[watched] is lock
        finally:
            lock.release()
        ctx.share_stamp(other.replace(day=13))
        assert watched not in ctx._share_stamps  # swept once idle

    def test_a_failed_read_is_remembered(
        self, share: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A broken mount costs one timeout per window; every poll in it gets the 503."""
        monkeypatch.setattr(_common, "SHARE_STAMP_TTL_S", 5.0)
        ctx, calls = self.slow_context(share, monkeypatch, delay=0.0, fail=True)
        for _ in range(3):
            with pytest.raises(HTTPException) as err:
                ctx.share_stamp(date(2026, 9, 11))
            assert err.value.status_code == 503
        assert calls["n"] == 1


def test_another_days_calibrations_move_it(writable: TestClient) -> None:
    """The empty Calibrations section's "Copy from <day>" is drawn, so an earlier day's sheet is a change."""
    before = stamp(writable)
    writable.post(
        "/api/entries",
        json={
            "day": "2026-09-01",
            "author": "a",
            "body_md": "gain",
            "section": "calibrations",
        },
    ).raise_for_status()
    assert stamp(writable) != before


def test_an_unpadded_date_sees_the_same_entries(writable: TestClient) -> None:
    """``2026-9-11`` parses to the same day, and its stamp counts that day's notes."""
    post(writable, body_md="x")
    padded = writable.get(f"/api/day/{DAY}/stamp").json()
    loose = writable.get("/api/day/2026-9-11/stamp").json()
    assert loose["entries"] == 1 and loose["stamp"] == padded["stamp"]
