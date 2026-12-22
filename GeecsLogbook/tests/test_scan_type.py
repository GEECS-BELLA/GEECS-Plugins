"""A scan's type: the claim, the poster that asks the portal, and the card.

The rule (``scan_type.py``): the newest kept note on the scan carrying a
``#type-<stem>`` tag. The picker writes that note and asks the portal to
post the type's plots (``type_posts.py``); the head shows how it went. The
portal here is a fake :data:`~geecs_logbook.type_posts.Call`; the real
conversation is pinned from the portal's side (its contract test mounts
this app with the portal's own app as the call).
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient
from geecs_schemas.log_entry import LogEntry

from geecs_logbook import type_posts
from geecs_logbook.app import create_app
from geecs_logbook.scan_type import (
    POSTER,
    POSTED_MARKER,
    claimed_type,
    note_body,
    type_head,
)
from geecs_logbook.tags import parse_tags
from geecs_logbook.type_posts import Post, TypePoster

DAY = "2026-09-11"
#: The portal's note heading (GEECS-DataPortal ``type_plots.note_body``).
DRAFT = "**Title** — this scan type's standard plots (`{stem}`), requested by Ada.\n\n![a](x.png)"
T0 = datetime(2026, 9, 11, 10, tzinfo=timezone.utc)


def entry(body: str, minutes: int = 0, status: str = "kept", **kw) -> LogEntry:
    """A stored scan note, as the store would hand it back."""
    at = T0 + timedelta(minutes=minutes)
    return LogEntry(
        entry_id=f"e{minutes:011d}",
        day=DAY,
        scan=1,
        author=kw.pop("author", "Ada"),
        body_md=body,
        tags=parse_tags(body),
        status=status,
        kind="agent_draft" if status == "draft" else "note",
        created_at=at,
        updated_at=at,
        **kw,
    )


def posted(body: str, minutes: int = 0) -> LogEntry:
    """The portal's post of a type's plots: a kept note signed by the operator."""
    return entry(body, minutes, payload={"kind": "analysis", "analyzer": POSTED_MARKER})


class Portal:
    """A fake portal: the type list, and each scan's jobs as the test sets them."""

    def __init__(self) -> None:
        self.experiment: Optional[str] = "Undulator"
        self.types: Optional[list[dict]] = [
            {"id": "ebeam", "title": "Electron beams standard"},
            {"id": "focus", "title": "Focus scan"},
        ]
        self.post_status = 202
        self.post_body: Any = {}
        self.jobs: dict[str, dict] = {}
        self.calls: list[tuple[str, str, Optional[dict]]] = []

    def __call__(self, method: str, path: str, body: Optional[dict]):
        self.calls.append((method, path, body))
        if path == "/api/scan-types":
            if self.types is None:
                return 0, {"detail": "the portal did not answer: refused"}
            named = {} if self.experiment is None else {"experiment": self.experiment}
            return 200, named | {"types": self.types}
        if method == "POST":
            if self.post_status == 202:
                self.jobs[body["scan_type"]] = {"state": "running"}
            return self.post_status, self.post_body
        return 200, {"jobs": self.jobs}

    def posts(self) -> list[tuple[str, dict]]:
        return [(p, b) for m, p, b in self.calls if m == "POST"]


# ---------------------------------------------------------------- the claim


class TestClaim:
    def test_none_without_a_type_tag(self) -> None:
        assert claimed_type([entry("plain"), entry("#typo not a type")]) is None

    def test_the_newest_kept_one_counts(self) -> None:
        c = claimed_type(
            [
                entry(note_body("ebeam", "E"), 1),
                entry(note_body("focus", "F"), 5, author="Bo"),
            ]  # fmt: skip
        )
        assert c is not None and (c.stem, c.author) == ("focus", "Bo")

    def test_a_draft_never_sets_a_type(self) -> None:
        c = claimed_type([entry("#type-ebeam", 1), entry("#type-focus", 5, status="draft")])  # fmt: skip
        assert c is not None and c.stem == "ebeam"

    def test_the_scanners_stamp_is_the_type_until_a_note_claims_one(self) -> None:
        c = claimed_type([entry("plain")], "ebeam")
        assert c is not None and (c.stem, c.stamped) == ("ebeam", True)
        c = claimed_type([entry("#type-focus", 1, author="Bo")], "ebeam")
        assert c is not None and (c.stem, c.author, c.stamped) == ("focus", "Bo", False)
        # a draft claims nothing: the stamp stands
        assert claimed_type([entry("#type-focus", 1, status="draft")], "ebeam").stem == "ebeam"  # fmt: skip
        assert claimed_type([], None) is None

    def test_the_note_is_one_line_carrying_the_tag(self) -> None:
        body = note_body("ebeam", "Electron beams standard")
        assert body == "Scan type: Electron beams standard #type-ebeam"
        assert parse_tags(body) == ["type-ebeam"]


class TestHead:
    claim = claimed_type([entry("#type-ebeam")])

    def test_without_a_post_here_the_operators_note_says_posted(self) -> None:
        note = posted(DRAFT.format(stem="ebeam"), 9)
        h = type_head(self.claim, "Electron beams standard", None, [note])
        assert (h.state, h.word, h.draft_id) == ("ok", "posted", note.entry_id)

    def test_an_earlier_portals_agent_draft_still_says_posted(self) -> None:
        draft = entry(DRAFT.format(stem="ebeam"), 9, status="draft", author=POSTER)
        h = type_head(self.claim, "E", None, [draft])
        assert (h.word, h.draft_id) == ("posted", draft.entry_id)

    def test_a_persons_note_with_the_same_heading_is_not_a_post(self) -> None:
        mine = entry(DRAFT.format(stem="ebeam"), 9)
        assert type_head(self.claim, "E", None, [mine]).word == "not posted"

    def test_a_post_of_the_scans_earlier_type_is_not_this_ones(self) -> None:
        earlier = posted(DRAFT.format(stem="focus"), 9)
        h = type_head(self.claim, "E", None, [earlier])
        assert (h.word, h.draft_id) == ("not posted", None)
        assert type_head(self.claim, None, None, []).word == "not posted"
        assert type_head(self.claim, None, None, []).title == "ebeam"

    @pytest.mark.parametrize(
        ("state", "detail", "chip", "live"),
        [
            ("waiting", "waits for the scan to finish", "queued", True),
            ("posting", "", "running", True),
            ("posted", "", "ok", False),
            ("posted", "1 set not posted", "degraded", False),
            ("failed", "no scan 9", "failed", False),
            ("nothing", "nothing to post", "unknown", False),
        ],
    )
    def test_a_post_of_this_type_says_how_it_went(
        self, state, detail, chip, live
    ) -> None:
        h = type_head(self.claim, "E", Post("ebeam", "Ada", state, detail), [])
        assert (h.state, h.detail, h.live) == (chip, detail, live)

    def test_a_post_of_another_type_is_not_this_ones(self) -> None:
        h = type_head(self.claim, "E", Post("focus", "Ada", "failed", "x"), [])
        assert (h.word, h.detail) == ("not posted", "")


# --------------------------------------------------------------- the poster


class TestPoster:
    def test_an_accepted_post_is_followed_to_its_end(self) -> None:
        portal = Portal()
        poster = TypePoster(portal, "Undulator", tick_s=0)
        assert poster.request(DAY, 1, "ebeam", "Ada").state == type_posts.POSTING
        assert portal.posts() == [(f"/api/scan/{DAY}/1/type-plots", {"scan_type": "ebeam", "author": "Ada", "experiment": "Undulator"})]  # fmt: skip
        poster.tick()
        assert poster.posts_for(DAY)[1].state == type_posts.POSTING
        portal.jobs["ebeam"] = {"state": "done", "error": "1 set not posted"}
        poster.tick()
        post = poster.posts_for(DAY)[1]
        assert (post.state, post.detail) == (type_posts.POSTED, "1 set not posted")

    def test_a_scan_still_recording_waits_and_is_asked_again(self) -> None:
        portal = Portal()
        portal.post_status, portal.post_body = 409, {"detail": "still recording"}
        poster = TypePoster(portal, "Undulator", tick_s=0)
        post = poster.request(DAY, 1, "ebeam", "Ada")
        assert (post.state, post.detail) == (type_posts.WAITING, "waits for the scan to finish")  # fmt: skip
        poster.tick()
        assert len(portal.posts()) == 2
        portal.post_status = 202
        poster.tick()
        assert poster.posts_for(DAY)[1].state == type_posts.POSTING

    def test_a_wait_ends(self, monkeypatch) -> None:
        portal = Portal()
        portal.post_status = 409
        poster = TypePoster(portal, "Undulator", tick_s=0)
        poster.request(DAY, 1, "ebeam", "Ada")
        monkeypatch.setattr(type_posts, "WAIT_S", -1.0)
        poster.tick()
        assert poster.posts_for(DAY)[1].state == type_posts.FAILED

    @pytest.mark.parametrize(
        ("status", "body", "words"),
        [
            (404, {"detail": "no single scan 1 on 2026-09-11"}, "no single scan 1"),
            (500, "boom", "refused it (500)"),
        ],
    )
    def test_a_refusal_fails_in_the_portals_words(self, status, body, words) -> None:
        portal = Portal()
        portal.post_status, portal.post_body = status, body
        post = TypePoster(portal, "Undulator", tick_s=0).request(DAY, 1, "ebeam", "Ada")
        assert post.state == type_posts.FAILED and words in post.detail

    def test_this_types_own_run_is_followed_never_posted_twice(self) -> None:
        portal = Portal()
        portal.post_status = 409
        portal.post_body = {"detail": "busy", "job": {"analyzer_id": "type:ebeam", "state": "running"}}  # fmt: skip
        portal.jobs["ebeam"] = {"state": "running"}
        poster = TypePoster(portal, "Undulator", tick_s=0)
        assert poster.request(DAY, 1, "ebeam", "Ada").state == type_posts.POSTING
        portal.jobs["ebeam"] = {"state": "done"}
        poster.tick()
        assert poster.posts_for(DAY)[1].state == type_posts.POSTED
        assert len(portal.posts()) == 1

    def test_another_analysis_running_waits(self) -> None:
        portal = Portal()
        portal.post_status = 409
        portal.post_body = {"detail": "busy", "job": {"analyzer_id": "UC_Crop"}}
        post = TypePoster(portal, "Undulator", tick_s=0).request(DAY, 1, "ebeam", "Ada")
        assert post.state == type_posts.WAITING and "analysis" in post.detail

    @pytest.mark.parametrize(
        ("started", "state"), [(True, type_posts.POSTED), (False, type_posts.FAILED)]
    )
    def test_no_answer_is_followed_not_failed(self, started, state) -> None:
        portal = Portal()
        portal.post_status = 0
        portal.post_body = {"detail": "the portal did not answer: timed out"}
        poster = TypePoster(portal, "Undulator", tick_s=0)
        assert poster.request(DAY, 1, "ebeam", "Ada").state == type_posts.POSTING
        if started:  # it had started the job after all
            portal.jobs["ebeam"] = {"state": "done", "submitted": time.time()}
        poster.tick()
        assert poster.posts_for(DAY)[1].state == state

    def test_a_slow_portals_job_is_this_posts(self, monkeypatch) -> None:
        # the portal submits its job 20 s in; this side gives up at 30 s
        clock = [1_000_000.0]
        monkeypatch.setattr(type_posts.time, "time", lambda: clock[0])
        portal = Portal()
        portal.post_status = 0
        portal.post_body = {"detail": "the portal did not answer: timed out"}
        real_call = portal.__call__

        def slow(method, path, body):
            if method == "POST":
                portal.jobs["ebeam"] = {"state": "done", "submitted": clock[0] + 20}
                clock[0] += 30
            return real_call(method, path, body)

        poster = TypePoster(slow, "Undulator", tick_s=0)
        poster.request(DAY, 1, "ebeam", "Ada")
        poster.tick()
        assert poster.posts_for(DAY)[1].state == type_posts.POSTED

    def test_no_answer_never_takes_an_earlier_posts_record(self) -> None:
        portal = Portal()
        portal.jobs["ebeam"] = {"state": "done", "submitted": time.time() - 3600}
        portal.post_status = 0
        portal.post_body = {"detail": "the portal did not answer: timed out"}
        poster = TypePoster(portal, "Undulator", tick_s=0)
        poster.request(DAY, 1, "ebeam", "Ada")
        poster.tick()
        post = poster.posts_for(DAY)[1]
        assert (post.state, post.detail) == (
            type_posts.FAILED,
            "the portal did not answer",
        )

    def test_a_job_the_portal_lost_fails(self) -> None:
        portal = Portal()
        poster = TypePoster(portal, "Undulator", tick_s=0)
        poster.request(DAY, 1, "ebeam", "Ada")
        portal.jobs.clear()
        poster.tick()
        assert "restarted" in poster.posts_for(DAY)[1].detail

    def test_the_type_list_is_kept_when_the_portal_is_down(self, monkeypatch) -> None:
        portal = Portal()
        poster = TypePoster(portal, "Undulator", tick_s=0)
        poster._read_types()  # the first read runs in the background; here, now
        assert poster.types() == {"ebeam": "Electron beams standard", "focus": "Focus scan"}  # fmt: skip
        portal.types = None
        poster._read_types()  # the background re-read, run here
        assert "ebeam" in poster.types()

    def test_the_mark_moves_with_a_post(self) -> None:
        portal = Portal()
        poster = TypePoster(portal, "Undulator", tick_s=0)
        before = poster.mark(DAY)
        poster.request(DAY, 1, "ebeam", "Ada")
        assert poster.mark(DAY) != before and poster.mark("2026-09-12") == ""


# ------------------------------------------------------------- the routes


@pytest.fixture
def portal() -> Portal:
    return Portal()


@pytest.fixture
def client(share: Path, tmp_path: Path, portal: Portal) -> TestClient:
    """A writable logbook over the shared fixture day, with a fake portal."""
    app = create_app(
        "Undulator",
        base_directory=share,
        notes_db=tmp_path / "n.db",
        portal_call=portal,
    )
    app.state.type_poster._read_types()  # the first read, now rather than in the background
    return TestClient(app)


def head(html: str, scan: str) -> str:
    """One scan block's <summary>."""
    m = re.search(rf'id="{scan}">\s*<summary class="scanhead">(.*?)</summary>', html, re.S)  # fmt: skip
    assert m, scan
    return m.group(1)


def stamp(share: Path, n: int, stem: str) -> None:
    """Give scan *n* the ``[Scan Type]`` the worker writes for a typed submission."""
    ini = next(share.glob(f"Undulator/Y2026/09-Sep/26_0911/scans/Scan{n:03d}/ScanInfoScan{n:03d}.ini"))  # fmt: skip
    ini.write_text(ini.read_text() + f"\n[Scan Type]\nName = {stem}\n")


def notes(client: TestClient) -> list[dict]:
    return client.get(f"/api/day/{DAY}/entries").json()


class TestRoutes:
    def test_choosing_writes_the_note_then_asks_for_the_post(
        self, client: TestClient, portal: Portal
    ) -> None:
        res = client.post(f"/api/day/{DAY}/scans/1/type", json={"scan_type": "ebeam", "author": "Ada"})  # fmt: skip
        assert res.status_code == 201, res.text
        assert res.json()["post"]["state"] == "posting"
        (note,) = notes(client)
        assert (note["scan"], note["author"], note["status"]) == (1, "Ada", "kept")
        assert note["tags"] == ["type-ebeam"]
        assert portal.posts()[-1][0] == f"/api/scan/{DAY}/1/type-plots"

    def test_the_note_stays_when_the_post_fails(self, client: TestClient, portal: Portal) -> None:  # fmt: skip
        portal.post_status, portal.post_body = 404, {"detail": "no logbook entry"}
        res = client.post(f"/api/day/{DAY}/scans/1/type", json={"scan_type": "ebeam", "author": "Ada"})  # fmt: skip
        assert res.json()["post"] == {"stem": "ebeam", "state": "failed", "detail": "no logbook entry"}  # fmt: skip
        assert len(notes(client)) == 1
        html = client.get(f"/day/{DAY}").text
        h = head(html, "Scan001")
        assert 'class="type-title">Electron beams standard<' in h
        assert 'data-state="failed">not posted<' in h and "no logbook entry" in h
        assert 'data-type-post="1"' in h

    @pytest.mark.parametrize(
        ("path", "body", "status"),
        [
            ("1/type", {"scan_type": "nope", "author": "Ada"}, 404),
            ("7/type", {"scan_type": "ebeam", "author": "Ada"}, 404),
            ("1/type", {"scan_type": "ebeam", "author": "  "}, 422),
            ("1/type-plots", {"author": "Ada"}, 404),  # no type claimed yet
        ],
    )
    def test_refusals_write_nothing(self, client, portal, path, body, status) -> None:
        assert client.post(f"/api/day/{DAY}/scans/{path}", json=body).status_code == status  # fmt: skip
        assert notes(client) == [] and portal.posts() == []

    def test_post_again_posts_the_claimed_type(self, client: TestClient, portal: Portal) -> None:  # fmt: skip
        body = {"day": DAY, "author": "Bo", "scan": 1, "body_md": "focus #type-focus"}
        client.post("/api/entries", json=body).raise_for_status()
        res = client.post(f"/api/day/{DAY}/scans/1/type-plots", json={"author": "Ada"})
        assert res.status_code == 202 and res.json()["post"]["stem"] == "focus"

    def test_the_picker_is_offered_on_scans_alone(self, client: TestClient) -> None:
        html = client.get(f"/day/{DAY}").text
        forms = re.findall(r'data-type-choose="(\d+)"', html)
        assert forms and len(forms) == html.count(
            '<details class="panel scan" id="Scan'
        )
        assert '<option value="ebeam">Electron beams standard</option>' in html
        assert "scantype.js" in html

    def test_a_head_can_post_when_the_list_has_not_come(self, share, tmp_path, portal) -> None:  # fmt: skip
        portal.types = None  # the portal does not answer: no list, no picker
        client = TestClient(create_app("Undulator", base_directory=share, notes_db=tmp_path / "n.db", portal_call=portal))  # fmt: skip
        body = {"day": DAY, "author": "Bo", "scan": 1, "body_md": "#type-focus"}
        client.post("/api/entries", json=body).raise_for_status()
        html = client.get(f"/day/{DAY}").text
        assert "data-type-choose" not in html
        assert "scantype.js" in html and 'data-type-post="1"' in head(html, "Scan001")

    def test_the_types_are_listed_for_the_scanner(self, client: TestClient) -> None:
        assert client.get("/api/scan-types").json() == {
            "types": [
                {"id": "ebeam", "title": "Electron beams standard"},
                {"id": "focus", "title": "Focus scan"},
            ]
        }

    def test_a_stamped_scan_shows_its_type_with_no_note(self, share, client) -> None:  # fmt: skip
        stamp(share, 1, "ebeam")
        h = head(client.get(f"/day/{DAY}").text, "Scan001")
        assert 'class="type-title">Electron beams standard<' in h
        assert 'title="the scanner"' in h and 'data-type-post="1"' in h
        assert "type-title" not in head(client.get(f"/day/{DAY}").text, "Scan006")

    def test_the_scanners_post_posts_the_stamp(self, share, client, portal) -> None:  # fmt: skip
        stamp(share, 1, "ebeam")
        res = client.post(f"/api/day/{DAY}/scans/1/type-plots", json={"author": "Ada"})
        assert res.status_code == 202, res.text
        assert res.json()["post"]["stem"] == "ebeam"
        assert portal.posts()[-1][1]["scan_type"] == "ebeam"
        assert notes(client) == []  # the stamp is the claim: no note written

    def test_a_persons_note_outranks_the_stamp(self, share, client, portal) -> None:  # fmt: skip
        stamp(share, 1, "ebeam")
        body = {"day": DAY, "author": "Bo", "scan": 1, "body_md": "#type-focus"}
        client.post("/api/entries", json=body).raise_for_status()
        res = client.post(f"/api/day/{DAY}/scans/1/type-plots", json={"author": "scanner"})  # fmt: skip
        assert res.json()["post"]["stem"] == "focus"
        assert 'class="type-title">Focus scan<' in head(client.get(f"/day/{DAY}").text, "Scan001")  # fmt: skip

    def test_the_stamp_moves_when_a_post_does(self, client: TestClient, portal: Portal) -> None:  # fmt: skip
        client.post(f"/api/day/{DAY}/scans/1/type", json={"scan_type": "ebeam", "author": "Ada"})  # fmt: skip
        before = client.get(f"/api/day/{DAY}/stamp").json()["stamp"]
        portal.jobs["ebeam"] = {"state": "failed", "error": "boom"}
        _poster(client).tick()
        assert client.get(f"/api/day/{DAY}/stamp").json()["stamp"] != before


class TestAnotherExperimentsPortal:
    """A portal serving another experiment offers no types and is asked nothing."""

    @pytest.mark.parametrize("served", ["PulsedWire", None])
    def test_no_types_and_no_post(self, share, client, portal, served) -> None:
        stamp(share, 1, "ebeam")
        portal.experiment = served  # None: a portal that names no experiment
        poster = _poster(client)
        poster._read_types()
        assert client.get("/api/scan-types").json() == {"types": []}
        assert "data-type-choose" not in client.get(f"/day/{DAY}").text
        res = client.post(f"/api/day/{DAY}/scans/1/type-plots", json={"author": "Ada"})
        post = res.json()["post"]
        assert post["state"] == type_posts.FAILED and portal.posts() == []
        assert repr(served or "") in post["detail"] and "'Undulator'" in post["detail"]
        assert "its own experiment's portal" in post["detail"]
        portal.experiment = "Undulator"  # put right: the next ask goes through
        res = client.post(f"/api/day/{DAY}/scans/1/type-plots", json={"author": "Ada"})
        assert res.json()["post"]["state"] == type_posts.POSTING

    def test_every_request_names_the_experiment(self, share, client, portal) -> None:
        stamp(share, 1, "ebeam")
        client.post(f"/api/day/{DAY}/scans/1/type-plots", json={"author": "Ada"})
        _poster(client).tick()
        assert portal.posts()[-1][1]["experiment"] == "Undulator"
        assert portal.calls[-1][1].endswith("/1/type-plots?experiment=Undulator")

    def test_the_portals_own_refusal_fails_never_waits(self, share, client, portal) -> None:  # fmt: skip
        # the portal changed experiment since its types were read
        stamp(share, 1, "ebeam")
        portal.post_status = 409
        portal.post_body = {"detail": "serves 'PulsedWire'", "experiment": "PulsedWire"}
        res = client.post(f"/api/day/{DAY}/scans/1/type-plots", json={"author": "Ada"})
        post = res.json()["post"]
        assert (post["state"], post["detail"]) == (type_posts.FAILED, "serves 'PulsedWire'")  # fmt: skip


def _poster(client: TestClient) -> TypePoster:
    """The app's poster (``app.state.type_poster``)."""
    return client.app.state.type_poster


class TestWithoutAPortal:
    def test_no_portal_no_picker_no_verbs(self, share: Path, tmp_path: Path) -> None:
        client = TestClient(create_app("Undulator", base_directory=share, notes_db=tmp_path / "n.db"))  # fmt: skip
        html = client.get(f"/day/{DAY}").text
        assert "data-type-choose" not in html and "scantype.js" not in html
        res = client.post(f"/api/day/{DAY}/scans/1/type", json={"scan_type": "ebeam", "author": "Ada"})  # fmt: skip
        assert res.status_code in (404, 405)

    def test_a_typed_tag_still_shows_the_type(
        self, share: Path, tmp_path: Path
    ) -> None:
        client = TestClient(create_app("Undulator", base_directory=share, notes_db=tmp_path / "n.db"))  # fmt: skip
        body = {"day": DAY, "author": "Bo", "scan": 1, "body_md": "#type-focus"}
        client.post("/api/entries", json=body).raise_for_status()
        h = head(client.get(f"/day/{DAY}").text, "Scan001")
        assert 'class="type-title">focus<' in h and "data-type-post" not in h

    def test_a_path_shaped_portal_url_is_refused(self, share: Path, tmp_path: Path) -> None:  # fmt: skip
        with pytest.raises(ValueError, match="absolute"):
            create_app("Undulator", base_directory=share, notes_db=tmp_path / "n.db", portal_url="/portal")  # fmt: skip
