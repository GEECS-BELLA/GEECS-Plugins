"""A scan's conclusion: a ``#conclusion`` note, drawn in the scan's head line.

The rule (``conclusion.py``): the newest kept note on the scan carrying
the tag, its first paragraph without the tag; a draft is never shown, a
kept note counts whoever wrote it; other conclusions are counted. The page draws it in the head so it
reads while the scan is shut, and offers "+ conclusion" on scans alone.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_schemas.log_entry import LogEntry

from geecs_logbook.app import create_app
from geecs_logbook.conclusion import conclusion
from geecs_logbook.tags import parse_tags, without_tag

T0 = datetime(2026, 9, 11, 10, tzinfo=timezone.utc)


def entry(body: str, minutes: int = 0, status: str = "kept", **kw) -> LogEntry:
    """A stored scan note, as the store would hand it back."""
    at = T0 + timedelta(minutes=minutes)
    return LogEntry(
        entry_id=f"e{minutes:011d}",
        day="2026-09-11",
        scan=1,
        author=kw.pop("author", "Ada"),
        body_md=body,
        tags=parse_tags(body),
        status=status,
        kind=kw.pop("kind", "agent_draft" if status == "draft" else "note"),
        created_at=at,
        updated_at=at,
        **kw,
    )


class TestWithoutTag:
    """Only what counts as the tag is removed."""

    @pytest.mark.parametrize(
        ("body", "out"),
        [
            ("#conclusion best at 2 mm", " best at 2 mm"),
            ("best #Conclusion at 2 mm", "best  at 2 mm"),
            (
                "#conclusions and C#conclusion stay",
                "#conclusions and C#conclusion stay",
            ),
            ("#laser #conclusion", "#laser "),
        ],
    )
    def test_cases(self, body: str, out: str) -> None:
        """Case-blind, whole tags only, other tags kept."""
        assert without_tag(body, "conclusion") == out


class TestConclusion:
    """Which note a scan's head line shows."""

    def test_none_without_the_tag(self) -> None:
        """Ordinary notes are not a conclusion."""
        assert conclusion([entry("a plain note"), entry("#laser tuned")]) is None

    def test_the_newest_kept_one_with_the_others_counted(self) -> None:
        """Two conclusions: the later shows, the earlier is "+1 more"."""
        c = conclusion(
            [
                entry("#conclusion later", 5, author="Bo"),
                entry("#conclusion earlier", 1),
                entry("plain", 9),
            ]
        )
        assert c is not None
        assert (c.text, c.author, c.more) == ("later", "Bo", 1)

    def test_a_draft_is_never_shown(self) -> None:
        """A draft waits to be kept, whoever wrote it."""
        assert conclusion([entry("#conclusion guessed", status="draft")]) is None
        c = conclusion(
            [entry("#conclusion mine", 1), entry("#conclusion bot", 2, status="draft")]
        )
        assert c is not None and (c.text, c.more) == ("mine", 0)

    def test_an_agents_kept_note_counts_as_a_persons_does(self) -> None:
        """An agent's entry is posted kept, so its conclusion is drawn like any other."""
        c = conclusion(
            [
                entry("#conclusion mine", 1),
                entry("#conclusion the agent's", 2, kind="agent_analysis"),
            ]
        )
        assert c is not None and (c.text, c.more) == ("the agent's", 1)

    def test_the_text_is_the_first_paragraph_without_the_tag(self) -> None:
        """The tag on a line of its own, markdown stripped as the summary does."""
        c = conclusion(
            [entry("#conclusion\n\nJitter is **compressor** drift.\n\nMore.")]
        )
        assert c is not None and c.text == "Jitter is compressor drift."


@pytest.fixture
def client(share: Path, tmp_path: Path) -> TestClient:
    """A writable logbook over the shared fixture day."""
    return TestClient(
        create_app("Undulator", base_directory=share, notes_db=tmp_path / "n.db")
    )


def head(html: str, scan: str) -> str:
    """One scan block's <summary>."""
    m = re.search(
        rf'id="{scan}">\s*<summary class="scanhead">(.*?)</summary>', html, re.S
    )
    assert m, scan
    return m.group(1)


def post(client: TestClient, **kw) -> None:
    """Write one note on the fixture day."""
    body = {"day": "2026-09-11", "author": "Ada", **kw}
    client.post("/api/entries", json=body).raise_for_status()


class TestThePage:
    """The day page draws it in the head and offers to add one."""

    def test_the_head_shows_the_conclusion(self, client: TestClient) -> None:
        """Scan001's head carries its conclusion; Scan006's says none yet."""
        post(client, scan=1, body_md="#conclusion Best at z = 2.1 mm")
        html = client.get("/day/2026-09-11").text
        assert 'class="concl-text">Best at z = 2.1 mm<' in head(html, "Scan001")
        assert "none yet" in head(html, "Scan006")

    def test_a_note_between_scans_is_no_scans_conclusion(
        self, client: TestClient
    ) -> None:
        """Only a note anchored to the scan counts, not one after it."""
        post(client, after=1, body_md="#conclusion of the gap")
        assert "of the gap</span>" not in head(
            client.get("/day/2026-09-11").text, "Scan001"
        )

    def test_a_read_only_logbook_draws_no_empty_line(self, share: Path) -> None:
        """Without a store nobody can add one, so "none yet" says nothing."""
        html = (
            TestClient(create_app("Undulator", base_directory=share))
            .get("/day/2026-09-11")
            .text
        )
        assert "scanconclusion" not in html

    def test_add_conclusion_is_offered_on_scans_alone(self, client: TestClient) -> None:
        """One "+ conclusion" per scan block; none on the day, a gap or the ops book."""
        html = client.get("/day/2026-09-11").text
        openers = re.findall(
            r'data-open-composer="([^"]+)"\s+data-compose-tag="conclusion"', html
        )
        assert openers and all(a.startswith("scan-") for a in openers)
        assert len(openers) == html.count('<details class="panel scan" id="Scan')
        assert "data-compose-tag" not in client.get("/month/2026-09").text


def test_without_tag_leaves_code_alone() -> None:
    """Text inside a code span or a fence is not a tag, so it is kept."""
    body = "#conclusion run `grep #conclusion`\n\n```\n#conclusion\n```"
    assert (
        without_tag(body, "conclusion")
        == " run `grep #conclusion`\n\n```\n#conclusion\n```"
    )
