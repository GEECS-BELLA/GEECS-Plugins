"""Sending a Plot-tab figure to the scan's logbook entry.

Two layers, tested apart: the four-call conversation with the logbook
(:mod:`geecs_portal.logbook_send`, driven against an in-process fake
logbook through an httpx transport) and the route's gate ladder (through
``TestClient``, with the conversation stubbed out).
"""

from __future__ import annotations

import base64
import dataclasses
import json
import re
from pathlib import Path
from typing import Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from geecs_portal import logbook_send
from geecs_data_utils.tiled_catalog import RunDetail, summary_from_metadata

from geecs_portal.app import create_app
from test_app import FakeCatalog, _detail

_UID = "uid-002"  # TEST_DAY, Scan 002 in the fake catalog
_BASE = "http://logbook.example:8400"

#: A one-pixel PNG — the bytes never matter here, only that they survive.
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_DATA_URL = "data:image/png;base64," + base64.b64encode(_PNG).decode()


class FakeLogbook:
    """The logbook's write verbs, enough of them to hold a conversation.

    Entries are dicts with a ``version`` that moves on every write, which
    is the part that matters: the real store rejects a stale one, so a
    client that patches with the version it read *before* uploading is a
    bug this fake can see.
    """

    def __init__(self) -> None:
        self.entries: dict[str, dict] = {}
        self.created: list[dict] = []
        self.uploads: list[bytes] = []
        self._next = 0
        #: Set to fail the next N patches with 409, to drive the retry.
        self.conflicts = 0
        #: Entry ids that answer 404 to an upload (deleted under us).
        self.gone: set[str] = set()
        #: Every PATCH attempt, 409s included — the retry loop would
        #: otherwise heal a stale-version bug into an invisible one.
        self.patch_attempts = 0
        #: Answer a GET without ``body_md`` / with a null one (skew).
        self.drop_body_md = False
        self.null_body_md = False
        #: Settings documents as stored, by the name the store gave them.
        self.documents: dict[str, dict] = {}
        #: Answer a JSON upload with this status (415: a logbook from
        #: before it took them; 503: it could not store the file).
        self.refuse_json = 0

    def handler(self, request: httpx.Request) -> httpx.Response:  # noqa: C901
        path = request.url.path
        if request.method == "POST" and path == "/api/entries":
            body = json.loads(request.content)
            self._next += 1
            entry_id = f"e{self._next:04d}"
            self.entries[entry_id] = {
                "entry_id": entry_id,
                "version": 1,
                "body_md": body["body_md"],
                "day": body["day"],
                "scan": body["scan"],
                "author": body["author"],
                "book": body["book"],
            }
            self.created.append(body)
            return httpx.Response(201, json=self.entries[entry_id])

        parts = path.strip("/").split("/")
        if len(parts) >= 3 and parts[:2] == ["api", "entries"]:
            entry_id = parts[2]
            if entry_id in self.gone or entry_id not in self.entries:
                return httpx.Response(404, json={"detail": "no such entry"})
            entry = self.entries[entry_id]
            if len(parts) == 4 and parts[3] == "attachments":
                if b"application/json" in request.content:
                    if self.refuse_json:
                        return httpx.Response(
                            self.refuse_json, json={"detail": "refused"}
                        )
                    offered = re.search(rb'filename="([^"]+)"', request.content)
                    assert offered is not None
                    name = offered.group(1).decode()
                    start = request.content.index(b"{")
                    end = request.content.rindex(b"}") + 1
                    self.documents[name] = json.loads(request.content[start:end])
                    entry["version"] += 1
                    return httpx.Response(
                        201,
                        json={
                            "attachment": {"filename": name},
                            "link": f"attachments/{entry_id}/{name}",
                        },
                    )
                self.uploads.append(request.content)
                entry["version"] += 1  # an upload moves the version
                name = f"plot-{len(self.uploads)}.png"
                return httpx.Response(
                    201,
                    json={
                        "attachment": {"filename": name},
                        "link": f"attachments/{entry_id}/{name}",
                    },
                )
            if request.method == "GET":
                served = dict(entry)
                if self.drop_body_md:
                    served.pop("body_md")
                elif self.null_body_md:
                    served["body_md"] = None
                return httpx.Response(200, json=served)
            if request.method == "PATCH":
                body = json.loads(request.content)
                self.patch_attempts += 1
                if self.conflicts:
                    self.conflicts -= 1
                    return httpx.Response(409, json={"detail": "version moved"})
                if body["expected_version"] != entry["version"]:
                    return httpx.Response(409, json={"detail": "stale version"})
                entry["body_md"] = body["body_md"]
                entry["version"] += 1
                return httpx.Response(200, json=entry)
        return httpx.Response(404, json={"detail": f"no route {path}"})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def only_entry(self) -> dict:
        assert len(self.entries) == 1, self.entries
        return next(iter(self.entries.values()))


def _send(book: FakeLogbook, **over) -> logbook_send.SendResult:
    kwargs = {
        "base_url": _BASE,
        "day": "2026-07-12",
        "scan": 2,
        "author": "Ada",
        "png": _PNG,
        "caption": "jet_pressure vs shot",
        "source_url": "http://portal/run/uid-002?y=jet_pressure",
    }
    kwargs.update(over)
    with book.client() as client:
        return logbook_send.send_plot(client=client, **kwargs)


class TestPureShapes:
    """The bits of markdown the body is assembled from."""

    def test_image_markdown_keeps_the_caption_as_alt_text(self) -> None:
        md = logbook_send.image_markdown("jet vs shot", "attachments/e1/p.png")
        assert md == "![jet vs shot](attachments/e1/p.png)"

    def test_brackets_in_a_caption_cannot_break_the_link(self) -> None:
        """A ``]`` in alt text would end the link early and orphan the image."""
        md = logbook_send.image_markdown("U [kV] vs shot", "attachments/e1/p.png")
        assert md == "![U (kV) vs shot](attachments/e1/p.png)"
        assert md.count("](") == 1

    def test_an_empty_caption_still_names_something(self) -> None:
        assert logbook_send.image_markdown("   ", "a.png") == "![plot](a.png)"

    def test_append_separates_paragraphs_with_a_blank_line(self) -> None:
        """Consecutive image PARAGRAPHS are what the logbook grids."""
        out = logbook_send.appended_body("![a](1.png)\n", "![b](2.png)")
        assert out == "![a](1.png)\n\n![b](2.png)\n"

    def test_append_to_an_empty_body_adds_no_leading_blank_line(self) -> None:
        assert logbook_send.appended_body("", "![b](2.png)") == "![b](2.png)\n"


class TestDataUrl:
    """What the browser hands over, and what is refused."""

    def test_round_trip(self) -> None:
        assert logbook_send.decode_png_data_url(_DATA_URL) == _PNG

    def test_a_non_png_data_url_is_refused(self) -> None:
        """The logbook keys the stored extension off the content type."""
        jpeg = "data:image/jpeg;base64," + base64.b64encode(_PNG).decode()
        with pytest.raises(ValueError, match="data:image/png"):
            logbook_send.decode_png_data_url(jpeg)

    def test_a_bare_url_is_refused(self) -> None:
        with pytest.raises(ValueError, match="data:image/png"):
            logbook_send.decode_png_data_url("http://example/plot.png")

    def test_broken_base64_is_refused(self) -> None:
        with pytest.raises(ValueError, match="base64"):
            logbook_send.decode_png_data_url("data:image/png;base64,not!base64")


class TestSendCreates:
    """The first plot for a scan makes the entry it lives in."""

    def test_entry_is_created_on_the_scan(self) -> None:
        book = FakeLogbook()
        result = _send(book)
        assert result.appended is False
        created = book.created[0]
        assert created["day"] == "2026-07-12"
        assert created["scan"] == 2
        assert created["book"] == "scans"
        assert created["author"] == "Ada"

    def test_the_png_reaches_the_store(self) -> None:
        book = FakeLogbook()
        _send(book)
        assert len(book.uploads) == 1
        assert _PNG in book.uploads[0]  # multipart-wrapped, bytes intact

    def test_the_body_links_the_image_the_store_named(self) -> None:
        """The store claims the free filename; the body must use THAT one."""
        book = FakeLogbook()
        result = _send(book)
        body = book.only_entry()["body_md"]
        assert result.link == "attachments/e0001/plot-1.png"
        assert "![jet_pressure vs shot](attachments/e0001/plot-1.png)" in body

    def test_the_portal_link_sits_above_the_images(self) -> None:
        """A paragraph BETWEEN two images would split the run the renderer grids."""
        book = FakeLogbook()
        _send(book)
        body = book.only_entry()["body_md"]
        assert body.index("http://portal/run/uid-002") < body.index("![jet_pressure")

    def test_no_source_url_leaves_the_body_starting_with_the_image(self) -> None:
        book = FakeLogbook()
        _send(book, source_url="")
        assert book.only_entry()["body_md"].startswith("![jet_pressure")

    def test_the_patch_uses_the_version_from_after_the_upload(self) -> None:
        """The upload moves the version, so a value read before it is stale.

        Asserting on the RESULT would not catch this: the retry re-reads
        and the second attempt succeeds, so a stale-version bug heals
        itself into a body that looks right. The wasted attempt is the
        only evidence, so that is what is asserted.
        """
        book = FakeLogbook()
        _send(book)
        assert book.patch_attempts == 1
        assert book.only_entry()["body_md"].count("![") == 1


class TestSendAppends:
    """A second plot joins the first, which is what makes a figure grid."""

    def test_two_images_land_in_one_entry_as_a_run(self) -> None:
        book = FakeLogbook()
        first = _send(book)
        second = _send(book, entry_id=first.entry_id, caption="charge vs shot")
        assert second.appended is True
        assert second.entry_id == first.entry_id
        body = book.only_entry()["body_md"]
        assert "![jet_pressure vs shot](attachments/e0001/plot-1.png)" in body
        assert "![charge vs shot](attachments/e0001/plot-2.png)" in body
        # Blank line between them: two image PARAGRAPHS, not one paragraph.
        assert "plot-1.png)\n\n![charge" in body

    def test_appending_does_not_repeat_the_portal_link(self) -> None:
        book = FakeLogbook()
        first = _send(book)
        _send(book, entry_id=first.entry_id, source_url="http://portal/other")
        assert book.only_entry()["body_md"].count("http://portal/") == 1

    def test_a_conflict_is_retried_against_the_fresh_body(self) -> None:
        """Someone saving the entry mid-send must not lose their sentence."""
        book = FakeLogbook()
        first = _send(book)
        book.entries[first.entry_id]["body_md"] += "\n\nthe jet was misaligned\n"
        book.entries[first.entry_id]["version"] += 1
        book.conflicts = 1
        _send(book, entry_id=first.entry_id, caption="charge vs shot")
        body = book.only_entry()["body_md"]
        assert "the jet was misaligned" in body
        assert "![charge vs shot]" in body

    def test_a_relentless_conflict_gives_up_rather_than_spinning(self) -> None:
        book = FakeLogbook()
        first = _send(book)
        book.conflicts = 99
        with pytest.raises(logbook_send.LogbookRefused) as caught:
            _send(book, entry_id=first.entry_id)
        assert caught.value.status == 409

    def test_an_entry_that_is_gone_starts_a_fresh_one(self) -> None:
        """The browser's memory of an entry outlives the entry itself."""
        book = FakeLogbook()
        first = _send(book)
        book.gone.add(first.entry_id)
        result = _send(book, entry_id=first.entry_id)
        assert result.entry_id != first.entry_id
        assert result.appended is False
        assert len(book.created) == 2

    def test_a_required_entry_that_is_gone_is_refused_never_replaced(self) -> None:
        """A caller that made the entry itself gets a 404, not a stand-in ``kept`` note."""
        book = FakeLogbook()
        first = _send(book)
        book.gone.add(first.entry_id)
        with pytest.raises(logbook_send.LogbookRefused) as caught:
            _send(book, entry_id=first.entry_id, entry_required=True)
        assert caught.value.status == 404
        assert len(book.created) == 1


_SETTINGS = {"schema_version": 1, "y": "jet_pressure", "y_fit": "gaussian"}


class TestSendFreezesTheSettings:
    """The entry carries the settings the plot was drawn with, not a set's name."""

    def test_the_settings_are_stored_whole_beside_the_image(self) -> None:
        book = FakeLogbook()
        result = _send(book, settings=_SETTINGS, settings_name="ada")
        assert result.settings_link == "attachments/e0001/plot-1-settings.json"
        assert book.documents["plot-1-settings.json"] == {
            "kind": "plot_settings",
            "image": "attachments/e0001/plot-1.png",
            "day": "2026-07-12",
            "scan": 2,
            "set": "ada",
            "source_url": "http://portal/run/uid-002?y=jet_pressure",
            "settings": _SETTINGS,
        }

    def test_a_later_change_to_the_set_does_not_reach_the_entry(self) -> None:
        book = FakeLogbook()
        live = dict(_SETTINGS)
        _send(book, settings=live, settings_name="ada")
        live["y"] = "something_else"  # the owner's next pick
        assert book.documents["plot-1-settings.json"]["settings"]["y"] == "jet_pressure"

    def test_the_body_links_the_settings_above_the_images(self) -> None:
        book = FakeLogbook()
        first = _send(book, settings=_SETTINGS, settings_name="ada")
        _send(book, settings=_SETTINGS, settings_name="ada", entry_id=first.entry_id)
        paragraphs = book.only_entry()["body_md"].strip().split("\n\n")
        # The portal link stays the entry's first line (its summary).
        assert paragraphs[0].startswith("[Plotted in the data portal]")
        assert paragraphs[1] == (
            "Plot settings as sent: "
            "[plot-1](attachments/e0001/plot-1-settings.json) · "
            "[plot-2](attachments/e0001/plot-2-settings.json)"
        )
        # The two images are still consecutive paragraphs: one figure grid.
        assert [p.startswith("![") for p in paragraphs[2:]] == [True, True]

    def test_the_settings_line_never_goes_above_what_someone_wrote(self) -> None:
        """A heading stays the first line: the logbook shows it as the summary."""
        body = "# Jet scan, good data\n\nunstable at first\n\n![a](attachments/e/a.png)\n\n![b](attachments/e/b.png)\n"
        out = logbook_send.with_settings_link(body, "plot-1", "attachments/e/s.json")
        assert out == (
            "# Jet scan, good data\n\nunstable at first\n\n"
            "Plot settings as sent: [plot-1](attachments/e/s.json)\n\n"
            "![a](attachments/e/a.png)\n\n![b](attachments/e/b.png)\n"
        )
        again = logbook_send.with_settings_link(out, "plot-2", "attachments/e/t.json")
        assert again == out.replace(
            "s.json)", "s.json) · [plot-2](attachments/e/t.json)"
        )

    def test_a_body_without_images_gets_the_line_at_its_end(self) -> None:
        out = logbook_send.with_settings_link("# Notes\n", "p", "attachments/e/s.json")
        assert out == "# Notes\n\nPlot settings as sent: [p](attachments/e/s.json)\n"
        only = logbook_send.with_settings_link("", "p", "attachments/e/s.json")
        assert only == "Plot settings as sent: [p](attachments/e/s.json)\n"
        first = logbook_send.with_settings_link(
            "![a](attachments/e/a.png)\n", "p", "attachments/e/s.json"
        )
        assert first.startswith("Plot settings as sent:") and first.endswith("a.png)\n")

    def test_an_indented_image_is_still_the_first_image(self) -> None:
        """The line must not land between two images: that splits their grid."""
        body = "intro\n\n  ![a](attachments/e/a.png)\n\n![b](attachments/e/b.png)\n"
        out = logbook_send.with_settings_link(body, "p", "attachments/e/s.json")
        assert out == (
            "intro\n\nPlot settings as sent: [p](attachments/e/s.json)\n\n"
            "  ![a](attachments/e/a.png)\n\n![b](attachments/e/b.png)\n"
        )

    def test_the_settings_link_survives_a_conflict(self) -> None:
        """The retry rebuilds the line from the body someone just saved."""
        book = FakeLogbook()
        first = _send(book, settings=_SETTINGS, settings_name="ada")
        book.entries[first.entry_id]["body_md"] += "\n\nthe jet was misaligned\n"
        book.entries[first.entry_id]["version"] += 1
        book.conflicts = 1
        _send(book, settings=_SETTINGS, settings_name="ada", entry_id=first.entry_id)
        body = book.only_entry()["body_md"]
        assert "the jet was misaligned" in body
        assert body.count("Plot settings as sent:") == 1
        assert body.count("-settings.json") == 2

    def test_a_send_without_settings_is_the_send_it_always_was(self) -> None:
        book = FakeLogbook()
        result = _send(book)
        assert result.settings_link is None and book.documents == {}
        assert "settings" not in book.only_entry()["body_md"]

    @pytest.mark.parametrize("status", [415, 413, 500, 503])
    def test_a_logbook_that_refuses_the_settings_still_gets_the_plot(
        self, status: int
    ) -> None:
        """The settings never veto the plot, or each retry leaves an unlinked image."""
        book = FakeLogbook()
        book.refuse_json = status
        result = _send(book, settings=_SETTINGS, settings_name="ada")
        assert result.settings_link is None
        body = book.only_entry()["body_md"]
        assert "attachments/e0001/plot-1.png" in body and "settings" not in body

    @pytest.mark.parametrize(
        "settings", [{"x": float("nan")}, {"x": "a" * 300_000}, {"x": object()}]
    )
    def test_settings_that_are_not_a_small_json_document_are_refused_first(
        self, settings: dict
    ) -> None:
        book = FakeLogbook()
        with pytest.raises(ValueError, match="settings"):
            _send(book, settings=settings)
        assert book.created == []


class TestSendRefusals:
    """What comes back when the send cannot happen."""

    def test_an_empty_image_is_rejected_before_any_call(self) -> None:
        book = FakeLogbook()
        with pytest.raises(ValueError, match="empty"):
            _send(book, png=b"")
        assert not book.created

    def test_an_oversized_image_is_rejected_before_any_call(self) -> None:
        book = FakeLogbook()
        big = b"\x89PNG" + b"0" * logbook_send.MAX_PLOT_BYTES
        with pytest.raises(ValueError, match="send cap"):
            _send(book, png=big)
        assert not book.created

    def test_a_refusal_carries_the_logbook_own_words(self) -> None:
        def refuse(request: httpx.Request) -> httpx.Response:
            return httpx.Response(415, json={"detail": "unsupported type 'text/csv'"})

        with httpx.Client(transport=httpx.MockTransport(refuse)) as client:
            with pytest.raises(logbook_send.LogbookRefused) as caught:
                logbook_send.send_plot(
                    base_url=_BASE,
                    day="2026-07-12",
                    scan=2,
                    author="Ada",
                    png=_PNG,
                    caption="c",
                    client=client,
                )
        assert caught.value.status == 415
        assert "text/csv" in caught.value.detail

    def test_a_dead_logbook_is_unreachable_not_refused(self) -> None:
        def dead(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with httpx.Client(transport=httpx.MockTransport(dead)) as client:
            with pytest.raises(logbook_send.LogbookUnreachable):
                logbook_send.send_plot(
                    base_url=_BASE,
                    day="2026-07-12",
                    scan=2,
                    author="Ada",
                    png=_PNG,
                    caption="c",
                    client=client,
                )


class _StubSend:
    """Stands in for the conversation, recording what the route asked for."""

    def __init__(self, result=None, error: Optional[Exception] = None) -> None:
        self.result = result or logbook_send.SendResult("e1", False, "attachments/x")
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


def _client(**over) -> TestClient:
    kwargs = {
        "default_experiment": "Undulator",
        "logbook_url": "http://logbook.example:8400",
    }
    kwargs.update(over)
    return TestClient(create_app(FakeCatalog(), **kwargs))


def _post(client: TestClient, **over) -> httpx.Response:
    body = {"author": "Ada", "image": _DATA_URL, "caption": "y vs shot"}
    body.update(over)
    return client.post(f"/api/run/{_UID}/logbook", json=body)


class TestRouteGate:
    """Who may send, and what the page is told."""

    def test_a_send_reaches_the_logbook_and_returns_the_entry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        response = _post(_client())
        assert response.status_code == 201
        assert response.json() == {
            "entry_id": "e1",
            "appended": False,
            "url": "http://logbook.example:8400/entry/e1",
            "link": "attachments/x",
            "settings_link": None,
        }
        call = stub.calls[0]
        assert call["day"] == "2026-07-12"
        assert call["scan"] == 2
        assert call["png"] == _PNG
        assert call["filename"] == "scan002-plot.png"

    def test_a_browser_url_names_the_entry_the_send_still_dials_the_logbook(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Behind a front door the browser and this process reach the logbook differently."""
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        client = _client(
            logbook_url="http://127.0.0.1:8400",
            logbook_browser_url="https://front.example/undulator/logbook",
        )
        response = _post(client)
        assert response.status_code == 201
        assert (
            response.json()["url"] == "https://front.example/undulator/logbook/entry/e1"
        )
        assert stub.calls[0]["base_url"] == "http://127.0.0.1:8400"
        html = client.get(f"/run/{_UID}").text
        assert (
            'href="https://front.example/undulator/logbook/day/2026-07-12#Scan002"'
            in html
        )

    def test_a_browser_url_alone_links_but_cannot_send(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The send dials --logbook-url only; the browser's address is never dialled."""
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        client = _client(logbook_url="", logbook_browser_url="https://front.example/l")
        assert _post(client).status_code == 404
        assert not stub.calls
        assert (
            'href="https://front.example/l/day/2026-07-12#Scan002"'
            in client.get(f"/run/{_UID}").text
        )

    def test_a_path_shaped_browser_url_is_refused(self) -> None:
        """A path would take the portal's own prefix: the front door's logbook is never there."""
        with pytest.raises(ValueError, match="absolute"):
            create_app(
                FakeCatalog(),
                default_experiment="Undulator",
                logbook_url="http://127.0.0.1:8400",
                logbook_browser_url="/undulator/logbook",
            )

    def test_no_logbook_url_means_no_send_route(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        assert _post(_client(logbook_url="")).status_code == 404
        assert not stub.calls

    def test_a_path_shaped_url_links_but_cannot_send(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``/log`` is the browser's front door and names no host to dial."""
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        client = _client(logbook_url="/log")
        assert _post(client).status_code == 404
        assert not stub.calls
        # ...and the link is still there, so this is a send gate, not a link one.
        assert '"/log/day/2026-07-12#Scan002"' in client.get(f"/run/{_UID}").text

    def test_a_run_from_another_experiment_cannot_send(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Scan numbers restart per experiment: the entry would be another scan's."""
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        catalog = FakeCatalog()
        detail = catalog.details[_UID]
        catalog.details[_UID] = dataclasses.replace(
            detail, summary=dataclasses.replace(detail.summary, experiment="Thomson")
        )
        client = TestClient(
            create_app(
                catalog,
                default_experiment="Undulator",
                logbook_url="http://logbook.example:8400",
            )
        )
        assert _post(client).status_code == 404
        assert not stub.calls

    def test_the_gate_is_in_the_run_json_and_the_scan_page_sends_nothing(self) -> None:
        """Plots are sent from the Plot pages (their gate:
        ``tests/plotter/test_plot_tools.py``); the scan page draws none."""
        assert 'id="modal-sendlog"' not in _client().get(f"/run/{_UID}").text
        assert _client().get(f"/api/run/{_UID}").json()["logbook_send"] is True
        assert (
            _client(logbook_url="").get(f"/api/run/{_UID}").json()["logbook_send"]
            is False
        )


class TestRouteCarriesTheSettings:
    def test_the_settings_reach_the_send_and_the_reply_names_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubSend(
            logbook_send.SendResult("e1", False, "attachments/x", "attachments/s")
        )
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        payload = {
            "author": "Ada",
            "image": _DATA_URL,
            "settings": _SETTINGS,
            "settings_name": "ada",
        }
        response = _client().post(f"/api/run/{_UID}/logbook", json=payload)
        assert response.status_code == 201
        assert response.json()["settings_link"] == "attachments/s"
        assert stub.calls[0]["settings"] == _SETTINGS
        assert stub.calls[0]["settings_name"] == "ada"

    def test_no_settings_is_null_in_the_reply(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        response = _client().post(
            f"/api/run/{_UID}/logbook", json={"author": "Ada", "image": _DATA_URL}
        )
        assert response.json()["settings_link"] is None
        assert stub.calls[0]["settings"] is None

    def test_settings_do_not_go_with_an_artifact(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        response = _client().post(
            f"/api/run/{_UID}/logbook",
            json={"author": "Ada", "path": "a/b.png", "settings": _SETTINGS},
        )
        assert response.status_code == 422 and stub.calls == []

    def test_the_plot_page_sends_the_set_it_shows(self) -> None:
        tools = Path(__file__).resolve().parents[1] / "geecs_portal" / "plotter"
        script = (tools / "static" / "plot_tools.js").read_text()
        assert "api/settings/${encodeURIComponent(setName)}" in script
        assert "settings, settings_name: setName" in script


class TestRouteErrors:
    """Every failure lands as itself, never as a 500."""

    def test_a_malformed_image_is_the_caller_error(self) -> None:
        response = _post(_client(), image="not-a-data-url")
        assert response.status_code == 400
        assert "data:image/png" in response.json()["detail"]

    def test_a_nameless_send_is_rejected_by_validation(self) -> None:
        assert _post(_client(), author="").status_code == 422

    def test_an_unreachable_logbook_is_503(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            logbook_send,
            "send_plot",
            _StubSend(error=logbook_send.LogbookUnreachable("no answer")),
        )
        assert _post(_client()).status_code == 503

    def test_a_refusal_about_our_payload_keeps_its_status(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            logbook_send,
            "send_plot",
            _StubSend(error=logbook_send.LogbookRefused(413, "over the cap")),
        )
        response = _post(_client())
        assert response.status_code == 413
        assert response.json()["detail"] == "over the cap"

    def test_another_service_trouble_is_a_bad_gateway(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A logbook 500 is not the portal's 500 — the caller must see whose."""
        monkeypatch.setattr(
            logbook_send,
            "send_plot",
            _StubSend(error=logbook_send.LogbookRefused(500, "store is wedged")),
        )
        assert _post(_client()).status_code == 502


class TestReadOnlyDoctrineUnchanged:
    """Sending writes to the logbook's service — never to the scans tree."""

    def test_the_send_touches_no_scan_folder(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        before = sorted(p.name for p in tmp_path.iterdir())
        assert _post(_client()).status_code == 201
        assert sorted(p.name for p in tmp_path.iterdir()) == before
        # The conversation is entirely URL-addressed: no filesystem path
        # is ever handed to it.
        assert "folder" not in stub.calls[0]


class TestPeerTroubleIsNotOurs:
    """A logbook that answers oddly must not read as a bad request."""

    def test_a_success_that_is_not_json_is_a_bad_gateway(self) -> None:
        """A wrong port or a proxy maintenance page answers 200 text/html."""

        def html(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>maintenance</html>")

        with httpx.Client(transport=httpx.MockTransport(html)) as client:
            with pytest.raises(logbook_send.LogbookRefused) as caught:
                logbook_send.send_plot(
                    base_url=_BASE,
                    day="2026-07-12",
                    scan=2,
                    author="Ada",
                    png=_PNG,
                    caption="c",
                    client=client,
                )
        assert caught.value.status == 502

    def test_a_reply_missing_a_key_is_a_bad_gateway(self) -> None:
        """Version skew between two services on separate release cadences."""

        def terse(request: httpx.Request) -> httpx.Response:
            return httpx.Response(201, json={"id": "e1"})  # no entry_id

        with httpx.Client(transport=httpx.MockTransport(terse)) as client:
            with pytest.raises(logbook_send.LogbookRefused) as caught:
                logbook_send.send_plot(
                    base_url=_BASE,
                    day="2026-07-12",
                    scan=2,
                    author="Ada",
                    png=_PNG,
                    caption="c",
                    client=client,
                )
        assert caught.value.status == 502
        assert "entry_id" in caught.value.detail


class TestRouteRejectsOurOwnMalformedRequests:
    """What the peer would refuse is refused here, as ours."""

    def test_a_blank_author_is_a_bad_request_not_a_bad_gateway(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stripped to nothing, it is the logbook's 422 — but our mistake."""
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        assert _post(_client(), author="   ").status_code == 422
        assert not stub.calls

    def test_an_entry_id_cannot_carry_a_path_segment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It becomes a path segment in the URLs the sender builds."""
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        assert _post(_client(), entry="../../api/entries").status_code == 422
        assert _post(_client(), entry="e1/attachments").status_code == 422
        assert not stub.calls

    def test_a_non_json_peer_reply_does_not_read_as_a_bad_image(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The decode and the conversation no longer share one ValueError arm."""
        monkeypatch.setattr(
            logbook_send,
            "send_plot",
            _StubSend(error=logbook_send.LogbookRefused(502, "not JSON")),
        )
        assert _post(_client()).status_code == 502


class TestTheSendTouchesNoShare:
    """A logbook write has no business stat-ing the scans mount."""

    def test_no_scan_folder_is_resolved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``resolve_scan_folder`` does is_dir() probes over SMB."""
        monkeypatch.setattr(logbook_send, "send_plot", _StubSend())
        import geecs_portal.routes.common as app_module

        calls: list = []
        real = app_module.resolve_scan_folder

        def spy(*args, **kwargs):
            calls.append(args)
            return real(*args, **kwargs)

        monkeypatch.setattr(app_module, "resolve_scan_folder", spy)
        client = _client()
        assert _post(client).status_code == 201
        assert calls == []
        # ...and the guard is meaningful: the run PAGE does resolve one.
        client.get(f"/run/{_UID}")
        assert calls


class TestAnAppendNeverErasesText:
    """The read half of a read-modify-write may not silently default.

    This is the one place the module can destroy something: the PATCH
    replaces the whole body, and its safety argument is that the body it
    sends is the body it just read. A missing ``body_md`` that arrives
    as ``""`` makes that argument false.
    """

    def test_an_entry_with_no_body_is_appended_to_normally(self) -> None:
        """An empty body is legitimate — created with no source_url."""
        book = FakeLogbook()
        first = _send(book, source_url="")
        _send(book, entry_id=first.entry_id, caption="second")
        body = book.only_entry()["body_md"]
        assert body.count("![") == 2

    def test_a_reply_without_body_md_refuses_rather_than_overwriting(self) -> None:
        """Skew must stop the write, not complete it with an empty body."""
        book = FakeLogbook()
        first = _send(book)
        prose = "the jet was misaligned for shots 4-9"
        book.entries[first.entry_id]["body_md"] += f"\n\n{prose}\n"
        book.drop_body_md = True
        with pytest.raises(logbook_send.LogbookRefused) as caught:
            _send(book, entry_id=first.entry_id, caption="second")
        assert caught.value.status == 502
        # The sentence is still there: nothing was written at all.
        assert prose in book.entries[first.entry_id]["body_md"]

    def test_a_non_text_body_md_refuses_rather_than_stringifying_it(self) -> None:
        """``str(None)`` would write the word "None" over someone's note."""
        book = FakeLogbook()
        first = _send(book)
        book.null_body_md = True
        with pytest.raises(logbook_send.LogbookRefused) as caught:
            _send(book, entry_id=first.entry_id)
        assert caught.value.status == 502
        assert "None" not in book.entries[first.entry_id]["body_md"]


class TestTheDayParamSurvivesTheSend:
    """A run with no usable start time resolves its day from ``?day=`` alone.

    The page renders such a run with the button showing, because the
    page itself was loaded with the param. A send that drops it resolves
    no day, fails the gate, and 404s every time — a button that is
    always visible and never works.
    """

    @staticmethod
    def _catalog_with_a_timeless_run() -> FakeCatalog:
        catalog = FakeCatalog()
        detail = _detail(7)
        detail.start_doc["time"] = 0
        catalog.details["uid-007"] = RunDetail(
            summary=summary_from_metadata(
                detail.start_doc["uid"], detail.start_doc, None
            ),
            start_doc=detail.start_doc,
            stop_doc=None,
            data=detail.data,
        )
        return catalog

    def test_the_send_with_the_day_works(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        client = TestClient(
            create_app(
                self._catalog_with_a_timeless_run(),
                default_experiment="Undulator",
                logbook_url="http://logbook.example:8400",
            )
        )
        day = "2026-07-12"
        body = {"author": "Ada", "image": _DATA_URL, "caption": "y vs shot"}
        assert (
            client.post(f"/api/run/uid-007/logbook?day={day}", json=body).status_code
            == 201
        )
        assert stub.calls[0]["day"] == day

    def test_without_the_day_there_is_nothing_to_join(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What the page would produce if its fetch dropped the param."""
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        client = TestClient(
            create_app(
                self._catalog_with_a_timeless_run(),
                default_experiment="Undulator",
                logbook_url="http://logbook.example:8400",
            )
        )
        body = {"author": "Ada", "image": _DATA_URL, "caption": "y vs shot"}
        assert client.post("/api/run/uid-007/logbook", json=body).status_code == 404
        assert not stub.calls

    def test_the_page_fetch_carries_the_day(self) -> None:
        """The Plot pages' send script is the only place this can be got wrong."""
        tools = Path(__file__).resolve().parents[1] / "geecs_portal" / "plotter"
        script = (tools / "static" / "plot_tools.js").read_text()
        send = script[
            script.index("/api/run/${encodeURIComponent(data.uid)}/logbook") :
        ][:300]
        assert 'url.searchParams.set("day", data.day)' in send


# ----------------------------------------------------- the artifact source


def _analysis_client(tmp_path, **over) -> TestClient:
    """A portal whose Scan002 has an analysis folder holding one PNG and one table."""
    yaml = pytest.importorskip("yaml")
    from geecs_data_utils.scan_info import analysis_folder_for

    scan_folder = (
        tmp_path / "Undulator" / "Y2026" / "07-Jul" / "26_0713" / "scans" / "Scan002"
    )
    (scan_folder / "cam").mkdir(parents=True)
    out = analysis_folder_for(scan_folder) / "UC_Crop" / "Array2DScanAnalyzer"
    out.mkdir(parents=True)
    (out / "summary.png").write_bytes(_PNG)
    (out / "table.json").write_text("{}")
    tree = tmp_path / "proc_configs"
    (tree / "analyzers" / "HTU").mkdir(parents=True)
    (tree / "analyzers" / "HTU" / "UC_Crop.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "name": "UC_Crop",
                "analyzer": {"kind": "standard"},
                "image": {"type": "camera", "bit_depth": 16},
                "scan": {"priority": 100, "device": "cam"},
            }
        )
    )
    catalog = FakeCatalog()
    detail = _detail(2)
    detail.start_doc["scan_folder"] = str(scan_folder)
    catalog.details[_UID] = detail
    kwargs = {
        "default_experiment": "Undulator",
        "logbook_url": _BASE,
        "processing_config_dir": tree,
        "analysis_factory": lambda *a, **k: None,  # the gate's "installed" half
    }
    kwargs.update(over)
    return TestClient(create_app(catalog, **kwargs))


_ARTIFACT = "UC_Crop/Array2DScanAnalyzer/summary.png"


def _post_path(client: TestClient, path: str = _ARTIFACT, **over) -> httpx.Response:
    body = {"author": "agent, admin supervision (Ada)", "path": path, "caption": "fit"}
    body.update(over)
    return client.post(f"/api/run/{_UID}/logbook", json=body)


class TestArtifactSource:
    """A run's figure goes to the logbook by reference; the portal reads it."""

    def test_the_artifact_bytes_are_sent_under_their_own_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        response = _post_path(_analysis_client(tmp_path))
        assert response.status_code == 201
        assert response.json()["link"] == "attachments/x"
        call = stub.calls[0]
        assert call["png"] == _PNG
        assert call["filename"] == "scan002-summary.png"
        assert call["content_type"] == "image/png"
        assert call["author"] == "agent, admin supervision (Ada)"
        # The fixture's folder is 26_0713 while the start doc says 2026-07-12
        # (claimed before midnight, started after): the entry joins the
        # FOLDER's scan, the one the artifact belongs to.
        assert call["day"] == "2026-07-13"
        assert call["scan"] == 2

    def test_a_path_that_escapes_or_is_missing_is_404(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        client = _analysis_client(tmp_path)
        assert _post_path(client, "../../../etc/passwd").status_code == 404
        assert _post_path(client, "UC_Crop/nope.png").status_code == 404
        assert not stub.calls

    def test_a_non_image_artifact_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        response = _post_path(
            _analysis_client(tmp_path), "UC_Crop/Array2DScanAnalyzer/table.json"
        )
        assert response.status_code == 400
        assert "raster image" in response.json()["detail"]
        assert not stub.calls

    def test_an_oversized_artifact_is_refused_before_it_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        """The cap is checked on the stat, so a huge file never enters this process."""
        from geecs_data_utils.scan_info import analysis_folder_for

        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        client = _analysis_client(tmp_path)
        scan_folder = (
            tmp_path
            / "Undulator"
            / "Y2026"
            / "07-Jul"
            / "26_0713"
            / "scans"
            / "Scan002"
        )
        big = analysis_folder_for(scan_folder) / "UC_Crop" / "huge.png"
        with big.open("wb") as handle:  # sparse: the size without the bytes
            handle.truncate(logbook_send.MAX_PLOT_BYTES + 1)

        def never(self):  # read-first would land here and answer 503, not 400
            raise AssertionError("the oversized artifact was read")

        monkeypatch.setattr(Path, "read_bytes", never)
        response = _post_path(client, "UC_Crop/huge.png")
        assert response.status_code == 400
        assert "send cap" in response.json()["detail"]
        assert not stub.calls

    def test_exactly_one_source_is_required(self, tmp_path) -> None:
        client = _analysis_client(tmp_path)
        both = _post_path(client, image=_DATA_URL)
        neither = client.post(f"/api/run/{_UID}/logbook", json={"author": "Ada"})
        assert both.status_code == 422
        assert neither.status_code == 422

    def test_the_feature_gate_holds_for_the_path_source(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        """No analysis tree configured: there is no artifact folder to read from."""
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        client = _analysis_client(
            tmp_path, processing_config_dir=None, analysis_factory=None
        )
        assert _post_path(client).status_code == 404
        assert not stub.calls

    def test_the_whole_conversation_runs_over_an_injected_client(
        self, tmp_path
    ) -> None:
        """The seam the MCP contract tests ride: no stub, an in-process logbook."""
        book = FakeLogbook()
        client = _analysis_client(tmp_path, logbook_client=book.client())
        response = _post_path(client)
        assert response.status_code == 201
        body = response.json()
        assert body["entry_id"] == "e0001"
        assert body["link"] == "attachments/e0001/plot-1.png"
        entry = book.only_entry()
        assert entry["author"] == "agent, admin supervision (Ada)"
        assert (
            entry["day"] == "2026-07-13"
        )  # the resolved folder's day, not the start doc's
        assert entry["scan"] == 2
        assert "![fit](attachments/e0001/plot-1.png)" in entry["body_md"]
        assert _PNG in book.uploads[0]

    def test_a_required_entry_that_is_gone_is_the_callers_404(self, tmp_path) -> None:
        book = FakeLogbook()
        book.gone.add("e0042")
        client = _analysis_client(tmp_path, logbook_client=book.client())
        response = _post_path(client, entry="e0042", entry_required=True)
        assert response.status_code == 404
        assert not book.created
        without = _post_path(client, entry_required=True)
        assert without.status_code == 422  # entry_required needs an entry


# -- the fit results, sent as text ---------------------------------------------

_FIT = logbook_send.SentFit(
    "Y Polynomial fit",
    "c0 + c1·x",
    (("c0", "-1461000 ± 31000"), ("c1", "7.14e+08 ± 1.5e+07")),
    0.99271,
    18,
)


class TestSendWritesTheFits:
    """The Plot tab's fit tables reach the entry as text, above the images."""

    def test_a_fit_is_one_line_of_text(self) -> None:
        assert logbook_send.fit_item("FROG save vs stage", _FIT) == (
            "- FROG save vs stage — Y Polynomial fit, c0 + c1·x: "
            "c0 = -1461000 ± 31000, c1 = 7.14e+08 ± 1.5e+07, r² = 0.9927, 18 points"
        )

    def test_markdown_in_a_name_reads_as_written(self) -> None:
        item = logbook_send.fit_item("U_Jet *pos* [mm]", _FIT)
        assert item.startswith("- U_Jet \\*pos\\* \\[mm\\] — ")

    def test_an_undefined_r2_and_one_point_say_so(self) -> None:
        fit = logbook_send.SentFit("Y Gaussian fit", "", (), None, 1)
        assert (
            logbook_send.fit_item("", fit)
            == "- Y Gaussian fit: r² = undefined, 1 point"
        )

    def test_the_fits_sit_above_the_images_and_the_grid_stays_whole(self) -> None:
        book = FakeLogbook()
        first = _send(book, fits=(_FIT,))
        second = logbook_send.SentFit(
            "Y2 Gaussian fit", "", (("σ", "2.0 ± 0.1"),), 0.5, 9
        )
        _send(book, entry_id=first.entry_id, caption="charge vs shot", fits=(second,))
        paragraphs = book.only_entry()["body_md"].strip().split("\n\n")
        assert paragraphs[0].startswith("[Plotted in the data portal]")
        lines = paragraphs[1].split("\n")
        assert lines[0] == "Fit results as sent:"
        assert lines[1].startswith("- jet_pressure vs shot — Y Polynomial fit")
        assert lines[2].startswith("- charge vs shot — Y2 Gaussian fit")
        # The two images are still consecutive paragraphs: one figure grid.
        assert [p.startswith("![") for p in paragraphs[2:]] == [True, True]

    def test_fits_and_settings_share_the_space_above_the_images(self) -> None:
        book = FakeLogbook()
        _send(book, fits=(_FIT,), settings=_SETTINGS, settings_name="ada")
        paragraphs = book.only_entry()["body_md"].strip().split("\n\n")
        assert paragraphs[1].startswith("Plot settings as sent:")
        assert paragraphs[2].startswith("Fit results as sent:")
        assert paragraphs[3].startswith("![")

    def test_a_send_without_fits_writes_no_list(self) -> None:
        book = FakeLogbook()
        _send(book)
        assert "Fit results" not in book.only_entry()["body_md"]

    def test_too_many_fits_are_refused_before_any_call(self) -> None:
        book = FakeLogbook()
        with pytest.raises(ValueError, match="fits"):
            _send(book, fits=(_FIT,) * (logbook_send.MAX_FIT_LINES + 1))
        assert book.entries == {}

    def test_the_route_passes_the_pages_fits_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        fit = {
            "title": "Y Polynomial fit",
            "formula": "c0 + c1·x",
            "terms": [["c0", "1 ± 2"]],
            "r2": 0.9,
            "points": 5,
        }
        assert _post(_client(), fits=[fit]).status_code == 201
        assert stub.calls[0]["fits"] == (
            logbook_send.SentFit(
                "Y Polynomial fit", "c0 + c1·x", (("c0", "1 ± 2"),), 0.9, 5
            ),
        )
        bad = {**fit, "terms": [["c0", "x" * 200]]}
        assert _post(_client(), fits=[bad]).status_code == 422


# -- the sender's description, sent as text ------------------------------------


class TestSendWritesTheDescription:
    """What the sender typed reaches the entry as text, above the images."""

    def test_a_description_is_one_item_named_by_the_plot(self) -> None:
        assert logbook_send.note_item("charge vs jet", "peak *moved*\n\nto 3 mm") == (
            "- charge vs jet — peak *moved* to 3 mm"
        )
        assert logbook_send.note_item("U_Jet [mm]", "x") == "- U_Jet \\[mm\\] — x"
        assert logbook_send.note_item("", "just this") == "- just this"

    def test_the_words_sit_above_everything_and_the_grid_stays_whole(self) -> None:
        book = FakeLogbook()
        first = _send(
            book,
            description="first look",
            fits=(_FIT,),
            settings=_SETTINGS,
            settings_name="ada",
        )
        _send(
            book,
            entry_id=first.entry_id,
            caption="charge vs shot",
            description="after the realignment",
        )
        paragraphs = book.only_entry()["body_md"].strip().split("\n\n")
        assert paragraphs[0].startswith("[Plotted in the data portal]")
        assert paragraphs[1].split("\n") == [
            "Notes on the plots:",
            "- jet_pressure vs shot — first look",
            "- charge vs shot — after the realignment",
        ]
        assert paragraphs[2].startswith("Plot settings as sent:")
        assert paragraphs[3].startswith("Fit results as sent:")
        assert [p.startswith("![") for p in paragraphs[4:]] == [True, True]

    def test_an_empty_description_writes_no_list(self) -> None:
        book = FakeLogbook()
        _send(book, description="  \n ")
        assert "Notes on the plots" not in book.only_entry()["body_md"]

    def test_a_long_description_is_refused_before_any_call(self) -> None:
        book = FakeLogbook()
        too_long = "x" * (logbook_send.MAX_DESCRIPTION_CHARS + 1)
        with pytest.raises(ValueError, match="description"):
            _send(book, description=too_long)
        assert book.entries == {}

    def test_the_route_passes_the_description_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubSend()
        monkeypatch.setattr(logbook_send, "send_plot", stub)
        assert _post(_client(), description="what I saw").status_code == 201
        assert stub.calls[0]["description"] == "what I saw"
        assert _post(_client()).status_code == 201
        assert stub.calls[1]["description"] == ""
        too_long = "x" * (logbook_send.MAX_DESCRIPTION_CHARS + 1)
        assert _post(_client(), description=too_long).status_code == 422

    def test_the_send_drawer_asks_for_it_and_sends_it(self) -> None:
        plotter = Path(__file__).resolve().parents[1] / "geecs_portal" / "plotter"
        page = (plotter / "templates" / "index.html").read_text()
        assert 'maxlength="{{ description_max }}"' in page  # the send's own cap
        tools = (plotter / "static" / "plot_tools.js").read_text()
        assert 'description: document.getElementById("sl-description")' in tools
        # A new picture starts with an empty box: no description rides along
        # from the last send.
        opened = tools[tools.index("function showSend(") :]
        assert 'getElementById("sl-description").value = ""' in opened[:1200]
