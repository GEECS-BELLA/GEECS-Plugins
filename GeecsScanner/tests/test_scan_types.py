"""Scan types: the form's choices from the logbook, and the post of a typed run that ended well."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from geecs_scanner.service import ScannerService, StreamCache
from geecs_scanner.service.demo import DemoQueueClient, DemoResolver, demo_preflight
from geecs_scanner.service.scan_types import LogbookScanTypes, run_post
from geecs_scanner.web import create_app

BASE = "http://logbook.test:8400"
START = {
    "uid": "r1",
    "scan_tag": {"year": 2026, "month": 9, "day": 1, "number": 7},
    "geecs": {"scan_type": "ebeam", "operator": "ada"},
}


class Logbook:
    """A fake logbook: answers by (method, path), records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Optional[dict]]] = []
        self.experiment = "Demo"
        self.types: tuple[int, Any] = (200, {"types": [{"id": "ebeam", "title": "Electron beams"}]})  # fmt: skip
        self.post_answers: list[tuple[int, Any]] = []
        self.posted = threading.Event()

    def __call__(self, method: str, url: str, body: Optional[dict]) -> tuple[int, Any]:
        self.calls.append((method, url.removeprefix(BASE), body))
        if url.endswith("/health"):
            return 200, {"experiment": self.experiment}
        if method == "GET":
            return self.types
        answer = self.post_answers.pop(0) if self.post_answers else (202, {})
        self.posted.set()
        return answer

    def posts(self) -> list[tuple[str, Optional[dict]]]:
        return [(u, b) for m, u, b in self.calls if m == "POST"]


@pytest.fixture
def logbook() -> Logbook:
    return Logbook()


@pytest.fixture
def types(logbook: Logbook) -> LogbookScanTypes:
    return LogbookScanTypes(BASE, experiment="Demo", identity="geecs-scanner test", call=logbook, retry_s=0)  # fmt: skip


class TestRunPost:
    def test_a_typed_successful_run_posts_by_day_and_number(self) -> None:
        post = run_post(START, {"exit_status": "success"}, "me")
        assert (post.day, post.scan, post.author) == ("2026-09-01", 7, "ada")

    @pytest.mark.parametrize("status", ["abort", "fail", None])
    def test_an_aborted_or_failed_run_posts_nothing(self, status) -> None:
        assert run_post(START, {"exit_status": status}, "me") is None

    def test_an_untyped_run_posts_nothing(self) -> None:
        start = {**START, "geecs": {"operator": "ada"}}
        assert run_post(start, {"exit_status": "success"}, "me") is None

    def test_no_operator_posts_as_the_scanner(self) -> None:
        start = {**START, "geecs": {"scan_type": "ebeam"}}
        assert run_post(start, {"exit_status": "success"}, "me").author == "me"

    @pytest.mark.parametrize("tag", [None, {"year": 2026}, {"year": "x", "month": 1, "day": 1, "number": 1}])  # fmt: skip
    def test_no_usable_scan_tag_posts_nothing(self, tag) -> None:
        assert run_post({**START, "scan_tag": tag}, {"exit_status": "success"}, "me") is None  # fmt: skip


class TestTypes:
    def test_listed_from_the_logbook_and_cached(self, types, logbook) -> None:
        out = types.types()
        assert out.enabled and out.state == "ok"
        assert [(t.id, t.title) for t in out.types] == [("ebeam", "Electron beams")]
        types.types()
        assert [u for _, u, _ in logbook.calls] == ["/health", "/api/scan-types"]

    def test_a_logbook_without_a_portal_offers_none(self, types, logbook) -> None:
        logbook.types = (404, {"detail": "Not Found"})
        out = types.types()
        assert out.enabled and out.state == "unknown" and out.types == []

    def test_a_failed_read_keeps_the_last_list(self, logbook) -> None:
        now = [0.0]
        t = LogbookScanTypes(BASE, experiment="Demo", identity="x", call=logbook, clock=lambda: now[0])  # fmt: skip
        t.types()
        logbook.types = (0, {"detail": "the logbook did not answer: refused"})
        now[0] = 1000.0
        out = t.types()
        assert out.state == "failed" and "refused" in out.detail
        assert [x.id for x in out.types] == ["ebeam"]

    def test_a_relative_url_is_refused(self) -> None:
        with pytest.raises(ValueError):
            LogbookScanTypes("/logbook", experiment="Demo", identity="x")

    def test_another_experiments_logbook_offers_none(self, types, logbook) -> None:
        logbook.experiment = "Undulator"
        out = types.types()
        assert out.state == "failed" and out.types == [] and "'Undulator'" in out.detail


class TestPost:
    def test_asks_the_logbook_once_per_run(self, types, logbook) -> None:
        types.on_run_end(START, {"exit_status": "success", "run_start": "r1"})
        assert logbook.posted.wait(5)
        assert logbook.posts() == [("/api/day/2026-09-01/scans/7/type-plots", {"author": "ada"})]  # fmt: skip

    def test_retries_an_unanswered_post_then_gives_up(self, types, logbook) -> None:
        logbook.post_answers = [(0, None), (503, None), (0, None)]
        assert types.post(run_post(START, {"exit_status": "success"}, "x")) is False
        assert len(logbook.posts()) == 3

    def test_another_experiments_logbook_is_posted_nothing(
        self, types, logbook
    ) -> None:
        logbook.experiment = "Undulator"
        assert types.post(run_post(START, {"exit_status": "success"}, "x")) is False
        assert logbook.posts() == []

    def test_a_refusal_is_not_retried(self, types, logbook) -> None:
        logbook.post_answers = [(422, {"detail": "bad"})]
        assert types.post(run_post(START, {"exit_status": "success"}, "x")) is False
        assert len(logbook.posts()) == 1

    def test_the_scan_without_a_type_is_retried(self, types, logbook) -> None:
        # the folder's ScanInfo may not be readable yet when the stop arrives
        logbook.post_answers = [(404, {"detail": "the scan has no type"}), (202, {})]
        assert types.post(run_post(START, {"exit_status": "success"}, "x")) is True


class TestStreamHook:
    def test_the_stop_reaches_the_listener_with_its_start(self) -> None:
        streams, seen = StreamCache(clock=lambda: 0.0), []
        streams.add_run_end_listener(lambda s, d: seen.append((s["uid"], d["exit_status"])))  # fmt: skip
        streams.on_document("stop", {"run_start": "never-started", "exit_status": "success"})  # fmt: skip
        streams.on_document("start", {"uid": "r1", "time": 0})
        streams.on_document("stop", {"run_start": "r1", "exit_status": "success", "time": 1})  # fmt: skip
        assert seen == [("r1", "success")]

    def test_a_failing_listener_never_breaks_the_stream(self) -> None:
        streams = StreamCache(clock=lambda: 0.0)
        streams.add_run_end_listener(lambda s, d: 1 / 0)
        streams.on_document("start", {"uid": "r1", "time": 0})
        streams.on_document("stop", {"run_start": "r1", "exit_status": "success", "time": 1})  # fmt: skip


class Recorder:
    def __init__(self) -> None:
        self.ends: list[tuple[dict, dict]] = []

    def types(self):
        from geecs_scanner.service.models import ScanTypesOut

        return ScanTypesOut(enabled=True, state="ok")

    def on_run_end(self, start: dict, stop: dict) -> None:
        self.ends.append((start, stop))


def test_a_submitted_type_rides_to_the_run_end(manager: DemoQueueClient, streams: StreamCache, tmp_path: Path) -> None:  # fmt: skip
    rec = Recorder()
    service = ScannerService(
        manager, DemoResolver(), experiment="Demo", identity="t", streams=streams,
        preflight=demo_preflight, heartbeat_path=tmp_path / "hb.json", scan_types=rec,
    )  # fmt: skip
    client = TestClient(create_app(service))
    doc = service.preset("jet_pressure_sweep")
    doc["scan_type"] = "ebeam"
    res = client.post("/api/submit", json={"preset": doc, "acknowledged": ["gateway_liveness"], "operator": "ada"})  # fmt: skip
    assert res.status_code == 200, res.text
    for _ in range(500):
        manager.step()
        if rec.ends:
            break
    ((start, stop),) = rec.ends
    assert (
        start["geecs"]["scan_type"] == "ebeam" and start["geecs"]["operator"] == "ada"
    )
    assert stop["exit_status"] == "success"
    assert client.get("/api/scan-types").json()["enabled"] is True


def test_without_a_logbook_the_choice_is_hidden(client: TestClient) -> None:
    out = client.get("/api/scan-types").json()
    assert out["enabled"] is False and "--logbook-url" in out["detail"]
