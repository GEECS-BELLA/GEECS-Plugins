"""A submit reopens the worker first when its configs changed since it opened; otherwise the preflight says how."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_bluesky.environment_stamp import EnvironmentStamp, read_stamp, write_stamp
from geecs_scanner.service import ScannerService, StreamCache
from geecs_scanner.service.demo import DemoQueueClient, DemoResolver, demo_preflight
from geecs_scanner.web import create_app

ACK = ["gateway_liveness"]
P = "shot_control_configurations/"


class _Worker:
    """The demo manager's open writes a fresh stamp, as the startup profile does."""

    def __init__(self, manager: DemoQueueClient, resolver: DemoResolver, path: Path):
        self.resolver, self.path = resolver, path
        self.profiles = ["standard_1hz", "no_gas"]
        self._open = manager.environment_open
        manager.environment_open = self.open  # type: ignore[method-assign]
        self.stamp()

    def stamp(self) -> None:
        write_stamp(
            self.path,
            EnvironmentStamp(
                experiment="Demo",
                opened_at="2026-12-01T14:18:03-08:00",
                profiles=list(self.profiles),
                default_profile="standard_1hz",
                inputs=self.resolver.environment_inputs(),
            ),
        )

    def open(self, *, timeout: float = 0.0):
        self.profiles = sorted(
            p.removeprefix(P).removesuffix(".yaml")
            for p in self.resolver.inputs
            if p.startswith(P)
        )
        self.stamp()
        return self._open(timeout=timeout)


@pytest.fixture
def resolver() -> DemoResolver:
    r = DemoResolver()
    r.inputs = {f"{P}standard_1hz.yaml": "a", f"{P}no_gas.yaml": "b"}
    return r


@pytest.fixture
def stamp_file(tmp_path: Path) -> Path:
    return tmp_path / "environment.json"


@pytest.fixture
def worker(manager, resolver, stamp_file) -> _Worker:
    return _Worker(manager, resolver, stamp_file)


@pytest.fixture
def wc_client(manager: DemoQueueClient, streams: StreamCache, resolver, stamp_file, worker, tmp_path: Path) -> TestClient:  # fmt: skip
    service = ScannerService(
        manager,
        resolver,
        experiment="Demo",
        identity="geecs-scanner test",
        streams=streams,
        preflight=demo_preflight,
        heartbeat_path=tmp_path / "heartbeat.json",
        environment_stamp_path=stamp_file,
    )
    return TestClient(create_app(service))


def _submit(client: TestClient, doc: dict, ack=ACK):
    return client.post("/api/submit", json={"preset": doc, "acknowledged": ack, "operator": "ada"})  # fmt: skip


def _doc(client: TestClient, profile: str) -> dict:
    doc = client.get("/api/configs/presets/jet_pressure_sweep").json()
    return {**doc, "trigger_profile": profile}


def _busy(client: TestClient, manager: DemoQueueClient) -> None:
    assert _submit(client, _doc(client, "standard_1hz")).status_code == 200
    assert manager._running is not None


def test_unchanged_configs_queue_without_a_reopen(wc_client, manager) -> None:
    r = _submit(wc_client, _doc(wc_client, "standard_1hz"))
    assert r.status_code == 200, r.text
    assert r.json()["reopened"] is None and manager.reopens == 0


def test_a_profile_saved_since_the_open_reopens_first_then_queues(wc_client, manager, resolver, stamp_file) -> None:  # fmt: skip
    resolver.inputs[f"{P}Continuous-1Hz.yaml"] = "d"
    r = _submit(wc_client, _doc(wc_client, "Continuous-1Hz"))
    assert r.status_code == 200, r.text
    assert manager.reopens == 1
    assert "Continuous-1Hz.yaml" in r.json()["reopened"]
    assert manager._running["kwargs"]["trigger_profile"] == "Continuous-1Hz"
    assert "Continuous-1Hz" in read_stamp(stamp_file).profiles


def test_an_edited_profile_reopens_first(wc_client, manager, resolver) -> None:
    resolver.inputs[f"{P}standard_1hz.yaml"] = "a2"
    r = _submit(wc_client, _doc(wc_client, "standard_1hz"))
    assert r.status_code == 200 and manager.reopens == 1


def test_another_profile_saved_reopens_nothing(wc_client, manager, resolver) -> None:
    resolver.inputs[f"{P}Continuous-1Hz.yaml"] = "d"
    r = _submit(wc_client, _doc(wc_client, "standard_1hz"))
    assert r.status_code == 200 and manager.reopens == 0


def test_while_a_scan_runs_a_new_profile_is_refused_with_the_fix(wc_client, manager, resolver) -> None:  # fmt: skip
    _busy(wc_client, manager)
    resolver.inputs[f"{P}Continuous-1Hz.yaml"] = "d"
    r = _submit(wc_client, _doc(wc_client, "Continuous-1Hz"))
    assert r.status_code == 400, r.text
    msg = r.json()["error"]["message"]
    assert "unknown trigger profile 'Continuous-1Hz'" in msg and "next environment reopen" in msg  # fmt: skip
    assert manager.reopens == 0 and manager._queue == []


def test_while_a_scan_runs_an_edited_profile_is_a_question(wc_client, manager, resolver) -> None:  # fmt: skip
    _busy(wc_client, manager)
    resolver.inputs[f"{P}standard_1hz.yaml"] = "a2"
    r = _submit(wc_client, _doc(wc_client, "standard_1hz"), ack=ACK)
    assert r.status_code == 409, r.text
    [q] = r.json()["error"]["needs_acknowledgement"]
    assert (
        q["check"] == "worker_configs" and "runs the versions it loaded" in q["message"]
    )
    r = _submit(wc_client, _doc(wc_client, "standard_1hz"), ack=[*ACK, "worker_configs"])  # fmt: skip
    assert r.status_code == 200, r.text  # behind the running scan, as loaded
    assert manager.reopens == 0 and len(manager._queue) == 1


def test_the_preflight_says_a_reopen_comes_first_and_does_none(wc_client, manager, resolver) -> None:  # fmt: skip
    resolver.inputs[f"{P}Continuous-1Hz.yaml"] = "d"
    r = wc_client.post("/api/preflight", json=_doc(wc_client, "Continuous-1Hz"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["refusal"] is None and manager.reopens == 0
    [o] = [o for o in body["outcomes"] if o["check"] == "worker_configs"]
    assert "reopens before this scan is queued" in o["detail"]


def test_no_stamp_skips_the_check_and_reopens_nothing(wc_client, manager, resolver, stamp_file) -> None:  # fmt: skip
    stamp_file.unlink()
    resolver.inputs[f"{P}standard_1hz.yaml"] = "a2"
    r = _submit(wc_client, _doc(wc_client, "standard_1hz"))
    assert r.status_code == 200 and manager.reopens == 0
    outcomes = manager._running["kwargs"]["md"]["geecs"]["submission"]["preflight"]
    [o] = [o for o in outcomes if o["check"] == "worker_configs"]
    assert o["result"] == "skipped"


def test_without_a_stamp_path_nothing_changes(client, manager) -> None:
    doc = client.get("/api/configs/presets/jet_pressure_sweep").json()
    r = _submit(client, doc)
    assert r.status_code == 200 and manager.reopens == 0
    outcomes = manager._running["kwargs"]["md"]["geecs"]["submission"]["preflight"]
    assert all(o["check"] != "worker_configs" for o in outcomes)


def test_another_experiments_stamp_is_not_judged(wc_client, manager, resolver, stamp_file) -> None:  # fmt: skip
    stamp = read_stamp(stamp_file)
    write_stamp(stamp_file, stamp.model_copy(update={"experiment": "Other"}))
    resolver.inputs[f"{P}standard_1hz.yaml"] = "a2"
    r = _submit(wc_client, _doc(wc_client, "standard_1hz"))
    assert r.status_code == 200 and manager.reopens == 0
    outcomes = manager._running["kwargs"]["md"]["geecs"]["submission"]["preflight"]
    [o] = [o for o in outcomes if o["check"] == "worker_configs"]
    assert o["result"] == "skipped"
