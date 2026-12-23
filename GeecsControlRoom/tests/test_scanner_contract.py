"""The home's run state against GeecsScanner's own app, in process: the fields it reads.

The scanner is built the way its own suite builds it (``DemoQueueClient`` with
``period=0``, a manager in memory that moves only when the test calls
``step()``) and mounted on an ``httpx.ASGITransport`` that the Control Room's
scanner client is pointed at. A route or field change in ``/api/status`` or
``/api/progress`` fails this suite in the same PR. geecs-scanner is in the
optional ``contract`` group (skipped without it): ``geecs_control_room`` never
imports it (the ``control-room-edges`` contract).
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from geecs_control_room.app import create_app
from geecs_control_room.module_client import ModuleClient
from geecs_control_room.settings import Settings

# Skip only when the peer is not installed at all: a peer that is installed
# but fails to import (a missing dependency of its own) must error, naming
# the module, not read as an absent group.
if importlib.util.find_spec("geecs_scanner") is None:
    pytest.skip(
        "the contract group is not installed: poetry install --with dev,contract",
        allow_module_level=True,
    )

FIRST_SCAN = 46
SHOTS = 5


@pytest.fixture
def scanner(tmp_path: Path):
    """The scanner's app over its demo manager, and the manager to step."""
    from geecs_scanner.service import ScannerService, StreamCache
    from geecs_scanner.service.demo import (
        DemoQueueClient,
        DemoReadback,
        DemoResolver,
        DemoSettables,
        demo_preflight,
    )
    from geecs_scanner.web import create_app as create_scanner_app

    streams = StreamCache(clock=lambda: 1_000.0)
    manager = DemoQueueClient(streams, period=0.0, first_scan=FIRST_SCAN, user="control-room test")  # fmt: skip
    service = ScannerService(
        manager,
        DemoResolver(),
        experiment="Demo",
        identity="control-room test",
        streams=streams,
        preflight=demo_preflight,
        version="0.0.0+test",
        settables=DemoSettables(),
        readback=DemoReadback(manager),
        heartbeat_path=tmp_path / "scanner-heartbeat.json",
    )
    return manager, create_scanner_app(service)


def _run(settings: Settings, module: ModuleClient, scanner_app) -> dict:
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=scanner_app))
    here = replace(settings, scanner_url="http://scanner.test")
    with TestClient(create_app(here, module, client)) as c:
        reply = c.get("/api/state")
    assert reply.status_code == 200, reply.text
    return reply.json()["experiments"][0]["run"]


def _scanner_status(scanner_app) -> dict:
    with TestClient(scanner_app) as c:
        return c.get("/api/status").json()


def test_an_idle_manager_is_the_scanners_idle_word(settings: Settings, module: ModuleClient, scanner) -> None:  # fmt: skip
    """The home relays the scanner's run word and kit state (idle is grey on both)."""
    _, app = scanner
    s = _run(settings, module, app)
    status = _scanner_status(app)
    assert (status["run_word"], status["run_kit"]) == ("idle", "unknown")
    assert (s["ok"], s["word"], s["kit"]) == (True, status["run_word"], status["run_kit"])  # fmt: skip
    assert s["shots_done"] == 0


def test_a_running_scan_fills_the_run(settings: Settings, module: ModuleClient, scanner) -> None:  # fmt: skip
    manager, app = scanner
    assert manager.submit_plan("count", kwargs={"detectors": ["U_ICT"], "num": SHOTS}).ok  # fmt: skip
    manager.step()
    manager.step()
    s = _run(settings, module, app)
    assert (s["ok"], s["word"], s["kit"]) == (True, "running", "running")
    status = _scanner_status(app)
    assert (status["run_word"], status["run_kit"]) == ("running", "running")
    assert s["scan_number"] == FIRST_SCAN + 1
    assert (s["shots_done"], s["planned_total"]) == (2, SHOTS)
