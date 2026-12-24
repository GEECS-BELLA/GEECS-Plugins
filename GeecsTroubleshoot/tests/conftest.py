"""A facility in memory: its services answer from ``Facility.answers``, its logbook is the real app."""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from geecs_logbook.app import create_app as create_logbook

from geecs_troubleshoot.app import create_app
from geecs_troubleshoot.settings import Settings

ROOM, SCANNER, LOGBOOK = "http://room.test", "http://scanner.test", "http://logbook.test"  # fmt: skip
CAMERA, PUMP, OLD = "U_Cam1", "U_Pump", "U_OldCam"


class Facility:
    """What each service answers, by URL; a missing URL refuses the connection."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.sent: list[tuple[str, str]] = []
        self.answers: dict[str, Any] = {}
        self.logbook_down = False
        self.logbook = create_logbook("Lab", base_directory=root / "share", notes_db=root / "log.db")  # fmt: skip
        self._logbook = httpx.ASGITransport(app=self.logbook)
        self.posts = 0
        self.rows = [
            {"name": CAMERA, "word": "live", "kit": "ok", "family": "ad_camera_chain", "kind": "camera", "alarm": ""},
            {"name": PUMP, "word": "error", "kit": "failed", "family": "Pump", "kind": "settables", "alarm": ""},
            {"name": OLD, "word": "dormant", "kit": "queued", "family": "ad_camera_chain", "kind": "camera", "cause": "lens is out", "alarm": ""},
        ]  # fmt: skip
        self.answers[f"{ROOM}/api/state"] = {
            "experiments": [{"id": "lab", "devices": {"state": "ok", "rows": self.rows}}],
            "services": [{"title": "Scanner", "health": {"kit": "ok", "word": "up"}}, {"title": "Docs", "health": None}],
        }  # fmt: skip
        self.answers[f"{ROOM}/api/devices/{CAMERA}"] = {
            "source": "native", "state": "live", "heartbeat": "live",
            "roles": [
                {"role": "rate", "label": "Rate", "verdict": "live", "value": 1.0, "units": "Hz"},
                {"role": "gain", "label": "Gain", "verdict": "live", "value": 3, "writable": True, "locked": True},
            ],
        }  # fmt: skip
        self.answers[f"{SCANNER}/api/status"] = {"connected": True, "run_word": "idle", "readiness": "ready", "tiled_writer": {"state": "ok"}}  # fmt: skip
        self.answers[f"{SCANNER}/api/queue"] = {
            "running": None, "waiting": [],
            "finished": [{"item_uid": "u1", "state": "failed", "word": "failed", "summary": "noscan 10 shots", "detail": "U_Cam1 *timed out*", "scan_numbers": [7]}],
        }  # fmt: skip
        self.answers[f"{SCANNER}/api/progress"] = {"available": True, "scan_number": None}  # fmt: skip
        self.answers[f"{SCANNER}/api/device-list"] = {"devices": [{"name": CAMERA, "source": "native", "family": "ad_camera_chain", "connected": True}, {"name": PUMP, "source": "gateway", "family": "Pump", "connected": False}]}  # fmt: skip
        self.iocs = root / "iocs.json"
        self.status()
        folder = root / "configs/scanner_configs/experiments/Lab"
        folder.mkdir(parents=True)
        (folder / "panel_devices.yaml").write_text(
            f"schema_version: 1\ndevices:\n  {CAMERA}: {{family: ad_camera_chain, prefix: 'lab:cam1:', ioc: lab-cam1}}\n"
        )

    def status(self, state: str = "running", age_s: float = 10) -> None:
        """Write the IOC status file."""
        now = dt.datetime.now(dt.timezone.utc)
        services = [
            {"name": "lab-cam1", "state": state, "since": (now - dt.timedelta(days=2)).isoformat(), "restarts": 0, "behind": False},
            {"name": "lab-motor", "state": "exited", "since": None, "restarts": 3, "behind": False},
        ]  # fmt: skip
        self.iocs.write_text(json.dumps({"checked": (now - dt.timedelta(seconds=age_s)).isoformat(), "hosts": [{"host": "host1", "ok": True, "error": None, "services": services}]}))  # fmt: skip

    def transport(self) -> httpx.MockTransport:
        """The services' side."""

        def answer(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            self.sent.append((request.method, url))
            if url not in self.answers:
                raise httpx.ConnectError("refused", request=request)
            return httpx.Response(200, json=self.answers[url])

        return httpx.MockTransport(answer)

    def logbook_transport(self) -> httpx.AsyncBaseTransport:
        """The real logbook, which can be down."""
        outer = self

        class Door(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:  # fmt: skip
                if outer.logbook_down:
                    raise httpx.ConnectError("refused", request=request)
                outer.posts += request.method == "POST"
                return await outer._logbook.handle_async_request(request)

        return Door()

    def settings(self, **over: Any) -> Settings:
        """The settings of a facility with every source."""
        state = self.root / "state"
        state.mkdir(exist_ok=True)
        env = {
            "GEECS_TROUBLESHOOT_LOGBOOKS": f"Lab={LOGBOOK}",
            "GEECS_TROUBLESHOOT_LOGBOOK_BROWSER_URLS": "Lab=https://door.test/lab/logbook",
            "GEECS_TROUBLESHOOT_SCANNERS": f"Lab={SCANNER}",
            "GEECS_TROUBLESHOOT_CONTROL_ROOM_URL": ROOM,
            "GEECS_TROUBLESHOOT_BROWSER_URL": "https://door.test/troubleshoot",
            "GEECS_TROUBLESHOOT_IOC_STATUS_FILE": str(self.iocs),
            "GEECS_TROUBLESHOOT_STATE_DIR": str(state),
            "GEECS_CONFIGS_ROOT": str(self.root / "configs"),
        }
        env.update(over)
        return Settings.from_env({k: v for k, v in env.items() if v is not None})


@pytest.fixture()
def facility(tmp_path: Path) -> Facility:
    """The facility."""
    return Facility(tmp_path)


@pytest.fixture()
def serve(facility: Facility) -> Iterator[Callable[..., TestClient]]:
    """Start the service over the facility; ``over`` changes its settings."""
    open_: list[TestClient] = []

    def start(**over: Any) -> TestClient:
        now = over.pop("now", lambda: dt.datetime.now().astimezone())
        app = create_app(facility.settings(**over), facility.transport(), facility.logbook_transport(), now)  # fmt: skip
        client = TestClient(app)
        client.__enter__()
        open_.append(client)
        return client

    yield start
    for client in open_:
        client.__exit__(None, None, None)


def report(client: TestClient, kind: str, name: str, problem: str, **more: Any) -> httpx.Response:  # fmt: skip
    """Send one report."""
    return client.post("/api/cases", json={"subject": {"kind": kind, "name": name}, "problem": problem, "reporter": "Ada", **more})  # fmt: skip


def finished(client: TestClient, id: str, posted: bool = True) -> dict[str, Any]:
    """The case once it is checked, and posted unless told otherwise."""
    for _ in range(200):
        case = client.get(f"/api/cases/{id}").json()
        if case["status"] == "checked" and (case["entry_id"] or (not posted and case["post_problem"])):  # fmt: skip
            return case
        time.sleep(0.02)
    raise AssertionError(f"the case did not finish: {case}")
