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
from geecs_control_room.home_site import Site
from geecs_control_room.home_sources import ioc_status
from geecs_control_room.home_view import device_view, systems_view
from geecs_logbook.app import create_app as create_logbook

from geecs_troubleshoot.app import create_app
from geecs_troubleshoot.settings import Settings

ROOM, SCANNER, LOGBOOK, PORTAL = "http://room.test", "http://scanner.test", "http://logbook.test", "http://portal.test"  # fmt: skip
CAMERA, PUMP, OLD = "U_Cam1", "U_Pump", "U_OldCam"


def device(name: str, word: str, family: str, kind: str, cause: str = "", alarm: bool = False, unread: bool = False) -> dict[str, Any]:  # fmt: skip
    """One row as the Control Room reads it from the module."""
    return {"name": name, "word": word, "kit": "", "family": family, "kind": kind, "cause": cause, "alarm": alarm, "unread": unread}  # fmt: skip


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
        self.devices = {
            "ok": True, "silent": "", "problem": "",
            "rows": {
                CAMERA: device(CAMERA, "live", "ad_camera_chain", "camera"),
                PUMP: device(PUMP, "error", "Pump", "settables", cause="error: pressure"),
                OLD: device(OLD, "unreachable", "ad_camera_chain", "camera"),
            },
        }  # fmt: skip
        self.site = Site.model_validate({"facility": "Lab", "experiments": [{"id": "lab", "title": "Lab", "dormant": {OLD: {"why": "lens is out", "review": "2099-01-01"}}}]})  # fmt: skip
        self.answers[f"{ROOM}/api/devices/{CAMERA}"] = {
            "source": "native", "state": "live", "heartbeat": "live",
            "roles": [
                {"role": "rate", "label": "Rate", "verdict": "live", "value": 1.0, "units": "Hz"},
                {"role": "gain", "label": "Gain", "verdict": "live", "value": 3, "writable": True, "locked": True},
            ],
        }  # fmt: skip
        self.answers[f"{SCANNER}/api/status"] = {"connected": True, "run_word": "idle", "manager_state": "idle", "re_state": "idle", "running_item_uid": None, "readiness": "ready", "tiled_writer": {"state": "ok"}}  # fmt: skip
        self.answers[f"{SCANNER}/api/queue"] = {
            "running": None, "waiting": [],
            "finished": [],
        }  # fmt: skip
        self.answers[f"{SCANNER}/api/progress"] = {"available": True, "scan_number": None}  # fmt: skip
        self.answers[f"{SCANNER}/api/device-list"] = {"devices": [{"name": CAMERA, "source": "native", "family": "ad_camera_chain", "connected": True}, {"name": PUMP, "source": "gateway", "family": "Pump", "connected": False}]}  # fmt: skip
        self.iocs = root / "iocs.json"
        self.status()
        self.front()
        folder = root / "configs/scanner_configs/experiments/Lab"
        folder.mkdir(parents=True)
        (folder / "panel_devices.yaml").write_text(
            f"schema_version: 1\ndevices:\n  {CAMERA}: {{family: ad_camera_chain, prefix: 'lab:cam1:', ioc: lab-cam1}}\n"
        )

    def front(self) -> None:
        """Draw the front page's state as the Control Room does, from ``devices`` and the status file."""
        now = dt.datetime.now(dt.timezone.utc)
        systems = {"ok": True} | ioc_status(self.iocs.read_text())
        self.answers[f"{ROOM}/api/state"] = {
            "experiments": [{"id": "lab", "devices": device_view(self.site, self.site.experiments[0], self.devices, now.date(), True)}],
            "services": [{"title": "Scanner", "health": {"kit": "ok", "word": "up"}}, {"title": "Docs", "health": None}],
            "systems": systems_view(self.site, systems, now),
        }  # fmt: skip

    def status(self, state: str = "running", age_s: float = 10, up: bool = True) -> None:  # fmt: skip
        """Write the IOC status file; ``up``: whether host1 answered."""
        now = dt.datetime.now(dt.timezone.utc)
        services = [
            {"name": "lab-cam1", "state": state, "since": (now - dt.timedelta(days=2)).isoformat(), "restarts": 0, "behind": False},
            {"name": "lab-motor", "state": "stopped", "since": None, "restarts": 3, "behind": False},
        ]  # fmt: skip
        self.iocs.write_text(json.dumps({"checked": (now - dt.timedelta(seconds=age_s)).isoformat(), "wanted_at": now.isoformat(), "hosts": [{"host": "host1", "ok": up, "error": "" if up else "timed out", "services": services if up else []}]}))  # fmt: skip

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
            "GEECS_TROUBLESHOOT_PORTAL_URL": PORTAL,
            "GEECS_CONTROL_ROOM_PORTAL_URL": "https://door.test/portal/",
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
        chat = over.pop("chat_transport", None)
        app = create_app(facility.settings(**over), facility.transport(), facility.logbook_transport(), now, chat)  # fmt: skip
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
    """The case once it is checked and somebody pressed to post it: in the logbook, or with why it is not."""
    for _ in range(200):
        case = client.get(f"/api/cases/{id}").json()
        if case["status"] == "checked" and not (case["entry_id"] or case["post_by"]):
            assert client.post(f"/api/cases/{id}/post", json={"by": "Ada"}).status_code == 202  # fmt: skip
        if case["status"] == "checked" and (case["entry_id"] or (not posted and case["post_problem"])):  # fmt: skip
            return case
        time.sleep(0.02)
    raise AssertionError(f"the case did not finish: {case}")
