"""The interlocks choice: listed from the interlock server, switched on the operator's pick only while idle."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Optional

import pytest
from fastapi.testclient import TestClient

from geecs_scanner.service import ScannerService, StreamCache
from geecs_scanner.service.demo import (
    DemoInterlocks,
    DemoQueueClient,
    DemoResolver,
    demo_preflight,
)
from geecs_scanner.service.errors import ScannerError
from geecs_scanner.service.interlocks import HttpInterlockServer
from geecs_scanner.web import create_app

ACK = ["gateway_liveness"]


@pytest.fixture
def interlocks() -> DemoInterlocks:
    return DemoInterlocks(["standard", "laser_only", "gas_jet"], running="standard")


@pytest.fixture
def ilk_client(
    manager: DemoQueueClient,
    streams: StreamCache,
    interlocks: DemoInterlocks,
    tmp_path: Path,
) -> TestClient:
    service = ScannerService(
        manager,
        DemoResolver(),
        experiment="Demo",
        identity="geecs-scanner test",
        streams=streams,
        preflight=demo_preflight,
        heartbeat_path=tmp_path / "heartbeat.json",
        interlocks=interlocks,
    )
    return TestClient(create_app(service))


def _submit(client: TestClient, preset_doc: dict, **extra):
    return client.post("/api/submit", json={"preset": preset_doc, "acknowledged": ACK, "operator": "ada", **extra})  # fmt: skip


def _switch(client: TestClient, name: str, operator: Optional[str] = "ada"):
    return client.post("/api/interlocks", json={"configuration": name, "operator": operator})  # fmt: skip


def _waiting(manager: DemoQueueClient) -> None:
    manager._queue.append(
        {
            "name": "count",
            "args": [],
            "kwargs": {},
            "item_type": "plan",
            "user": "t",
            "item_uid": "w1",
        }  # fmt: skip
    )


# ----------------------------------------------------------------- listing


def test_the_listing_names_the_running_and_saved_configurations(ilk_client: TestClient) -> None:  # fmt: skip
    body = ilk_client.get("/api/interlocks").json()
    assert body["enabled"] is True and body["state"] == "ok"
    assert body["running"] == "standard"
    assert body["saved"] == ["gas_jet", "laser_only", "standard"]


def test_an_unreachable_server_lists_failed_never_a_500(ilk_client: TestClient, interlocks: DemoInterlocks) -> None:  # fmt: skip
    interlocks.down = True
    r = ilk_client.get("/api/interlocks")
    assert r.status_code == 200
    assert r.json()["state"] == "failed" and "did not answer" in r.json()["detail"]


def test_without_a_server_the_choice_is_hidden_and_a_switch_refused(client: TestClient) -> None:  # fmt: skip
    assert client.get("/api/interlocks").json()["enabled"] is False
    r = _switch(client, "standard")
    assert r.status_code == 400 and r.json()["error"]["kind"] == "invalid_request"


# ------------------------------------------------------------------ switch


def test_a_pick_while_idle_switches_now_and_answers_the_new_listing(ilk_client, manager, interlocks) -> None:  # fmt: skip
    r = _switch(ilk_client, "gas_jet")
    assert r.status_code == 200, r.text
    assert r.json()["running"] == "gas_jet"
    assert interlocks.switches == [("gas_jet", "ada")]
    assert manager._running is None and manager._queue == []  # nothing queued


def test_the_running_configuration_switches_nothing_even_behind_a_scan(ilk_client, preset_doc, interlocks) -> None:  # fmt: skip
    assert _submit(ilk_client, preset_doc).status_code == 200  # a scan runs
    r = _switch(ilk_client, "standard", operator=None)
    assert r.status_code == 200, r.text  # no operator needed: nothing switched
    assert interlocks.switches == []


def test_a_switch_while_a_scan_runs_or_waits_is_refused(ilk_client, preset_doc, manager, interlocks) -> None:  # fmt: skip
    assert _submit(ilk_client, preset_doc).status_code == 200  # a scan runs
    r = _switch(ilk_client, "gas_jet")
    assert r.status_code == 409, r.text
    err = r.json()["error"]
    assert err["kind"] == "policy_refusal" and err["re_state"] == "running"
    assert "would change the interlocks of a scan" in err["message"]
    assert interlocks.switches == [] and interlocks.running == "standard"
    while manager.status().re_state == "running":
        manager.step()
    _waiting(manager)  # idle, an item waits (a failed one back at the front)
    r = _switch(ilk_client, "gas_jet")
    assert r.status_code == 409 and r.json()["error"]["items_in_queue"] == 1
    assert interlocks.switches == []


def test_a_refused_switch_relays_the_server_and_keeps_its_interlocks(ilk_client, interlocks) -> None:  # fmt: skip
    interlocks.refuse = {"gas_jet"}
    r = _switch(ilk_client, "gas_jet")
    assert r.status_code == 409
    assert "keeps its current interlocks" in r.json()["error"]["message"]
    assert interlocks.running == "standard"


def test_an_unreachable_server_is_peer_unreachable(ilk_client, interlocks) -> None:  # fmt: skip
    interlocks.down = True
    r = _switch(ilk_client, "gas_jet")
    assert r.status_code == 502 and r.json()["error"]["kind"] == "peer_unreachable"


@pytest.mark.parametrize("operator", [None, "", "  "])
def test_a_switch_needs_the_operator(ilk_client, interlocks, operator) -> None:  # fmt: skip
    r = _switch(ilk_client, "gas_jet", operator=operator)
    assert r.status_code == 400 and "operator" in r.json()["error"]["message"]
    assert interlocks.switches == []


def test_a_blank_name_is_refused(ilk_client, interlocks) -> None:
    assert _switch(ilk_client, " ").status_code in (400, 422)
    assert interlocks.switches == []


# ------------------------------------------------------------------ submit


def test_a_submit_records_what_runs_and_switches_nothing(ilk_client, preset_doc, manager, interlocks) -> None:  # fmt: skip
    r = _submit(ilk_client, preset_doc, interlocks="none")
    assert r.status_code == 200, r.text
    assert interlocks.switches == [] and interlocks.running == "standard"
    assert manager._running["kwargs"]["md"]["geecs"]["interlocks"] == {"configuration": "standard"}  # fmt: skip


@pytest.mark.parametrize("name", ["gas_jet", "standard"])
def test_an_old_page_naming_a_configuration_at_submit_is_refused_loud(ilk_client, preset_doc, manager, interlocks, name) -> None:  # fmt: skip
    r = _submit(ilk_client, preset_doc, interlocks=name)
    assert r.status_code == 400 and "reload the page" in r.json()["error"]["message"]
    assert (
        manager._running is None and manager._queue == [] and interlocks.switches == []
    )


def test_without_a_server_a_submit_records_nothing(client, preset_doc, manager) -> None:  # fmt: skip
    assert _submit(client, preset_doc).status_code == 200
    assert "interlocks" not in manager._running["kwargs"]["md"]["geecs"]


# ------------------------------------------------------------ the HTTP client


class _Server:
    """The interlock server's two routes as a ``send`` double."""

    def __init__(self, reload_status: int = 200, reload_body: Optional[dict] = None, down: bool = False, experiment: Optional[str] = "Demo"):  # fmt: skip
        self.calls: list[tuple[str, str, Optional[dict]]] = []
        self.reload_status = reload_status
        self.reload_body = reload_body or {
            "ok": True,
            "message": "switched",
            "armed": [],
        }
        self.down = down
        self.experiment = experiment  # None: a server that names none

    def __call__(
        self, method: str, url: str, data: Optional[bytes]
    ) -> tuple[int, bytes]:
        if self.down:
            raise urllib.error.URLError("connection refused")
        self.calls.append((method, url, json.loads(data) if data else None))
        if url.endswith("/api/configs"):
            return 200, json.dumps({"running": "windmill", "saved": ["windmill", "Windmill_In_air"], "experiment": self.experiment}).encode()  # fmt: skip
        return self.reload_status, json.dumps(self.reload_body).encode()


def _http(server: _Server) -> HttpInterlockServer:
    return HttpInterlockServer("http://interlocks.example:8600/", experiment="Demo", send=server)  # fmt: skip


@pytest.mark.parametrize("experiment", ["Demo", None])
def test_the_http_client_lists_and_posts_the_contract(experiment) -> None:
    server = _Server(experiment=experiment)
    ilk = _http(server)
    configs = ilk.configs()
    assert configs.running == "windmill" and configs.saved == [
        "Windmill_In_air",
        "windmill",
    ]
    assert ilk.switch("Windmill_In_air", operator="ada") == "switched"
    assert server.calls[-1] == (
        "POST",
        "http://interlocks.example:8600/api/reload",
        {"operator": "ada", "config": "Windmill_In_air"},
    )


@pytest.mark.parametrize(
    ("status", "body", "kind"),
    [
        (409, {"ok": False, "message": "no configuration 'x'"}, "policy_refusal"),
        (400, {"detail": "operator required"}, "invalid_request"),
        (500, {"detail": "boom"}, "peer_unreachable"),
    ],
)
def test_the_http_client_maps_refusals(status: int, body: dict, kind: str) -> None:
    ilk = _http(_Server(status, body))
    with pytest.raises(ScannerError) as err:
        ilk.switch("x", operator="ada")
    assert err.value.kind == kind
    assert (body.get("message") or body.get("detail")) in err.value.message


def test_the_http_client_reports_an_unreachable_server() -> None:
    ilk = _http(_Server(down=True))
    with pytest.raises(ScannerError) as err:
        ilk.configs()
    assert err.value.kind == "peer_unreachable"


def test_another_experiments_server_is_not_listed() -> None:
    with pytest.raises(ScannerError) as err:
        _http(_Server(experiment="Other")).configs()
    assert err.value.kind == "policy_refusal"
    for part in ("'Other'", "'Demo'", "--interlocks-url"):
        assert part in err.value.message


def test_another_experiments_server_is_never_sent_a_switch() -> None:
    server = _Server(experiment="Other")
    with pytest.raises(ScannerError):
        _http(server).switch("windmill", operator="ada")
    assert "POST" not in [method for method, _, _ in server.calls]


@pytest.mark.parametrize(
    "interlocks", [_http(_Server(down=True)), _http(_Server(experiment="Other"))]
)
def test_a_submit_queues_without_a_usable_server_and_records_nothing(ilk_client, preset_doc, manager) -> None:  # fmt: skip
    r = _submit(ilk_client, preset_doc)
    assert r.status_code == 200, r.text
    assert "interlocks" not in manager._running["kwargs"]["md"]["geecs"]
