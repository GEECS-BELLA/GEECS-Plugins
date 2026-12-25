"""Refresh devices: a reopen that also restarts the CA gateway and drops the lists kept from the GEECS DB."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from geecs_web_theme.testing import node_available

from geecs_scanner.service import ScannerService, gateway
from geecs_scanner.service.demo import DemoGateway, DemoQueueClient
from geecs_scanner.service.errors import ScannerError
from geecs_scanner.service.models import ReopenIn
from geecs_scanner.service.scan_log_list import DbLoggedVariables
from geecs_scanner.service.device_list import DeviceList

_PKG = Path(__file__).resolve().parents[1] / "geecs_scanner"


class _Gateway:
    """Records its restart into the manager's own call list, so the order shows."""

    def __init__(self, calls: list[str], ok: bool = True) -> None:
        self.calls, self.ok = calls, ok

    def restart(self) -> tuple[bool, str]:
        self.calls.append("gateway")
        return self.ok, "gateway said so"


def _logged(manager: DemoQueueClient, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    for verb in ("close", "open"):
        real = getattr(manager, f"environment_{verb}")
        monkeypatch.setattr(
            manager,
            f"environment_{verb}",
            lambda _verb=verb, _real=real, **kw: (calls.append(_verb), _real(**kw))[1],
        )
    return calls


def test_the_gateway_restarts_only_while_the_environment_is_closed(service: ScannerService, manager: DemoQueueClient, monkeypatch) -> None:  # fmt: skip
    calls = _logged(manager, monkeypatch)
    service._gateway = _Gateway(calls)
    out = service.reopen_environment(ReopenIn(operator="t", restart_gateway=True))
    assert calls == ["close", "gateway", "open"]
    assert out.gateway_restarted is True and "gateway said so" in out.message


def test_a_plain_reopen_leaves_the_gateway_alone(service: ScannerService, manager: DemoQueueClient, monkeypatch) -> None:  # fmt: skip
    calls = _logged(manager, monkeypatch)
    service._gateway = _Gateway(calls)
    out = service.reopen_environment(ReopenIn())
    assert calls == ["close", "open"] and out.gateway_restarted is None


def test_a_gateway_that_does_not_return_still_opens_the_environment(service: ScannerService, manager: DemoQueueClient, monkeypatch) -> None:  # fmt: skip
    calls = _logged(manager, monkeypatch)
    service._gateway = _Gateway(calls, ok=False)
    out = service.reopen_environment(ReopenIn(operator="t", restart_gateway=True))
    assert calls == ["close", "gateway", "open"]
    assert out.ok and out.gateway_restarted is False and "gateway said so" in out.message  # fmt: skip


def test_a_close_refused_never_restarts_the_gateway(service: ScannerService, manager: DemoQueueClient) -> None:  # fmt: skip
    """Another client's plan started between the poll and the close: its scan keeps its gateway."""
    calls: list[str] = []
    service._gateway = _Gateway(calls)
    manager.environment_close = lambda **_: (False, "a plan runs")  # type: ignore[method-assign]
    with pytest.raises(ScannerError):
        service.reopen_environment(ReopenIn(operator="t", restart_gateway=True))
    assert calls == [] and not service.reopening


def test_while_a_scan_runs_or_waits_nothing_is_touched_and_the_status_says_why(client: TestClient, service: ScannerService, manager: DemoQueueClient, preset_doc: dict) -> None:  # fmt: skip
    service._gateway = demo = DemoGateway()
    assert client.get("/api/status").json()["reopen_blocker"] is None
    r = client.post("/api/submit", json={"preset": preset_doc, "acknowledged": ["gateway_liveness"]})  # fmt: skip
    assert r.status_code == 200
    for why in ("a plan is running", "wait in the queue"):
        blocker = client.get("/api/status").json()["reopen_blocker"]
        assert why in blocker
        r = client.post(
            "/api/environment/reopen", json={"operator": "t", "restart_gateway": True}
        )
        assert r.status_code == 409 and r.json()["error"]["message"] == blocker
        while client.get("/api/status").json()["re_state"] != "idle":
            manager.step()
        manager._queue.append({"name": "count", "args": [], "kwargs": {}, "item_uid": "w"})  # fmt: skip
    assert demo.restarts == 0 and manager.reopens == 0


def test_no_operator_is_fine_for_a_reopen_but_not_for_the_gateway(client: TestClient, service: ScannerService, manager: DemoQueueClient) -> None:  # fmt: skip
    """An empty operator field is sent as null, as every verb takes it."""
    service._gateway = demo = DemoGateway()
    r = client.post("/api/environment/reopen", json={"operator": None, "restart_gateway": True})  # fmt: skip
    assert r.status_code == 400 and "operator" in r.json()["error"]["message"]
    assert demo.restarts == 0 and manager.reopens == 0
    r = client.post("/api/environment/reopen", json={"operator": None})
    assert r.status_code == 200, r.text


def test_two_refreshes_at_once_restart_the_gateway_once(service: ScannerService, manager: DemoQueueClient) -> None:  # fmt: skip
    """The second waited on the lock for the first: it is refused, not a second dropout."""
    service._gateway = demo = DemoGateway()
    guard = service._reopen_guard

    def another_first() -> int:
        generation = guard()
        service._reopen_guard = guard  # type: ignore[method-assign]
        service.reopen_environment(ReopenIn(operator="a", restart_gateway=True))
        return generation

    service._reopen_guard = another_first  # type: ignore[method-assign]
    with pytest.raises(ScannerError) as err:
        service.reopen_environment(ReopenIn(operator="b", restart_gateway=True))
    assert err.value.extra.get("reopening") is True
    assert demo.restarts == 1 and manager.reopens == 1


class _Db:
    """A roster that grows between two reads."""

    def __init__(self) -> None:
        self.devices = ["U_Old"]

    def get_experiment_device_variables(self, _expt: str) -> dict:
        row = {"name": "x", "settable": True, "variabletype": "numeric", "choices": None, "alias": "", "units": "", "min": None, "max": None}  # fmt: skip
        return {d: [row] for d in self.devices}

    def get_all_experiment_variables(self, _expt: str) -> dict:
        return {d: ["x"] for d in self.devices}

    def get_subscribed_variables(self, _expt: str) -> dict:
        return {}

    def get_experiment_device_types(self, _expt: str) -> dict:
        return {}


def _silent(pvs: Any) -> list:
    return [None] * len(pvs)


def test_every_list_kept_from_the_db_is_read_again_after_a_reopen(service: ScannerService) -> None:  # fmt: skip
    db = _Db()
    service._device_list = DeviceList("Demo", object(), db=db, read_ctrl=_silent)
    service._logged_variables = DbLoggedVariables("Demo", db=db)

    def lists() -> list[set[str]]:
        return [
            {d.name for d in service.device_list(scannable=True).devices},
            {i.name.split(":")[0] for i in service.logged_variables().items},
        ]

    assert lists() == [{"U_Old"}] * 2
    db.devices.append("U_New")
    assert lists() == [{"U_Old"}] * 2  # kept
    before = service.status().reopens
    service.reopen_environment(ReopenIn())
    assert lists() == [{"U_Old", "U_New"}] * 2
    assert service.status().reopens == before + 1


def test_a_db_down_after_a_reopen_keeps_the_lists_that_were_good() -> None:
    db = _Db()
    source = DeviceList("Demo", object(), db=db, read_ctrl=_silent)
    good = source.devices(scannable=True).devices
    source.forget()
    read, db.get_experiment_device_variables = db.get_experiment_device_variables, None  # type: ignore[method-assign,assignment]
    out = source.devices(scannable=True)
    assert out.devices == good and "GEECS DB" in out.detail and "read before" in out.detail  # fmt: skip
    db.devices.append("U_New")
    db.get_experiment_device_variables = read  # type: ignore[method-assign]
    out = source.devices(scannable=True)  # tried again on the next request
    assert len(out.devices) == 2 and out.detail == ""


# ------------------------------------------------------------ the CA restart


@pytest.mark.parametrize(
    ("uptime", "before", "elapsed", "missed", "new"),
    [
        (None, 900.0, 5.0, True, False),
        (901.0, 900.0, 1.0, False, False),  # the old process, not gone yet
        (915.0, 900.0, 12.0, True, False),  # one read lost; still the old process
        (0.0, 900.0, 12.0, True, True),
        (0.0, 0.0, 0.5, False, False),  # just started when asked: not proof yet
        (0.0, 0.0, 13.0, True, True),
    ],
)
def test_only_the_relaunched_process_counts_as_back(uptime, before, elapsed, missed, new) -> None:  # fmt: skip
    assert gateway.is_new_process(uptime, before, elapsed, missed) is new


def _fake_ca(monkeypatch: pytest.MonkeyPatch, uptimes: list[Any]) -> list[tuple]:
    """An ``aioca`` whose uptime reads follow *uptimes* (the last repeats); returns the puts."""
    puts: list[tuple] = []

    class _Value(float):
        ok = True

    async def caget(pv: str, **_: Any) -> Any:
        assert pv == "exp:cagateway:uptime"
        value = uptimes.pop(0) if len(uptimes) > 1 else uptimes[0]
        return SimpleNamespace(ok=False) if value is None else _Value(value)

    async def caput(pv: str, value: Any, **_: Any) -> Any:
        puts.append((pv, value))
        return SimpleNamespace(ok=True)

    mod = types.ModuleType("aioca")
    mod.caget, mod.caput = caget, caput  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aioca", mod)
    monkeypatch.setattr(gateway, "POLL_S", 0.0)
    return puts


def test_the_restart_waits_for_the_new_process(monkeypatch) -> None:
    uptimes = [900.0, 901.0, None, None, 0.0]
    puts = _fake_ca(monkeypatch, uptimes)
    ok, said = gateway.CaGateway("Exp").restart()
    assert ok, said
    assert puts == [("exp:cagateway:restart", 1)] and uptimes == [0.0]


def test_a_silent_gateway_is_not_asked(monkeypatch) -> None:
    puts = _fake_ca(monkeypatch, [None])
    ok, said = gateway.CaGateway("Exp").restart()
    assert not ok and "does not answer" in said and puts == []


def test_a_gateway_that_never_returns_is_reported(monkeypatch) -> None:
    _fake_ca(monkeypatch, [900.0, None])
    monkeypatch.setattr(gateway, "RETURN_TIMEOUT_S", 0.05)
    ok, said = gateway.CaGateway("Exp").restart()
    assert not ok and "has not answered since" in said


def test_whatever_the_ca_client_raises_is_an_answer_never_an_exception(monkeypatch) -> None:  # fmt: skip
    """An exception here would leave the worker environment closed."""

    class _Odd(Exception):
        pass

    async def caget(*_: Any, **__: Any) -> Any:
        raise _Odd("libca gone")

    _fake_ca(monkeypatch, [900.0])
    monkeypatch.setattr(sys.modules["aioca"], "caget", caget)
    ok, said = gateway.CaGateway("Exp").restart()
    assert not ok and "libca gone" in said


# ------------------------------------------------------------------ the page


def test_the_page_offers_the_refresh_with_the_gateway_ticked(client: TestClient) -> None:  # fmt: skip
    html = client.get("/").text
    assert 'data-dialog-open="dlg-refresh-devices"' in html
    assert re.search(r'id="refresh-gateway" type="checkbox" checked', html)


@pytest.mark.skipif(not node_available(), reason="node is not installed")
def test_a_page_reads_its_lists_again_once_per_reopen() -> None:
    script = (_PKG / "static" / "scanner.js").read_text()
    m = re.search(r"\n  function followReopens\(st\) \{\n.*?\n  \}\n", script, re.S)
    assert m
    cases = {
        "a reopen seen whole": [[0, False], [1, True], [1, False], [1, False]],
        "missed while disconnected": [[0, False], [1, False]],
        "opened mid-reopen": [[1, True], [1, False]],
        "none": [[3, False], [3, False]],
        "still reopening": [[0, False], [1, True]],
    }
    harness = (
        "var S, n; function loadDeviceLists() { n++; }"
        + m.group(0)
        + f"var cases = {json.dumps(cases)}, out = {{}};"
        + "Object.keys(cases).forEach(function (k) { S = {reopens: null}; n = 0;"
        + " cases[k].forEach(function (c) { followReopens({reopens: c[0], reopening: c[1]}); }); out[k] = n; });"
        + "console.log(JSON.stringify(out));"
    )
    out = subprocess.run(["node", "-"], input=harness, text=True, capture_output=True, check=True)  # fmt: skip
    assert json.loads(out.stdout) == {
        "a reopen seen whole": 1,
        "missed while disconnected": 1,
        "opened mid-reopen": 1,
        "none": 0,
        "still reopening": 0,
    }
