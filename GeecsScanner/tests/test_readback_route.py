"""The readback route, by a canonical ``Device:Variable`` alone."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from geecs_scanner.service.errors import ScannerError
from geecs_scanner.service.readback import parse_device_variable


def test_parse_device_variable_refuses_anything_but_device_colon_variable() -> None:
    assert parse_device_variable(" U_S1H : Current ") == ("U_S1H", "Current")
    for bad in ("U_S1H", ":Current", "U_S1H:", "S1H current"):
        with pytest.raises(ScannerError):
            parse_device_variable(bad)


def test_readback_follows_a_move_and_carries_units(client: TestClient, manager) -> None:
    before = client.get(
        "/api/readback", params={"variable": "U_S1H:current", "units": "A"}
    ).json()
    assert before["ok"] is True and before["value"] == 0.0 and before["units"] == "A"
    assert before["age_s"] == 0.0 and before["variable"] == "U_S1H:current"
    r = client.post("/api/move", json={"variable": "U_S1H:current", "value": 1.5})
    assert r.status_code == 200, r.text
    manager.step()  # the fake worker finishes the mv item
    after = client.get("/api/readback", params={"variable": "U_S1H:current"}).json()
    assert after["value"] == 1.5


def test_readback_refuses_a_non_canonical_name(client: TestClient) -> None:
    r = client.get("/api/readback", params={"variable": "S1H current"})
    assert r.status_code == 400 and "Device:Variable" in r.json()["error"]["message"]
