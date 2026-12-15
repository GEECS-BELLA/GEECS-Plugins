"""Setups through the scanner: the read-only diff and readback; no route applies, lists or previews one."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from geecs_scanner.service import ScannerService
from geecs_scanner.web import create_app


@pytest.fixture
def client(service: ScannerService) -> TestClient:
    return TestClient(create_app(service))


def test_the_diff_reads_each_write_target_as_a_number_or_a_word(client: TestClient) -> None:  # fmt: skip
    d = client.get("/api/setups/low_power/diff").json()
    rows = {r["variable"]: r for r in d["rows"]}
    assert rows["current"]["reading"] == 0.0 and rows["current"]["will_change"] is False
    assert rows["Jet pressure"]["will_change"] is True
    assert rows["Jet pressure"]["difference"] == -2.0  # read 0.0, writes 2.0
    assert rows["shutter1"]["difference"] is None  # a word has none
    assert rows["shutter1"]["reading"] == "off"  # read as a word
    assert (d["changes"], d["unread"]) == (1, 0)
    assert len(d["digest"]) == 64
    assert client.get("/api/setups/nope/diff").status_code == 404
    assert client.get("/api/setups/loop_a/diff").status_code == 400


def test_the_readback_reads_a_word_when_asked(client: TestClient) -> None:
    """The configurator's capture reads a word-valued variable as one (``word``)."""
    r = client.get("/api/readback", params={"variable": "U_148_PLC:shutter1", "word": "true"})  # fmt: skip
    assert r.json()["text"] == "off" and r.json()["value"] is None
    assert client.get("/api/readback", params={"variable": "U_148_PLC:shutter1"}).json()["text"] is None  # fmt: skip


def test_no_route_applies_lists_or_previews_a_setup(client: TestClient) -> None:
    """A setup is applied from the Control Room's setups page, through Canopy; the listing stays a config kind."""
    assert client.post("/api/setups/low_power/apply", json={"operator": "ada"}).status_code in (404, 405)  # fmt: skip
    assert client.get("/api/setups").status_code in (404, 405)
    assert client.get("/api/setups/low_power").status_code in (404, 405)
    assert client.get("/api/configs/setups").json()["names"] == [
        "loop_a",
        "loop_b",
        "low_power",
        "shutters_closed",
    ]
