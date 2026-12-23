"""The interlocks client against GEECS-Interlocks' own app, in process.

The server runs a real ``Engine`` over two saved configurations that watch no
device, so nothing is dialled. ``geecs_scanner`` never imports the peer.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_scanner.service.errors import ScannerError
from geecs_scanner.service.interlocks import HttpInterlockServer, InterlockConfigs

# An installed peer that fails to import must error, not skip as an absent group.
if importlib.util.find_spec("geecs_interlocks") is None:
    pytest.skip("the contract group is not installed: poetry install --with dev,contract", allow_module_level=True)  # fmt: skip

URL = "http://interlocks.test"


@pytest.fixture
def server(tmp_path: Path):
    from geecs_interlocks.config import Settings
    from geecs_interlocks.engine import Engine, geecs_sources
    from geecs_interlocks.web import create_app

    for name in ("standard", "gas_jet"):
        (tmp_path / f"{name}.yaml").write_text("schema_version: 1\ninterlocks: []\n")
    engine = Engine(tmp_path / "standard.yaml", geecs_sources(), Settings(status_port=0))  # fmt: skip
    engine.start()
    yield TestClient(create_app(engine, experiment="Demo"), base_url=URL)
    engine.stop()


def _client(server: TestClient, experiment: str = "Demo") -> HttpInterlockServer:
    def send(method, url, data):
        reply = server.request(method, url, content=data, headers={"Content-Type": "application/json"})  # fmt: skip
        return reply.status_code, reply.content

    return HttpInterlockServer(URL, experiment=experiment, send=send)


def test_a_switch_changes_what_the_listing_says_runs(server) -> None:
    client = _client(server)
    saved = ["gas_jet", "standard"]
    assert client.configs() == InterlockConfigs(running="standard", saved=saved)
    assert client.switch("gas_jet", operator="ada").startswith("reloaded")
    assert client.configs() == InterlockConfigs(running="gas_jet", saved=saved)


def test_a_refused_switch_is_a_policy_refusal_in_the_servers_words(server) -> None:
    with pytest.raises(ScannerError, match="no saved configuration 'nope'") as refused:
        _client(server).switch("nope", operator="ada")
    assert refused.value.kind == "policy_refusal"


def test_a_server_of_another_experiment_is_refused(server) -> None:
    with pytest.raises(ScannerError, match="serves experiment 'Demo'") as refused:
        _client(server, experiment="Other").switch("gas_jet", operator="ada")
    assert refused.value.kind == "policy_refusal"
    assert _client(server).configs().running == "standard"
