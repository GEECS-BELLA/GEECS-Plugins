"""The command: check lists every term; serve fails closed on an unknown link."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from aiohttp import web

from geecs_frame_relay.__main__ import main
from geecs_frame_relay.relay import RELAY_KEY

EXAMPLE = Path(__file__).parent.parent / "deploy" / "relay.example.yaml"


@pytest.fixture
def served(monkeypatch) -> list[web.Application]:
    calls: list[web.Application] = []
    monkeypatch.setattr(web, "run_app", lambda app, **kw: calls.append(app))
    return calls


def _sysfs(tmp_path: Path, speed: str | None) -> Path:
    root = tmp_path / "net"
    (root / "eno1").mkdir(parents=True)
    if speed is not None:
        (root / "eno1" / "speed").write_text(speed)
    return root


def test_the_example_checks_and_lists_every_term(capsys) -> None:
    assert main(["check", str(EXAMPLE)]) == 0
    out = capsys.readouterr().out
    settings = yaml.safe_load(EXAMPLE.read_text())
    for name in settings["writers"]:
        assert f"writer {name}" in out
    for reader in settings["relay"]["other_readers"]:
        assert f"reader {reader['name']}" in out
    for word in ("viewers relay", "mjpeg", "total", "allowed", "burst"):
        assert word in out


def test_serve_refuses_an_unknown_link_speed(tmp_path, served) -> None:
    assert main(["serve", str(EXAMPLE), "--sysfs", str(_sysfs(tmp_path, None))]) == 2
    assert not served


def test_serve_on_an_unknown_link_with_the_dev_override(tmp_path, served) -> None:
    sysfs = _sysfs(tmp_path, None)
    assert (
        main(["serve", str(EXAMPLE), "--sysfs", str(sysfs), "--dev-assume-link"]) == 0
    )
    assert len(served) == 1


def test_serve_with_a_known_link(tmp_path, served) -> None:
    assert main(["serve", str(EXAMPLE), "--sysfs", str(_sysfs(tmp_path, "1000"))]) == 0
    assert len(served) == 1


def test_serve_refuses_a_link_that_negotiated_down(tmp_path, served) -> None:
    assert main(["serve", str(EXAMPLE), "--sysfs", str(_sysfs(tmp_path, "100"))]) == 2
    assert not served


@pytest.mark.parametrize("saved", [True, False])
def test_serve_refuses_a_pva_server_not_on_this_host(tmp_path, served, saved) -> None:
    """Rule 2 for every writer: a source nothing saves is at 0 in rule 7, so its local read is all that keeps it off the link."""
    settings = yaml.safe_load(EXAMPLE.read_text())
    (writer,) = [
        w for w in settings["writers"].values() if w.get("saved", True) is saved
    ][:1]
    writer["pva_server"] = "192.0.2.10:5517"  # TEST-NET-1: never this host's
    path = tmp_path / "relay.yaml"
    path.write_text(yaml.safe_dump(settings))
    sysfs = _sysfs(tmp_path, "1000")
    assert main(["serve", str(path), "--sysfs", str(sysfs)]) == 2
    assert not served


def test_serve_admits_and_reports_the_lower_measured_link(tmp_path, served) -> None:
    """Recorded 1000 Mbit/s, negotiated 500: the relay's budget is at 500."""
    assert main(["serve", str(EXAMPLE), "--sysfs", str(_sysfs(tmp_path, "500"))]) == 0
    budget = served[0][RELAY_KEY].budget
    assert budget.link_mbps == 500
    assert budget.as_dict()["allowed_mbps"] == 400
