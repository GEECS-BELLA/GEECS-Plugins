"""Tests for the CLI entry point argument parsing (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from geecs_ca_gateway.__main__ import _parse_args
from geecs_ca_gateway.config import GatewayConfig
from geecs_ca_gateway.gateway import (
    _PLAIN_SET_REPLY_CEILING_S,
    RESTART_EXIT_CODE,
    _SET_REPLY_CEILING_S,
)
from geecs_ca_gateway.watchdog import SHUTDOWN_GRACE_S, WATCHDOG_EXIT_CODE


def test_defaults() -> None:
    """Only --experiment is required; the monitoring subset is the default."""
    args = _parse_args(["--experiment", "Undulator"])
    assert args.experiment == "Undulator"
    assert args.all_variables is False
    assert args.include_disabled is False
    assert args.derived_channels is None
    assert args.show_missing is False
    assert args.set_timeout == pytest.approx(_SET_REPLY_CEILING_S)
    assert args.plain_set_timeout == pytest.approx(_PLAIN_SET_REPLY_CEILING_S)


def test_flags() -> None:
    """The boolean flags flip their defaults."""
    args = _parse_args(
        ["--experiment", "X", "--all-variables", "--include-disabled", "--show-missing"]
    )
    assert args.all_variables is True
    assert args.include_disabled is True
    assert args.show_missing is True


def test_derived_channels_path_flag() -> None:
    """A derived-channel overlay path is parsed for startup loading."""
    args = _parse_args(["--experiment", "X", "--derived-channels", "derived.yaml"])
    assert args.derived_channels == Path("derived.yaml")


def test_set_timeout_flag() -> None:
    """``--set-timeout`` overrides the exe-reply ceiling per host (#906)."""
    args = _parse_args(["--experiment", "X", "--set-timeout", "900"])
    assert args.set_timeout == pytest.approx(
        900.0
    )  # not the default — a dropped flag would show
    for bad in ("0", "-5", "soon"):
        with pytest.raises(SystemExit):
            _parse_args(["--experiment", "X", "--set-timeout", bad])


def test_experiment_required() -> None:
    """--experiment is mandatory."""
    with pytest.raises(SystemExit):
        _parse_args([])


@pytest.mark.parametrize(
    "code",
    [RESTART_EXIT_CODE, WATCHDOG_EXIT_CODE],
    ids=["restart-request", "delivery-stall"],
)
def test_main_exits_with_the_run_status(monkeypatch, code: int) -> None:
    """main() exits with the status run() reports: a restart request or a stall."""
    from geecs_ca_gateway import __main__ as entry

    async def fake_run(experiment: str, **kwargs: object) -> int:
        return code

    monkeypatch.setattr(entry, "_run", fake_run)
    # --show-missing: without it main() installs a process-global log filter
    # that would swallow the warning test_transport asserts later in the run.
    with pytest.raises(SystemExit) as exc_info:
        entry.main(["--experiment", "X", "--show-missing"])
    assert exc_info.value.code == code


def test_the_two_exit_statuses_differ() -> None:
    """The unit treats 86 as a clean relaunch; a stall must exit as a failure."""
    assert RESTART_EXIT_CODE == 86
    assert WATCHDOG_EXIT_CODE not in (0, RESTART_EXIT_CODE)


def test_main_returns_normally_without_restart(monkeypatch) -> None:
    """A normal shutdown does not raise SystemExit."""
    from geecs_ca_gateway import __main__ as entry

    seen: dict[str, object] = {}

    async def fake_run(experiment: str, **kwargs: object) -> None:
        seen.update(kwargs)

    monkeypatch.setattr(entry, "_run", fake_run)
    entry.main(
        [
            "--experiment",
            "X",
            "--derived-channels",
            "derived.yaml",
            "--show-missing",
            "--set-timeout",
            "900",
            "--plain-set-timeout",
            "30",
        ]
    )  # no exception
    assert seen["derived_channels_path"] == Path("derived.yaml")
    assert seen["set_timeout_s"] == pytest.approx(900.0)  # not the default
    assert seen["plain_set_timeout_s"] == pytest.approx(30.0)


async def test_run_loads_default_derived_channels_from_configs_repo(
    monkeypatch, tmp_path
) -> None:
    """Without an explicit path, _run loads the configs-repo convention file."""
    from geecs_ca_gateway import __main__ as entry

    repo = tmp_path / "GEECS-Plugins-Configs"
    path = (
        repo
        / "scanner_configs"
        / "experiments"
        / "Undulator"
        / "gateway"
        / "derived_channels.yaml"
    )
    path.parent.mkdir(parents=True)
    path.write_text(
        """
schema_version: 1
derived_channels:
  - device: U_ChamberVac
    variable: Pressure
    expression: "v"
    inputs:
      - symbol: v
        device: U_DaqPad1
        variable: "Analog Input 10"
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEECS_SCANNER_CONFIG_DIR", raising=False)
    monkeypatch.setenv("GEECS_PLUGINS_CONFIGS", str(repo))
    monkeypatch.setattr(
        entry.GatewayConfig,
        "from_geecs_experiment",
        classmethod(lambda cls, *args, **kwargs: GatewayConfig()),
    )
    seen: dict[str, GatewayConfig] = {}

    class FakeGateway:
        def __init__(self, config: GatewayConfig, **kwargs: object) -> None:
            seen["config"] = config
            seen["init_kwargs"] = kwargs
            self.pvdb = {}

        async def run(self) -> int | None:
            return None

    monkeypatch.setattr(entry, "GeecsCaGateway", FakeGateway)

    exit_code = await entry._run(
        "Undulator",
        subscribed_only=True,
        enabled_only=True,
        include_settable=True,
    )

    assert exit_code is None
    assert seen["config"].derived_channels[0].device == "U_ChamberVac"
    # The production endpoint-resolver wiring (#611) — without this pin,
    # dropping the kwarg from _run would silently disable re-resolve in
    # production while every gateway-level test injects its own resolver.
    assert seen["init_kwargs"]["endpoint_resolver"] is entry._db_endpoint_resolver
    # The CLI's exe-reply ceiling reaches the gateway (default when unset).
    assert seen["init_kwargs"]["set_timeout_s"] == pytest.approx(_SET_REPLY_CEILING_S)
    assert seen["init_kwargs"]["plain_set_timeout_s"] == pytest.approx(
        _PLAIN_SET_REPLY_CEILING_S
    )
    # The production process arms the hard exit after a delivery stall; the
    # gateway's default (None) leaves it unarmed for tests and the demo.
    assert seen["init_kwargs"]["hard_exit_grace_s"] == pytest.approx(SHUTDOWN_GRACE_S)
