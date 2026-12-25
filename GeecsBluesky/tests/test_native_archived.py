"""NativeArchived — the measurements the archiver keeps of a native device reach every row, softly, on mocks."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

pytest.importorskip("aioca")

from epicscorelibs.ca import dbr
from bluesky import RunEngine
from ophyd_async.core import set_mock_value

from geecs_schemas import NativeDevices, PanelDevices

from geecs_bluesky.devices.background import BackgroundSnapshot
from geecs_bluesky.devices.native_archived import NativeArchived, number_signal_r
from geecs_bluesky.namespace import GeecsNamespace
from tests.ca_mock_helpers import connect_mock
from tests.test_namespace import ROSTER

SUPPLY = {"kind": "setpoint_device", "template": "easydriver", "settables": {"current": {}}}  # fmt: skip
MOTOR = {"kind": "epics_motor", "axes": ["m1"]}


def _namespace(registry=None, panels=None) -> GeecsNamespace:
    return GeecsNamespace(
        ROSTER,
        file_plugin_hosts=None,
        native_devices=NativeDevices.model_validate({"devices": registry or {}}),
        panel_devices=None
        if panels is None
        else PanelDevices.model_validate({"devices": panels}),
    )


def _columns(ns: GeecsNamespace) -> dict[str, str]:
    """Every further column → its header."""
    return {k: v for d in ns._archived for k, v in d._column_headers.items()}


@pytest.fixture
def RE() -> RunEngine:
    return RunEngine()


def test_a_scan_reads_what_the_archiver_keeps_and_the_noun_does_not() -> None:
    ns = _namespace({"U_VS1H": SUPPLY, "U_Stage": MOTOR}, {"U_Jet": {"family": "easydriver"}})  # fmt: skip
    # the supply's current is the noun's own column, the stage's readback too
    assert _columns(ns) == {
        "u_vs1h-voltage": "U_VS1H voltage",
        "u_jet-current": "U_Jet current",
        "u_jet-voltage": "U_Jet voltage",
    }
    signals = [s for d in ns._archived for s in d.signals]
    assert all(any(s is t for t in ns.telemetry()) for s in signals)
    assert signals[0].source.endswith("testexp:u_vs1h:voltage")
    # a panel device is recorded, never bound: no plan takes it by name
    assert "U_Jet" not in ns


def test_without_the_panel_data_a_scan_records_the_registrys_columns_alone() -> None:
    assert _columns(_namespace({"U_VS1H": SUPPLY})) == {}


def test_no_column_is_ever_named_twice(caplog) -> None:
    """A twin differing in case alone would fail every run with a key read twice."""
    with caplog.at_level(logging.WARNING, logger="geecs_bluesky.namespace"):
        ns = _namespace({"U_VS1H": SUPPLY}, {"u_vs1h": {"family": "easydriver"}})
    assert _columns(ns) == {"u_vs1h-voltage": "U_VS1H voltage"}
    assert "u_vs1h: the same name as U_VS1H" in caplog.text


def test_a_witnesss_count_stays_the_strict_shots_alone() -> None:
    ns = _namespace({"U_Wit": {"kind": "witness"}}, {})
    assert _columns(ns) == {}
    assert not [s for s in ns.telemetry() if "u_wit" in getattr(s, "name", "")]


def test_a_panel_device_that_does_not_resolve_is_named_in_the_journal(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="geecs_bluesky.namespace"):
        ns = _namespace(panels={"U_Loop": {"family": "loop_contract"}})
    assert _columns(ns) == {} and "U_Loop: a loop_contract device names no axes" in caplog.text  # fmt: skip


def test_a_device_the_db_owns_is_the_dbs() -> None:
    assert _columns(_namespace(panels={"UC_TestCam": {"family": "easydriver"}})) == {}


def test_a_supply_in_the_run_still_has_its_other_measurements_in_the_row(RE) -> None:
    ns = _namespace({"U_VS1H": SUPPLY}, {})
    supply = ns["U_VS1H"]
    connect_mock(RE, supply, *ns._archived)
    voltage = ns._archived[0].signals[0]
    set_mock_value(voltage, 1.25)
    snapshot = BackgroundSnapshot([supply, voltage], mock=True)

    async def read():
        await snapshot.probe(own=[supply])
        return await snapshot.read()

    row = asyncio.run_coroutine_threadsafe(read(), RE._loop).result(5)
    assert {k: v["value"] for k, v in row.items()} == {"u_vs1h-voltage": 1.25}
    assert snapshot._column_headers == {"u_vs1h-voltage": "U_VS1H voltage"}


def _connected(monkeypatch, native_type):
    """The signal's backend after a connect to a scalar PV of *native_type*."""
    signal = number_signal_r("testexp:u_filters:pos")
    backend = signal._connector.backend

    async def initial(pv, timeout):
        backend.initial_values[pv] = SimpleNamespace(
            datatype=native_type, element_count=1, enums=["a", "b"]
        )

    monkeypatch.setattr(backend, "_store_initial_value", initial)
    asyncio.run(backend.connect(1.0))
    return backend


@pytest.mark.parametrize("native_type", [dbr.DBR_LONG, dbr.DBR_SHORT, dbr.DBR_DOUBLE])
def test_an_integer_record_reads_as_a_number(monkeypatch, native_type) -> None:
    """A filter's position is an integer record: ``epics_signal_r(float)`` refuses it."""
    backend = _connected(monkeypatch, native_type)
    assert backend.converter.datatype is float
    assert backend.converter.read_dbr == dbr.DBR_DOUBLE


@pytest.mark.parametrize("native_type", [dbr.DBR_STRING, dbr.DBR_ENUM])
def test_a_record_that_is_no_number_is_refused(monkeypatch, native_type) -> None:
    with pytest.raises(TypeError, match="not a numeric"):
        _connected(monkeypatch, native_type)


def test_a_record_named_like_a_device_method_binds() -> None:
    device = NativeArchived("U_Odd", "x:u_odd:", ["name", "connect", "x:Value_RBV"])
    assert list(device._column_headers.values()) == ["U_Odd name", "U_Odd connect", "U_Odd x:Value_RBV"]  # fmt: skip
    assert device.signals[2].name == "u_odd-x_value_rbv"
