"""NativeSensor — a read-only device's readbacks as row columns (the registry's ``sensor``), on mocks.

Pinned here: a ``sensor`` entry binds a noun with no settable child whose
readbacks are found like a setpoint device's (``Device.record``); a row
reads them as ``<device>-<record>`` columns whose s-file header is
``Device record``; the device is a telemetry candidate with the
``.scalars`` view; it is judged down by a readback at INVALID or an IOC
that does not answer; and one owner per device holds.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("aioca")

import bluesky.plans as bp
from bluesky import RunEngine
from ophyd_async.core import set_mock_value

from geecs_schemas import NativeDevices

from geecs_bluesky.devices import native_setpoint
from geecs_bluesky.devices.native_setpoint import (
    NativeSensor,
    NativeSetpointDevice,
    native_setpoint_devices,
)
from geecs_bluesky.exceptions import GeecsConfigurationError, GeecsDeviceDownError
from geecs_bluesky.namespace import GeecsNamespace
from geecs_bluesky.plans.registry import liveness_gate
from geecs_bluesky.preprocessors import scalar_headers
from tests.ca_mock_helpers import DocCollector, connect_mock
from tests.test_namespace import ROSTER

PROBE = {"kind": "sensor", "template": "ls455", "readbacks": ["rawfield", "field"]}


def _namespace(**devices) -> GeecsNamespace:
    registry = NativeDevices.model_validate({"devices": devices})
    return GeecsNamespace(ROSTER, file_plugin_hosts=None, native_devices=registry)


def _run(RE: RunEngine, make_awaitable):
    async def call():
        return await make_awaitable()

    return asyncio.run_coroutine_threadsafe(call(), RE._loop).result(timeout=10.0)


@pytest.fixture
def RE() -> RunEngine:
    return RunEngine()


def _probe(RE: RunEngine) -> NativeSensor:
    """A connected mock Lake Shore 455: the field at 0.83 T both ways, nothing in alarm."""
    probe = _namespace(U_BCaveHallProbe=PROBE)["U_BCaveHallProbe"]
    connect_mock(RE, probe)
    for signal in (probe.rawfield, probe.field):
        set_mock_value(signal, 0.83)
    for severity in probe.readback_severities.values():
        set_mock_value(severity, "NO_ALARM")
    return probe


# ------------------------------------------------------------- the namespace
def test_a_sensor_binds_its_readbacks_and_nothing_settable() -> None:
    ns = _namespace(U_BCaveHallProbe=PROBE)
    probe = ns["U_BCaveHallProbe"]
    assert isinstance(probe, NativeSensor) and probe.settables == ()
    assert probe._geecs_device_name == "U_BCaveHallProbe"
    assert probe.rawfield.source.endswith("testexp:u_bcavehallprobe:rawfield")
    assert probe.field.source.endswith("testexp:u_bcavehallprobe:field")
    # a row's scalars: a telemetry candidate, and one of the setpoint devices the run gate judges
    assert probe in ns.telemetry()
    assert native_setpoint_devices([probe.scalars]) == [probe]
    assert isinstance(probe, NativeSetpointDevice)


def test_a_sensor_the_db_owns_refuses_to_open() -> None:
    with pytest.raises(GeecsConfigurationError, match="one owner"):
        _namespace(UC_TestCam=PROBE)


def test_the_namespace_logs_a_sensor_apart_from_the_supplies(caplog) -> None:
    import logging

    with caplog.at_level(logging.INFO, logger="geecs_bluesky.namespace"):
        _namespace(U_BCaveHallProbe=PROBE)
    assert "0 setpoint device(s): none; 1 sensor(s): U_BCaveHallProbe (rawfield, field)" in caplog.text  # fmt: skip


# ------------------------------------------------------------------ the row
def test_a_row_reads_each_readback_as_a_device_record_column(RE: RunEngine) -> None:
    probe = _probe(RE)
    set_mock_value(probe.rawfield, 0.8312)
    whole = _run(RE, probe.read)
    assert set(whole) == {"u_bcavehallprobe-rawfield", "u_bcavehallprobe-field"}
    assert whole["u_bcavehallprobe-rawfield"]["value"] == 0.8312
    assert _run(RE, probe.scalars.read) == whole
    assert probe._column_headers == {
        "u_bcavehallprobe-rawfield": "U_BCaveHallProbe rawfield",
        "u_bcavehallprobe-field": "U_BCaveHallProbe field",
    }


def test_a_count_records_the_field_per_row_under_its_s_file_header(RE: RunEngine) -> None:  # fmt: skip
    probe = _probe(RE)
    collector = DocCollector()
    RE(scalar_headers(bp.count([probe], num=3)), collector)
    (start,) = collector.docs["start"]
    assert start["geecs_scalar_headers"]["u_bcavehallprobe-rawfield"] == "U_BCaveHallProbe rawfield"  # fmt: skip
    rows = collector.primary_events()
    assert [e["data"]["u_bcavehallprobe-rawfield"] for e in rows] == [0.83] * 3


# --------------------------------------------------------------- liveness
def test_the_run_gate_passes_a_live_sensor(RE: RunEngine) -> None:
    probe = _probe(RE)
    RE(liveness_gate(object(), [probe]))
    RE(liveness_gate(object(), [probe.scalars]))


def test_the_run_gate_refuses_a_sensor_with_an_invalid_readback(RE: RunEngine) -> None:
    """A unit other than the IOC's, or a lost line, reads the field INVALID: the device is down."""
    probe = _probe(RE)
    set_mock_value(probe.readback_severities[0], "INVALID")
    with pytest.raises(GeecsDeviceDownError, match="U_BCaveHallProbe DISCONNECTED"):
        RE(liveness_gate(object(), [probe.scalars]))


def test_the_run_gate_refuses_a_sensor_whose_ioc_never_answers(RE, monkeypatch) -> None:
    monkeypatch.setattr(native_setpoint, "LIVENESS_TIMEOUT_S", 0.5)
    probe = NativeSensor(
        "U_BCaveHallProbe",
        "geecs_test_no_such_ioc:",
        ["rawfield"],
        name="u_bcavehallprobe",
    )
    with pytest.raises(GeecsDeviceDownError, match="U_BCaveHallProbe DISCONNECTED"):
        RE(liveness_gate(object(), [probe]))
