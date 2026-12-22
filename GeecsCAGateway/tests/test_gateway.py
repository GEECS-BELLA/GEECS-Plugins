"""Offline gateway tests against the in-process FakeGeecsServer.

These verify the two data paths without any CA client or lab network:

* stream → readback channel value
* setpoint channel write → GEECS device (caput semantics)
"""

from __future__ import annotations

import asyncio
import errno
import logging
import math
import socket
from typing import Any

import pytest
from caproto import AlarmSeverity, AlarmStatus
from caproto._data import CannotExceedLimits
from geecs_core.testing.fake_device_server import FakeGeecsDevice, FakeGeecsServer
from geecs_core.testing.hand_fed_udp import hand_fed_udp_client, wait_for_command

from geecs_core.db.alarms import AlarmLimits
from geecs_core.pv_naming import (
    GATEWAY_ARCHIVED_STATUS,
    device_status_pv,
    gateway_status_pv,
)
from geecs_ca_gateway.channels import _to_text
from geecs_ca_gateway.config import DeviceSpec, GatewayConfig, VariableSpec
from geecs_core.exceptions import GeecsCommandFailedError
from geecs_ca_gateway.gateway import (
    RESTART_EXIT_CODE,
    GeecsCaGateway,
    _extract_timestamp,
)

pytestmark = pytest.mark.fake_server

DEVICE = "U_ESP_JetXYZ"
DEVICE_PV = "u_esp_jetxyz"  # pv_name(DEVICE) — PVs are lowercase
LABVIEW_OFFSET = 2_082_844_800  # LabVIEW epoch (1904) → Unix epoch (1970)


def test_extract_timestamp_converts_labview_to_unix() -> None:
    """`systimestamp` (LabVIEW epoch) converts to a Unix-epoch timestamp."""
    unix = _extract_timestamp(
        {"systimestamp": LABVIEW_OFFSET + 1000.5}, ["systimestamp"]
    )
    assert unix == pytest.approx(1000.5)


def test_extract_timestamp_ladder_prefers_first_present() -> None:
    """The ladder tries variables in order; missing rungs fall through."""
    frame = {
        "acq_timestamp": LABVIEW_OFFSET + 5.0,
        "systimestamp": LABVIEW_OFFSET + 9.0,
    }
    ladder = ["acq_timestamp", "systimestamp"]
    assert _extract_timestamp(frame, ladder) == pytest.approx(5.0)
    assert _extract_timestamp(
        {"systimestamp": LABVIEW_OFFSET + 9.0}, ladder
    ) == pytest.approx(9.0)


def test_extract_timestamp_none_when_absent_or_implausible() -> None:
    """No timestamp var, or a nonsense (pre-1970) value, yields None."""
    assert _extract_timestamp({"Position": 1.0}, ["systimestamp"]) is None
    assert _extract_timestamp({"systimestamp": 100.0}, ["systimestamp"]) is None


def _free_port() -> int:
    """Grab a currently-free localhost TCP port."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


async def _wait_until(predicate, timeout: float = 6.0, interval: float = 0.05) -> bool:
    """Poll ``predicate`` until true or ``timeout`` elapses."""
    waited = 0.0
    while waited < timeout:
        if predicate():
            return True
        await asyncio.sleep(interval)
        waited += interval
    return predicate()


async def _start_on_port(device: FakeGeecsDevice, port: int) -> FakeGeecsServer:
    """Start a fake server on a specific port, retrying while it frees up."""
    last: OSError | None = None
    for _ in range(15):
        srv = FakeGeecsServer(device, port=port)
        try:
            await srv.start()
            return srv
        except OSError as exc:  # port not yet released after prior close
            last = exc
            await asyncio.sleep(0.1)
    raise last  # type: ignore[misc]


def _config(host: str, port: int) -> GatewayConfig:
    return GatewayConfig(
        devices=[
            DeviceSpec(
                name=DEVICE,
                host=host,
                port=port,
                variables=[
                    VariableSpec(
                        geecs_var="Position",
                        dtype="float",
                        settable=True,
                        egu="mm",
                        converges=True,
                    ),
                    VariableSpec(geecs_var="save", dtype="string", settable=True),
                    VariableSpec(geecs_var="acq_timestamp", dtype="float"),
                ],
            )
        ]
    )


def _alarm_config() -> GatewayConfig:
    """Return a network-free config with scalar alarm limits."""
    return GatewayConfig(
        devices=[
            DeviceSpec(
                name=DEVICE,
                host="127.0.0.1",
                port=1,
                variables=[
                    VariableSpec(
                        geecs_var="Position",
                        dtype="float",
                        alarm_limits=AlarmLimits(high=5.0, hihi=10.0),
                    )
                ],
            )
        ]
    )


def test_experiment_prefix_and_manifest() -> None:
    """Experiment prefix flows into PV names; the manifest maps PV → GEECS var."""
    cfg = GatewayConfig(
        devices=[
            DeviceSpec(
                name="U_S1H",
                host="h",
                port=1,
                experiment="Undulator",
                variables=[VariableSpec(geecs_var="Current", settable=True)],
            )
        ]
    )
    gw = GeecsCaGateway(cfg)
    assert "undulator:u_s1h:current" in gw.pvdb
    assert "undulator:u_s1h:current:SP" in gw.pvdb
    assert gw.manifest["undulator:u_s1h:current"] == ("U_S1H", "Current", "readback")
    assert gw.manifest["undulator:u_s1h:current:SP"] == ("U_S1H", "Current", "setpoint")


def test_description_served_as_desc_field() -> None:
    """A variable description becomes a served '<pv>.DESC' string channel."""
    cfg = GatewayConfig(
        devices=[
            DeviceSpec(
                name="U_S1H",
                host="h",
                port=1,
                experiment="Undulator",
                variables=[
                    VariableSpec(
                        geecs_var="Current",
                        description="S1H steering magnet current",
                    ),
                    VariableSpec(geecs_var="Voltage"),  # no description
                ],
            )
        ]
    )
    gw = GeecsCaGateway(cfg)
    desc_pv = "undulator:u_s1h:current.DESC"
    assert desc_pv in gw.pvdb
    assert gw.pvdb[desc_pv].value == "S1H steering magnet current"
    # A variable with no description gets no .DESC entry.
    assert "undulator:u_s1h:voltage.DESC" not in gw.pvdb


def test_pv_name_collision_raises() -> None:
    """Two GEECS variables mapping to one PV is a hard error, not silent clobber."""
    cfg = GatewayConfig(
        devices=[
            DeviceSpec(
                name="U_DG645",
                host="h",
                port=1,
                # "Trigger.Source" and "Trigger Source" both normalize identically.
                variables=[
                    VariableSpec(geecs_var="Trigger.Source"),
                    VariableSpec(geecs_var="Trigger Source"),
                ],
            )
        ]
    )
    with pytest.raises(ValueError, match="collision"):
        GeecsCaGateway(cfg)


async def test_pvdb_contains_readback_and_setpoint() -> None:
    """Settable variable yields both a readback and a ``:SP`` setpoint PV."""
    gw = GeecsCaGateway(_config("127.0.0.1", 1))
    assert f"{DEVICE_PV}:position" in gw.pvdb
    assert f"{DEVICE_PV}:position:SP" in gw.pvdb
    # non-settable variable has no setpoint
    assert f"{DEVICE_PV}:acq_timestamp" in gw.pvdb
    assert f"{DEVICE_PV}:acq_timestamp:SP" not in gw.pvdb


async def test_stream_updates_readback() -> None:
    """The 5 Hz subscription stream drives the readback channel value."""
    device = FakeGeecsDevice(
        DEVICE, variables={"Position": 7.5, "acq_timestamp": 1000.0}
    )
    async with FakeGeecsServer(device) as srv:
        gw = GeecsCaGateway(_config(srv.host, srv.port))
        await gw.connect()
        await gw.subscribe()
        try:
            await asyncio.sleep(0.4)  # a couple of 5 Hz frames
            assert gw.pvdb[f"{DEVICE_PV}:position"].value == pytest.approx(7.5)
        finally:
            await gw.close()


async def test_reconnect_and_validity() -> None:
    """On drop: readback goes INVALID; on reconnect: recovers and updates."""
    port = _free_port()
    device = FakeGeecsDevice(
        DEVICE, variables={"Position": 7.5, "acq_timestamp": 1000.0}
    )
    srv = await _start_on_port(device, port)
    gw = GeecsCaGateway(
        _config("127.0.0.1", port), reconnect_min_s=0.2, reconnect_max_s=0.4
    )
    await gw.connect()
    await gw.subscribe()
    rb = gw.pvdb[f"{DEVICE_PV}:position"]
    try:
        # live: value flows and severity is clear
        assert await _wait_until(lambda: rb.value == pytest.approx(7.5))
        assert int(rb.severity) == int(AlarmSeverity.NO_ALARM)

        # drop: the device goes away -> readback marked INVALID
        await srv.stop()
        assert await _wait_until(
            lambda: int(rb.severity) == int(AlarmSeverity.INVALID_ALARM)
        )

        # restore on the same port with a new value -> auto-recovers
        device2 = FakeGeecsDevice(
            DEVICE, variables={"Position": 9.0, "acq_timestamp": 1001.0}
        )
        srv2 = await _start_on_port(device2, port)
        try:
            assert await _wait_until(
                lambda: int(rb.severity) == int(AlarmSeverity.NO_ALARM)
                and rb.value == pytest.approx(9.0)
            )
        finally:
            await srv2.stop()
    finally:
        await gw.close()


async def test_subscription_socket_has_keepalive() -> None:
    """The live subscription socket carries SO_KEEPALIVE (PV_CONTRACT §5:
    the half-open blind spot is closed by TCP keepalive — issue #611)."""
    device = FakeGeecsDevice(
        DEVICE, variables={"Position": 7.5, "acq_timestamp": 1000.0}
    )
    async with FakeGeecsServer(device) as srv:
        gw = GeecsCaGateway(_config(srv.host, srv.port))
        await gw.connect()
        await gw.subscribe()
        try:
            assert await _wait_until(lambda: DEVICE in gw._subs)
            sock = gw._subs[DEVICE]._writer.get_extra_info("socket")
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        finally:
            await gw.close()


async def test_endpoint_re_resolve_heals_moved_device() -> None:
    """A device that re-registers on a new port heals once backoff hits its
    ceiling and the resolver reports the move — no gateway restart (#611)."""
    port_a, port_b = _free_port(), _free_port()
    endpoint = {"port": port_a}

    def resolver(name: str) -> tuple[str, int]:
        assert name == DEVICE
        return "127.0.0.1", endpoint["port"]

    device = FakeGeecsDevice(
        DEVICE, variables={"Position": 7.5, "acq_timestamp": 1000.0}
    )
    srv = await _start_on_port(device, port_a)
    gw = GeecsCaGateway(
        _config("127.0.0.1", port_a),
        reconnect_min_s=0.1,
        reconnect_max_s=0.2,
        endpoint_resolver=resolver,
    )
    await gw.connect()
    await gw.subscribe()
    rb = gw.pvdb[f"{DEVICE_PV}:position"]
    try:
        assert await _wait_until(lambda: rb.value == pytest.approx(7.5))

        # The device moves: old endpoint dies, new one appears on port B.
        await srv.stop()
        device2 = FakeGeecsDevice(
            DEVICE, variables={"Position": 9.0, "acq_timestamp": 1001.0}
        )
        srv2 = await _start_on_port(device2, port_b)
        endpoint["port"] = port_b
        try:
            # Generous timeout: a first resolve can race the move (returning
            # the old port) and the next one waits out the holdoff cycles.
            assert await _wait_until(
                lambda: int(rb.severity) == int(AlarmSeverity.NO_ALARM)
                and rb.value == pytest.approx(9.0),
                timeout=12.0,
            )
            # The UDP set client followed the move too.
            assert await _wait_until(lambda: gw._udp[DEVICE]._port == port_b)
        finally:
            await srv2.stop()
    finally:
        await gw.close()


async def test_endpoint_resolver_failure_keeps_old_endpoint() -> None:
    """A raising resolver (DB down) degrades to the pre-resolve behavior:
    the supervisor keeps retrying the last known endpoint and still
    recovers when the device returns there."""
    port = _free_port()

    def resolver(name: str) -> tuple[str, int]:
        raise RuntimeError("DB unreachable")

    device = FakeGeecsDevice(
        DEVICE, variables={"Position": 7.5, "acq_timestamp": 1000.0}
    )
    srv = await _start_on_port(device, port)
    gw = GeecsCaGateway(
        _config("127.0.0.1", port),
        reconnect_min_s=0.1,
        reconnect_max_s=0.2,
        endpoint_resolver=resolver,
    )
    await gw.connect()
    await gw.subscribe()
    rb = gw.pvdb[f"{DEVICE_PV}:position"]
    try:
        assert await _wait_until(lambda: rb.value == pytest.approx(7.5))
        await srv.stop()
        assert await _wait_until(
            lambda: int(rb.severity) == int(AlarmSeverity.INVALID_ALARM)
        )
        # Long enough for several ceiling-rate retries, each with a failing
        # resolve — none of which may crash the supervisor or move the dial.
        device2 = FakeGeecsDevice(
            DEVICE, variables={"Position": 9.0, "acq_timestamp": 1001.0}
        )
        srv2 = await _start_on_port(device2, port)
        try:
            assert await _wait_until(
                lambda: int(rb.severity) == int(AlarmSeverity.NO_ALARM)
                and rb.value == pytest.approx(9.0)
            )
        finally:
            await srv2.stop()
    finally:
        await gw.close()


async def test_value_alarm_limits_set_live_readback_severity() -> None:
    """Curated scalar limits set MINOR/MAJOR severity on live values."""
    cfg = _alarm_config()
    gw = GeecsCaGateway(cfg)
    rb = gw.pvdb[f"{DEVICE_PV}:position"]
    callback = gw._make_callback(cfg.devices[0])

    await callback({"Position": 7.0})
    assert rb.value == pytest.approx(7.0)
    assert int(rb.severity) == int(AlarmSeverity.MINOR_ALARM)
    assert int(rb.status) == int(AlarmStatus.HIGH)

    await callback({"Position": 11.0})
    assert rb.value == pytest.approx(11.0)
    assert int(rb.severity) == int(AlarmSeverity.MAJOR_ALARM)
    assert int(rb.status) == int(AlarmStatus.HIHI)

    await callback({"Position": 4.0})
    assert rb.value == pytest.approx(4.0)
    assert int(rb.severity) == int(AlarmSeverity.NO_ALARM)
    assert int(rb.status) == int(AlarmStatus.NO_ALARM)


async def test_high_only_alarm_row_does_not_trigger_native_low_alarm() -> None:
    """A partial curated row must not activate caproto's native limit evaluator."""
    cfg = GatewayConfig(
        devices=[
            DeviceSpec(
                name=DEVICE,
                host="127.0.0.1",
                port=1,
                variables=[
                    VariableSpec(
                        geecs_var="Position",
                        dtype="float",
                        alarm_limits=AlarmLimits(high=5.0),
                    )
                ],
            )
        ]
    )
    gw = GeecsCaGateway(cfg)
    rb = gw.pvdb[f"{DEVICE_PV}:position"]
    callback = gw._make_callback(cfg.devices[0])

    await callback({"Position": -1.0})

    assert rb.value == pytest.approx(-1.0)
    assert int(rb.severity) == int(AlarmSeverity.NO_ALARM)
    assert int(rb.status) == int(AlarmStatus.NO_ALARM)


async def test_alarm_hysteresis_holds_hihi_before_stepping_down() -> None:
    """HIHI does not chatter to HIGH until value exits the hysteresis band."""
    cfg = GatewayConfig(
        devices=[
            DeviceSpec(
                name=DEVICE,
                host="127.0.0.1",
                port=1,
                variables=[
                    VariableSpec(
                        geecs_var="Position",
                        dtype="float",
                        alarm_limits=AlarmLimits(high=4.0, hihi=5.0, hysteresis=0.1),
                    )
                ],
            )
        ]
    )
    gw = GeecsCaGateway(cfg)
    rb = gw.pvdb[f"{DEVICE_PV}:position"]
    callback = gw._make_callback(cfg.devices[0])

    await callback({"Position": 5.1})
    assert int(rb.status) == int(AlarmStatus.HIHI)

    await callback({"Position": 4.95})
    assert int(rb.status) == int(AlarmStatus.HIHI)
    assert int(rb.severity) == int(AlarmSeverity.MAJOR_ALARM)

    await callback({"Position": 4.89})
    assert int(rb.status) == int(AlarmStatus.HIGH)
    assert int(rb.severity) == int(AlarmSeverity.MINOR_ALARM)


async def test_invalid_liveness_overrides_value_alarm_until_live_frame() -> None:
    """A disconnect still reports INVALID/COMM; the next live value recomputes."""
    cfg = _alarm_config()
    gw = GeecsCaGateway(cfg)
    rb = gw.pvdb[f"{DEVICE_PV}:position"]
    callback = gw._make_callback(cfg.devices[0])

    await callback({"Position": 7.0})
    assert int(rb.severity) == int(AlarmSeverity.MINOR_ALARM)

    await gw._mark_device_invalid(DEVICE)
    assert int(rb.severity) == int(AlarmSeverity.INVALID_ALARM)
    assert int(rb.status) == int(AlarmStatus.COMM)

    gw._last_written[DEVICE] = {}
    await callback({"Position": 4.0})
    assert int(rb.severity) == int(AlarmSeverity.NO_ALARM)
    assert int(rb.status) == int(AlarmStatus.NO_ALARM)


async def test_timestamp_vars_exposed_as_pvs_with_raw_value() -> None:
    """systimestamp/acq_timestamp become float PVs carrying the raw LabVIEW value."""
    labview = LABVIEW_OFFSET + 1000.0
    device = FakeGeecsDevice(
        DEVICE, variables={"Position": 1.0, "systimestamp": labview}
    )
    async with FakeGeecsServer(device) as srv:
        cfg = GatewayConfig(
            devices=[
                DeviceSpec(
                    name=DEVICE,
                    host=srv.host,
                    port=srv.port,
                    variables=[VariableSpec(geecs_var="Position", dtype="float")],
                )
            ]
        )
        gw = GeecsCaGateway(cfg)
        # both intrinsic timestamp vars get PVs (acq even if this device won't push it)
        assert f"{DEVICE_PV}:systimestamp" in gw.pvdb
        assert f"{DEVICE_PV}:acq_timestamp" in gw.pvdb
        await gw.connect()
        await gw.subscribe()
        try:
            rb = gw.pvdb[f"{DEVICE_PV}:systimestamp"]
            # RAW LabVIEW value, not unix-converted
            assert await _wait_until(lambda: rb.value == pytest.approx(labview))
        finally:
            await gw.close()


async def test_pv_timestamp_from_systimestamp() -> None:
    """A `systimestamp` frame stamps the readback PV with the converted time."""
    labview_val = LABVIEW_OFFSET + 1782949690.5
    device = FakeGeecsDevice(
        DEVICE, variables={"Position": 3.3, "systimestamp": labview_val}
    )
    async with FakeGeecsServer(device) as srv:
        cfg = GatewayConfig(
            devices=[
                DeviceSpec(
                    name=DEVICE,
                    host=srv.host,
                    port=srv.port,
                    variables=[VariableSpec(geecs_var="Position", dtype="float")],
                )
            ]
        )
        gw = GeecsCaGateway(cfg)
        await gw.connect()
        await gw.subscribe()
        rb = gw.pvdb[f"{DEVICE_PV}:position"]
        try:
            assert await _wait_until(lambda: rb.value == pytest.approx(3.3))
            assert rb.timestamp == pytest.approx(1782949690.5, abs=1e-3)
        finally:
            await gw.close()


def _enum_label(channel) -> str:
    """The current option label of an enum channel, as a str."""
    v = channel.value
    return v.decode() if isinstance(v, (bytes, bytearray)) else str(v)


async def test_enum_readback_and_setpoint() -> None:
    """Enum: GEECS string ↔ enum index in both directions, over the gateway."""
    device = FakeGeecsDevice(DEVICE, variables={"Enable_Output": "off"})
    async with FakeGeecsServer(device) as srv:
        cfg = GatewayConfig(
            devices=[
                DeviceSpec(
                    name=DEVICE,
                    host=srv.host,
                    port=srv.port,
                    variables=[
                        VariableSpec(
                            geecs_var="Enable_Output",
                            dtype="enum",
                            settable=True,
                            choices=["on", "off"],
                        )
                    ],
                )
            ]
        )
        gw = GeecsCaGateway(cfg)
        await gw.connect()
        await gw.subscribe()
        rb = gw.pvdb[f"{DEVICE_PV}:enable_output"]
        sp = gw.pvdb[f"{DEVICE_PV}:enable_output:SP"]
        try:
            # readback: GEECS "off" string -> enum label "off"
            assert await _wait_until(lambda: _enum_label(rb) == "off")
            # setpoint: CA put index 0 -> GEECS "on"
            await sp.write(0)
            assert device.get("Enable_Output") == "on"
            # readback follows back to "on"
            assert await _wait_until(lambda: _enum_label(rb) == "on")
        finally:
            await gw.close()


def _text(value: Any) -> str:
    """A char-array channel value as a str (the package's own decode helper)."""
    return _to_text(value)


def test_last_set_error_pv_exists_only_for_settable_devices() -> None:
    """Devices with a settable variable get a LAST_SET_ERROR PV; others don't."""
    gw = GeecsCaGateway(_config("127.0.0.1", 1))  # Position is settable
    assert f"{DEVICE_PV}:last_set_error" in gw.pvdb

    readonly_cfg = GatewayConfig(
        devices=[
            DeviceSpec(
                name=DEVICE,
                host="127.0.0.1",
                port=1,
                variables=[VariableSpec(geecs_var="Position", dtype="float")],
            )
        ]
    )
    assert f"{DEVICE_PV}:last_set_error" not in GeecsCaGateway(readonly_cfg).pvdb


async def test_out_of_range_set_fails_put_alarms_sp_and_records_error() -> None:
    """A GEECS-rejected set fails the put, alarms the :SP, records the message.

    Pins the live-verified out-of-bounds behavior (U_S1H ``Current``,
    2026-07-23): the device ACKs ``accepted`` but the exe reply is
    ``error,… value not in range …``. The gateway must surface that as a
    failed caput + ``WRITE``/``INVALID`` alarm on the ``:SP`` + the message
    on ``LAST_SET_ERROR`` — never as a silent success. A subsequent in-range
    set succeeds, clears the alarm, and leaves the error record sticky.
    """
    device = FakeGeecsDevice(
        DEVICE,
        variables={"Current": 0.0},
        limits={"Current": (-5.0, 5.0)},
    )
    async with FakeGeecsServer(device) as srv:
        cfg = GatewayConfig(
            devices=[
                DeviceSpec(
                    name=DEVICE,
                    host=srv.host,
                    port=srv.port,
                    variables=[
                        VariableSpec(geecs_var="Current", dtype="float", settable=True)
                    ],
                )
            ]
        )
        gw = GeecsCaGateway(cfg)
        await gw.connect()
        sp = gw.pvdb[f"{DEVICE_PV}:current:SP"]
        err = gw.pvdb[f"{DEVICE_PV}:last_set_error"]
        try:
            with pytest.raises(GeecsCommandFailedError, match="value not in range"):
                await sp.write(-100.0)
            assert device.get("Current") == pytest.approx(0.0)  # hardware untouched
            assert sp.value != pytest.approx(-100.0)  # not stored
            assert int(sp.alarm.severity) == int(AlarmSeverity.INVALID_ALARM)
            assert int(sp.alarm.status) == int(AlarmStatus.WRITE)
            assert "value not in range" in _text(err.value)

            await sp.write(2.5)
            assert device.get("Current") == pytest.approx(2.5)
            assert sp.value == pytest.approx(2.5)
            assert int(sp.alarm.severity) == int(AlarmSeverity.NO_ALARM)
            assert int(sp.alarm.status) == int(AlarmStatus.NO_ALARM)
            # Sticky forensic record — the alarm carries the cleared state.
            assert "value not in range" in _text(err.value)
        finally:
            await gw.close()


async def test_ctrl_limit_gate_layers_with_device_side_rejection() -> None:
    """DB ctrl limits gate at CA; device-side rejection still alarms behind it.

    Layered enforcement end-to-end: a put outside the DB span fails with
    ``CannotExceedLimits`` before any UDP traffic (no alarm, no
    ``LAST_SET_ERROR`` — a client error, §2/§7); a put *inside* the DB span
    but outside the device's own (tighter) limits reaches the device, is
    rejected in the exe reply, and drives the 0.15.0 machinery — put fails,
    ``WRITE``/``INVALID`` alarm, message recorded.
    """
    device = FakeGeecsDevice(
        DEVICE,
        variables={"Current": 0.0},
        limits={"Current": (-3.0, 3.0)},  # device enforces tighter than DB
    )
    async with FakeGeecsServer(device) as srv:
        cfg = GatewayConfig(
            devices=[
                DeviceSpec(
                    name=DEVICE,
                    host=srv.host,
                    port=srv.port,
                    variables=[
                        VariableSpec(
                            geecs_var="Current",
                            dtype="float",
                            settable=True,
                            lo=-5.0,
                            hi=5.0,  # DB span, served as :SP ctrl limits
                        )
                    ],
                )
            ]
        )
        gw = GeecsCaGateway(cfg)
        await gw.connect()
        sp = gw.pvdb[f"{DEVICE_PV}:current:SP"]
        err = gw.pvdb[f"{DEVICE_PV}:last_set_error"]
        try:
            # Outside the DB span: rejected at the CA layer, pre-forward.
            with pytest.raises(CannotExceedLimits):
                await sp.write(100.0)
            assert device.get("Current") == pytest.approx(0.0)
            assert int(sp.alarm.severity) == int(AlarmSeverity.NO_ALARM)
            assert _text(err.value) == ""  # no device outcome to record

            # Inside the DB span, outside the device's: device-side path.
            with pytest.raises(GeecsCommandFailedError, match="value not in range"):
                await sp.write(4.0)
            assert device.get("Current") == pytest.approx(0.0)
            assert int(sp.alarm.severity) == int(AlarmSeverity.INVALID_ALARM)
            assert int(sp.alarm.status) == int(AlarmStatus.WRITE)
            assert "value not in range" in _text(err.value)
        finally:
            await gw.close()


async def test_deadband_suppresses_small_changes() -> None:
    """A float change within the deadband is not re-posted; a larger one is."""
    device = FakeGeecsDevice(DEVICE, variables={"Pos": 5.0})
    async with FakeGeecsServer(device) as srv:
        cfg = GatewayConfig(
            devices=[
                DeviceSpec(
                    name=DEVICE,
                    host=srv.host,
                    port=srv.port,
                    variables=[
                        VariableSpec(geecs_var="Pos", dtype="float", deadband=0.1)
                    ],
                )
            ]
        )
        gw = GeecsCaGateway(cfg)
        await gw.connect()
        await gw.subscribe()
        rb = gw.pvdb[f"{DEVICE_PV}:pos"]
        try:
            assert await _wait_until(lambda: rb.value == pytest.approx(5.0))
            # within deadband (0.05 <= 0.1): suppressed, value stays 5.0
            device.variables["Pos"] = 5.05
            await asyncio.sleep(0.5)
            assert rb.value == pytest.approx(5.0)
            # beyond deadband: posts
            device.variables["Pos"] = 5.5
            assert await _wait_until(lambda: rb.value == pytest.approx(5.5))
        finally:
            await gw.close()


async def test_nan_readback_accepted_despite_limits() -> None:
    """A NaN readback (e.g. failed analysis) is reported, not rejected by limits."""
    device = FakeGeecsDevice(DEVICE, variables={"Pos": "NaN"})
    async with FakeGeecsServer(device) as srv:
        cfg = GatewayConfig(
            devices=[
                DeviceSpec(
                    name=DEVICE,
                    host=srv.host,
                    port=srv.port,
                    variables=[
                        VariableSpec(geecs_var="Pos", dtype="float", lo=0.0, hi=100.0)
                    ],
                )
            ]
        )
        gw = GeecsCaGateway(cfg)
        await gw.connect()
        await gw.subscribe()
        rb = gw.pvdb[f"{DEVICE_PV}:pos"]
        try:
            await asyncio.sleep(0.4)
            value = rb.value
            if hasattr(value, "__len__") and not isinstance(value, str):
                value = value[0]
            assert math.isnan(value)  # accepted, not clamped/rejected to 0
        finally:
            await gw.close()


async def test_uncoercible_value_warns_once_and_skips() -> None:
    """A float PV fed a string (DB type mismatch) skips it and warns just once."""
    device = FakeGeecsDevice(
        DEVICE, variables={"Pos": "off"}
    )  # float var, string value
    async with FakeGeecsServer(device) as srv:
        cfg = GatewayConfig(
            devices=[
                DeviceSpec(
                    name=DEVICE,
                    host=srv.host,
                    port=srv.port,
                    variables=[VariableSpec(geecs_var="Pos", dtype="float")],
                )
            ]
        )
        gw = GeecsCaGateway(cfg)
        await gw.connect()
        await gw.subscribe()
        try:
            await asyncio.sleep(0.5)  # several 5 Hz frames of the bad value
            # value skipped (PV stays at initial), no crash, warned exactly once
            assert gw.pvdb[f"{DEVICE_PV}:pos"].value == pytest.approx(0.0)
            assert (DEVICE, "Pos") in gw._coerce_warned
        finally:
            await gw.close()


async def test_setpoint_write_reaches_geecs() -> None:
    """Writing the setpoint channel forwards the value to the GEECS device."""
    device = FakeGeecsDevice(
        DEVICE, variables={"Position": 1.0, "acq_timestamp": 1000.0}
    )
    async with FakeGeecsServer(device) as srv:
        gw = GeecsCaGateway(_config(srv.host, srv.port))
        await gw.connect()
        await gw.subscribe()
        try:
            await gw.pvdb[f"{DEVICE_PV}:position:SP"].write(4.2)
            assert device.get("Position") == pytest.approx(4.2)
            # and the change streams back into the readback
            await asyncio.sleep(0.4)
            assert gw.pvdb[f"{DEVICE_PV}:position"].value == pytest.approx(4.2)
        finally:
            await gw.close()


# ---------------------------------------------------------------------------
# Push-frame fan-out ordering: timestamp variables are posted last
# ---------------------------------------------------------------------------


class _OrderRecordingChannel:
    """Fake readback channel that records the order of PV writes."""

    def __init__(self, var: str, log: list[str]) -> None:
        self._var = var
        self._log = log

    async def write(self, value: Any, **kwargs: Any) -> None:
        """Record this variable as written, in call order."""
        self._log.append(self._var)


async def test_callback_posts_timestamp_variables_last() -> None:
    """A frame listing acq_timestamp FIRST still writes it to its PV LAST.

    Frame-completeness ordering guarantee for strict shot control: each PV
    write is an await, so posting acq_timestamp before the data variables
    would let a Bluesky CaTriggerable complete trigger() on the new shot id
    while data PVs still hold the previous frame — pairing shot N's id with
    shot N-1's values. Data variables must keep their device payload order.
    """
    cfg = GatewayConfig(
        devices=[
            DeviceSpec(
                name=DEVICE,
                host="127.0.0.1",
                port=1,
                variables=[
                    VariableSpec(geecs_var="Position", dtype="float"),
                    VariableSpec(geecs_var="Voltage", dtype="float"),
                ],
            )
        ]
    )
    gw = GeecsCaGateway(cfg)
    dev = cfg.devices[0]
    writes: list[str] = []
    for var, (_channel, spec) in list(gw._readbacks[DEVICE].items()):
        gw._readbacks[DEVICE][var] = (_OrderRecordingChannel(var, writes), spec)
    callback = gw._make_callback(dev)

    # Device payload lists the timestamp FIRST (echo order is not guaranteed).
    await callback(
        {"acq_timestamp": LABVIEW_OFFSET + 5.0, "Position": 1.0, "Voltage": 2.0}
    )

    assert writes == ["Position", "Voltage", "acq_timestamp"]

    # Next frame: data-variable relative order is preserved, timestamp still last.
    writes.clear()
    await callback(
        {"Voltage": 3.0, "acq_timestamp": LABVIEW_OFFSET + 6.0, "Position": 4.0}
    )
    assert writes == ["Voltage", "Position", "acq_timestamp"]


# ---------------------------------------------------------------------------
# Self-diagnostics: read-only readbacks + status PVs
# ---------------------------------------------------------------------------


def test_readback_channels_deny_client_writes() -> None:
    """Readbacks report READ-only access; setpoints keep WRITE access.

    Regression: a mistaken caput to a readback used to *stick* (the deadband
    cache suppressed the next unchanged hardware frame).
    """
    from caproto import AccessRights

    from geecs_ca_gateway.channels import make_readback_channel, make_setpoint_channel
    from geecs_ca_gateway.config import VariableSpec

    for dtype in ("float", "int", "string", "path"):
        rb = make_readback_channel(VariableSpec(geecs_var="x", dtype=dtype))
        assert rb.check_access("h", "u") == AccessRights.READ, dtype
    rb = make_readback_channel(
        VariableSpec(geecs_var="x", dtype="enum", choices=["on", "off"])
    )
    assert rb.check_access("h", "u") == AccessRights.READ

    async def setter(value):
        return value

    sp = make_setpoint_channel(
        VariableSpec(geecs_var="x", dtype="float", settable=True), setter
    )
    assert AccessRights.WRITE in sp.check_access("h", "u")


def test_pvdb_has_connected_and_gateway_status_pvs() -> None:
    """Every device gets a CONNECTED PV; the gateway exposes devIocStats-style PVs."""
    spec = DeviceSpec(
        name="U_Dev",
        host="h",
        port=1,
        experiment="Test",
        variables=[VariableSpec(geecs_var="Val")],
    )
    gw = GeecsCaGateway(GatewayConfig(devices=[spec]))

    # The served name is the one geecs_core.pv_naming mints for the gateway's
    # clients (the archiver's archive set): a rename here must fail statically.
    assert device_status_pv("Test", "U_Dev") == "test:u_dev:connected"
    assert "test:u_dev:connected" in gw.pvdb
    assert str(gw.pvdb["test:u_dev:connected"].value) == "Disconnected"
    # The gateway's own PVs, byte-identical to before geecs_core.pv_naming
    # minted them — the archiver derives the status pair through the same helper.
    assert sorted(pv for pv in gw.pvdb if ":cagateway:" in pv) == [
        "test:cagateway:devices_connected",
        "test:cagateway:heartbeat",
        "test:cagateway:restart",
        "test:cagateway:uptime",
        "test:cagateway:version",
    ]
    assert [gateway_status_pv("Test", n) for n in GATEWAY_ARCHIVED_STATUS] == [
        "test:cagateway:heartbeat",
        "test:cagateway:devices_connected",
    ]
    assert gw.manifest["test:u_dev:connected"] == ("U_Dev", "CONNECTED", "status")


async def test_status_loop_ticks_heartbeat_and_uptime() -> None:
    """One status-loop pass writes the heartbeat the archiver records."""
    spec = DeviceSpec(
        name="U_Dev",
        host="h",
        port=1,
        experiment="Test",
        variables=[VariableSpec(geecs_var="Val")],
    )
    gw = GeecsCaGateway(GatewayConfig(devices=[spec]))
    task = asyncio.create_task(gw._status_loop(period_s=60.0))
    try:
        for _ in range(50):
            if gw.pvdb["test:cagateway:heartbeat"].value in (1, [1]):
                break
            await asyncio.sleep(0.01)
        assert gw.pvdb["test:cagateway:heartbeat"].value in (1, [1])
    finally:
        task.cancel()


def test_status_loop_ticks_at_the_named_heartbeat_period() -> None:
    """The loop's period is the one constant the tick-waiting probe reads."""
    import inspect

    from geecs_core.pv_naming import GATEWAY_HEARTBEAT_PERIOD_S

    period = inspect.signature(GeecsCaGateway._status_loop).parameters["period_s"]
    assert period.default == GATEWAY_HEARTBEAT_PERIOD_S


async def test_set_connected_updates_pv_severity_and_count() -> None:
    """CONNECTED transitions carry MAJOR severity when down, count when up."""
    from caproto import AlarmSeverity

    spec = DeviceSpec(
        name="U_Dev",
        host="h",
        port=1,
        experiment="Test",
        variables=[VariableSpec(geecs_var="Val")],
    )
    gw = GeecsCaGateway(GatewayConfig(devices=[spec]))

    await gw._set_connected("U_Dev", True)
    conn = gw.pvdb["test:u_dev:connected"]
    assert str(conn.value) == "Connected"
    assert conn.alarm.severity == AlarmSeverity.NO_ALARM
    assert gw.pvdb["test:cagateway:devices_connected"].value in (1, [1])

    await gw._set_connected("U_Dev", False)
    assert str(conn.value) == "Disconnected"
    assert conn.alarm.severity == AlarmSeverity.MAJOR_ALARM
    assert gw.pvdb["test:cagateway:devices_connected"].value in (0, [0])


async def test_set_connected_posts_transitions_only() -> None:
    """A repeated state (a failed reconnect every 30 s) writes neither PV again."""
    spec = DeviceSpec(
        name="U_Dev",
        host="h",
        port=1,
        experiment="Test",
        variables=[VariableSpec(geecs_var="Val")],
    )
    gw = GeecsCaGateway(GatewayConfig(devices=[spec]))
    writes: list[tuple[str, object]] = []
    for pv in ("test:u_dev:connected", "test:cagateway:devices_connected"):
        channel = gw.pvdb[pv]
        original = channel.write

        async def recording(value, *args, _pv=pv, _original=original, **kwargs):
            writes.append((_pv, value))
            return await _original(value, *args, **kwargs)

        channel.write = recording

    for state in (True, True, False, False, False, True):
        await gw._set_connected("U_Dev", state)

    assert writes == [
        ("test:u_dev:connected", 1),
        ("test:cagateway:devices_connected", 1),
        ("test:u_dev:connected", 0),
        ("test:cagateway:devices_connected", 0),
        ("test:u_dev:connected", 1),
        ("test:cagateway:devices_connected", 1),
    ]


# ---------------------------------------------------------------------------
# UDP timeout budgets + per-device startup fault tolerance
# ---------------------------------------------------------------------------


class _RecordingUdp:
    """Stand-in for ``GeecsUdpClient`` at the gateway → UDP boundary."""

    def __init__(self, host: str = "", port: int = 0, device_name: str = "") -> None:
        self.device_name = device_name
        self.set_calls: list[tuple[str, Any, float | None]] = []
        self.closed = False
        self.fail_connect: OSError | None = None

    async def connect(self) -> None:
        if self.fail_connect is not None:
            raise self.fail_connect

    async def close(self) -> None:
        self.closed = True

    async def set(self, variable: str, value: Any, timeout: float | None = None) -> Any:
        self.set_calls.append((variable, value, timeout))
        return value


async def test_setpoint_write_uses_move_budget_timeout() -> None:
    """A blocking set waits minutes for its exe reply, not the short get default.

    Pins review finding #7 and issue #906: GEECS sets block until the device
    reports convergence and only the device knows how long that takes — a
    19 mm ModeImager stage move answered ``no error`` at 32 s (Scan009 of
    26_0914), which the former 30 s budget failed and then discarded as a
    stale datagram. The ceiling is minutes: past it a legitimate reply is
    dropped unread, and a dead device fails at the ACK stage regardless.
    """
    gw = GeecsCaGateway(_config("127.0.0.1", 1))
    udp = _RecordingUdp(device_name=DEVICE)
    gw._udp[DEVICE] = udp

    await gw.pvdb[f"{DEVICE_PV}:position:SP"].write(4.2)

    assert len(udp.set_calls) == 1
    variable, value, timeout = udp.set_calls[0]
    assert variable == "Position"
    assert value == pytest.approx(4.2)
    assert timeout == pytest.approx(gw._set_timeout)
    # Longer than any client's own wait: the #906 design gives GeecsBluesky's
    # CaMotor a 300 s hard ceiling on its reply wait (companion PR; the shipped
    # constant is still 30 s), and a reply discarded here never reaches a
    # client still waiting for it. Not imported — the gateway has no
    # dependency on the worker; the number is the contract (PV_CONTRACT §2).
    assert gw._set_timeout > 300.0


async def test_set_timeout_is_configurable() -> None:
    """``set_timeout_s`` flows from the constructor to the UDP set exchange."""
    gw = GeecsCaGateway(_config("127.0.0.1", 1), set_timeout_s=45.0)
    udp = _RecordingUdp(device_name=DEVICE)
    gw._udp[DEVICE] = udp

    await gw.pvdb[f"{DEVICE_PV}:position:SP"].write(1.0)

    assert udp.set_calls[0][2] == pytest.approx(45.0)


async def test_a_set_that_does_not_converge_waits_the_plain_ceiling() -> None:
    """A set the device answers at once waits two minutes for its reply, not ten.

    The UDP client serialises a device's exchanges, so an acknowledged set
    whose reply is lost holds every later set to that device for its
    ceiling. A camera's ``save`` flag has no DB tolerance: its clients give
    up in seconds, and holding the device's sets ten minutes behind it
    failed every scan in between (a lost reply on a PW MagSpec camera).
    """
    from geecs_ca_gateway.gateway import _PLAIN_SET_REPLY_CEILING_S

    gw = GeecsCaGateway(_config("127.0.0.1", 1))
    udp = _RecordingUdp(device_name=DEVICE)
    gw._udp[DEVICE] = udp

    await gw.pvdb[f"{DEVICE_PV}:save:SP"].write("on")
    await gw.pvdb[f"{DEVICE_PV}:position:SP"].write(1.0)

    (save_var, _, save_ceiling), (pos_var, _, pos_ceiling) = udp.set_calls
    assert (save_var, pos_var) == ("save", "Position")
    assert save_ceiling == pytest.approx(_PLAIN_SET_REPLY_CEILING_S)
    assert pos_ceiling == pytest.approx(gw._set_timeout)
    # Above every client's wait for such a set — ophyd's 10 s default put,
    # the trigger box's 10 s, and GeecsBluesky's CaMotor's 90 s REPLY_WAIT for
    # a catalog-only motor (not imported: the gateway has no dependency on the
    # worker; the number is the contract, PV_CONTRACT §2) — and far below the
    # converging ceiling.
    assert 90.0 < _PLAIN_SET_REPLY_CEILING_S < gw._set_timeout


async def test_plain_set_timeout_is_configurable() -> None:
    """``plain_set_timeout_s`` reaches a non-converging set and no other."""
    gw = GeecsCaGateway(_config("127.0.0.1", 1), plain_set_timeout_s=20.0)
    udp = _RecordingUdp(device_name=DEVICE)
    gw._udp[DEVICE] = udp

    await gw.pvdb[f"{DEVICE_PV}:save:SP"].write("off")
    await gw.pvdb[f"{DEVICE_PV}:position:SP"].write(2.0)

    assert udp.set_calls[0][2] == pytest.approx(20.0)
    assert udp.set_calls[1][2] == pytest.approx(gw._set_timeout)


async def test_get_uses_standard_exe_timeout() -> None:
    """``get`` keeps the client's short default exe timeout; only sets get 30 s."""
    from geecs_core.transport.udp_client import _EXE_TIMEOUT, GeecsUdpClient

    client = GeecsUdpClient("127.0.0.1", 1)
    recorded: list[float] = []

    async def fake_exchange(variable: str, cmd: str, exe_timeout: float) -> Any:
        recorded.append(exe_timeout)
        return 0.0

    client._exchange = fake_exchange  # type: ignore[method-assign]
    await client.get("Position")

    assert recorded == [pytest.approx(_EXE_TIMEOUT)]
    assert _EXE_TIMEOUT < 30.0  # gets stay snappy — a 10 s get IS a dead device


# --- the exe-reply ceiling, driven end to end with a hand-fed device ---------
#
# The real GeecsUdpClient with fake transports: the test plays the device,
# delivering the two replies of a GEECS set by hand — the ACK on the command
# port, then the exe reply on cmd_port + 1 — while a virtual clock moves the
# loop past the old 30 s budget without sleeping for it.

_DEVICE_ADDR = ("127.0.0.1", 50000)


async def _ack(client) -> None:
    """Play the device's first reply (the command ACK) and let the client arm its exe wait.

    The yields matter: the client schedules the exe-reply timer only after it
    has consumed the ACK, and it must do so *before* the virtual clock moves,
    or the timer is armed against an already-shifted clock and never ages.
    """
    client._cmd_proto.datagram_received(b"accepted", _DEVICE_ADDR)
    for _ in range(10):
        await asyncio.sleep(0)


class _VirtualClock:
    """Shift ``loop.time()`` forward so ``wait_for`` deadlines age instantly.

    ``asyncio.wait_for`` schedules its timeout against ``loop.time()`` and the
    loop fires due timers on its next iteration, so advancing the clock and
    yielding a few times is equivalent to that much wall time passing —
    without the test actually taking 32 s.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, monkeypatch) -> None:
        real_time = loop.time
        self._offset = 0.0
        monkeypatch.setattr(loop, "time", lambda: real_time() + self._offset)

    async def advance(self, seconds: float) -> None:
        self._offset += seconds
        for _ in range(10):  # let due timers fire and their cancellations land
            await asyncio.sleep(0)


async def test_acknowledged_set_replying_after_30s_completes_the_put(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scan009 of 26_0914 (#906): an ACKed set whose exe reply lands at 32 s completes.

    The device ACKs at once (it is alive) and answers ``no error`` 32 s later
    (the stage took that long). Under the old 30 s budget the put had already
    failed and the reply was discarded as stale — see the twin test below.
    Under the minutes-long ceiling the put is still waiting and completes.
    """
    gw = GeecsCaGateway(_config("127.0.0.1", 1))
    udp = hand_fed_udp_client(DEVICE, port=1)
    gw._udp[DEVICE] = udp
    clock = _VirtualClock(asyncio.get_running_loop(), monkeypatch)
    sp = gw.pvdb[f"{DEVICE_PV}:position:SP"]

    put = asyncio.create_task(sp.write(-25.0))
    await wait_for_command(udp, 1)
    await _ack(udp)  # reply 1: the device is alive and took the command

    await clock.advance(32.0)  # the old 30 s budget has elapsed ...
    assert not put.done(), "an acknowledged set must still be waiting at 32 s"

    udp._exe_proto.datagram_received(  # reply 2: the device's verdict
        f"{DEVICE}>>Position>>-25.0>>no error,".encode(), _DEVICE_ADDR
    )
    await asyncio.wait_for(put, 1.0)

    assert sp.value == pytest.approx(-25.0)  # stored: the put succeeded
    assert sp.alarm.severity == AlarmSeverity.NO_ALARM


async def test_reply_past_the_ceiling_is_the_only_stale_discard(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The Scan009 failure, reproduced with the old 30 s budget re-applied.

    Proves the twin above bites (the same 32 s reply fails the put under a
    30 s ceiling) and pins that the transport's "no exchange in flight"
    discard is reachable only *after* the ceiling: the exe future stays armed
    for the whole wait, so nothing short of the ceiling drops a reply.
    """
    from geecs_core.exceptions import GeecsConnectionError

    gw = GeecsCaGateway(_config("127.0.0.1", 1), set_timeout_s=30.0)
    udp = hand_fed_udp_client(DEVICE, port=1)
    gw._udp[DEVICE] = udp
    clock = _VirtualClock(asyncio.get_running_loop(), monkeypatch)
    sp = gw.pvdb[f"{DEVICE_PV}:position:SP"]
    caplog.set_level(logging.WARNING, logger="geecs_core.transport.udp_client")

    put = asyncio.create_task(sp.write(-25.0))
    await wait_for_command(udp, 1)
    await _ack(udp)

    await clock.advance(29.0)  # under the ceiling: the exe future is still armed
    assert not put.done()
    armed = udp._exe_proto._future
    assert armed is not None and not armed.done(), "a reply now would be accepted"

    await clock.advance(3.0)  # 32 s: past the 30 s ceiling
    with pytest.raises(GeecsConnectionError, match="no exe response within 30"):
        await put
    assert sp.value == pytest.approx(0.0)  # failed put leaves :SP unstored

    udp._exe_proto.datagram_received(  # the late `no error` — dropped unread
        f"{DEVICE}>>Position>>-25.0>>no error,".encode(), _DEVICE_ADDR
    )
    assert "no exchange in flight" in caplog.text


async def test_one_device_bind_failure_does_not_abort_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One device's EADDRNOTAVAIL at connect() is logged and skipped (finding #13).

    A device row with an unroutable IP makes local-IP detection fall back to
    ``""`` and the UDP bind raise ``EADDRNOTAVAIL`` — previously this aborted
    the whole gateway, leaving the N-1 healthy devices unserved. Now the failed
    device is skipped (its partial transports closed) and the rest start.
    """
    instances: dict[str, _RecordingUdp] = {}

    def make(host: str, port: int, device_name: str = "") -> _RecordingUdp:
        udp = _RecordingUdp(host, port, device_name=device_name)
        if device_name == "U_Bad":
            udp.fail_connect = OSError(
                errno.EADDRNOTAVAIL, "Can't assign requested address"
            )
        instances[device_name] = udp
        return udp

    monkeypatch.setattr("geecs_ca_gateway.gateway.GeecsUdpClient", make)
    cfg = GatewayConfig(
        devices=[
            # Bad device FIRST — proves the loop continues past the failure.
            DeviceSpec(
                name="U_Bad",
                host="10.99.99.99",
                port=1,
                variables=[VariableSpec(geecs_var="Position", settable=True)],
            ),
            DeviceSpec(
                name="U_Good",
                host="127.0.0.1",
                port=1,
                variables=[VariableSpec(geecs_var="Position", settable=True)],
            ),
        ]
    )
    gw = GeecsCaGateway(cfg)
    with caplog.at_level(logging.ERROR, logger="geecs_ca_gateway.gateway"):
        await gw.connect()

    assert "U_Good" in gw._udp  # healthy device serves normally
    assert "U_Bad" not in gw._udp  # failed device skipped, not fatal
    assert instances["U_Bad"].closed  # partially-created transports released
    assert "U_Bad" in caplog.text  # the failure is logged loudly


async def test_setpoint_write_without_udp_client_raises_cleanly() -> None:
    """A caput to a device whose UDP bind failed gets a clear connection error."""
    from geecs_core.exceptions import GeecsConnectionError

    gw = GeecsCaGateway(_config("127.0.0.1", 1))  # connect() never called
    with pytest.raises(GeecsConnectionError, match="bind failed at startup"):
        await gw.pvdb[f"{DEVICE_PV}:position:SP"].write(1.0)


class _ValueRecordingChannel:
    """Fake readback channel that records written values."""

    def __init__(self, log: list) -> None:
        self._log = log

    async def write(self, value, **kwargs) -> None:
        """Record the written value, in call order."""
        self._log.append(value)


def _empty_skip_gateway(variables):
    cfg = GatewayConfig(
        devices=[DeviceSpec(name=DEVICE, host="127.0.0.1", port=1, variables=variables)]
    )
    gw = GeecsCaGateway(cfg)
    logs: dict[str, list] = {}
    for var, (_channel, spec) in list(gw._readbacks[DEVICE].items()):
        logs[var] = []
        gw._readbacks[DEVICE][var] = (_ValueRecordingChannel(logs[var]), spec)
    return gw, cfg.devices[0], logs


class TestEmptyValueSkip:
    """'' from a device means "no value yet" for numeric/enum variables.

    Observed at every gateway start against live hardware (2026-07-06):
    cameras push '' for analysis fields until their first acquisition, and
    idle devices push '' for whole frames — dozens of misleading "DB
    variabletype mismatch" warnings. Empty numeric/enum values now skip at
    DEBUG; string/path dtypes still pass '' through (a cleared save path is
    a real value).
    """

    async def test_empty_numeric_and_enum_skip_without_warning(self, caplog) -> None:
        gw, dev, logs = _empty_skip_gateway(
            [
                VariableSpec(geecs_var="centroidx", dtype="float"),
                VariableSpec(
                    geecs_var="roistatus", dtype="enum", choices=["on", "off"]
                ),
            ]
        )
        callback = gw._make_callback(dev)
        with caplog.at_level(logging.DEBUG):
            await callback({"centroidx": "", "roistatus": ""})
        assert logs["centroidx"] == []
        assert logs["roistatus"] == []
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    async def test_real_value_after_empty_still_posts(self) -> None:
        gw, dev, logs = _empty_skip_gateway(
            [VariableSpec(geecs_var="centroidx", dtype="float")]
        )
        callback = gw._make_callback(dev)
        await callback({"centroidx": ""})
        await callback({"centroidx": "12.5"})
        assert logs["centroidx"] == [12.5]

    async def test_empty_string_dtype_passes_through(self) -> None:
        gw, dev, logs = _empty_skip_gateway(
            [VariableSpec(geecs_var="localsavingpath", dtype="path")]
        )
        callback = gw._make_callback(dev)
        await callback({"localsavingpath": ""})
        assert logs["localsavingpath"] == [""]


async def test_run_returns_the_restart_code_on_restart_request(monkeypatch) -> None:
    """A CA put to CAGateway:RESTART ends run() cleanly, reporting the request.

    The entrypoint exits with the returned restart code, which the systemd
    unit's RestartForceExitStatus converts into a service relaunch.
    """
    gw = GeecsCaGateway(GatewayConfig(devices=[]))

    async def fake_serve() -> None:
        await asyncio.sleep(30)  # stand in for the CA server (no real ports)

    monkeypatch.setattr(gw, "serve", fake_serve)
    run_task = asyncio.create_task(gw.run())
    await asyncio.sleep(0.05)
    assert not run_task.done()  # serving; no restart requested yet

    await gw.pvdb["cagateway:restart"].write("Restart")
    assert await asyncio.wait_for(run_task, timeout=5) == RESTART_EXIT_CODE
