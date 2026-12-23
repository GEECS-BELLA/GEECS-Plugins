"""Where a native device's variable reads back: its axes, its family's roles, and what is refused."""

from __future__ import annotations

import asyncio
import sys
import types

import pytest
from geecs_schemas import NativeDevices, PanelDevices

from geecs_scanner.service.native_readback import NativeReadbacks, NoReadback
from geecs_scanner.service.readback import CaReadback

_NATIVE = {
    "schema_version": 1,
    "devices": {
        "U_S1H": {"kind": "setpoint_device", "settables": {"current": {}}},
        "U_Velmex": {"kind": "epics_motor", "axes": ["m1"]},
        "UC_Cam": {"kind": "aravis_camera", "trigger_source": "software"},
    },
}


class _Resolver:
    """The device files; ``error`` raises for either, ``panel_error`` for the panel file alone."""

    def __init__(self) -> None:
        self.native, self.panel = _NATIVE, {"schema_version": 1, "devices": {}}
        self.error: Exception | None = None
        self.panel_error: Exception | None = None
        self.reads = 0

    def resolve_native_devices(self) -> NativeDevices:
        self.reads += 1
        if self.error is not None:
            raise self.error
        return NativeDevices.model_validate(self.native)

    def resolve_panel_devices(self) -> PanelDevices:
        if self.error or self.panel_error:
            raise self.error or self.panel_error
        return PanelDevices.model_validate(self.panel)


def _pv(source: NativeReadbacks, device: str, variable: str) -> str | None:
    return asyncio.run(source.pv(device, variable))


@pytest.mark.parametrize(
    ("device", "variable", "pv"),
    [
        ("U_Velmex", "m1", "exp:u_velmex:m1.RBV"),
        ("U_Velmex", "M1", "exp:u_velmex:m1.RBV"),  # case carries no meaning
        ("U_Velmex", "m1.val", "exp:u_velmex:m1.RBV"),  # a setpoint: what reads it back
        ("U_Velmex", "m1.rbv", "exp:u_velmex:m1.RBV"),
        ("U_S1H", "current", "exp:u_s1h:current"),
        ("U_S1H", "current_sp", "exp:u_s1h:current"),
        ("U_S1H", "output_sp", "exp:u_s1h:enable_output"),  # a bit: never its request
        ("U_S1H", "Enable_Output", "exp:u_s1h:enable_output"),  # the record's name
        ("U_S1H", "enable_output:sp", "exp:u_s1h:enable_output"),  # still no request
        ("u_s1h", "Current", "exp:u_s1h:current"),
        ("UC_Cam", "exposure", "exp:uc_cam:cam1:AcquireTime_RBV"),
        ("U_Hexapod", "xpos", None),  # not native: the gateway's
    ],
)
def test_every_name_a_setup_uses_reads_at_its_own_record(device, variable, pv) -> None:
    assert _pv(NativeReadbacks(_Resolver(), "Exp"), device, variable) == pv


def test_a_panel_device_reads_too_at_its_own_prefix() -> None:
    resolver = _Resolver()
    resolver.panel = {
        "schema_version": 1,
        "devices": {"UC_Bench": {"family": "ad_camera_chain", "prefix": "bench:cam:"}},
    }
    pv = _pv(NativeReadbacks(resolver, "Exp"), "UC_Bench", "exposure")
    assert pv == "bench:cam:cam1:AcquireTime_RBV"


@pytest.mark.parametrize(
    ("device", "variable", "why"),
    [
        ("UC_Cam", "Exposure Time", "no role"),
        ("U_Velmex", "m9", "no role"),
        ("U_Velmex", "val", "needs an axis"),
        ("UC_Cam", "raw_frame", "no single value"),
        ("Loop", "x.mode", "takes no axis"),
        ("Scope", "data", "no single value"),
        ("Scope", "last_error", "no single value"),
    ],
)
def test_a_name_the_native_device_has_not_is_refused(device, variable, why) -> None:
    """Never the gateway's PV, which would read "no answer from the gateway"."""
    resolver = _Resolver()
    resolver.panel = {
        "schema_version": 1,
        "devices": {
            "Loop": {"family": "loop_contract", "axes": ["x", "y"]},
            "Scope": {"family": "scope_contract"},
        },
    }
    with pytest.raises(NoReadback, match=why):
        _pv(NativeReadbacks(resolver, "Exp"), device, variable)


def test_a_failed_first_registry_read_is_tried_again() -> None:
    resolver = _Resolver()
    resolver.error = OSError("share not mounted")
    source = NativeReadbacks(resolver, "Exp")
    assert _pv(source, "U_Velmex", "m1") is None
    resolver.error = None  # the share is back
    assert _pv(source, "U_Velmex", "m1") == "exp:u_velmex:m1.RBV"


@pytest.mark.anyio
async def test_no_configs_root_still_reads_the_gateways_devices(monkeypatch) -> None:
    """The resolver's panel read raises RuntimeError with no root; a DB device's readback stands."""
    calls = _fake_aioca(monkeypatch)
    resolver = _Resolver()
    resolver.native = {"schema_version": 1, "devices": {}}
    resolver.panel_error = RuntimeError("Cannot resolve the scanner configs base")
    source = NativeReadbacks(resolver, "Exp")
    assert (await CaReadback("Exp", native=source).read("U_Hexapod", "xpos")).ok
    assert calls == ["exp:u_hexapod:xpos"]


def test_a_broken_panel_file_leaves_the_registry_readable() -> None:
    resolver = _Resolver()
    resolver.panel_error = ValueError("not a panel file")
    source = NativeReadbacks(resolver, "Exp")
    assert _pv(source, "U_Velmex", "m1") == "exp:u_velmex:m1.RBV"
    assert _pv(source, "UC_Cam", "exposure") == "exp:uc_cam:cam1:AcquireTime_RBV"


def test_the_readback_follows_a_registry_change_without_a_list_request() -> None:
    """#1468 P2: an axis added after the first read reads its .RBV, never the bare record (.VAL)."""
    resolver = _Resolver()
    source = NativeReadbacks(resolver, "Exp")
    assert _pv(source, "U_Velmex", "m1") == "exp:u_velmex:m1.RBV"
    resolver.native = {
        "schema_version": 1,
        "devices": {"U_Velmex": {"kind": "epics_motor", "axes": ["m1", "m2"]}},
    }
    assert _pv(source, "U_Velmex", "m2") == "exp:u_velmex:m2.RBV"
    resolver.error = OSError("share blip")  # a failed read keeps the last good copy
    assert _pv(source, "U_Velmex", "m2") == "exp:u_velmex:m2.RBV"


def test_readings_made_together_share_one_read_of_the_files() -> None:
    resolver = _Resolver()
    source = NativeReadbacks(resolver, "Exp")

    async def diff() -> None:
        await asyncio.gather(*(source.pv("U_S1H", "current") for _ in range(50)))
        assert resolver.reads == 1
        await source.pv("U_S1H", "current")
        assert resolver.reads == 2  # the next request reads again

    asyncio.run(diff())


def _fake_aioca(monkeypatch, severity: int = 0, status: int = 0) -> list:
    class _Value(float):
        ok = True
        timestamp = 0.0

    value = _Value(0.0)
    value.severity, value.status = severity, status
    calls: list = []

    async def caget(pv, **kw):
        calls.append(pv)
        return value

    mod = types.ModuleType("aioca")
    mod.caget, mod.FORMAT_TIME, mod.DBR_STRING = caget, object(), "DBR_STRING"
    monkeypatch.setitem(sys.modules, "aioca", mod)
    return calls


@pytest.mark.anyio
async def test_the_ca_readback_reads_what_the_files_name(monkeypatch) -> None:
    calls = _fake_aioca(monkeypatch)
    readback = CaReadback("Exp", native=NativeReadbacks(_Resolver(), "Exp"))
    camera = await readback.read("UC_Cam", "exposure")
    other = await readback.read("U_Hexapod", "xpos")
    refused = await readback.read("UC_Cam", "Exposure Time")
    assert calls == ["exp:uc_cam:cam1:AcquireTime_RBV", "exp:u_hexapod:xpos"]
    assert camera.ok and other.ok
    assert not refused.ok and "no role" in refused.detail and not refused.not_numeric


@pytest.mark.anyio
@pytest.mark.parametrize("word", [False, True])
async def test_a_disconnected_devices_held_value_is_no_reading(
    monkeypatch, word
) -> None:
    """The gateway serves 0 for a device it never reached, INVALID / COMM (PV_CONTRACT §5)."""
    _fake_aioca(monkeypatch, severity=3, status=9)
    out = await CaReadback("Exp").read("U_Off", "Current", word=word)
    assert not out.ok and out.value is None and out.text is None
    assert "no live reading" in out.detail and not out.not_numeric


@pytest.mark.anyio
@pytest.mark.parametrize(("severity", "status"), [(3, 3), (3, 5), (2, 9), (1, 4)])
async def test_a_value_alarm_is_still_a_reading(monkeypatch, severity, status) -> None:
    """A curated limit may be INVALID (LOLO, HIHI): the value is live."""
    _fake_aioca(monkeypatch, severity=severity, status=status)
    assert (await CaReadback("Exp").read("U_S1H", "Current")).ok


def test_the_service_reads_the_files_its_resolver_names() -> None:
    from geecs_scanner.service import ScannerService
    from geecs_scanner.service.demo import DemoQueueClient, DemoResolver
    from geecs_scanner.service.streams import StreamCache

    streams = StreamCache()
    resolver = DemoResolver()
    service = ScannerService(
        DemoQueueClient(streams, period=0),
        resolver,
        experiment="Exp",
        identity="test",
        streams=streams,
    )
    native = service._readback_source()._native
    assert isinstance(native, NativeReadbacks) and native._resolver is resolver


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
