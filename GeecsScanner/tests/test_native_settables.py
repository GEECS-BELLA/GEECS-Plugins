"""Native EPICS devices in the axis picker (#1467): the registry's axes beside the DB's."""

from __future__ import annotations

import sys
import types

import pytest
from geecs_schemas import NativeDevices

from geecs_scanner.service.native_settables import NativeSettables, native_axes
from geecs_scanner.service.readback import CaReadback
from geecs_scanner.service.settables import DbSettables

_REGISTRY = {
    "schema_version": 1,
    "devices": {
        "U_S1H": {"kind": "setpoint_device", "settables": {"current": {}}},
        "U_Velmex": {"kind": "epics_motor", "axes": ["m1"]},
        "UC_Cam": {"kind": "aravis_camera", "trigger_source": "software"},  # no axis
    },
}

#: What the IOCs answer, field by field (the supply's setpoint record, the motor record).
_IOC = {
    "exp:u_s1h:current:SP.EGU": "A",
    "exp:u_s1h:current:SP.DRVL": -8.0,
    "exp:u_s1h:current:SP.DRVH": 8.0,
    "exp:u_velmex:m1.EGU": "mm",
    "exp:u_velmex:m1.LLM": 0.0,
    "exp:u_velmex:m1.HLM": 150.0,
}


class _Resolver:
    def __init__(self, doc: dict | None = None, error: Exception | None = None):
        self.doc, self.error, self.reads = doc or _REGISTRY, error, 0

    def resolve_native_devices(self) -> NativeDevices:
        self.reads += 1
        if self.error is not None:
            raise self.error
        return NativeDevices.model_validate(self.doc)


class _Reader:
    """A CA double: answers the PVs in *answers*; ``None`` for the rest (a down IOC)."""

    def __init__(self, answers: dict):
        self.answers, self.asked = dict(answers), []

    def __call__(self, pvs):
        self.asked.append(list(pvs))
        return [self.answers.get(pv) for pv in pvs]


class _Db:
    def __init__(self, rows: dict):
        self.rows = rows

    def get_experiment_device_variables(self, experiment: str) -> dict:
        return self.rows


def _db_row(name, *, alias="", units="", lo=None, hi=None) -> dict:
    return {
        "name": name,
        "settable": True,
        "variabletype": "numeric",
        "choices": None,
        "alias": alias,
        "units": units,
        "min": lo,
        "max": hi,
    }


def _source(reader, resolver=None, db_rows=None) -> DbSettables:
    native = NativeSettables(resolver or _Resolver(), "Exp", read_fields=reader)
    return DbSettables("Exp", db=_Db(db_rows or {}), native=native)


def test_axes_by_kind_with_verbatim_readbacks() -> None:
    axes = native_axes(NativeDevices.model_validate(_REGISTRY), "Exp")
    assert [(a.device, a.variable, a.readback_pv, a.record) for a in axes] == [
        ("U_S1H", "current", "exp:u_s1h:current", "exp:u_s1h:current:SP"),
        ("U_Velmex", "m1", "exp:u_velmex:m1.RBV", "exp:u_velmex:m1"),
    ]


def test_native_rows_carry_the_records_units_and_limits() -> None:
    out = _source(_Reader(_IOC)).settables()
    by_name = {s.name: s for s in out.items}
    assert set(by_name) == {"U_S1H:current", "U_Velmex:m1"} and out.detail == ""
    supply, stage = by_name["U_S1H:current"], by_name["U_Velmex:m1"]
    assert (supply.units, supply.min, supply.max) == ("A", -8.0, 8.0)
    assert (stage.units, stage.min, stage.max) == ("mm", 0.0, 150.0)
    assert supply.device == "U_S1H" and supply.variable == "current"


def test_equal_limits_are_no_limits() -> None:
    reader = _Reader({**_IOC, "exp:u_velmex:m1.HLM": 0.0})  # HLM = LLM = 0
    stage = {s.name: s for s in _source(reader).settables().items}["U_Velmex:m1"]
    assert stage.units == "mm" and stage.min is None and stage.max is None


def test_a_down_ioc_still_lists_its_axis_and_is_asked_again() -> None:
    reader = _Reader({k: v for k, v in _IOC.items() if "velmex" not in k})
    src = _source(reader)
    stage = {s.name: s for s in src.settables().items}["U_Velmex:m1"]
    assert (stage.units, stage.min, stage.max) == ("", None, None)
    reader.answers.update(_IOC)  # the IOC comes back
    stage = {s.name: s for s in src.settables().items}["U_Velmex:m1"]
    assert (stage.units, stage.max) == ("mm", 150.0)
    # the second request asked for the motor alone: the supply's answer was kept
    assert all("velmex" in pv for pv in reader.asked[1])
    src.settables()
    assert len(reader.asked) == 2  # everything answered: no further reads


def test_a_changed_registry_reads_the_records_again() -> None:
    resolver = _Resolver()
    reader = _Reader(_IOC)
    src = _source(reader, resolver)
    src.settables()
    resolver.doc = {
        "schema_version": 1,
        "devices": {"U_Velmex": {"kind": "epics_motor", "axes": ["m1", "m2"]}},
    }
    out = src.settables()
    assert [s.name for s in out.items] == ["U_Velmex:m1", "U_Velmex:m2"]
    assert resolver.reads == 2  # re-read per request
    assert "exp:u_velmex:m1.EGU" in reader.asked[1]  # the cache was dropped


def test_native_rows_sort_with_the_db_rows() -> None:
    db = {"U_Hexapod": [_db_row("xpos", alias="Hexapod X"), _db_row("zpos")]}
    names = [s.name for s in _source(_Reader(_IOC), db_rows=db).settables().items]
    assert names == ["U_Hexapod:xpos", "U_Hexapod:zpos", "U_S1H:current", "U_Velmex:m1"]


def test_a_device_in_both_lists_once_from_the_registry_and_says_so() -> None:
    db = {"u_s1h": [_db_row("Current", units="amps")], "U_Other": [_db_row("x")]}
    out = _source(_Reader(_IOC), db_rows=db).settables()
    names = [s.name for s in out.items]
    assert names == ["U_Other:x", "U_S1H:current", "U_Velmex:m1"]
    assert "u_s1h" in out.detail and "refuses to open" in out.detail


def test_an_unreadable_registry_keeps_the_db_rows_and_says_why() -> None:
    resolver = _Resolver(error=ValueError("native device registry x is invalid"))
    out = _source(_Reader(_IOC), resolver, {"U_Other": [_db_row("x")]}).settables()
    assert [s.name for s in out.items] == ["U_Other:x"]
    assert out.detail.startswith("native device registry:") and "invalid" in out.detail


def test_a_resolver_without_a_registry_lists_the_db_alone() -> None:
    native = NativeSettables(object(), "Exp", read_fields=_Reader({}))
    out = DbSettables("Exp", db=_Db({"U_Other": [_db_row("x")]}), native=native)
    assert [s.name for s in out.settables().items] == ["U_Other:x"]


class _Value(float):
    ok = True
    timestamp = 0.0


def _fake_aioca(monkeypatch) -> list:
    calls: list = []

    async def caget(pv, **kw):
        calls.append(pv)
        return _Value(1.0)

    mod = types.ModuleType("aioca")
    mod.caget, mod.FORMAT_TIME, mod.DBR_STRING = caget, object(), "DBR_STRING"
    monkeypatch.setitem(sys.modules, "aioca", mod)
    return calls


@pytest.mark.anyio
async def test_readback_of_a_native_axis_reads_its_own_pv(monkeypatch) -> None:
    calls = _fake_aioca(monkeypatch)
    native = NativeSettables(_Resolver(), "Exp", read_fields=_Reader({}))
    readback = CaReadback("Exp", native=native)
    motor = await readback.read("U_Velmex", "M1")  # case carries no meaning
    supply = await readback.read("U_S1H", "current")
    other = await readback.read("U_Hexapod", "xpos")
    assert calls == [
        "exp:u_velmex:m1.RBV",  # the motor record's readback, never m1_rbv
        "exp:u_s1h:current",
        "exp:u_hexapod:xpos",  # not native: the gateway's name
    ]
    assert motor.ok and motor.pv == "exp:u_velmex:m1.RBV" and supply.ok and other.ok


def test_the_service_shares_the_registry_with_its_readback() -> None:
    from geecs_scanner.service import ScannerService
    from geecs_scanner.service.demo import DemoQueueClient, DemoResolver
    from geecs_scanner.service.streams import StreamCache

    streams = StreamCache()
    native = NativeSettables(_Resolver(), "Exp", read_fields=_Reader({}))
    service = ScannerService(
        DemoQueueClient(streams, period=0),
        DemoResolver(),
        experiment="Exp",
        identity="test",
        streams=streams,
        settables=DbSettables("Exp", db=_Db({}), native=native),
    )
    assert service._readback_source()._native is native


def test_a_native_axis_expands_to_the_workers_binding() -> None:
    """The submit path binds nothing itself: expand_preset spells a native axis as the worker binds it."""
    from geecs_bluesky.qs_client.presets import scan_variable_reference

    assert scan_variable_reference("U_Velmex:m1") == "U_Velmex.m1"
    assert scan_variable_reference("U_S1H:current") == "U_S1H.current"


def test_the_ca_thread_reads_a_batch_and_marks_a_non_answer_none(monkeypatch) -> None:
    from geecs_scanner.service.native_settables import _CaThread

    class _Nothing:
        ok = False

    class _Str(str):
        ok = True

    seen: dict = {}

    async def caget(pvs, **kw):
        seen.update(pvs=pvs, **kw)
        return [_Str("mm"), _Value(150.0), _Nothing()]

    mod = types.ModuleType("aioca")
    mod.caget = caget
    monkeypatch.setitem(sys.modules, "aioca", mod)
    out = _CaThread().read(["a.EGU", "a.HLM", "b.EGU"], timeout=0.5)
    assert out == ["mm", 150.0, None]
    assert seen["pvs"] == ["a.EGU", "a.HLM", "b.EGU"] and seen["throw"] is False
