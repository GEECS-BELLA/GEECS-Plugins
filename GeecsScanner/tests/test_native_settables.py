"""Native EPICS devices in the axis picker (#1467): the registry's axes beside the DB's."""

from __future__ import annotations

import sys
import types

import pytest
from types import SimpleNamespace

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


def _ctrl(units, low, high):
    """What a FORMAT_CTRL read answers: the value with its units and control limits."""
    return SimpleNamespace(units=units, lower_ctrl_limit=low, upper_ctrl_limit=high)


#: Each setpoint PV's control metadata (an ao's DRVL/DRVH, a motor's .VAL: LLM/HLM).
_IOC = {
    "exp:u_s1h:current:SP": _ctrl("A", -8.0, 8.0),
    "exp:u_velmex:m1.VAL": _ctrl("mm", 0.0, 150.0),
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
    native = NativeSettables(resolver or _Resolver(), "Exp", read_ctrl=reader)
    return DbSettables("Exp", db=_Db(db_rows or {}), native=native)


def test_axes_and_their_pvs_come_from_the_family_files() -> None:
    axes = native_axes(NativeDevices.model_validate(_REGISTRY), "Exp")
    assert [(a.device, a.variable, a.readback_pv, a.setpoint_pv) for a in axes] == [
        ("U_S1H", "current", "exp:u_s1h:current", "exp:u_s1h:current:SP"),
        ("U_Velmex", "m1", "exp:u_velmex:m1.RBV", "exp:u_velmex:m1.VAL"),
    ]


def test_a_family_with_another_setpoint_record_is_followed() -> None:
    """The FAST-PS writes current_ramp:SP beside current: the family says so, not a rule here."""
    doc = {
        "schema_version": 1,
        "devices": {
            "U_FPS": {
                "kind": "setpoint_device",
                "template": "fastps",
                "settables": {"current": {}},
            }
        },
    }
    (axis,) = native_axes(NativeDevices.model_validate(doc), "Exp")
    assert axis.setpoint_pv == "exp:u_fps:current_ramp:SP"
    assert axis.readback_pv == "exp:u_fps:current"


def test_native_rows_carry_the_setpoints_units_and_limits() -> None:
    reader = _Reader(_IOC)
    out = _source(reader).settables()
    by_name = {s.name: s for s in out.items}
    assert set(by_name) == {"U_S1H:current", "U_Velmex:m1"} and out.detail == ""
    supply, stage = by_name["U_S1H:current"], by_name["U_Velmex:m1"]
    assert (supply.units, supply.min, supply.max) == ("A", -8.0, 8.0)
    assert (stage.units, stage.min, stage.max) == ("mm", 0.0, 150.0)
    assert supply.device == "U_S1H" and supply.variable == "current"
    # one batch, the setpoint PVs: the record the write goes to bounds it
    assert reader.asked == [["exp:u_s1h:current:SP", "exp:u_velmex:m1.VAL"]]


def test_equal_limits_are_no_limits() -> None:
    reader = _Reader({**_IOC, "exp:u_velmex:m1.VAL": _ctrl("mm", 0.0, 0.0)})
    stage = {s.name: s for s in _source(reader).settables().items}["U_Velmex:m1"]
    assert stage.units == "mm" and stage.min is None and stage.max is None


def test_units_follow_the_schema_and_limits_canopys_gate() -> None:
    """A record's EGU wins (Role.units: "where the record carries none"); the role's limits win (the gate's order)."""
    from geecs_scanner.service.native_settables import NativeAxis, _metadata

    axis = NativeAxis("D", "x", "rb", "sp", units="V", limits=(-1.0, 1.0))
    assert _metadata(axis, _ctrl("A", -8.0, 8.0)) == ("A", -1.0, 1.0)
    assert _metadata(axis, _ctrl("", -8.0, 8.0))[0] == "V"  # the record carries none
    assert _metadata(axis, None) == ("V", -1.0, 1.0)  # its IOC did not answer


def test_a_down_ioc_still_lists_its_axis_and_every_request_reads_afresh() -> None:
    reader = _Reader({k: v for k, v in _IOC.items() if "velmex" not in k})
    src = _source(reader)
    stage = {s.name: s for s in src.settables().items}["U_Velmex:m1"]
    assert (stage.units, stage.min, stage.max) == ("", None, None)
    reader.answers.update(_IOC)  # the IOC comes back
    stage = {s.name: s for s in src.settables().items}["U_Velmex:m1"]
    assert (stage.units, stage.max) == ("mm", 150.0)
    reader.answers["exp:u_velmex:m1.VAL"] = _ctrl("mm", 0.0, 120.0)  # HLM moved live
    stage = {s.name: s for s in src.settables().items}["U_Velmex:m1"]
    assert stage.max == 120.0  # never stale


def test_a_changed_registry_is_followed() -> None:
    resolver = _Resolver()
    src = _source(_Reader(_IOC), resolver)
    src.settables()
    resolver.doc = {
        "schema_version": 1,
        "devices": {"U_Velmex": {"kind": "epics_motor", "axes": ["m1", "m2"]}},
    }
    assert [s.name for s in src.settables().items] == ["U_Velmex:m1", "U_Velmex:m2"]
    assert resolver.reads == 2  # re-read per request


def test_native_rows_sort_with_the_db_rows() -> None:
    db = {"U_Hexapod": [_db_row("xpos", alias="Hexapod X"), _db_row("zpos")]}
    names = [s.name for s in _source(_Reader(_IOC), db_rows=db).settables().items]
    assert names == ["U_Hexapod:xpos", "U_Hexapod:zpos", "U_S1H:current", "U_Velmex:m1"]


def test_a_registry_alias_lists_its_axis_first_with_the_dbs() -> None:
    """The registry's aliases are the DB's per-instance alias for a native axis: alias-first, beside the name."""
    doc = {
        "schema_version": 1,
        "devices": {
            "U_S1H": {"kind": "setpoint_device", "settables": {"current": {}}},
            "U_Velmex": {
                "kind": "epics_motor",
                "axes": ["m1"],
                "aliases": {"m1": "Jet_X (mm)"},
            },
        },
    }
    db = {"U_Hexapod": [_db_row("xpos", alias="Hexapod X"), _db_row("zpos")]}
    items = _source(_Reader(_IOC), _Resolver(doc), db_rows=db).settables().items
    assert [(s.name, s.alias) for s in items] == [
        ("U_Hexapod:xpos", "Hexapod X"),
        ("U_Velmex:m1", "Jet_X (mm)"),
        ("U_Hexapod:zpos", ""),
        ("U_S1H:current", ""),
    ]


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
    native = NativeSettables(object(), "Exp", read_ctrl=_Reader({}))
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
    native = NativeSettables(_Resolver(), "Exp", read_ctrl=_Reader({}))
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
    native = NativeSettables(_Resolver(), "Exp", read_ctrl=_Reader({}))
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


def test_the_ca_thread_reads_ctrl_in_one_batch_and_fails_open(monkeypatch) -> None:
    from geecs_scanner.service.native_settables import _CaThread

    class _Nothing:
        ok = False

    seen: dict = {}

    async def caget(pvs, **kw):
        seen.update(pvs=pvs, **kw)
        if pvs == ["broken"]:
            raise RuntimeError("CA context gone")
        return [SimpleNamespace(ok=True, units="mm"), _Nothing()]

    mod = types.ModuleType("aioca")
    mod.caget, mod.FORMAT_CTRL = caget, "FORMAT_CTRL"
    monkeypatch.setitem(sys.modules, "aioca", mod)
    reader = _CaThread()
    out = reader.read_ctrl(["a.VAL", "b:SP"])
    assert out[0].units == "mm" and out[1] is None  # a silent PV is None
    assert seen["pvs"] == ["a.VAL", "b:SP"] and seen["format"] == "FORMAT_CTRL"
    assert seen["throw"] is False and seen["timeout"] == 1.0
    assert reader.read_ctrl(["broken"]) == [
        None
    ]  # a failed read fails open, never a 500


def test_a_failed_first_registry_read_is_tried_again(monkeypatch) -> None:
    import asyncio

    resolver = _Resolver(error=OSError("share not mounted"))
    native = NativeSettables(resolver, "Exp", read_ctrl=_Reader({}))
    assert asyncio.run(native.readback_pv("U_Velmex", "m1")) is None
    resolver.error = None  # the share is back
    pv = asyncio.run(native.readback_pv("U_Velmex", "m1"))
    assert pv == "exp:u_velmex:m1.RBV" and resolver.reads == 2


def test_the_readback_follows_a_registry_change_without_a_list_request() -> None:
    """#1468 P2: an axis added after the first read reads its .RBV, never the bare record (.VAL)."""
    import asyncio

    resolver = _Resolver()
    native = NativeSettables(resolver, "Exp", read_ctrl=_Reader({}))
    assert asyncio.run(native.readback_pv("U_Velmex", "m1")) == "exp:u_velmex:m1.RBV"
    resolver.doc = {
        "schema_version": 1,
        "devices": {"U_Velmex": {"kind": "epics_motor", "axes": ["m1", "m2"]}},
    }  # the configurator's apply, no /api/settables in between
    assert asyncio.run(native.readback_pv("U_Velmex", "m2")) == "exp:u_velmex:m2.RBV"
    resolver.error = OSError("share blip")  # a failed read keeps the last good map
    assert asyncio.run(native.readback_pv("U_Velmex", "m2")) == "exp:u_velmex:m2.RBV"


# ------------------------------------------------- scan variables, judged
_CATALOG = {
    "variables": {
        "Slit": {"target": "U_S2V:Current", "kind": "motor"},  # a DB settable
        "Stage": {"target": "U_Velmex:m1", "kind": "setpoint"},  # a native axis
        "Stale stage": {"target": "U_Velmex:Position.Ch1", "kind": "motor"},
        "Bump": {
            "kind": "pseudo",
            "mode": "absolute",
            "targets": [{"target": "U_S2V:Current", "forward": "composite_var"}],
        },
        "Native bump": {
            "kind": "pseudo",
            "mode": "absolute",
            "targets": [{"target": "U_Velmex:m1", "forward": "composite_var"}],
        },
    }
}


def _judged(*, db=None, resolver=None, ctrl=None) -> dict:
    from geecs_schemas import ScanVariables

    from geecs_scanner.service import ScannerService
    from geecs_scanner.service.demo import DemoQueueClient, DemoResolver
    from geecs_scanner.service.streams import StreamCache

    class _Catalog(DemoResolver):
        def scan_variable_catalog(self):
            return ScanVariables.model_validate(_CATALOG)

    streams = StreamCache()
    reader = ctrl if ctrl is not None else _Reader(_IOC)
    native = NativeSettables(resolver or _Resolver(), "Exp", read_ctrl=reader)
    rows = {"U_S2V": [_db_row("Current")]}
    service = ScannerService(
        DemoQueueClient(streams, period=0),
        _Catalog(),
        experiment="Exp",
        identity="test",
        streams=streams,
        settables=DbSettables("Exp", db=db or _Db(rows), native=native),
    )
    return {v.name: v for v in service.scan_variables()}


def test_a_catalog_entry_naming_no_listed_settable_is_not_scannable() -> None:
    """The LabVIEW name left behind when a device moved native: the worker refuses it."""
    rows = _judged()
    assert rows["Slit"].scannable and rows["Stage"].scannable and rows["Bump"].scannable
    stale = rows["Stale stage"]
    assert not stale.scannable and "U_Velmex:Position.Ch1" in stale.reason
    native_bump = rows["Native bump"]
    assert not native_bump.scannable and "native device" in native_bump.reason


def test_the_judgement_reads_no_ca() -> None:
    reader = _Reader(_IOC)
    _judged(ctrl=reader)
    assert reader.asked == []


@pytest.mark.parametrize("broken", ["db", "registry"])
def test_an_unreadable_list_judges_nothing(broken) -> None:
    """Half a list would call a good entry stale: every entry stays scannable."""

    class _DownDb:
        def get_experiment_device_variables(self, experiment):
            raise RuntimeError("DB unreachable")

    if broken == "db":
        rows = _judged(db=_DownDb())
    else:
        rows = _judged(resolver=_Resolver(error=ValueError("bad registry")))
    assert all(v.scannable and v.reason is None for v in rows.values())
