"""The native devices' scan axes, from the registry and the family files (#1467)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

from geecs_schemas import NativeDevices, load_families

from geecs_scanner.service.native_axes import native_axes

_REGISTRY = {
    "schema_version": 1,
    "devices": {
        "U_S1H": {"kind": "setpoint_device", "settables": {"current": {}}},
        "U_Velmex": {"kind": "epics_motor", "axes": ["m1"]},
        "UC_Cam": {"kind": "aravis_camera", "trigger_source": "software"},  # no axis
    },
}


def test_axes_and_their_pvs_come_from_the_family_files() -> None:
    axes = native_axes(NativeDevices.model_validate(_REGISTRY), "Exp")
    assert [(a.device, a.variable, a.axis, a.role, a.readback_pv) for a in axes] == [
        ("U_S1H", "current", None, "current_sp", "exp:u_s1h:current"),
        ("U_Velmex", "m1", "m1", "val", "exp:u_velmex:m1.RBV"),
    ]


def test_a_family_with_another_setpoint_record_is_followed() -> None:
    """The FAST-PS writes current_ramp:SP and reads current: the family says so, not a rule here."""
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
    assert load_families()["fastps"].role(axis.role).write_suffix == "current_ramp:SP"
    assert axis.readback_pv == "exp:u_fps:current"


def test_an_open_loop_settable_is_an_axis_reading_the_record_it_writes() -> None:
    """The gas jet's Ao2: no role reads it back, so its readback is the value commanded."""
    from geecs_bluesky.qs_client.presets import scan_variable_reference

    doc = {
        "schema_version": 1,
        "devices": {
            "U_HP_Daq": {
                "kind": "setpoint_device",
                "template": "niusb_621x",
                "settables": {"Ao2": {"confirm": "none", "settle": 1.0}},
            }
        },
    }
    (axis,) = native_axes(NativeDevices.model_validate(doc), "Exp")
    assert (axis.device, axis.variable) == ("U_HP_Daq", "Ao2")
    assert (axis.role, axis.readback_pv) == ("ao2", "exp:u_hp_daq:Ao2")
    assert scan_variable_reference("U_HP_Daq:Ao2") == "U_HP_Daq.ao2"


def test_a_native_axis_expands_to_the_workers_binding() -> None:
    """The submit path binds nothing itself: expand_preset spells a native axis as the worker binds it."""
    from geecs_bluesky.qs_client.presets import scan_variable_reference

    assert scan_variable_reference("U_Velmex:m1") == "U_Velmex.m1"
    assert scan_variable_reference("U_S1H:current") == "U_S1H.current"


def test_the_ca_thread_reads_ctrl_in_one_batch_and_fails_open(monkeypatch) -> None:
    from geecs_scanner.service.ca_thread import CaThread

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
    reader = CaThread()
    out = reader.read_ctrl(["a.VAL", "b:SP"])
    assert out[0].units == "mm" and out[1] is None  # a silent PV is None
    assert seen["pvs"] == ["a.VAL", "b:SP"] and seen["format"] == "FORMAT_CTRL"
    assert seen["throw"] is False and seen["timeout"] == 1.0
    assert reader.read_ctrl(["broken"]) == [
        None
    ]  # a failed read fails open, never a 500
