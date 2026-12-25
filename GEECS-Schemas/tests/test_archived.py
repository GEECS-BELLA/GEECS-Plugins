"""The one rule for which of a native device's values are kept, and which a scan reads on every shot."""

from geecs_schemas import NativeDevices, PanelDevices, load_families
from geecs_schemas.epics.archived import (
    archived_roles,
    read_every_shot,
    served_devices,
)

FAMILIES = load_families()


def served(registry=None, panels=None, owned=()):
    return served_devices(
        NativeDevices.model_validate({"devices": registry or {}}),
        PanelDevices.model_validate({"devices": panels or {}}),
        prefix_of=lambda name: f"exp:{name.lower()}:",
        db_owner=lambda name: name if name in owned else None,
        families=FAMILIES,
    )


def shot_roles(template: str) -> set[str]:
    return {r.name for r in archived_roles(FAMILIES[template], None) if read_every_shot(r)}  # fmt: skip


def test_a_shot_reads_a_supplys_measurements_and_never_its_setpoint_or_bits() -> None:
    assert shot_roles("easydriver") == {"current", "voltage"}


def test_a_commanded_value_no_readback_reports_is_read_every_shot() -> None:
    """The gas jet's DAQ output: the command is the only word there is on the pressure."""
    jet = served(panels={"U_HP_Daq": {"family": "niusb_621x"}})
    assert "Ao2" in jet.devices[0].shot_records()


def test_a_cameras_settings_and_states_are_not_read_every_shot() -> None:
    """Its region of interest is of type readback, so it is; its exposure, trigger and lock are not."""
    kept = {r.name for r in archived_roles(FAMILIES["ad_camera_chain"], None)}
    assert {"exposure", "gain", "acquire", "lock"} <= kept
    assert not {"exposure", "gain", "acquire", "lock"} & shot_roles("ad_camera_chain")


def test_a_devices_own_archive_choices_reach_the_shot() -> None:
    entry = {"family": "easydriver", "no_archive": ["voltage"]}
    assert served(panels={"U_S": entry}).devices[0].shot_records() == ["current"]
    entry = {"family": "easydriver", "omit": ["voltage"]}
    assert served(panels={"U_S": entry}).devices[0].shot_records() == ["current"]


def test_a_per_axis_devices_records_carry_the_axis() -> None:
    motor = {"U_ESP": {"kind": "epics_motor", "axes": ["x", "y"]}}
    assert served(motor).devices[0].shot_records() == ["x.RBV", "y.RBV"]


def test_who_is_served_and_who_is_left_out() -> None:
    motor = {"kind": "epics_motor", "axes": ["x"]}
    supply = {"family": "easydriver"}
    out = served(
        {"U_Moved": motor, "U_Doubled": motor, "U_Drift": motor},
        {
            "U_Drift": supply,  # another family than the registry's
            "U_Panel": supply,
            "U_Bench": {"family": "easydriver", "prefix": "bench:b1:"},
            "U_Lab": supply,  # still the DB's
        },
        owned={"U_Doubled", "U_Lab"},
    )
    assert [(d.name, d.prefix) for d in out.devices] == [
        ("U_Moved", "exp:u_moved:"),
        ("U_Panel", "exp:u_panel:"),
        ("U_Bench", "bench:b1:"),
    ]
    assert len(out.conflicts) == 1 and out.conflicts[0].startswith("U_Doubled")
    assert len(out.unresolved) == 1 and out.unresolved[0].startswith("U_Drift")
    assert len(out.skipped) == 1 and out.skipped[0].startswith("U_Lab")
