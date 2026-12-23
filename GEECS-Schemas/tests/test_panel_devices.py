"""PanelDevices: per-device panel data round-trips and is checked against its family."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from pydantic import ValidationError

from geecs_schemas import (
    SCHEMA_REGISTRY,
    DeviceNames,
    FamilyFile,
    NativeDevices,
    PanelDevice,
    PanelDevices,
    alias_axis_problems,
    load_families,
)
from test_family_file import TINY

#: The tiny family under two names: one with actions, one per-axis without.
FAMILIES = {
    "tiny": FamilyFile.model_validate(TINY),
    "axes": FamilyFile.model_validate(
        {**copy.deepcopy(TINY), "template": "axes", "per_axis": True, "actions": {}}
    ),
}

DOC = {
    "schema_version": 1,
    "devices": {
        "U_Tiny": {
            "family": "tiny",
            "prefix": "bench:tiny1:",
            "roles": {"level_sp": "level_ramp:SP"},
            "labels": {"fault": "chiller flow"},
            "allow": ["fire", "stop", "level"],
            "note": "On the bench.",
            "archive": ["mean"],
        },
        "U_Stage": {"family": "axes", "axes": ["m1", "m2"]},
    },
}


def doc() -> dict:
    """A fresh, mutable copy of :data:`DOC`."""
    return copy.deepcopy(DOC)


def validate(document: dict) -> PanelDevices:
    """Validate against the tiny families."""
    return PanelDevices.model_validate(document, context={"families": FAMILIES})


def test_it_is_a_registered_document() -> None:
    assert SCHEMA_REGISTRY["panel_devices"] is PanelDevices


def test_a_document_round_trips() -> None:
    devices = validate(doc())
    assert validate(devices.model_dump()) == devices
    assert devices.families() == {"U_Tiny": "tiny", "U_Stage": "axes"}


def test_resolve_applies_the_devices_differences() -> None:
    device = validate(doc()).devices["U_Tiny"]
    roles = {r.name: r for r in device.resolve(FAMILIES["tiny"])}
    assert roles["level_sp"].suffix == "level_ramp:SP"
    assert roles["fault"].label == "chiller flow"
    assert roles["mean"].archive and roles["level_sp"].archive
    assert not roles["level"].archive
    assert roles["level"].suffix == "level"  # not overridden: the family's own


def test_allowed_actions_are_the_familys_within_allow() -> None:
    devices = validate(doc())
    tiny = FAMILIES["tiny"]
    assert devices.devices["U_Tiny"].allowed_actions(tiny) == ["fire", "stop", "level"]
    unrestricted = devices.devices["U_Tiny"].model_copy(update={"allow": None})
    assert unrestricted.allowed_actions(tiny) == ["fire", "stop", "level", "acquire"]


def test_an_omitted_role_is_gone_with_its_actions() -> None:
    d = doc()
    d["devices"]["U_Tiny"].update(
        omit=["trace", "level_sp"], allow=["fire", "stop"], roles={}
    )
    device = validate(d).devices["U_Tiny"]
    names = [r.name for r in device.resolve(FAMILIES["tiny"])]
    assert "trace" not in names and "level_sp" not in names
    unrestricted = device.model_copy(update={"allow": None})
    assert unrestricted.allowed_actions(FAMILIES["tiny"]) == ["fire", "stop", "acquire"]


def test_a_device_hazard_is_applied() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["hazard"] = ["level_sp"]
    roles = {r.name: r for r in validate(d).devices["U_Tiny"].resolve(FAMILIES["tiny"])}
    assert roles["level_sp"].confirm == "hazard"
    assert roles["fire"].confirm == "hazard"  # the family's own stays
    assert roles["stop"].confirm is None


def test_a_resolved_role_shares_nothing_with_the_family() -> None:
    device = validate(doc()).devices["U_Tiny"]
    resolved = {r.name: r for r in device.resolve(FAMILIES["tiny"])}
    family_role = FAMILIES["tiny"].role("level_sp")
    assert resolved["level_sp"].fields == family_role.fields
    assert resolved["level_sp"].fields is not family_role.fields


def _refused(document: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        validate(document)


def test_a_family_must_exist() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["family"] = "tinny"
    _refused(d, "no family 'tinny'")


@pytest.mark.parametrize(
    "key, value",
    [
        ("roles", {"levl": "x"}),
        ("labels", {"falt": "x"}),
        ("archive", ["meen"]),
        ("no_archive", ["meen"]),
        ("omit", ["falt"]),
        ("hazard", ["levl"]),
    ],
)
def test_an_overridden_relabelled_or_archived_role_exists(
    key: str, value: object
) -> None:
    d = doc()
    d["devices"]["U_Tiny"][key] = value
    _refused(d, f"{key} names role")


def test_an_allowed_action_keeps_its_roles() -> None:
    d = doc()
    d["devices"]["U_Tiny"].update(omit=["level_sp"], roles={})
    _refused(d, r"allows 'level' but omits its role\(s\) \['level_sp'\]")


def test_an_omitted_role_is_not_one_a_kept_role_needs() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["omit"] = ["counter"]
    _refused(d, "omits 'counter', which 'mean' needs")


def test_a_hazard_is_on_a_writable_role() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["hazard"] = ["level"]
    _refused(d, r"hazard on read-only role\(s\) \['level'\]")


def test_a_role_on_two_records_is_not_overridden() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["roles"] = {"acquire": "cam2:Acquire_RBV"}
    _refused(d, "read and write two records")


def test_an_omission_never_leaves_an_action_without_what_it_requires() -> None:
    d = doc()
    d["devices"]["U_Tiny"].update(omit=["stop"], allow=None)
    _refused(d, r"'fire' would be available without \['stop'\]")


def test_an_omitted_role_is_not_also_configured() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["omit"] = ["fault"]
    _refused(d, r"omits role\(s\) \['fault'\] it also configures")


def test_an_archive_opt_out_removes_a_familys_archived_role() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["no_archive"] = ["level_sp"]
    roles = {r.name: r for r in validate(d).devices["U_Tiny"].resolve(FAMILIES["tiny"])}
    assert not roles["level_sp"].archive and roles["mean"].archive


def test_a_role_is_not_both_archived_and_not() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["no_archive"] = ["mean"]
    _refused(d, r"\['mean'\] both archived and not archived")


def test_an_ioc_is_named_as_its_compose_file_names_it() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["ioc"] = "tiny-ioc1"
    assert validate(d).devices["U_Tiny"].ioc == "tiny-ioc1"
    d["devices"]["U_Tiny"]["ioc"] = "tiny:ioc"
    _refused(d, "String should match pattern")


def test_an_allowed_action_exists() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["allow"] = ["stop", "launch"]
    _refused(d, r"unknown action\(s\) \['launch'\]")


def test_an_allowed_action_brings_what_it_requires() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["allow"] = ["fire"]
    _refused(d, r"allowing 'fire' needs \['stop'\]")


def test_allow_needs_a_family_with_actions() -> None:
    d = doc()
    d["devices"]["U_Stage"]["allow"] = ["stop"]
    _refused(d, "has no actions to allow")


def test_axes_need_a_per_axis_family() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["axes"] = ["x"]
    _refused(d, "has no axes")


def test_an_override_may_not_make_two_roles_read_one_record() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["roles"] = {"level_sp": "level"}
    _refused(d, "read suffixes must be unique")


@pytest.mark.parametrize("name", ["a/b", "a b", "..", "50%"])
def test_a_device_name_is_one_url_segment(name: str) -> None:
    d = doc()
    d["devices"][name] = d["devices"].pop("U_Stage")
    _refused(d, "is not one URL path segment")


def test_a_prefix_ends_in_a_colon() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["prefix"] = "bench:tiny1"
    _refused(d, "String should match pattern")


def test_a_file_validates_against_the_installed_families(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    path = tmp_path / "panel_devices.yaml"
    path.write_text(
        "devices:\n"
        "  U_ChicaneInner:\n"
        "    family: fastps\n"
        "    prefix: 'undulator:fpstest1:'\n"
        "    labels: {interlock_1: chiller flow}\n"
        "    allow: [current, output, reset]\n"
    )
    devices = PanelDevices.from_path(path)
    fastps = load_families()["fastps"]
    assert devices.devices["U_ChicaneInner"].allowed_actions(fastps) == [
        "current",
        "output",
        "reset",
    ]
    path.write_text("devices:\n  U_X: {family: motor_record, allow: [move]}\n")
    with pytest.raises(ValidationError, match=r"allowing 'move' needs \['stop'\]"):
        PanelDevices.from_path(path)


def test_the_6210_is_the_621x_family_less_its_outputs() -> None:
    """The 6210 has the 6211's records less Ao1-2: its one model-level omit."""
    daq = load_families()["niusb_621x"]
    doc = {"devices": {"U_Daq": {"family": "niusb_621x", "omit": ["ao1", "ao2"]}}}
    device = PanelDevices.model_validate(doc).devices["U_Daq"]
    assert {r.name for r in device.resolve(daq)} == set(daq.role_names()) - {
        "ao1",
        "ao2",
    }


def test_each_delay_generator_model_omits_what_it_lacks() -> None:
    """The contract's per-model gaps (geecs-epics docs/delaygen-contract.md, its per-model table) resolve as each model's omit.

    The lists are copied by hand from that table, as the 6210's is from the
    6211's (above): the test holds that they name the family's roles and leave
    the rest, not that they match the IOC, which geecs-epics' own test holds.
    """
    dg = load_families()["delay_generator"]
    dg535 = [f"{c}_{s}" for c in "efgh" for s in ("delay", "delay_tol", "reference")]
    dg535 += [f"{o}_{s}" for o in ("ef", "gh") for s in ("amplitude", "offset", "polarity", "load", "mode")]  # fmt: skip
    dg535 += ["ab_polarity", "cd_polarity", "error_message"]
    dg645 = [f"{o}_{s}" for o in ("a", "b", "c", "d") for s in ("amplitude", "offset", "polarity")]  # fmt: skip
    dg645 += [f"{o}_{s}" for o in ("t0", "a", "b", "ab", "c", "d", "cd", "ef", "gh") for s in ("load", "mode")]  # fmt: skip
    dg645 += ["trigger_slope", "trigger_load"]
    for name, omit in (("U_DG535", dg535), ("U_DG645", dg645)):
        doc = {"devices": {name: {"family": "delay_generator", "omit": omit}}}
        device = PanelDevices.model_validate(doc).devices[name]
        assert {r.name for r in device.resolve(dg)} == set(dg.role_names()) - set(omit)


def test_a_daq_wiring_one_output_serves_that_output_alone() -> None:
    """A device that wires one AO omits every other channel: its page draws that output and the unit's state, its label and hazard its own."""
    daq = load_families()["niusb_621x"]
    channels = [r.name for r in daq.roles if r.name[:2] in ("ai", "ao", "bi", "bo")]
    doc = {"devices": {"U_Jet": {"family": "niusb_621x", "omit": [c for c in channels if c != "ao1"],
                                 "labels": {"ao1": "jet pressure"}, "hazard": ["ao1"]}}}  # fmt: skip
    device = PanelDevices.model_validate(doc).devices["U_Jet"]
    kept = {r.name: r for r in device.resolve(daq)}
    assert set(kept) == {
        "connected",
        "last_error",
        "model",
        "serial",
        "firmware",
        "ao1",
    }
    assert (kept["ao1"].label, kept["ao1"].confirm) == ("jet pressure", "hazard")
    # a digital output kept without its readback is refused: the page would show no state for it
    doc["devices"]["U_Jet"]["omit"] = [
        c for c in channels if c not in ("ao1", "bo1", "bo1_rbv")
    ]
    PanelDevices.model_validate(doc)
    doc["devices"]["U_Jet"]["omit"].append("bo1_rbv")
    with pytest.raises(ValidationError, match=r"omits 'bo1_rbv', which 'bo1' needs"):
        PanelDevices.model_validate(doc)


def test_a_relay_unit_labels_and_guards_what_each_relay_drives() -> None:
    """A 6525 device names each relay for what it drives and marks it a hazard; keeping a relay keeps its readback."""
    relays = load_families()["niusb_6525"]
    doc = {"devices": {"U_Plungers": {"family": "niusb_6525",
                                      "labels": {"bo1": "VisaPlunger8"}, "hazard": [f"bo{n}" for n in range(1, 9)]}}}  # fmt: skip
    device = PanelDevices.model_validate(doc).devices["U_Plungers"]
    kept = {r.name: r for r in device.resolve(relays)}
    assert (kept["bo1"].label, kept["bo1"].confirm) == ("VisaPlunger8", "hazard")
    doc["devices"]["U_Plungers"]["omit"] = ["bo1_rbv"]
    with pytest.raises(ValidationError, match=r"omits 'bo1_rbv', which 'bo1' needs"):
        PanelDevices.model_validate(doc)


# ---- a feedback loop's camera: the raw frame its page draws its position and target on
def _loops(**row: object) -> PanelDevices:
    doc = {"devices": {"stab": {"family": "loop_contract", "prefix": "bench:stab:", "axes": ["x", "y"], **row}}}  # fmt: skip
    return PanelDevices.model_validate(doc, context={"families": load_families()})


def test_a_loop_may_name_the_camera_whose_frame_its_page_draws() -> None:
    assert _loops().devices["stab"].camera is None
    assert _loops(camera="UC_GhostFocus").devices["stab"].camera == "UC_GhostFocus"
    assert load_families()["loop_contract"].kind == "feedback_loop"


@pytest.mark.parametrize(
    "row, why",
    [
        ({"camera": "UC_GhostFocus", "axes": ["z"]}, "a camera's frame needs two axes"),
        ({"camera": "stab"}, "a loop is not its own camera"),
        ({"camera": "a/b"}, "camera"),
    ],
)
def test_a_loops_camera_needs_two_axes_and_another_device(row: dict, why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        _loops(**row)


def test_only_a_feedback_loop_or_a_live_wavefront_names_a_camera() -> None:
    d = doc()
    d["devices"]["U_Tiny"]["camera"] = "Cam1"
    _refused(d, "only a feedback loop, a live wavefront or a live FROG names a camera")


def test_a_live_frog_names_its_two_cameras_each_another_device() -> None:
    """A GRENOUILLE is three devices: the pulse's panel entry names the trace's camera and the beam's."""

    def frog(family: str = "live_frog", **row: object) -> PanelDevice:
        entry = {"family": family, "prefix": "bench:frog:", **row}
        return PanelDevices.model_validate({"devices": {"frog": entry}}, context={"families": load_families()}).devices["frog"]  # fmt: skip

    both = frog(camera="U_Trace", beam_camera="U_Beam")
    assert (both.camera, both.beam_camera) == ("U_Trace", "U_Beam")
    assert frog(camera="U_Trace").beam_camera is None
    for row in ({"beam_camera": "frog"}, {"camera": "U_Beam", "beam_camera": "U_Beam"}):
        with pytest.raises(ValidationError, match="its beam camera is another device"):
            frog(**row)
    with pytest.raises(ValidationError, match="a live FROG is not its own camera"):
        frog(camera="frog")
    with pytest.raises(ValidationError, match="only a live FROG names a beam camera"):
        frog("live_wavefront", beam_camera="U_Beam")


def test_a_live_wavefront_names_its_sensors_camera_and_never_itself() -> None:
    """A HASO is two IOCs: the wavefront's panel entry names the camera, which needs no axes as a loop's does."""

    def wave(**row: object) -> PanelDevices:
        entry = {"family": "live_wavefront", "prefix": "bench:haso:", **row}
        return PanelDevices.model_validate({"devices": {"haso": entry}}, context={"families": load_families()})  # fmt: skip

    assert wave().devices["haso"].camera is None
    assert wave(camera="U_Haso").devices["haso"].camera == "U_Haso"
    with pytest.raises(ValidationError, match="a live wavefront is not its own camera"):
        wave(camera="haso")
    with pytest.raises(ValidationError, match="only a feedback loop names an analysis"):
        wave(analysis="an")


# ---- a feedback loop's analysis: the live analysis its page shows beside it
def _with_analysis(**more: object) -> dict:
    return {"devices": {"stab": {"family": "loop_contract", "prefix": "bench:stab:", "axes": ["x", "y"], "analysis": "an"},
                        "an": {"family": "live_analysis", "prefix": "bench:an:"}, **more}}  # fmt: skip


def _checked(d: dict) -> PanelDevices:
    return PanelDevices.model_validate(d, context={"families": load_families()})


def test_a_loop_may_name_the_live_analysis_it_steers_on() -> None:
    assert _loops().devices["stab"].analysis is None
    assert _checked(_with_analysis()).devices["stab"].analysis == "an"


def test_a_loops_analysis_is_a_live_analysis_of_the_same_file() -> None:
    d = _with_analysis()
    del d["devices"]["an"]
    with pytest.raises(ValidationError, match="its analysis 'an' is not a device of this file"):  # fmt: skip
        _checked(d)
    d = _with_analysis(an={"family": "loop_contract", "prefix": "bench:an:", "axes": ["x"]})  # fmt: skip
    with pytest.raises(ValidationError, match="its analysis 'an' is no live analysis"):
        _checked(d)
    d = _with_analysis()
    d["devices"]["stab"]["analysis"] = "stab"
    with pytest.raises(ValidationError, match="a loop is not its own analysis"):
        _checked(d)


def test_only_a_feedback_loop_names_an_analysis() -> None:
    d = _with_analysis()
    d["devices"]["an"]["analysis"] = "stab"
    with pytest.raises(ValidationError, match="only a feedback loop names an analysis"):
        _checked(d)


# What operators call a device: description, aliases, labels (decision 2 of
# the names arc: one home per device, this file).


def _named(**row) -> dict:
    d = doc()
    d["devices"]["U_Stage"].update(row)
    return d


def test_names_are_one_lookup() -> None:
    """A device's description, aliases and own labels come back together; an unlisted device has none."""
    d = _named(description="Mirror mount on the jet.", aliases={"m2": "Jet_Y (mm)"})
    devices = validate(d)
    names = devices.names("U_Stage")
    assert names == DeviceNames("Mirror mount on the jet.", {"m2": "Jet_Y (mm)"}, {})
    assert devices.names("U_Tiny").labels == {"fault": "chiller flow"}
    assert devices.names("U_Nobody") == DeviceNames()
    assert validate(devices.model_dump()) == devices


def test_unset_names_are_not_written() -> None:
    """A row with no description or aliases dumps none, so a file stays readable to an older reader."""
    dumped = validate(doc()).model_dump(exclude_defaults=True)
    assert "description" not in dumped["devices"]["U_Stage"]
    assert "aliases" not in dumped["devices"]["U_Stage"]


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ({"aliases": {"m1": " "}}, "alias of 'm1' is blank or padded"),
        ({"aliases": {"m1": "Jet_X "}}, "alias of 'm1' is blank or padded"),
        ({"aliases": {"m1": "Jet\tX"}}, r"U\+0009"),
        ({"aliases": {"m1": "Jet\u00a0X"}}, r"U\+00A0"),
        ({"aliases": {"m1": "Jet\u2028X"}}, r"U\+2028"),
        ({"aliases": {"m1": "x" * 41}}, "41 characters, over 40"),
        ({"description": " Mirror."}, "description is blank or padded"),
        ({"description": "Mirror\nmount."}, r"U\+000A"),
        ({"description": "x" * 161}, "161 characters, over 160"),
    ],
)
def test_names_are_readable(row: dict, match: str) -> None:
    _refused(_named(**row), match)


def test_names_at_their_limits_and_with_punctuation_are_fine() -> None:
    devices = validate(_named(description="x" * 160, aliases={"m1": "Grating separation (um)", "m2": "y" * 40}))  # fmt: skip
    assert devices.names("U_Stage").aliases["m2"] == "y" * 40


def test_an_alias_names_one_axis_in_the_file() -> None:
    d = _named(aliases={"m1": "TargetIn"})
    d["devices"]["U_Other"] = {"family": "axes", "axes": ["m1"], "aliases": {"m1": "targetin"}}  # fmt: skip
    _refused(d, "alias 'targetin' names both U_Stage:m1 and U_Other:m1")


def _registry(**devices) -> NativeDevices:
    return NativeDevices.model_validate({"devices": devices})


def test_an_alias_names_a_scan_axis_of_the_registry_entry_or_the_row() -> None:
    """The registry's axes win for a device it lists; a bench device's are its row's; anything else has none."""
    native = _registry(
        U_Jet={"kind": "epics_motor", "axes": ["m1", "m2", "m3"]},
        U_Box={
            "kind": "setpoint_device",
            "template": "delay_generator",
            "settables": {"C:Delay_RBV": {"timeout": 10.0}},
            "readbacks": [],
            "status": [],
        },
    )
    d = _named(aliases={"m2": "Stage Y"})
    d["devices"]["U_Jet"] = {"family": "axes", "aliases": {"m3": "Jet_Z (mm)"}}
    d["devices"]["U_Box"] = {"family": "tiny", "aliases": {"C:Delay_RBV": "gaia lamp timing"}}  # fmt: skip
    panel = validate(d)
    assert alias_axis_problems(native, panel) == []
    d["devices"]["U_Jet"]["aliases"] = {"m4": "Jet_W"}
    d["devices"]["U_Stage"]["aliases"] = {"m3": "Stage Z"}
    d["devices"]["U_Tiny"]["aliases"] = {"level": "Level"}
    assert alias_axis_problems(native, validate(d)) == [
        "device 'U_Tiny': aliases name no scan axis: ['level'] (it has no scan axes)",
        "device 'U_Stage': aliases name no scan axis: ['m3'] (its axes are m1, m2)",
        "device 'U_Jet': aliases name no scan axis: ['m4'] (its axes are m1, m2, m3)",
    ]


def test_the_writable_roles_are_the_available_actions_or_every_writable_role() -> None:
    from geecs_schemas import PanelDevice, load_families, writable_roles

    motor, camera = (load_families()[t] for t in ("motor_record", "ad_camera_chain"))
    panel = PanelDevice(family="motor_record", allow=["move", "stop"])
    allowed = {r for a in ("move", "stop") for r in motor.actions[a].roles}
    assert writable_roles(motor, panel) == allowed < writable_roles(motor)
    every = {r.name for r in camera.roles if r.writable}
    assert writable_roles(camera) == every
    omits = PanelDevice(family="ad_camera_chain", omit=["gain"])
    assert writable_roles(camera, omits) == every - {"gain"}
