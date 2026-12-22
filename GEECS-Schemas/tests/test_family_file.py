"""FamilyFile: the installed families load, a tiny family round-trips, every rule bites."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from geecs_schemas import (
    SCHEMA_REGISTRY,
    FamilyFile,
    NativeDevice,
    NativeDevices,
    PanelDevices,
    load_families,
)
from geecs_schemas.epics import family as family_module
from geecs_schemas.epics.family import FamilyKind

#: A tiny family touching every link: a counter-judged statistic, a
#: setpoint with its readback, a parameter written beside its _RBV that
#: settles by that readback, a hazard command, a fault bit, an array.
TINY = {
    "schema_version": 1,
    "template": "tiny",
    "kind": "setpoint_device",
    "description": "A family small enough to read.",
    "roles": [
        {"name": "counter", "suffix": "ArrayCounter_RBV", "type": "counter", "label": "frames"},
        {"name": "flag", "suffix": "Compute", "type": "bit", "label": "computing"},
        {"name": "mean", "suffix": "Mean_RBV", "type": "readback", "label": "mean",
         "fresh_by": "counter", "computed_by": "flag"},
        {"name": "level", "suffix": "level", "type": "readback", "label": "level"},
        {"name": "level_sp", "suffix": "level:SP", "type": "setpoint", "label": "level setpoint",
         "writable": True, "readback": "level", "limits": [0, 10], "archive": True},
        {"name": "acquire", "suffix": "Acquire_RBV", "type": "enum", "label": "acquire",
         "writable": True, "write": "Acquire", "settled_by": "acquire", "locked": True},
        {"name": "fire", "suffix": "fire", "type": "command", "label": "fire",
         "writable": True, "confirm": "hazard"},
        {"name": "stop", "suffix": "stop", "type": "command", "label": "stop", "writable": True},
        {"name": "fault", "suffix": "fault", "type": "bit", "label": "fault", "fault": True},
        {"name": "trace", "suffix": "Trace", "type": "array", "label": "trace"},
    ],
    "actions": {
        "fire": {"label": "fire", "roles": ["fire"], "requires": ["stop"]},
        "stop": {"label": "stop", "roles": ["stop"]},
        "level": {"label": "level", "roles": ["level_sp"]},
        "acquire": {"label": "acquire", "roles": ["acquire"]},
    },
}  # fmt: skip


def tiny() -> dict:
    """A fresh, mutable copy of :data:`TINY`."""
    return copy.deepcopy(TINY)


def role(doc: dict, name: str) -> dict:
    """The role called *name* in a raw family document."""
    return next(r for r in doc["roles"] if r["name"] == name)


def test_it_is_a_registered_document() -> None:
    assert SCHEMA_REGISTRY["family_file"] is FamilyFile


def test_a_tiny_family_round_trips() -> None:
    family = FamilyFile.model_validate(tiny())
    again = FamilyFile.model_validate_json(family.model_dump_json())
    assert again == family
    assert family.role_names()[:3] == ["counter", "flag", "mean"]


def test_how_each_role_is_read_and_written() -> None:
    family = FamilyFile.model_validate(tiny())
    assert family.role("mean").read_mode == "monitor"
    assert family.role("trace").read_mode == "on_request"
    assert (
        family.role("fire").read_mode == "never"
    )  # a command's record is pressed, not read
    assert family.role("acquire").write_suffix == "Acquire"
    assert family.role("level_sp").write_suffix == "level:SP"
    assert family.role("level").write_suffix is None
    with pytest.raises(KeyError):
        family.role("nope")


def _refused(doc: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        FamilyFile.model_validate(doc)


def test_a_role_name_is_unique() -> None:
    doc = tiny()
    doc["roles"].append({**role(doc, "level"), "suffix": "other"})
    _refused(doc, "role names must be unique")


def test_a_read_suffix_is_unique() -> None:
    doc = tiny()
    role(doc, "level")["suffix"] = "Mean_RBV"
    _refused(doc, "read suffixes must be unique")


def test_a_write_suffix_is_unique() -> None:
    doc = tiny()
    role(doc, "level_sp")["suffix"] = "Acquire"
    _refused(doc, "write suffixes must be unique")


def test_settled_by_names_a_role() -> None:
    doc = tiny()
    role(doc, "acquire")["settled_by"] = "acquire_rbv"
    _refused(doc, "settled_by names no role")


def test_settled_by_names_a_monitored_role() -> None:
    doc = tiny()
    role(doc, "acquire")["settled_by"] = "trace"
    _refused(doc, "settled_by 'trace' is not monitored")


def test_readback_names_a_role() -> None:
    doc = tiny()
    role(doc, "level_sp")["readback"] = "levl"
    _refused(doc, "readback names no role")


def test_fresh_by_names_a_counter() -> None:
    doc = tiny()
    role(doc, "mean")["fresh_by"] = "level"
    _refused(doc, "fresh_by names a counter")


def test_computed_by_names_a_role() -> None:
    doc = tiny()
    role(doc, "mean")["computed_by"] = "flg"
    _refused(doc, "computed_by names no role")


def test_a_hazard_confirm_is_on_a_writable_role_only() -> None:
    doc = tiny()
    role(doc, "fault")["confirm"] = "hazard"
    _refused(doc, "apply to writable roles only")


@pytest.mark.parametrize(
    "key, value",
    [("locked", True), ("limits", [0, 1]), ("choices", ["a"]), ("integer", True),
     ("settled_by", "level")],
)  # fmt: skip
def test_write_policy_is_on_a_writable_role_only(key: str, value: object) -> None:
    doc = tiny()
    role(doc, "level")[key] = value
    _refused(doc, "apply to writable roles only")


@pytest.mark.parametrize("name", ["level_sp", "stop"])
def test_setpoints_and_commands_are_writable(name: str) -> None:
    doc = tiny()
    role(doc, name)["writable"] = False
    _refused(doc, "is writable")


@pytest.mark.parametrize("name", ["level", "counter", "trace"])
def test_readbacks_counters_and_arrays_are_never_writable(name: str) -> None:
    doc = tiny()
    role(doc, name)["writable"] = True
    _refused(doc, "is never writable")


def test_a_separate_write_record_needs_writable() -> None:
    doc = tiny()
    role(doc, "flag").update(write="Compute:SP")
    _refused(doc, "'write' needs writable")


def test_only_a_bit_is_a_fault() -> None:
    doc = tiny()
    role(doc, "level")["fault"] = True
    _refused(doc, "only a bit is a fault")


def test_limits_are_low_then_high() -> None:
    doc = tiny()
    role(doc, "level_sp")["limits"] = [10, 0]
    _refused(doc, "limits are low then high")


def test_an_action_writes_writable_roles() -> None:
    doc = tiny()
    doc["actions"]["peek"] = {"label": "peek", "roles": ["level"]}
    _refused(doc, "'level' is not a writable role")


def test_an_action_requires_known_actions() -> None:
    doc = tiny()
    doc["actions"]["fire"]["requires"] = ["halt"]
    _refused(doc, "requires unknown action")


def test_with_actions_every_writable_role_belongs_to_one() -> None:
    doc = tiny()
    del doc["actions"]["level"]
    _refused(doc, r"writable role\(s\) \['level_sp'\] belong to no action")
    doc["actions"] = {}  # without actions, each writable role is its own permission
    FamilyFile.model_validate(doc)


@pytest.mark.parametrize("word", ["off", "on", "yes", "no", "true", "null"])
def test_a_role_name_is_not_a_yaml_word(word: str) -> None:
    doc = tiny()
    role(doc, "level")["name"] = word
    role(doc, "level_sp")["readback"] = word
    _refused(doc, "reads as a boolean or null in YAML")


def test_the_installed_families_cannot_be_changed_in_place() -> None:
    families = load_families()
    with pytest.raises(TypeError):
        families["tiny"] = families["fastps"]  # type: ignore[index]
    with pytest.raises(ValidationError, match="frozen"):
        families["fastps"].role("current").label = "amps"


def _registry_kinds() -> set[str]:
    """The kinds a ``native_devices.yaml`` entry may carry."""
    return {
        member.model_fields["kind"].annotation.__args__[0]
        for member in NativeDevice.__args__[0].__args__
    }


def test_every_registry_kind_has_a_family_kind() -> None:
    assert _registry_kinds() <= set(FamilyKind.__args__)


def test_an_unknown_key_is_refused() -> None:
    doc = tiny()
    role(doc, "level")["egu"] = "A"
    _refused(doc, "Extra inputs are not permitted")


# ---- the installed families -------------------------------------------------


def test_the_installed_families_load_by_template() -> None:
    families = load_families()
    assert set(families) == {
        "ad_camera_chain",
        "chicane_r56",
        "delay_generator",
        "easydriver",
        "emq_triplet_bipolar",
        "fastps",
        "fw102c",
        "haso_camera",
        "live_analysis",
        "live_frog",
        "live_wavefront",
        "loop_contract",
        "ls455",
        "motor_record",
        "niusb_621x",
        "niusb_6525",
        "plc_dio",
        "plc_shutter",
        "scope_contract",
        "spectrometer_contract",
        "tdk_zplus_chain",
        "wfs_contract",
        "witness_counter",
    }
    assert families["motor_record"].per_axis
    assert families["ad_camera_chain"].kind == "aravis_camera"
    camera = families["ad_camera_chain"]
    # the raw frame's source is never read by the bridge (its own route reads it); its geometry
    # and counter travel with it on request: none is monitored, judged or archived
    assert camera.role("raw_frame").read_mode == "never" and camera.role("raw_frame").type == "array"  # fmt: skip
    assert {camera.role(r).read_mode for r in ("raw_width", "raw_height", "raw_counter")} == {"on_request"}  # fmt: skip
    assert not any(camera.role(r).archive for r in ("raw_frame", "raw_width", "raw_height", "raw_counter"))  # fmt: skip


def test_the_wavefront_family_serves_an_image_without_the_camera_chain() -> None:
    """What a wavefront sensor's family must hold for the module to read, judge and write it."""
    wfs = load_families()["wfs_contract"]
    by_name = {role.name: role for role in wfs.roles}
    # a kind of its own, and no registry kind: a panel device only, so no native entry can name
    # this template as a camera's and nothing keyed by the camera kind reaches it
    assert wfs.kind == "wavefront_sensor"
    assert wfs.kind not in _registry_kinds()
    # the spot field reaches the page through the frame relay, from the plugin at PVA:OUTPUT: its
    # frame counter and sizes are that plugin's, and no JPEG server is served (no `image` role)
    assert "image" not in by_name
    assert {n: by_name[n].suffix for n in ("image_counter", "width", "height")} == {
        "image_counter": "PVA:ArrayCounter_RBV",
        "width": "PVA:ArraySize0_RBV",
        "height": "PVA:ArraySize1_RBV",
    }
    assert not [n for n, r in by_name.items() if r.suffix.startswith("MJPG1:")]
    # a raw frame, where an instance serves one, is served as the camera family serves it
    camera = load_families()["ad_camera_chain"]
    for name in (
        "full_scale",
        "raw_frame",
        "raw_width",
        "raw_height",
        "raw_counter",
    ):
        assert by_name[name].suffix == camera.role(name).suffix, name
        assert by_name[name].read_mode == camera.role(name).read_mode, name
    # no run lock: the module refuses every write to a locked role of a family with no `lock` role
    assert "lock" not in by_name
    assert not [name for name, role in by_name.items() if role.locked]
    # a numeric setpoint with no bounds is refused (bounds_unknown): each has the family's, or its
    # record's own control limits (named here, so a new one is a decision)
    record_limited = {"exposure", "trigger_delay", "zernike_order", "min_spots"}
    setpoints = {name for name, role in by_name.items() if role.type == "setpoint"}
    assert {
        name for name in setpoints if by_name[name].limits is None
    } == record_limited
    # a monitored counter is judged by its own advance: only the two that advance with every frame
    # are counters (one that counts losses would read stale on a healthy sensor)
    monitored = {
        n
        for n, r in by_name.items()
        if r.type == "counter" and r.read_mode == "monitor"
    }
    assert monitored == {"count", "image_counter"}
    assert by_name["dropped"].type == by_name["frames_in_acquire"].type == "readback"
    # a frame's results post only on a change, so each, the warnings included, is fresh by the
    # analysis's frame counter; nothing else is
    results = {
        "mean_curvature", "delta_curvature", "roc", "roc_zernike",
        "curvature_x", "curvature_y", "curvature_xy", "tilt_x", "tilt_y", "residual",
        "wavefront_pv", "wavefront_rms", "wavefront_min", "wavefront_max",
        "beam_centroid_x", "beam_centroid_y", "beam_diameter_x", "beam_diameter_y",
        "spots_found", "spots_used", "spots_x", "spots_y",
        "saturated", "low_power", "fit_failed", "analysis_time",
    }  # fmt: skip
    assert {
        name for name, role in by_name.items() if role.fresh_by == "count"
    } == results
    assert not [
        name for name, role in by_name.items() if role.fresh_by not in (None, "count")
    ]
    # no per-frame value is archived by the family (tens of events a second from one device):
    # a device opts one in through its panel entry
    assert not [
        name for name in results | {"count", "image_counter"} if by_name[name].archive
    ]
    assert not any(
        by_name[r].archive
        for r in ("raw_frame", "raw_width", "raw_height", "raw_counter")
    )


def test_the_wavefront_family_serves_its_maps_on_request() -> None:
    """The wavefront and each lenslet's light are arrays a page asks for, as the camera's lineouts are."""
    families = load_families()
    wfs, camera = families["wfs_contract"], families["ad_camera_chain"]
    maps = {
        "wavefront_map": ("WavefrontMap_RBV", "um"),
        "intensity_map": ("IntensityMap_RBV", "counts"),
    }
    for name, (suffix, units) in maps.items():
        role = wfs.role(name)
        assert (role.suffix, role.type, role.units) == (suffix, "array", units), name
        # read as the camera's lineouts and histogram are: on request, by the type's own rule
        assert role.read is None and role.read_mode == "on_request", name
        assert camera.role("profile_x").read is None
        assert camera.role("profile_x").read_mode == role.read_mode
        assert camera.role("histogram").read_mode == role.read_mode
        # never monitored, so no counter judges it; never archived, never written
        assert role.fresh_by is None and not role.archive and not role.writable, name
    # they are the family's only arrays a page asks for (the raw frame is its own route's)
    asked = {r.name for r in wfs.roles if r.type == "array" and r.read_mode == "on_request"}  # fmt: skip
    assert asked == set(maps)
    # one value per lenslet: the grid (and its pitch) are monitored roles the page reads beside the arrays
    grid = ("lenslets_x", "lenslets_y", "lenslet_pitch")
    assert {wfs.role(r).read_mode for r in grid} == {"monitor"}
    assert wfs.role("lenslet_pitch").units == "um"


def test_the_haso_camera_is_the_camera_chain_less_its_display_chain() -> None:
    """Every record a HASO's camera shares with the camera family is that family's, role for role; the crop is read only."""
    families = load_families()
    haso, chain = families["haso_camera"], families["ad_camera_chain"]
    # a camera to the registry, the worker and the archiver: `template: haso_camera` on an aravis_camera entry
    assert haso.kind == chain.kind == "aravis_camera"
    entry = {"kind": "aravis_camera", "trigger_source": "line1", "template": "haso_camera"}  # fmt: skip
    assert NativeDevices.model_validate({"devices": {"U_Haso": entry}}).devices["U_Haso"].family_template == "haso_camera"  # fmt: skip
    # no record of a plugin its IOC does not run
    plugins = {r.suffix.split(":")[0] for r in haso.roles if ":" in r.suffix}
    assert plugins == {"cam1", "STAT0", "PVA", "HDF1", "RUN"}
    # the page's image is the relay's source, so its counter and sizes are that plugin's, as a wavefront sensor's
    own = {"image_counter", "width", "height"}
    assert {haso.role(n).suffix for n in own} == {"PVA:ArrayCounter_RBV", "PVA:ArraySize0_RBV", "PVA:ArraySize1_RBV"}  # fmt: skip
    crop = {"min_x", "min_y", "size_x", "size_y"}
    for role in haso.roles:
        if (
            role.name in crop
        ):  # the reconstruction places every microlens by its pixel: no page offers another crop
            assert not role.writable and role.suffix == chain.role(role.name).suffix
            assert role.archive
        elif role.name not in own:
            assert role == chain.role(role.name)
    # what changes a saved frame is refused while a run holds the camera
    assert {r.name for r in haso.roles if r.writable} == {r.name for r in haso.roles if r.locked}  # fmt: skip
    assert {"lock", "owner"} <= set(haso.role_names())


#: The records WAVEFRONT_CONTRACT.md gives the live wavefront and, under ``Lift:``, LIFT.
_WAVEFRONT = {
    "PhaseMap_RBV", "RawPhaseMap_RBV", "IntensityMap_RBV", "SlopesXMap_RBV", "SlopesYMap_RBV",
    "PhaseRms_RBV", "PhasePv_RBV", "Valid_RBV", "UniqueId_RBV", "AnalysisTime_RBV", "MapX_RBV", "MapY_RBV",
    "Revision_RBV",
}  # fmt: skip


def test_the_live_frog_family_is_a_live_analysis_with_its_pulse() -> None:
    """GeecsLiveAnalysis/PV_CONTRACT.md for the frog_quick measure: its numbers, its curves, and its retrieval's settings."""
    families = load_families()
    frog, plain = families["live_frog"], families["live_analysis"]
    assert frog.kind == "live_frog" and frog.kind not in _registry_kinds()
    by_name = {r.name: r for r in frog.roles}
    for role in plain.roles:  # what both serve is one definition
        if role.name in by_name:
            assert by_name[role.name] == role
    numbers = {r.suffix.removesuffix("_RBV") for r in frog.roles if r.fresh_by == "analysed"}  # fmt: skip
    assert numbers == {
        "pulse_width_rms", "main_peak_fwhm", "tw_per_joule", "spectral_fwhm", "center_wavelength", "frog_error",
        "RawMax", "SaturatedPixels", "UniqueId", "AnalysisTime", "Flags",
    }  # fmt: skip
    # one frame's curves in one array, read by the page alone
    assert [r.name for r in frog.roles if r.read_mode == "on_request"] == ["curves"]
    assert not [r for r in frog.roles if r.archive]
    # written: the numbers its instance names in `live_measure`, each with the one running, and the way back
    settings = {r.suffix: by_name[r.readback].suffix for r in frog.roles if r.type == "setpoint"}  # fmt: skip
    names = {"iterations", "starts", "target_error", "max_time", "delt", "dellam", "lam0"}  # fmt: skip
    assert settings == {f"Measure:{n}": f"Measure:{n}_RBV" for n in names}
    assert {r.suffix for r in frog.roles if r.writable} == {*settings, "Revert"}


def test_the_live_wavefront_family_is_the_contracts_records() -> None:
    """GeecsLiveAnalysis/WAVEFRONT_CONTRACT.md, role by role: what a HASO's page reads, writes and judges."""
    wave = load_families()["live_wavefront"]
    assert wave.kind == "live_wavefront" and wave.kind not in _registry_kinds()
    assert not wave.per_axis and not wave.actions
    by_name = {r.name: r for r in wave.roles}
    grabs = {f"{what}:{r}" for what in ("Background", "Reference") for r in ("Enable", "Grab", "Clear", "State_RBV", "Taken_RBV")}  # fmt: skip
    assert {r.suffix for r in wave.roles} == {
        *_WAVEFRONT, *(f"Lift:{s}" for s in _WAVEFRONT), *grabs,
        "Width_RBV", "Height_RBV", "Light_RBV", "RawMax_RBV", "Saturated_RBV",
        "Lift:Compute", "Lift:Follow", "Lift:State_RBV", "Lift:LastError_RBV",
        "Pupil:Enable", "Pupil:Left", "Pupil:Right", "Pupil:Top", "Pupil:Bottom",
        "Remove:TiltX", "Remove:TiltY", "Remove:Curvature", "Remove:Astigmatism0", "Remove:Astigmatism45",
        "GrabFrames", "SettingsError_RBV", "SettingsRevision_RBV",
        "Received_RBV", "Dropped_RBV", "Analysed_RBV", "Connected_RBV", "StreamStatus_RBV",
        "LastError_RBV", "Stream_RBV", "Core_RBV", "SensorConfig_RBV",
    }  # fmt: skip
    # the maps are read one at a time by the Control Room's own route: never by the bridge, never in /arrays
    maps = [r for r in wave.roles if r.type == "array"]
    assert len(maps) == 10 and {r.read_mode for r in maps} == {"never"}
    assert {r.units for r in maps} == {"um", "counts", "mrad"}
    # LIFT runs when asked: none of its roles is a counter or judged by one, so a quiet LIFT is no stale device
    lift = {n: r for n, r in by_name.items() if n.startswith("lift_")}
    assert {r.suffix.split(":")[0] for r in lift.values()} == {"Lift"}
    assert not [n for n, r in lift.items() if r.type == "counter" or r.fresh_by]
    assert {r.name for r in wave.roles if r.type == "counter"} == {"received", "analysed"}  # fmt: skip
    # every live number is judged by the frames analysed
    for name in ("rms", "pv", "valid", "unique_id", "analysis_time", "light", "raw_max", "saturated", "revision"):  # fmt: skip
        assert by_name[name].fresh_by == "analysed", name
    # each live map has LIFT's twin of the same name, label and units
    for role in maps:
        if not role.name.startswith("lift_"):
            assert by_name[f"lift_{role.name}"].units == role.units
    # no run lock: a setting here changes no saved frame; nothing archived or restored by the family
    assert not any(r.locked or r.archive or r.autosaved for r in wave.roles)
    # every writable role is on the rail, and no other but what its control needs beside it
    railed = [n for g in wave.panel.rail for n in g.roles]
    assert {r.name for r in wave.roles if r.writable} <= set(railed)


def test_a_haso_without_lift_omits_every_lift_role() -> None:
    """What such a sensor's panel entry says: the IOC serves no ``Lift:`` record, and every other role stands alone."""
    wave = load_families()["live_wavefront"]
    lift = [n for n in wave.role_names() if n.startswith("lift_")]
    entry = {"family": "live_wavefront", "prefix": "bench:haso:", "omit": lift}
    device = PanelDevices.model_validate({"devices": {"haso": entry}}).devices["haso"]
    assert not [r for r in device.resolve(wave) if r.suffix.startswith("Lift:")]


def test_the_installed_families_mark_their_hazards() -> None:
    families = load_families()
    hazards = {
        name: sorted(r.name for r in f.roles if r.confirm == "hazard")
        for name, f in families.items()
    }
    assert hazards["motor_record"] == ["homf", "homr"]
    assert hazards["fastps"] == hazards["easydriver"] == ["output_sp"]
    assert hazards["scope_contract"] == hazards["spectrometer_contract"] == []
    # a DAQ's output is hazardous by what it drives: a device's `hazard`, never the family's
    assert hazards["niusb_621x"] == []
    # the 6525's whole-byte write drives all eight relays at once: always confirmed
    assert hazards["niusb_6525"] == ["all_off", "bo_word"]
    # a filter wheel's move is hazardous by what it sits in front of: a device's `hazard`
    assert hazards["fw102c"] == []
    # a coil is hazardous by what it drives: a device's `hazard`, never the family's
    assert hazards["plc_dio"] == []
    # a gaussmeter GEECS only reads: nothing to confirm
    assert hazards["ls455"] == []
    # a delay generator's writes are hazardous by what it times: a device's `hazard`
    assert hazards["delay_generator"] == []
    # every output asks first, as a supply's does: the magnets' requests, and each unit's on the chain
    assert hazards["emq_triplet_bipolar"] == ["output_ch1_sp", "output_ch2_sp", "output_ch3_sp"]  # fmt: skip
    assert hazards["tdk_zplus_chain"] == [f"enable_output_ch{n}_sp" for n in (1, 2, 3, 4)]  # fmt: skip
    # a wavefront sensor's settings are hazardous by what reads it (a loop): a device's `hazard`
    assert hazards["wfs_contract"] == []
    # a HASO's camera asks nothing more than any camera, and its wavefront's settings change no scan
    assert hazards["haso_camera"] == hazards["live_wavefront"] == []


def test_autosaved_round_trips_and_defaults_false() -> None:
    doc = tiny()
    role(doc, "level_sp")["autosaved"] = True
    family = FamilyFile.model_validate(doc)
    assert family.role("level_sp").autosaved and not family.role("fire").autosaved
    assert FamilyFile.model_validate(family.model_dump(mode="json")) == family


def test_the_installed_families_mark_what_autosave_restores() -> None:
    families = load_families()
    saved = {n: {r.name for r in f.roles if r.autosaved} for n, f in families.items()}
    # The camera pins its trigger mode at boot; motors and supplies run no autosave.
    assert {"exposure", "roi_minx"} <= saved["ad_camera_chain"]
    assert "trigger_mode" not in saved["ad_camera_chain"]
    assert {"trigger_level", "ch_a_range"} <= saved["scope_contract"]
    # the spectrometer IOC writes nothing at boot: its output records take the board's values
    assert saved["motor_record"] == saved["fastps"] == saved["easydriver"] == saved["spectrometer_contract"] == set()  # fmt: skip
    # the NI DAQ's outputs have PINI NO and no request file: an IOC start leaves them as the unit holds them
    assert saved["niusb_621x"] == saved["niusb_6525"] == set()
    # the filter wheel's IOC runs no autosave and no output record has PINI: the wheel keeps its position
    assert saved["fw102c"] == set()
    # the PLC's setpoints start from a read of the coils and the triplet starts latched: neither IOC runs autosave
    assert saved["plc_dio"] == saved["emq_triplet_bipolar"] == saved["tdk_zplus_chain"] == set()  # fmt: skip
    # the gaussmeter's IOC runs no autosave and writes nothing at boot
    assert saved["ls455"] == set()
    # the delay generators' IOCs run no autosave: nothing is restored into the instrument
    assert saved["delay_generator"] == set()
    # the wavefront sensor's IOC runs no autosave: every start is the driver's defaults
    assert saved["wfs_contract"] == set()


def test_the_loader_refuses_a_file_named_for_another_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "families").mkdir()
    (tmp_path / "families" / "other.json").write_text(json.dumps(TINY))
    monkeypatch.setattr(family_module.resources, "files", lambda _pkg: tmp_path)
    load_families.cache_clear()
    try:
        with pytest.raises(ValueError, match="declares template 'tiny'"):
            load_families()
        (tmp_path / "families" / "other.json").rename(
            tmp_path / "families" / "tiny.json"
        )
        load_families.cache_clear()
        assert list(load_families()) == ["tiny"]
    finally:
        load_families.cache_clear()


# ---- an array's axis, the panel ---------------------------------------------


def _with_axis(**axis: object) -> dict:
    doc = tiny()
    doc["roles"].append(
        {"name": "x", "suffix": "X", "type": "array", "label": "x", **axis}
    )
    return doc


def test_an_axis_names_its_array() -> None:
    family = FamilyFile.model_validate(_with_axis(axis_of="trace"))
    assert family.role("x").axis_of == ["trace"]  # one name is a list of one
    assert family.role("trace").axis_of is None


def _with_second_array() -> dict:
    doc = tiny()
    doc["roles"].append({"name": "trace2", "suffix": "Trace2", "type": "array", "label": "trace 2"})  # fmt: skip
    return doc


def test_an_axis_draws_several_arrays() -> None:
    doc = _with_second_array()
    doc["roles"].append({"name": "x", "suffix": "X", "type": "array", "label": "x", "axis_of": ["trace", "trace2"]})  # fmt: skip
    family = FamilyFile.model_validate(doc)
    assert family.role("x").axis_of == ["trace", "trace2"]
    assert FamilyFile.model_validate(family.model_dump(mode="json")) == family
    for bad, match in (([], "at least 1 item"), (["trace", "level"], "axis_of names an array other than itself"),
                       (["trace", "trac"], "axis_of names no role")):  # fmt: skip
        role(doc, "x")["axis_of"] = bad
        _refused(doc, match)


def test_an_array_of_a_list_still_has_one_axis() -> None:
    doc = _with_second_array()
    doc["roles"] += [
        {"name": "x", "suffix": "X", "type": "array", "label": "x", "axis_of": ["trace", "trace2"]},
        {"name": "x2", "suffix": "X2", "type": "array", "label": "x2", "axis_of": "trace2"},
    ]  # fmt: skip
    _refused(doc, r"axes \(one per array\) must be unique; repeated: \['trace2'\]")


def test_an_axis_names_a_role() -> None:
    _refused(_with_axis(axis_of="trac"), "axis_of names no role")


def test_an_axis_is_of_an_array() -> None:
    _refused(_with_axis(axis_of="level"), "axis_of names an array other than itself")
    _refused(_with_axis(axis_of="x"), "axis_of names an array other than itself")


def test_only_an_array_is_an_axis() -> None:
    doc = tiny()
    role(doc, "level")["axis_of"] = "trace"
    _refused(doc, "only an array is an axis")


def test_an_array_has_one_axis() -> None:
    doc = _with_axis(axis_of="trace")
    doc["roles"].append(
        {
            "name": "x2",
            "suffix": "X2",
            "type": "array",
            "label": "x2",
            "axis_of": "trace",
        }
    )
    _refused(doc, r"axes \(one per array\) must be unique; repeated: \['trace'\]")


def test_an_axis_is_no_arrays_trace() -> None:
    doc = _with_axis(axis_of="trace")
    role(doc, "trace")["axis_of"] = "x"  # each the other's axis: which is the trace?
    _refused(doc, "an axis is no array's trace")


def test_a_channel_count_is_an_arrays_and_a_readback() -> None:
    doc = tiny()
    role(doc, "trace")["channels_by"] = "level"
    assert FamilyFile.model_validate(doc).role("trace").channels_by == "level"
    for owner, target in (("trace", "counter"), ("trace", "lvl"), ("level", "level")):
        doc = tiny()
        role(doc, owner)["channels_by"] = target
        _refused(doc, "channels_by is an array's, naming a readback")


PANEL = {
    "rail": [
        {"title": "Run", "roles": ["acquire", "level_sp"]},
        {"title": "Safety", "roles": ["fire", "stop", "fault"]},
    ],
    "readings": ["mean", "counter", "fault"],
}


def test_a_panel_round_trips_and_takes_any_role_type() -> None:
    family = FamilyFile.model_validate({**tiny(), "panel": PANEL})
    assert [g.title for g in family.panel.rail] == ["Run", "Safety"]
    assert family.panel.readings == ["mean", "counter", "fault"]
    assert FamilyFile.model_validate(family.model_dump(mode="json")) == family
    assert FamilyFile.model_validate(tiny()).panel is None


@pytest.mark.parametrize("where", ["rail", "readings"])
def test_a_panel_names_family_roles(where: str) -> None:
    panel = copy.deepcopy(PANEL)
    if where == "rail":
        panel["rail"][1]["roles"].append("halt")
    else:
        panel["readings"].append("halt")
    _refused({**tiny(), "panel": panel}, r"panel names no role \['halt'\]")


def test_a_reading_is_monitored_and_listed_once() -> None:
    for reading, match in (("trace", "panel readings \\['trace'\\] are not monitored"),
                           ("mean", "panel readings must be unique")):  # fmt: skip
        panel = copy.deepcopy(PANEL)
        panel["readings"].append(reading)
        _refused({**tiny(), "panel": panel}, match)


def _buttons(**over: object) -> dict:
    doc = {**tiny(), "panel": {**copy.deepcopy(PANEL), **over}}
    role(doc, "acquire").update(integer=True, limits=[0, 1])
    return doc


def test_a_two_state_rail_role_may_be_drawn_as_a_button_pair() -> None:
    family = FamilyFile.model_validate(_buttons(buttons={"acquire": ["Stop", "Start"]}))
    assert family.panel.buttons == {"acquire": ("Stop", "Start")}
    assert FamilyFile.model_validate(family.model_dump(mode="json")) == family
    assert FamilyFile.model_validate({**tiny(), "panel": PANEL}).panel.buttons == {}


@pytest.mark.parametrize(
    "name, change",
    [
        ("level_sp", None),  # a setpoint limited to [0, 10]: not two-state
        ("fault", None),  # a bit, but read only and not in the rail
        ("acquire", lambda doc: role(doc, "acquire").pop("limits")),  # no [0, 1] limits
        ("acquire", lambda doc: doc["panel"]["rail"][0]["roles"].remove("acquire")),  # not in the rail
    ],
)  # fmt: skip
def test_a_button_pair_draws_a_writable_two_state_rail_role(name, change) -> None:
    doc = _buttons(buttons={name: ["Off", "On"]})
    if change:
        change(doc)
    _refused(doc, f"panel buttons {name!r}: a button pair draws a writable two-state rail role")  # fmt: skip


def test_a_button_pair_has_two_labels() -> None:
    for labels in (["Stop"], ["Stop", "Start", "Pause"], ["", "Start"]):
        _refused(_buttons(buttons={"acquire": labels}), "buttons")
    _refused(
        _buttons(buttons={"halt": ["Off", "On"]}), r"panel names no role \['halt'\]"
    )


def test_a_default_array_is_one_an_axis_draws_while_a_monitored_role_reads_1() -> None:
    doc = _with_second_array()
    doc["roles"].append({"name": "x", "suffix": "X", "type": "array", "label": "x", "axis_of": ["trace", "trace2"]})  # fmt: skip
    family = FamilyFile.model_validate({**doc, "panel": {"show_while": {"trace2": "flag"}}})  # fmt: skip
    assert family.panel.show_while == {"trace2": "flag"}
    _refused({**doc, "panel": {"show_while": {"x": "flag"}}}, "panel show_while 'x': no axis draws it")  # fmt: skip
    _refused({**doc, "panel": {"show_while": {"trace2": "fire"}}}, "'fire' is not monitored")  # fmt: skip
    _refused({**doc, "panel": {"show_while": {"trace2": "flg"}}}, r"panel names no role \['flg'\]")  # fmt: skip


def test_a_rail_role_sits_in_one_group() -> None:
    panel = copy.deepcopy(PANEL)
    panel["rail"][1]["roles"].append("acquire")
    _refused({**tiny(), "panel": panel}, "panel rail roles must be unique")


def _tweak(**over: object) -> dict:
    """TINY with a step setpoint and two step commands beside level_sp in its group."""
    doc = tiny()
    doc["roles"] += [
        {"name": "step", "suffix": "step", "type": "setpoint", "label": "step", "writable": True},
        {"name": "up", "suffix": "up", "type": "command", "label": "up", "writable": True},
        {"name": "down", "suffix": "down", "type": "command", "label": "down", "writable": True},
    ]  # fmt: skip
    doc["actions"]["level"]["roles"] += ["step", "up", "down"]
    panel = copy.deepcopy(PANEL)
    panel["rail"][0]["roles"] += ["step", "up", "down"]
    panel["tweak"] = {"level_sp": {"step": "step", "forward": "up", "reverse": "down"}}
    doc["panel"] = {**panel, **over}
    return doc


def test_a_setpoint_may_be_drawn_with_its_step_and_step_commands() -> None:
    family = FamilyFile.model_validate(_tweak())
    hint = family.panel.tweak["level_sp"]
    assert (hint.step, hint.forward, hint.reverse) == ("step", "up", "down")
    assert FamilyFile.model_validate(family.model_dump(mode="json")) == family
    assert FamilyFile.model_validate({**tiny(), "panel": PANEL}).panel.tweak == {}


@pytest.mark.parametrize(
    "hint, match",
    [
        ({"step": "step", "forward": "up", "reverse": "lvl"}, r"panel names no role \['lvl'\]"),
        ({"step": "level", "forward": "up", "reverse": "down"}, r"'level' must be a rail setpoint \(a readback off the rail\)"),
        ({"step": "step", "forward": "step", "reverse": "down"}, r"'step' must be a rail command \(a setpoint\)"),
        ({"step": "step", "forward": "up", "reverse": "up"}, r"panel tweak roles must be unique; repeated: \['up'\]"),
        ({"step": "step", "forward": "fire", "reverse": "down"}, "'fire' sits in the setpoint's rail group"),
    ],
)  # fmt: skip
def test_a_tweak_names_a_step_setpoint_and_two_commands_of_its_group(
    hint, match
) -> None:
    _refused(_tweak(tweak={"level_sp": hint}), match)


def test_a_tweak_is_one_group_not_one_heading() -> None:
    """Two groups may share a heading: the tweak's group is the group itself, never its title."""
    doc = _tweak()
    doc["panel"]["rail"][0]["roles"].remove("up")
    doc["panel"]["rail"].append(
        {"title": "Run", "roles": ["up"]}
    )  # the setpoint's heading, another group
    _refused(
        doc,
        r"'up' sits in the setpoint's rail group \('Run', group 1\), not \('Run', group 3\)",
    )


def test_a_tweaked_setpoint_and_its_roles_are_on_the_rail() -> None:
    doc = _tweak()
    doc["panel"]["rail"][0]["roles"].remove("down")
    _refused(doc, r"'down' must be a rail command \(a command off the rail\)")
    doc = _tweak(
        tweak={"acquire": {"step": "step", "forward": "up", "reverse": "down"}}
    )
    _refused(
        doc, r"panel tweak 'acquire': 'acquire' must be a rail setpoint \(an enum\)"
    )


def test_a_role_is_drawn_by_one_hint() -> None:
    doc = _tweak(buttons={"up": ["Off", "On"]})
    _refused(
        doc, "a button pair draws a writable two-state rail role"
    )  # a command is no two-state role
    doc = _tweak()
    role(doc, "step").update(integer=True, limits=[0, 1])
    doc["panel"]["buttons"] = {"step": ["Off", "On"]}
    _refused(doc, r"panel roles \['step'\] are drawn by a tweak and a button pair")


def test_a_grid_group_draws_bits_and_enums() -> None:
    panel = copy.deepcopy(PANEL)
    panel["rail"] = [
        {"title": "Run", "roles": ["acquire", "flag"], "layout": "grid"},
        {"title": "Safety", "roles": ["fire", "stop"]},
    ]
    family = FamilyFile.model_validate({**tiny(), "panel": panel})
    assert [g.layout for g in family.panel.rail] == ["grid", "fields"]
    assert FamilyFile.model_validate(family.model_dump(mode="json")) == family
    panel["rail"][1]["layout"] = "grid"
    _refused({**tiny(), "panel": panel}, r"panel group 'Safety' \(group 2\): a grid draws short controls only \(bits, enums, two-state whole numbers\), not \['fire', 'stop'\]")  # fmt: skip
    # a two-state whole number is short, as a button pair counts it; a whole number over a wider span is not
    doc = {
        **tiny(),
        "panel": {"rail": [{"title": "Run", "roles": ["level_sp"], "layout": "grid"}]},
    }
    _refused(doc, r"not \['level_sp'\]")
    role(doc, "level_sp").update(integer=True, limits=[0, 1])
    assert FamilyFile.model_validate(doc).panel.rail[0].layout == "grid"
    panel["rail"][1]["layout"] = "table"
    _refused({**tiny(), "panel": panel}, "layout")


def _railed_is_writable(family: FamilyFile) -> None:
    """The rail is exactly the family's writable roles; every reading is monitored."""
    railed = [r for g in family.panel.rail for r in g.roles]
    assert sorted(railed) == sorted(r.name for r in family.roles if r.writable)
    assert all(family.role(r).read_mode == "monitor" for r in family.panel.readings)


def test_the_motor_record_draws_its_target_with_a_tweak() -> None:
    motor = load_families()["motor_record"]
    _railed_is_writable(motor)
    assert [g.title for g in motor.panel.rail] == ["Move", "Home", "Speed"]
    hint = motor.panel.tweak["val"]
    assert (hint.step, hint.forward, hint.reverse) == ("twv", "twf", "twr")
    # position, done moving, the limit switches and the soft-limit violation
    assert motor.panel.readings == ["rbv", "dmov", "hls", "lls", "lvio"]
    # the action groups stay the write permissions the page's hints do not replace
    assert motor.actions["tweak"].roles == ["twv", "twf", "twr"]


@pytest.mark.parametrize("name", ["easydriver", "fastps"])
def test_the_supplies_draw_output_as_a_button_pair(name: str) -> None:
    supply = load_families()[name]
    _railed_is_writable(supply)
    assert [g.title for g in supply.panel.rail] == ["Output", "Faults"]
    assert supply.panel.buttons == {
        "output_sp": ("Off", "On")
    }  # 0 then 1, behind its hazard confirm
    assert supply.role("output_sp").confirm == "hazard"
    faults = [r.name for r in supply.roles if r.fault]
    assert supply.panel.readings[:3] == ["current", "voltage", "output"]
    assert set(faults) <= set(supply.panel.readings)


def test_the_scope_contract_draws_its_capture_over_its_time_axis() -> None:
    scope = load_families()["scope_contract"]
    assert scope.role("time_axis").axis_of == ["data"]
    # [channels, samples] by arr_channels, held on the ARR plugin's own counter (it publishes after the driver's)
    assert (scope.role("data").channels_by, scope.role("data").fresh_by) == ("arr_channels", "arr_counter")  # fmt: skip
    assert scope.role("arr_counter").suffix == "ARR:ArrayCounter_RBV"
    assert [g.title for g in scope.panel.rail] == [
        "Acquisition", "Trigger", "Channel A", "Channel B", "Channel C", "Channel D",
    ]  # fmt: skip
    assert scope.panel.rail[2].roles == [
        "ch_a_enable", "ch_a_range", "ch_a_coupling", "ch_a_offset",
    ]  # fmt: skip
    # the detector's health beside its Start button: the state word, the line, the driver's reason
    assert scope.panel.readings[:4] == ["state", "connected", "status", "count"]
    assert scope.panel.readings[-1] == "last_error"
    # the rail is exactly the family's writable roles: none left off, no read-only one placed
    railed = [r for g in scope.panel.rail for r in g.roles]
    assert sorted(railed) == sorted(r.name for r in scope.roles if r.writable)
    assert scope.panel.buttons == {"acquire": ("Stop", "Start")}  # 0 then 1


def test_the_spectrometer_contract_draws_its_spectrum_over_its_wavelengths() -> None:
    spec = load_families()["spectrometer_contract"]
    assert spec.kind == "array_detector"
    # the raw spectrum (ARR, on the driver's port) first, then the background-subtracted one (PROC's own ARR)
    assert (
        spec.role("wavelength").axis_of == ["spectrum", "processed"]
        and spec.role("wavelength").units == "nm"
    )
    # one channel ([pixels]) each, held on its own plugin's counter, as the scope's capture is
    assert (spec.role("spectrum").channels_by, spec.role("spectrum").fresh_by) == (None, "arr_counter")  # fmt: skip
    assert (spec.role("processed").channels_by, spec.role("processed").fresh_by) == (None, "proc_counter")  # fmt: skip
    assert spec.role("arr_counter").suffix == "ARR:ArrayCounter_RBV"
    assert (spec.role("processed").suffix, spec.role("proc_counter").suffix) == ("PROC:ARR:ArrayData", "PROC:ARR:ArrayCounter_RBV")  # fmt: skip
    # the page shows the processed spectrum while subtraction is on; acquire is a Stop / Start pair
    assert spec.panel.show_while == {"processed": "background_enable"}
    assert spec.panel.buttons == {"acquire": ("Stop", "Start")}
    assert [g.title for g in spec.panel.rail] == [
        "Acquisition",
        "Trigger",
        "Background",
    ]
    assert spec.panel.readings[:4] == ["state", "connected", "status", "count"]
    assert spec.panel.readings[-1] == "last_error"
    # the rail is exactly the family's writable roles: none left off, no read-only one placed
    railed = [r for g in spec.panel.rail for r in g.roles]
    assert sorted(railed) == sorted(r.name for r in spec.roles if r.writable)
    # saturation is read as the record's own word (OK / Saturated), not a fault bit of the
    # family's; its alarm severity is the IOC's, and the module's verdict follows that
    assert spec.role("saturated").type == "enum" and not spec.role("saturated").fault
    # the statistics are NDStats' over PROC: fresh by that plugin's own counter, as the camera's are
    stats = [r for r in spec.roles if r.suffix.startswith("STAT1:") and r.type not in ("counter", "bit")]  # fmt: skip
    assert len(stats) == 8 and {r.fresh_by for r in stats} == {"stat_counter"}
    assert spec.role("stat_counter").suffix == "STAT1:ArrayCounter_RBV"
    # and each bound to the flag that computes it (off: the value reads 'off', never fresh)
    assert {r.name: r.computed_by for r in stats} == {
        "total": "compute_statistics", "max": "compute_statistics", "min": "compute_statistics",
        "mean": "compute_statistics", "sigma": "compute_statistics", "peak_index": "compute_statistics",
        "centroid_index": "compute_centroid", "width_index": "compute_centroid",
    }  # fmt: skip
    assert (spec.role("compute_statistics").suffix, spec.role("compute_centroid").suffix) == ("STAT1:ComputeStatistics", "STAT1:ComputeCentroid")  # fmt: skip
    # the background is the chain's (NDProcess), never the instrument's dark command
    assert spec.role("background_save").type == "command" and spec.role("background_save").read_mode == "never"  # fmt: skip


def test_the_two_array_detector_families_share_their_vocabulary() -> None:
    """A convention, pinned so a divergence is a decision: where the two families serve the same thing, they name it alike."""
    scope, spec = (
        load_families()["scope_contract"],
        load_families()["spectrometer_contract"],
    )
    shared = {"connected", "state", "status", "last_error", "acquire", "image_mode", "num_images", "trigger_mode", "count", "arr_counter", "arr_uid", "model", "serial", "manufacturer", "firmware"}  # fmt: skip
    assert shared <= {r.name for r in scope.roles} and shared <= {
        r.name for r in spec.roles
    }
    for name in shared:
        assert (scope.role(name).type, scope.role(name).suffix) == (spec.role(name).type, spec.role(name).suffix), name  # fmt: skip


def test_a_setpoints_tolerance_is_a_number_or_a_readback() -> None:
    doc = tiny()
    role(doc, "level_sp")["tolerance"] = 0.5
    assert FamilyFile.model_validate(doc).role("level_sp").tolerance == 0.5
    role(doc, "level_sp").update(tolerance=None, tolerance_by="level")
    assert FamilyFile.model_validate(doc).role("level_sp").tolerance_by == "level"


@pytest.mark.parametrize(
    "name, fields, match",
    [
        ("level_sp", {"tolerance": 0.5, "tolerance_by": "level"}, "a number or a role, not both"),
        ("level_sp", {"tolerance": -1}, "greater than or equal to 0"),
        ("level_sp", {"tolerance_by": "levl"}, "tolerance_by names no role"),
        ("level_sp", {"tolerance_by": "flag"}, "tolerance_by names a readback, not bit"),
        ("level_sp", {"tolerance_by": "trace"}, "tolerance_by 'trace' is not monitored"),
        ("acquire", {"tolerance": 0.5}, "only a setpoint has a tolerance"),
    ],
)  # fmt: skip
def test_a_tolerance_is_refused_off_a_setpoint_or_a_readback(name: str, fields: dict, match: str) -> None:  # fmt: skip
    doc = tiny()
    role(doc, name).update(fields)
    _refused(doc, match)


def test_a_tolerance_record_may_be_a_constant_read_once() -> None:
    """A tolerance link takes a monitored readback or one read once (an IOC's :TOL), never one read on request."""
    doc = tiny()
    doc["roles"].append({"name": "level_tol", "suffix": "level:TOL", "type": "readback", "label": "level tolerance", "read": "once"})  # fmt: skip
    role(doc, "level_sp")["tolerance_by"] = "level_tol"
    assert FamilyFile.model_validate(doc).role("level_sp").tolerance_by == "level_tol"
    role(doc, "level_tol")["read"] = "on_request"
    _refused(doc, "tolerance_by 'level_tol' is not monitored")
    role(doc, "level_tol")["read"] = "once"
    role(doc, "level_sp").update(tolerance_by=None, readback="level_tol")
    _refused(
        doc, "readback 'level_tol' is not monitored"
    )  # only a tolerance may be read once


@pytest.mark.parametrize(
    "template, setpoint", [("easydriver", "current:SP"), ("fastps", "current_ramp:SP")]
)
def test_a_supplys_setpoint_is_judged_by_its_iocs_set_tolerance_record(template: str, setpoint: str) -> None:  # fmt: skip
    """The IOC's ``current:TOL`` (geecs-epics decision 21): a constant, read once, expert, never written, archived, railed or a reading."""
    family = load_families()[template]
    sp, tol = family.role("current_sp"), family.role("current_tol")
    assert (sp.suffix, sp.readback, sp.tolerance_by, sp.tolerance) == (setpoint, "current", "current_tol", None)  # fmt: skip
    assert (tol.suffix, tol.type, tol.level, tol.read_mode) == ("current:TOL", "readback", "expert", "once")  # fmt: skip
    assert not (tol.writable or tol.archive or tol.locked) and tol.write_suffix is None
    railed = {r for g in family.panel.rail for r in g.roles}
    assert "current_tol" not in railed | set(family.panel.readings)
    assert "current_tol" not in {r for a in family.actions.values() for r in a.roles}
    # the worker's setpoint for the measured current is still the setpoint role's, never the tolerance record
    assert family.setpoint_for("current") == setpoint


def test_the_chicane_r56_setpoint_is_judged_by_its_iocs_set_tolerance_record() -> None:
    """The soft R56 device: r56:SP beside its computed r56, judged within r56:TOL (read once, expert, never written, archived or railed)."""
    family = load_families()["chicane_r56"]
    assert (
        family.kind == "setpoint_device" and not family.per_axis and not family.actions
    )
    sp, tol = family.role("r56_sp"), family.role("r56_tol")
    assert (sp.suffix, sp.readback, sp.tolerance_by, sp.tolerance) == ("r56:SP", "r56", "r56_tol", None)  # fmt: skip
    assert (tol.suffix, tol.type, tol.level, tol.read_mode) == ("r56:TOL", "readback", "expert", "once")  # fmt: skip
    assert not (tol.writable or tol.archive) and tol.write_suffix is None
    assert family.setpoint_for("r56") == "r56:SP"
    assert family.tolerance_for("r56") == "r56:TOL"
    # one write: the setpoint. The calcouts that carry it to the supplies are not roles: processed
    # only by a put (no PINI: a boot-time process would write 0 A), a read-only role on them would
    # hold the device word at unknown after every IOC start
    assert [r.name for r in family.roles if r.writable] == ["r56_sp"]
    assert {r.suffix for r in family.roles} == {"r56:SP", "r56", "r56:TOL", "outer_mismatch"}  # fmt: skip
    assert {r.name for r in family.roles if r.archive} == {"r56_sp", "r56", "outer_mismatch"}  # fmt: skip
    _railed_is_writable(family)


def test_a_motors_target_is_judged_within_its_retry_deadband() -> None:
    val = load_families()["motor_record"].role("val")
    assert (val.readback, val.settled_by, val.tolerance_by) == ("rbv", "dmov", "rdbd")


# ---- a panel's trends -------------------------------------------------------


def _trend(*roles: str, title: str = "Level") -> dict:
    return {**tiny(), "panel": {"trends": [{"title": title, "roles": list(roles)}]}}


def test_a_panel_names_trends_of_monitored_numbers() -> None:
    family = FamilyFile.model_validate(_trend("level", "level_sp", "flag", "counter"))
    assert [(t.title, t.roles) for t in family.panel.trends] == [("Level", ["level", "level_sp", "flag", "counter"])]  # fmt: skip
    assert FamilyFile.model_validate(family.model_dump(mode="json")) == family
    assert FamilyFile.model_validate({**tiny(), "panel": {}}).panel.trends == []
    # a role may sit in two trends, and a trend's role need not be a reading
    doc = _trend("level")
    doc["panel"]["trends"].append({"title": "Again", "roles": ["level", "mean"]})
    assert len(FamilyFile.model_validate(doc).panel.trends) == 2


def test_a_panel_has_four_trends_at_most_each_of_its_own_title() -> None:
    doc = _trend("level")
    doc["panel"]["trends"] = [{"title": f"T{i}", "roles": ["level"]} for i in range(4)]
    assert len(FamilyFile.model_validate(doc).panel.trends) == 4
    doc["panel"]["trends"].append({"title": "T4", "roles": ["level"]})
    _refused(doc, "at most 4 items")
    doc["panel"]["trends"] = [{"title": "Level", "roles": ["level"]}, {"title": "Level", "roles": ["mean"]}]  # fmt: skip
    _refused(doc, r"panel trend titles must be unique; repeated: \['Level'\]")


def test_a_trend_has_a_title_and_one_to_four_roles() -> None:
    _refused(_trend("level", title=""), "title")
    _refused(_trend(), "roles")
    _refused(_trend("level", "level_sp", "flag", "counter", "mean"), "roles")
    _refused(_trend("level", "level"), "panel trend 'Level' roles must be unique")
    _refused(_trend("levle"), r"panel names no role \['levle'\]")


@pytest.mark.parametrize(
    "name, change, why",
    [
        ("fire", None, "not monitored"),  # a command's record is never read
        ("trace", None, "not monitored"),  # an array is read on request
        ("mean", lambda r: r.update(read="once"), "not monitored"),  # read once: no live value
        ("level", lambda r: r.update(text="string"), "carry no number"),  # text
        ("acquire", None, "carry no number"),  # an enum travels as its state
        ("trace", lambda r: r.update(read="monitor"), "carry no number"),  # an array, even monitored
    ],
)  # fmt: skip
def test_a_trend_draws_monitored_numbers_only(name, change, why) -> None:
    doc = _trend(name)
    if change:
        change(role(doc, name))
    _refused(doc, rf"panel trend 'Level': \['{name}'\].*{why}")


def test_the_loop_family_serves_the_actuator_and_names_its_trends() -> None:
    loop = load_families()["loop_contract"]
    actuator, target = loop.role("actuator"), loop.role("target")
    assert actuator.suffix == ":Actuator_RBV" and not actuator.writable
    # declared as the last target is: a monitored number in the actuator's unit, archived
    assert actuator.model_dump(exclude={"name", "suffix", "label"}) == target.model_dump(exclude={"name", "suffix", "label"})  # fmt: skip
    readings = loop.panel.readings
    assert readings.index("actuator") == readings.index("target") + 1
    assert [(t.title, t.roles) for t in loop.panel.trends] == [
        ("Value", ["value_display", "setpoint_display", "mean_display"]),
        ("Averaged error", ["mean_error"]),
        ("Actuator", ["actuator", "target"]),
    ]


def test_the_niusb_621x_family_is_ioc_daqs_6211_record_names() -> None:
    """GEECS-BELLA/ioc-daq's USB6211 records (measComp's names), written only at the outputs; the 6210 is the same set less ao1-2."""
    daq = load_families()["niusb_621x"]
    assert daq.kind == "setpoint_device" and not daq.per_axis and not daq.actions
    suffixes = {r.suffix for r in daq.roles}
    want = {"Model", "SerialNumber", "Connected", "LastError", "Firmware", "Ao1", "Ao2"}
    want |= {f"Ai{n}" for n in range(1, 17)} | {f"Bi{n}" for n in range(1, 5)}
    want |= {f"Bo{n}" for n in range(1, 5)} | {f"Bo{n}_RBV" for n in range(1, 5)}
    assert suffixes == want
    writable = sorted(r.name for r in daq.roles if r.writable)
    assert writable == ["ao1", "ao2", "bo1", "bo2", "bo3", "bo4"]
    # an AO has no readback record: the setpoint is its own value, bounded by the record's DRVL/DRVH
    ao = daq.role("ao1")
    assert ao.type == "setpoint" and ao.readback is None and ao.write_suffix == "Ao1"
    assert {"DRVH", "DRVL"} <= set(ao.fields) and ao.limits is None
    assert daq.role("bo2").readback == "bo2_rbv" and not daq.role("bo2_rbv").writable
    # the 621x's inputs are port 0, its outputs port 1
    assert (daq.role("bi1").label, daq.role("bo1").label) == (
        "Bi1 (P0.0)",
        "Bo1 (P1.0)",
    )
    # its output readback is a read of the port (pfiRead), valid before any write
    assert daq.role("bo1_rbv").label == "Bo1 read back (P1.0)"
    _railed_is_writable(daq)
    assert [(g.title, g.layout) for g in daq.panel.rail] == [("Analog outputs", "fields"), ("Digital outputs", "grid")]  # fmt: skip
    # the text roles are text; the char arrays are never archived (the appliance keeps scalars)
    assert {r.name: r.text for r in daq.roles if r.text} == {"last_error": "char_array", "model": "string", "serial": "string", "firmware": "char_array"}  # fmt: skip
    assert not any(r.archive for r in daq.roles if r.text == "char_array")


def test_the_niusb_6525_family_is_ioc_daqs_6525_record_names() -> None:
    """GEECS-BELLA/ioc-daq's USB6525 records: eight relays with their last-written and known states, eight inputs; only the relays are written."""
    relays = load_families()["niusb_6525"]
    assert (
        relays.kind == "setpoint_device" and not relays.per_axis and not relays.actions
    )
    suffixes = {r.suffix for r in relays.roles}
    want = {
        "Model",
        "SerialNumber",
        "Connected",
        "LastError",
        "Firmware",
        "BoWord",
        "BoWord_RBV",
        "AllOff",
    }
    want |= {f"Bo{n}{s}" for n in range(1, 9) for s in ("", "_RBV", "_Known")}
    want |= {f"Bi{n}" for n in range(1, 9)}
    assert suffixes == want
    assert sorted(r.name for r in relays.roles if r.writable) == sorted([f"bo{n}" for n in range(1, 9)] + ["bo_word", "all_off"])  # fmt: skip
    # the whole-byte write: the only way to make the relays known after a start, so the page offers it, confirmed
    word = relays.role("bo_word")
    assert word.readback == "bo_word_rbv" and word.confirm == "hazard" and word.write_suffix == "BoWord"  # fmt: skip
    # the one-press form of it: every relay off (ioc-daq's AllOff writes BoWord 0), first on the rail
    off = relays.role("all_off")
    assert (
        off.type == "command"
        and off.confirm == "hazard"
        and off.write_suffix == "AllOff"
    )
    assert relays.panel.rail[0].roles == ["all_off", "bo_word"]
    assert all(relays.role(f"bo{n}").readback == f"bo{n}_rbv" for n in range(1, 9))
    # the 6525's relays are port 0, its inputs port 1 (the 621x's the other way round)
    assert (relays.role("bo1").label, relays.role("bi1").label) == (
        "Bo1 (P0.0)",
        "Bi1 (P1.0)",
    )
    _railed_is_writable(relays)
    assert [g.title for g in relays.panel.rail] == [
        "All relays (first, after every IOC start)",
        "Relays",
    ]
    assert not any(r.archive for r in relays.roles if r.text == "char_array")


def test_the_fw102c_family_is_the_wheels_record_names() -> None:
    """geecs-epics' fw102c.template at channel 0: the position by number and by name, both written through the position setpoint; the sensor mode read only."""
    wheel = load_families()["fw102c"]
    assert wheel.kind == "setpoint_device" and not wheel.per_axis and not wheel.actions
    assert {r.suffix for r in wheel.roles} == {
        "pos_channel0",
        "pos_channel0:SP",
        "filter_channel0",
        "status_channel0",
        "sensors_channel0",
        "speed_channel0",
        "trig_channel0",
        "pcount_channel0",
        "id_channel0",
    }
    # two writes, both a move: the number (a longout, 1..6) and the name (an mbbo into it)
    assert {r.name: r.write_suffix for r in wheel.roles if r.writable} == {
        "filter": "filter_channel0:SP",
        "position_sp": "pos_channel0:SP",
    }
    # a screen's select binds the name: an enum whose choices are the mbbi's own states
    name = wheel.role("filter")
    assert name.type == "enum" and name.choices is None
    # a move's put completes when the wheel reports the position: the module waits on it as a move
    number = wheel.role("position_sp")
    assert name.settled_by == number.settled_by == "position"
    assert (number.readback, number.integer, number.limits) == ("position", True, (1, 6))  # fmt: skip
    # the sensor mode is the wheel's setting (LabVIEW's connect-time choice), never the page's
    sensors = wheel.role("sensors")
    assert sensors.level == "expert" and not sensors.writable
    assert {r.name for r in wheel.roles if r.archive} == {"position", "position_sp", "status", "sensors"}  # fmt: skip
    assert wheel.role("model").text == "string"
    _railed_is_writable(wheel)
    assert wheel.panel.rail[0].roles == ["filter", "position_sp"]


def test_the_delay_generator_family_is_the_contracts_names() -> None:
    """geecs-epics' delay-generator contract: channels A-H, outputs T0 to GH, the trigger, the single shot, the error and the verified flag, every model's union."""
    dg = load_families()["delay_generator"]
    assert dg.kind == "setpoint_device" and not dg.per_axis and not dg.actions
    channels, outputs = "ABCDEFGH", ["T0", "A", "B", "AB", "C", "D", "CD", "EF", "GH"]
    want = {"Unverified_RBV", "Error_RBV", "ErrorMessage_RBV"}
    want |= {f"{c}:{s}" for c in channels for s in ("Delay_RBV", "Delay_RBV:TOL", "Reference_RBV")}  # fmt: skip
    want |= {f"{o}:{s}_RBV" for o in outputs for s in ("Amplitude", "Offset", "Polarity", "Load", "Mode")}  # fmt: skip
    want |= {f"{o}:Amplitude_RBV:TOL" for o in outputs}
    want |= {f"Trigger{s}_RBV" for s in ("Source", "Level", "Slope", "Load", "Rate")}
    want |= {"SingleShot"}
    assert {r.suffix for r in dg.roles} == want
    # each delay is a settable: written at <CH>:Delay, confirmed on <CH>:Delay_RBV within the IOC's :TOL
    for c in channels:
        assert dg.setpoint_for(f"{c}:Delay_RBV") == f"{c}:Delay"
        assert dg.tolerance_for(f"{c}:Delay_RBV") == f"{c}:Delay_RBV:TOL"
        assert dg.role(f"{c.lower()}_delay_tol").read_mode == "once"
        # a delay reads its readback, never the setpoint record: a DG535's reads UDF INVALID until written
        delay = dg.role(f"{c.lower()}_delay")
        assert (delay.suffix, delay.readback) == (f"{c}:Delay_RBV", delay.name)
    # each amplitude too, within the IOC's <O>:Amplitude_RBV:TOL (a model whose IOC serves none omits it)
    for o in outputs:
        assert (
            dg.role(f"{o.lower()}_amplitude").tolerance_by
            == f"{o.lower()}_amplitude_tol"
        )
        assert dg.role(f"{o.lower()}_amplitude_tol").suffix == f"{o}:Amplitude_RBV:TOL"
    # the single shot: a write-only command, no readback, no setpoint pair
    shot = dg.role("single_shot")
    assert (shot.type, shot.suffix, shot.write, shot.readback) == (
        "command",
        "SingleShot",
        None,
        None,
    )
    # every setting reads its readback and writes its setpoint; a delay and an amplitude confirm a set
    writable = [r for r in dg.roles if r.writable and r.type != "command"]
    assert all(r.suffix == f"{r.write}_RBV" for r in writable)
    assert all(
        (r.tolerance_by is None) != r.name.endswith(("_delay", "_amplitude"))
        for r in writable
    )
    # the verified flag is the one fault bit: a set waits on it
    assert [r.suffix for r in dg.roles if r.fault] == ["Unverified_RBV"]
    assert not any(r.archive for r in dg.roles if r.text)
    _railed_is_writable(dg)
    assert [g.title for g in dg.panel.rail] == ["Delays", "Outputs", "Trigger"]


def test_the_plc_dio_family_reads_each_coil_and_writes_its_setpoint() -> None:
    """geecs-epics' plc_coil / plc_input / plc_comm templates: 32 coils read at do_ch<n> and written at do_ch<n>:SP, 32 inputs, the poll counters."""
    plc = load_families()["plc_dio"]
    assert plc.kind == "setpoint_device" and not plc.per_axis
    coils = [plc.role(f"do{n}") for n in range(1, 33)]
    # a control shows the coil (the FC1 readback), never the last put: one role over two records
    assert [(r.suffix, r.write_suffix, r.type) for r in coils] == [(f"do_ch{n}", f"do_ch{n}:SP", "bit") for n in range(1, 33)]  # fmt: skip
    assert all(r.read_mode == "monitor" and r.archive and r.readback is None for r in coils)  # fmt: skip
    inputs = [plc.role(f"di{n}") for n in range(1, 33)]
    assert [(r.suffix, r.type, r.writable) for r in inputs] == [(f"di_ch{n}", "bit", False) for n in range(1, 33)]  # fmt: skip
    assert {r.suffix for r in plc.roles} - {r.suffix for r in [*coils, *inputs]} == {
        "comm:coils_read_ok",
        "comm:coils_io_errors",
        "comm:inputs_read_ok",
        "comm:inputs_io_errors",
    }
    # each coil its own action: a device's allow names the coils a page may switch
    assert {a: v.roles for a, v in plc.actions.items()} == {f"do{n}": [f"do{n}"] for n in range(1, 33)}  # fmt: skip
    assert not any(r.fault for r in plc.roles)
    _railed_is_writable(plc)
    (outputs,) = plc.panel.rail
    assert (outputs.title, outputs.layout) == ("Outputs", "grid")


def test_a_plc_device_allows_the_coils_its_pages_may_switch() -> None:
    """A device's allow is its open coils: the others are read, shown and never written."""
    open_coils = [f"do{n}" for n in (*range(1, 15), *range(18, 31))]
    doc = {"devices": {"U_Plc": {"family": "plc_dio", "allow": open_coils}}}
    entry = PanelDevices.model_validate(doc).devices["U_Plc"]
    plc = load_families()["plc_dio"]
    assert entry.allowed_actions(plc) == open_coils
    assert {r.name for r in entry.resolve(plc)} >= {"do15", "do16", "do17", "do31", "do32"}  # fmt: skip


def test_the_emq_triplet_family_is_the_composites_record_names() -> None:
    """geecs-epics' emq_composite.template: three signed magnets on one IOC; the supplies are a tdk_zplus_chain device."""
    emq = load_families()["emq_triplet_bipolar"]
    assert emq.kind == "setpoint_device" and not emq.per_axis
    for ch in ("ch1", "ch2", "ch3"):
        sp, tol = emq.role(f"current_limit_{ch}_sp"), emq.role(f"current_settled_{ch}_tol")  # fmt: skip
        # a set is judged on the settled current: NaN while its step runs, then the signed measured current
        assert (sp.suffix, sp.readback, sp.tolerance_by, sp.tolerance) == (f"current_limit_{ch}:SP", f"current_settled_{ch}", f"current_settled_{ch}_tol", None)  # fmt: skip
        assert (tol.suffix, tol.type, tol.level, tol.read_mode) == (f"current_settled_{ch}:TOL", "readback", "expert", "once")  # fmt: skip
        assert not (tol.writable or tol.archive)
        assert emq.setpoint_for(f"current_settled_{ch}") == f"current_limit_{ch}:SP"
        assert emq.tolerance_for(f"current_settled_{ch}") == f"current_settled_{ch}:TOL"
        # no set is judged on the programmed or the raw measured current: both are plain readbacks
        assert emq.setpoint_for(f"current_limit_{ch}") is None and emq.setpoint_for(f"current_{ch}") is None  # fmt: skip
        assert f"current_limit_{ch}_tol" not in emq.role_names()
        # the settled current is NaN while a step runs: archived as the measured current and busy instead
        assert (emq.role(f"current_{ch}").archive, emq.role(f"current_settled_{ch}").archive) == (True, False)  # fmt: skip
        # the sequence's words are enums read by name; busy is no fault bit (it rises on every set)
        assert {emq.role(f"{r}_{ch}").type for r in ("state", "busy", "polarity")} == {"enum"}  # fmt: skip
        assert emq.role(f"message_{ch}").text == "string"
        assert emq.role(f"reset_{ch}").type == "command"
        request, state = emq.role(f"output_{ch}_sp"), emq.role(f"output_{ch}")
        # the request reads 0 after every start whatever the unit does: written, never read; the unit's state is its readback
        assert (request.suffix, request.type, request.readback, request.confirm) == (f"output_{ch}:SP", "bit", f"output_{ch}", "hazard")  # fmt: skip
        assert request.read_mode == "never" and request.writable and request.archive
        assert (state.suffix, state.type, state.read_mode, state.writable, state.fault) == (f"output_{ch}", "bit", "monitor", False, False)  # fmt: skip
        # the request's buttons show no state, so the state is a reading; the raw measured current too (the setpoint's own is NaN mid-step)
        assert {f"output_{ch}", f"current_{ch}", f"message_{ch}"} <= set(emq.panel.readings)  # fmt: skip
    # nothing of the trim's (ch4): it is the chain's
    assert not [r for r in emq.roles if "ch4" in r.suffix]
    assert not any(r.fault for r in emq.roles)
    assert {a: len(v.roles) for a, v in emq.actions.items()} == {"current": 3, "output": 3, "reset": 3}  # fmt: skip
    _railed_is_writable(emq)
    assert [g.title for g in emq.panel.rail] == ["EMQ1", "EMQ2", "EMQ3"]
    assert set(emq.panel.buttons) == {"output_ch1_sp", "output_ch2_sp", "output_ch3_sp"}


def test_the_tdk_chain_family_is_four_units_each_its_own_action() -> None:
    """geecs-epics' tdk_zplus.template once per unit, ch1-ch4 under one prefix: the IOC that owns the line."""
    chain = load_families()["tdk_zplus_chain"]
    assert chain.kind == "setpoint_device" and not chain.per_axis
    for ch in ("ch1", "ch2", "ch3", "ch4"):
        for what in ("current_limit", "voltage_limit"):
            sp = chain.role(f"{what}_{ch}_sp")
            assert (sp.suffix, sp.readback, sp.tolerance_by) == (f"{what}_{ch}:SP", f"{what}_{ch}", f"{what}_{ch}_tol")  # fmt: skip
            assert chain.setpoint_for(f"{what}_{ch}") == f"{what}_{ch}:SP"
            assert chain.tolerance_for(f"{what}_{ch}") == f"{what}_{ch}:TOL"
        out = chain.role(f"enable_output_{ch}_sp")
        assert (out.suffix, out.readback, out.confirm) == (f"enable_output_{ch}:SP", f"enable_output_{ch}", "hazard")  # fmt: skip
        # the panel's output-off bit records an operator, not a fault
        assert not chain.role(f"panel_off_{ch}").fault
    assert [r.name for r in chain.roles if r.fault] == [f"{b}_ch{n}" for n in (1, 2, 3, 4) for b in ("fault", "interlock")]  # fmt: skip
    # each unit its own action: a device's allow names the units a page may set
    assert {a: v.roles for a, v in chain.actions.items()} == {f"ch{n}": [f"enable_output_ch{n}_sp", f"current_limit_ch{n}_sp", f"voltage_limit_ch{n}_sp"] for n in (1, 2, 3, 4)}  # fmt: skip
    _railed_is_writable(chain)
    # a chain whose ch1-3 a composite drives offers the trim alone
    doc = {"devices": {"U_Chain": {"family": "tdk_zplus_chain", "allow": ["ch4"]}}}
    assert PanelDevices.model_validate(doc).devices["U_Chain"].allowed_actions(chain) == ["ch4"]  # fmt: skip


def test_the_ls455_family_reads_the_gaussmeter_and_writes_nothing() -> None:
    """geecs-epics' ls455.template: the field raw and calibrated, the settings and the status register, every role read only; a sensor family."""
    gauss = load_families()["ls455"]
    assert gauss.kind == "sensor" and not gauss.per_axis and not gauss.actions
    assert {r.suffix for r in gauss.roles} == {
        "rawfield",
        "field",
        "unit",
        "range",
        "autorange",
        "meas_mode",
        "dc_resolution",
        "opst_fault",
        "opst_no_probe",
        "opst_overload",
        "opst_cal_error",
        "idn",
        "self_test",
        *(f"calibrationcoefficient{n}" for n in range(4)),
    }
    # read only: no role a page may write, so no rail, and no setpoint a scan could confirm a set on
    assert not any(r.writable for r in gauss.roles) and not gauss.panel.rail
    assert all(r.type in ("readback", "enum", "bit") for r in gauss.roles)
    assert gauss.setpoint_role_for("rawfield") is None
    # the field's units are the record's EGU (tesla as deployed), never the family's
    assert (
        gauss.role("rawfield").units is None and "EGU" in gauss.role("rawfield").fields
    )
    assert {r.name for r in gauss.roles if r.archive} == {
        "rawfield",
        "field",
        "unit",
        "opst_fault",
        "opst_no_probe",
        "opst_overload",
        "opst_cal_error",
    }
    assert sorted(r.name for r in gauss.roles if r.fault) == ["opst_cal_error", "opst_no_probe", "opst_overload"]  # fmt: skip
    assert gauss.role("idn").text == "string"
    _railed_is_writable(gauss)
    assert [t.roles for t in gauss.panel.trends] == [["rawfield"]]


def test_the_live_analysis_family_names_what_every_instance_serves_and_no_output() -> (
    None
):
    """GeecsLiveAnalysis/PV_CONTRACT.md's shared records only: an instance's values are the IOC's to name, in its sample layout."""
    live = load_families()["live_analysis"]
    assert live.kind == "live_analysis" and not live.per_axis and not live.actions
    suffixes = {r.suffix for r in live.roles}
    assert suffixes == {
        "Connected_RBV", "Received_RBV", "Analysed_RBV", "Dropped_RBV", "AnalysisTime_RBV",
        "Flags_RBV", "StreamStatus_RBV", "LastError_RBV",
        "Recipe_RBV", "Core_RBV", "Applied_RBV", "Stream_RBV", "SampleLayout_RBV",
        "Sample_RBV",
        "Steps_RBV", "Edited_RBV", "Revision_RBV", "Refused_RBV", "SettingsError_RBV",
    }  # fmt: skip
    # read only: no Steps put, no Revert, until the IOC has access security
    assert not any(r.writable for r in live.roles)
    # the sample is read by the Control Room's own route, never by the module's bridge, never JSON in /arrays
    assert (
        live.role("sample").type == "array" and live.role("sample").read_mode == "never"
    )
    # the frames counted: the stream's and the analysis's, each judged by its own advance
    assert {r.name for r in live.roles if r.type == "counter"} == {
        "received",
        "analysed",
    }
    # nothing archived from the family: the archive policy's native includes keep a live analysis
    assert not any(r.archive for r in live.roles)
    assert live.panel is not None and not live.panel.rail and not live.panel.trends


def test_no_registry_kind_is_a_live_analysis() -> None:
    """A live analysis is a panel device only: no scan binds it, so no registry kind serves its family."""
    registry_kinds = {
        member.model_fields["kind"].annotation.__args__[0]
        for member in NativeDevice.__args__[0].__args__
    }
    assert (
        "live_analysis" in FamilyKind.__args__ and "live_analysis" not in registry_kinds
    )


def test_a_live_analysis_is_a_panel_device() -> None:
    doc = {
        "devices": {
            "bench_charge": {"family": "live_analysis", "prefix": "bench:charge:"}
        }
    }
    panels = PanelDevices.model_validate(doc)
    assert panels.devices["bench_charge"].family == "live_analysis"


# ---- a per-axis family's shared roles: the device's own records, at the prefix
def _per_axis(**shared: bool) -> dict:
    """The tiny family as a per-axis one, with the named roles shared."""
    doc = {**copy.deepcopy(TINY), "template": "axes", "per_axis": True, "actions": {}}
    for name in shared:
        role(doc, name)["shared"] = True
    return doc


def test_a_shared_role_is_read_at_the_prefix_and_every_other_under_its_axis() -> None:
    from geecs_schemas import role_pv, role_places

    loop = load_families()["loop_contract"]
    assert loop.per_axis
    mode, setpoint, actuator = loop.role("mode"), loop.role("setpoint"), loop.role("actuator")  # fmt: skip
    assert mode.shared and not setpoint.shared
    assert role_pv("exp:stab:", "x", mode) == "exp:stab:Mode" == role_pv("exp:stab:", None, mode)  # fmt: skip
    assert role_pv("exp:stab:", "x", setpoint, write=True) == "exp:stab:x:Setpoint"
    assert role_pv("exp:stab:", "y", actuator) == "exp:stab:y:Actuator_RBV"
    with pytest.raises(ValueError, match="not writable"):
        role_pv("exp:stab:", "y", actuator, write=True)
    places = role_places(list(loop.roles), ("x", "y"))
    shared = [r.name for a, r in places if a is None]
    assert shared == [r.name for r in loop.roles if r.shared] and "mode" in shared
    assert [a for a, r in places if r.name == "gain"] == ["x", "y"]
    assert len(places) == len(shared) + 2 * sum(not r.shared for r in loop.roles)
    # a device with no axes: every role once, with none
    assert role_places(list(loop.roles), ()) == [(None, r) for r in loop.roles]


def test_the_loop_family_keeps_the_loops_own_records_apart_from_each_axiss() -> None:
    """geecs-epics' loop contract, "Names": the loop's records at its prefix, each axis's under ``<prefix><axis>:``."""
    loop = load_families()["loop_contract"]
    own = {"mode", "mode_taken", "state", "reason", "reason_text", "use_current", "accept", "average", "averages", "steps", "owns", "heartbeat", "off_since_boot", "stepping", "axes"}  # fmt: skip
    assert own <= {r.name for r in loop.roles if r.shared}
    per_axis = {r.name: r.suffix for r in loop.roles if not r.shared}
    assert {"setpoint", "gain", "deadband", "max_step", "limit_low", "limit_high", "value", "error", "mean_error", "resolution", "step", "target", "actuator"} <= set(per_axis)  # fmt: skip
    assert all(suffix.startswith(":") for suffix in per_axis.values())
    assert [(g.title, {loop.role(r).shared for r in g.roles}) for g in loop.panel.rail] == [("Loop", {True}), ("Target", {False}), ("Tuning", {False}), ("Travel limits", {False})]  # fmt: skip
    assert loop.role("mode").settled_by == "mode_taken"


def test_the_loop_archives_no_role_another_archived_role_determines() -> None:
    """``value_display`` (the value in the operator's unit) and ``error`` (value minus
    setpoint) post on every frame and are fixed functions of archived roles."""
    loop = load_families()["loop_contract"]
    assert {r.name for r in loop.roles if r.archive} == {"mode", "mode_taken", "state", "reason", "average", "owns", "setpoint", "gain", "deadband", "max_step", "limit_low", "limit_high", "value", "mean_error", "step", "target", "actuator"}  # fmt: skip


def test_a_shared_role_needs_a_per_axis_family() -> None:
    doc = copy.deepcopy(TINY)
    role(doc, "mean")["shared"] = True
    _refused(doc, "shared, but the family is not per_axis")


def test_a_shared_role_links_only_to_shared_roles_and_an_axis_role_to_a_shared_counter_or_flag() -> None:  # fmt: skip
    _refused(_per_axis(level_sp=True), "shared, but its readback 'level' repeats per axis")  # fmt: skip
    FamilyFile.model_validate(_per_axis(level=True, level_sp=True))
    # the module reads a counter or a computed flag wherever it is: an axis's value judged by the device's one
    family = FamilyFile.model_validate(_per_axis(counter=True, flag=True))
    assert family.role("mean").fresh_by == "counter" and family.role("counter").shared
    # a page reads a control's readback, done flag and tolerance on the control's axis: never a shared one
    _refused(_per_axis(level=True), "repeats per axis, but its readback 'level' is shared")  # fmt: skip
    doc = _per_axis(level=True, level_sp=True)
    role(doc, "acquire")["settled_by"] = "level"
    _refused(doc, "repeats per axis, but its settled_by 'level' is shared")


def test_a_rail_group_or_a_trend_is_the_devices_or_an_axiss_never_both() -> None:
    rail = {"rail": [{"title": "Run", "roles": ["level_sp", "acquire"]}]}
    FamilyFile.model_validate({**_per_axis(), "panel": rail})  # both an axis's
    _refused({**_per_axis(acquire=True), "panel": rail}, "rail group 'Run' mixes shared roles with per-axis ones")  # fmt: skip
    trend = {"trends": [{"title": "Level", "roles": ["level", "mean"]}]}
    FamilyFile.model_validate({**_per_axis(), "panel": trend})
    own = dict(level=True, level_sp=True)  # the level and its setpoint the device's own
    _refused({**_per_axis(**own), "panel": trend}, "trend 'Level' mixes shared roles with per-axis ones")  # fmt: skip
    # readings may name both: the device's are drawn once, an axis's in its pane
    FamilyFile.model_validate({**_per_axis(**own), "panel": {"readings": ["level", "mean"]}})  # fmt: skip


def test_plc_shutter_writes_only_the_ioc_command() -> None:
    shutter = load_families()["plc_shutter"]
    assert {role.suffix for role in shutter.roles if role.writable} == {"cmd"}
    assert shutter.actions["position"].roles == ["cmd"]
    assert {role.name for role in shutter.roles if role.archive} == {
        "cmd",
        "state",
        "expected",
        "busy",
        "timeout",
        "mismatch",
    }
