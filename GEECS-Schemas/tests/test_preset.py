"""Preset — the saved scan: device group + plan call (GEECS-Plugins#807, PR 2)."""

import json

import pytest
from pydantic import ValidationError

from geecs_schemas import SCHEMA_REGISTRY, PlanCall, Preset, PresetDevice, Sweep


def test_registry_has_preset_and_no_save_set():
    assert SCHEMA_REGISTRY["preset"] is Preset
    assert "save_set" not in SCHEMA_REGISTRY


def test_minimal_preset_is_a_device_group():
    preset = Preset(name="group", devices=[PresetDevice(device="UC_Cam")])
    assert preset.plan is None
    assert preset.devices[0].save_images is True
    assert preset.devices[0].required is True  # phase 2: waited on every shot
    assert preset.trigger_profile is None
    assert preset.native_image_save is None  # unset: the experiment default
    assert preset.background_telemetry is None  # unset: the experiment default


def test_full_preset_round_trips():
    document = {
        "schema_version": 1,
        "name": "emq1",
        "description": "emq1 sweep",
        "trigger_profile": "HTU-Normal",
        "native_image_save": False,
        "background_telemetry": True,
        "scan_type": "emq1-focus",
        "devices": [
            {"device": "UC_ALineEBeam3", "save_images": True, "required": True},
            {"device": "U_BCaveICT", "save_images": False, "required": True},
            {"device": "UC_SlowCam", "save_images": True, "required": False},
        ],
        "plan": {
            "name": "scan",
            "args": ["EMQ1 Current", 1.2, 1.7, 6],
            "kwargs": {"shots_per_step": 20, "acquisition": "strict"},
        },
    }
    preset = Preset.model_validate(document)
    assert preset.plan == PlanCall(
        name="scan",
        args=["EMQ1 Current", 1.2, 1.7, 6],
        kwargs={"shots_per_step": 20, "acquisition": "strict"},
    )
    assert preset.model_dump(mode="json") == document
    assert [d.required for d in preset.devices] == [True, True, False]


def test_the_old_essential_field_is_refused_naming_required():
    """Ruling 6: no alias — an ``essential`` preset fails, the message names the new field."""
    with pytest.raises(ValidationError, match="'essential' was renamed 'required'"):
        Preset.model_validate(
            {"name": "p", "devices": [{"device": "C", "essential": False}]}
        )


def test_native_image_save_is_one_value_per_scan():
    """The run-level switch (GEECS-Plugins#738): unset, on, or off — never per device."""
    for value in (None, True, False):
        preset = Preset.model_validate(
            {"name": "p", "native_image_save": value, "devices": [{"device": "C"}]}
        )
        assert preset.native_image_save is value
        assert preset.model_dump(mode="json")["native_image_save"] is value
    with pytest.raises(ValidationError):
        PresetDevice.model_validate({"device": "C", "native_image_save": False})


def test_background_telemetry_is_one_value_per_scan():
    """The run-level background switch (GEECS-Plugins#1016): unset, on, or off."""
    for value in (None, True, False):
        preset = Preset.model_validate(
            {"name": "p", "background_telemetry": value, "devices": [{"device": "C"}]}
        )
        assert preset.background_telemetry is value
        assert preset.model_dump(mode="json")["background_telemetry"] is value
    with pytest.raises(ValidationError):
        PresetDevice.model_validate({"device": "C", "background_telemetry": False})


def test_duplicate_devices_are_refused():
    with pytest.raises(ValidationError, match="more than once"):
        Preset(
            name="p",
            devices=[PresetDevice(device="UC_Cam"), PresetDevice(device="UC_Cam")],
        )


def test_unknown_keys_and_empty_names_are_refused():
    with pytest.raises(ValidationError):
        Preset.model_validate({"name": "p", "save_sets": ["x"]})
    with pytest.raises(ValidationError):  # the retired background-scan flag
        Preset.model_validate({"name": "p", "background": True})
    with pytest.raises(ValidationError):
        Preset.model_validate({"name": "p", "devices": [{"device": ""}]})
    with pytest.raises(ValidationError):
        Preset.model_validate({"name": "p", "plan": {"name": ""}})


def test_plan_arguments_are_plain_json():
    preset = Preset.model_validate(
        {
            "name": "p",
            "plan": {"name": "list_scan", "args": ["U_S1H:Current", [0, 0.5, 1.0]]},
        }
    )
    assert preset.plan.args[1] == [0, 0.5, 1.0]


@pytest.mark.parametrize(
    ("value", "kept"),
    [("electron-beams-standard", "electron-beams-standard"), ("", None), (None, None)],
)
def test_a_scan_type_is_a_types_name_or_none(value, kept):
    assert Preset.model_validate({"name": "p", "scan_type": value}).scan_type == kept


@pytest.mark.parametrize("value", ["Electron Beams", "type-x", "x" * 28, "1st"])
def test_a_scan_type_that_cannot_be_a_tag_is_refused(value):
    if value == "type-x":  # a legal stem; its tag is type-type-x
        assert Preset.model_validate({"name": "p", "scan_type": value}).scan_type
        return
    with pytest.raises(ValueError, match="scan type's name"):
        Preset.model_validate({"name": "p", "scan_type": value})


#: Every key the previous schema's Preset accepts; its readers refuse any other.
PREVIOUS_PRESET_KEYS = {
    "schema_version",
    "name",
    "description",
    "trigger_profile",
    "native_image_save",
    "background_telemetry",
    "devices",
    "plan",
}


def every_dump(preset):
    return [
        preset.model_dump(),
        preset.model_dump(mode="json"),
        json.loads(preset.model_dump_json()),
    ]


@pytest.mark.parametrize("unset", [{}, {"scan_type": None}, {"scan_type": ""}])
def test_a_preset_without_a_scan_type_dumps_only_keys_the_previous_schema_knew(unset):
    preset = Preset.model_validate({"name": "p", **unset})
    for dumped in every_dump(preset):
        assert set(dumped) <= PREVIOUS_PRESET_KEYS
        assert Preset.model_validate(dumped) == preset
    assert preset.model_dump(include={"name", "scan_type"}) == {"name": "p"}
    assert "name" not in preset.model_dump(exclude={"name"})


def test_a_chosen_scan_type_is_always_written():
    preset = Preset(name="p", scan_type="emq1-focus")
    for dumped in every_dump(preset):
        assert dumped["scan_type"] == "emq1-focus"
        assert Preset.model_validate(dumped) == preset


def test_a_preset_holding_a_sweep_is_stable_over_save_and_load():
    axes = [{"kind": "range", "axis": "x", "start": 0, "stop": 1, "num": 3}]
    sweep = Sweep.model_validate({"trajectory": {"kind": "axes", "axes": axes}})
    preset = Preset(
        name="p",
        plan=PlanCall(name="sweep", kwargs={"sweep": sweep.model_dump(mode="json")}),
    )
    saved = preset.model_dump(mode="json")
    assert set(saved["plan"]["kwargs"]["sweep"]) == {"trajectory"}
    assert Preset.model_validate(saved).model_dump(mode="json") == saved
