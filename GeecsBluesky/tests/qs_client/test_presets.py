"""expand_preset: a saved preset → the stock plan queue item (PR 2, #807)."""

from __future__ import annotations

import pytest

from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_bluesky.qs_client.presets import expand_preset, scan_variable_reference
from geecs_bluesky.utils import device_reference
from geecs_schemas import Preset, ScanVariables

CATALOG = ScanVariables.model_validate(
    {
        "schema_version": 1,
        "variables": {
            "EMQ1 Current": {
                "target": "U_EMQTripletBipolar:Current_Limit.Ch1",
                "kind": "setpoint",
            },
            "JetZ_with_probe": {
                "kind": "pseudo",
                "targets": [{"target": "U_Jet:Z", "forward": "x"}],
                "mode": "absolute",
            },
        },
    }
).variables


def sweep_call(axis="EMQ1 Current", positions=None):
    spec = {
        "kind": "list",
        "axis": axis,
        "positions": positions or [1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
    }
    return {
        "name": "sweep",
        "kwargs": {
            "sweep": {"trajectory": {"kind": "axes", "axes": [spec]}},
            "shots_per_step": 20,
        },
    }


def _preset(**overrides) -> Preset:
    base = {
        "name": "emq1",
        "description": "emq1 sweep",
        "trigger_profile": "HTU-Normal",
        "devices": [
            {"device": "UC_ALineEBeam3"},
            {"device": "UC_VisaEBeam1", "save_images": False},
            {"device": "U_BCaveICT", "save_images": False},
        ],
        "plan": sweep_call(),
    }
    base.update(overrides)
    return Preset.model_validate(base)


def test_device_reference_spellings() -> None:
    assert device_reference("U_S1H") == "U_S1H"
    assert device_reference("U_S1H", "Current") == "U_S1H.current"
    assert (
        device_reference("U_ESP_JetXYZ", "Position.Axis 1")
        == "U_ESP_JetXYZ.position_axis_1"
    )
    assert device_reference("2BL-Shutter") == "2bl_shutter"


def test_scan_variable_reference_from_pair_and_catalog() -> None:
    assert scan_variable_reference("U_S1H:Current") == "U_S1H.current"
    assert scan_variable_reference("U_S1H") == "U_S1H"
    # the namespace's collision rule: a protocol-named variable binds with "_"
    assert scan_variable_reference("UC_Cam:trigger") == "UC_Cam.trigger_"
    assert (
        scan_variable_reference("EMQ1 Current", CATALOG)
        == "U_EMQTripletBipolar.current_limit_ch1"
    )
    # a pseudo is its own namespace noun under the catalog name
    assert scan_variable_reference("JetZ_with_probe", CATALOG) == "JetZ_with_probe"


def test_expand_builds_the_stock_plan_item() -> None:
    item = expand_preset(
        _preset(), catalog=CATALOG, md={"geecs": {"submission": {"client": "c"}}}
    )
    assert item.name == "sweep"
    assert item.args == [
        ["UC_ALineEBeam3", "UC_VisaEBeam1.scalars", "U_BCaveICT.scalars"],
    ]
    assert (
        item.kwargs["sweep"]["trajectory"]["axes"][0]["axis"]
        == "U_EMQTripletBipolar.current_limit_ch1"
    )
    assert item.kwargs["shots_per_step"] == 20
    assert item.kwargs["trigger_profile"] == "HTU-Normal"
    assert item.kwargs["md"] == {
        "description": "emq1 sweep",
        "geecs": {"submission": {"client": "c"}, "preset": "emq1"},
    }


def test_a_presets_scan_type_rides_in_md_never_as_a_keyword() -> None:
    assert "scan_type" not in expand_preset(_preset()).kwargs["md"]["geecs"]
    item = expand_preset(_preset(scan_type="emq1-focus"))
    assert item.kwargs["md"]["geecs"]["scan_type"] == "emq1-focus"
    assert "scan_type" not in item.kwargs
    # a client's own choice in md wins over the preset's default
    picked = expand_preset(
        _preset(scan_type="emq1-focus"), md={"geecs": {"scan_type": "other"}}
    )
    assert picked.kwargs["md"]["geecs"]["scan_type"] == "other"


def test_native_image_save_rides_as_the_plans_keyword_only_when_set() -> None:
    """Unset defers to the experiment default the worker reads per run (#738)."""
    assert "native_image_save" not in expand_preset(_preset()).kwargs
    item = expand_preset(_preset(native_image_save=False))
    assert item.kwargs["native_image_save"] is False
    assert "native_image_save" not in item.kwargs["md"]  # a plan argument, not md


def test_background_telemetry_rides_as_the_plans_keyword_only_when_set() -> None:
    """Unset defers to the experiment default the worker reads per run (#1016)."""
    assert "background_telemetry" not in expand_preset(_preset()).kwargs
    item = expand_preset(_preset(background_telemetry=False))
    assert item.kwargs["background_telemetry"] is False
    assert "background_telemetry" not in item.kwargs["md"]


@pytest.mark.parametrize(
    ("field", "copy", "top_levels"),
    [
        ("native_image_save", True, (False, None)),
        ("trigger_profile", "HTU-Other", ("HTU-Normal", None)),
        ("background_telemetry", True, (False, None)),
    ],
)
def test_run_level_field_in_plan_kwargs_is_refused_not_merged(
    field, copy, top_levels
) -> None:
    """The preset field is the one source of truth: a kwargs copy cannot win (Codex, #944).

    Both run-level fields: the switch, and the trigger profile whose
    ``setdefault`` used to let a kwargs copy override the field.
    """
    from geecs_bluesky.qs_client.presets import RUN_LEVEL_FIELDS

    assert field in RUN_LEVEL_FIELDS
    call = sweep_call()
    call["kwargs"][field] = copy
    for top_level in top_levels:
        with pytest.raises(
            GeecsConfigurationError, match="preset field, not a plan keyword"
        ):
            expand_preset(_preset(**{field: top_level}, plan=call))


def test_count_preset_and_pair_spelled_variables() -> None:
    preset = _preset(
        trigger_profile=None,
        plan=sweep_call("U_S1H:Current", [0, 0.5, 1.0]),
    )
    item = expand_preset(preset)
    assert item.kwargs["sweep"]["trajectory"]["axes"][0] == {
        "kind": "list",
        "axis": "U_S1H.current",
        "positions": [0, 0.5, 1],
        "relative": False,
    }
    assert "trigger_profile" not in item.kwargs


def test_expand_refuses_no_plan_and_unknown_plan() -> None:
    with pytest.raises(GeecsConfigurationError, match="no plan call"):
        expand_preset(_preset(plan=None))
    with pytest.raises(GeecsConfigurationError, match="scan verb"):
        expand_preset(_preset(plan={"name": "tune_centroid"}))


def test_expand_a_pseudo_axis_to_its_namespace_noun() -> None:
    item = expand_preset(
        _preset(plan=sweep_call("JetZ_with_probe", [1, 2, 3])),
        catalog=CATALOG,
    )
    assert item.kwargs["sweep"]["trajectory"]["axes"][0]["axis"] == "JetZ_with_probe"
    assert "JetZ_with_probe" in item.references  # the preflight checks it exists
    assert "U_Jet" in item.needed  # its component's device: down refuses


def test_expansion_records_axis_references_and_preserves_order():
    item = expand_preset(_preset(plan=sweep_call("U_S1H.current", [2, 1, 2])))
    axis = item.kwargs["sweep"]["trajectory"]["axes"][0]
    assert axis["positions"] == [2, 1, 2]
    assert item.references[-1] == axis["axis"] == "U_S1H.current"


@pytest.mark.parametrize(
    "name", ["scan", "rel_scan", "grid_scan", "list_scan", "spiral"]
)
def test_moving_stock_presets_are_retired(name):
    with pytest.raises(GeecsConfigurationError, match="scan verb"):
        expand_preset(_preset(plan={"name": name}))


def test_alias_collision_is_rejected():
    call = sweep_call()
    call["kwargs"]["sweep"]["trajectory"]["axes"].append(
        {
            "kind": "list",
            "axis": "U_EMQTripletBipolar:Current_Limit.Ch1",
            "positions": [1, 2, 3, 4, 5, 6],
        }
    )
    with pytest.raises(GeecsConfigurationError, match="only once"):
        expand_preset(_preset(plan=call), catalog=CATALOG)


def test_a_preset_cannot_name_mv() -> None:
    with pytest.raises(GeecsConfigurationError, match="submit_plan\\('mv'"):
        expand_preset(_preset(plan={"name": "mv", "args": ["U_S1H:Current", 0.0]}))


def test_a_preset_cannot_name_apply_setup() -> None:
    with pytest.raises(GeecsConfigurationError, match="submit_plan\\('apply_setup'"):
        expand_preset(_preset(plan={"name": "apply_setup", "args": ["Amp4_DUMP_HP"]}))


# ------------------------------------------------------------- phase 2b
def test_the_required_devices_ride_as_required() -> None:
    preset = _preset(
        devices=[
            {"device": "UC_ALineEBeam3"},
            {"device": "UC_SlowCam", "required": False},
            {"device": "U_BCaveICT", "save_images": False},
        ],
        plan={"name": "count", "kwargs": {"num": 10, "acquisition": "fly"}},
    )
    item = expand_preset(preset)
    assert item.args == [["UC_ALineEBeam3", "UC_SlowCam", "U_BCaveICT.scalars"]]
    assert item.kwargs["required"] == ["UC_ALineEBeam3", "U_BCaveICT.scalars"]
    assert "non_essential" not in item.kwargs
    assert item.kwargs["acquisition"] == "fly"
    assert item.references == ["UC_ALineEBeam3", "UC_SlowCam", "U_BCaveICT.scalars"]
    # None required: an explicit empty list, never absent (absent = all).
    none = _preset(devices=[{"device": "UC_SlowCam", "required": False}])
    assert expand_preset(none).kwargs["required"] == []


def test_a_condition_is_never_required_once_the_tree_says_so() -> None:
    """A stampless device (its default ``required``) beside a non-essential camera."""
    preset = _preset(
        devices=[
            {"device": "UC_Cam"},
            {"device": "U_Gauge"},
            {"device": "UC_Slow", "required": False},
        ]
    )
    tree = {"UC_Cam.acq_timestamp", "UC_Slow.hdf", "U_Gauge", "U_Gauge.pressure"}
    item = expand_preset(preset, device_tree=tree)
    assert item.args[0] == ["UC_Cam", "U_Gauge", "UC_Slow"]
    assert item.kwargs["required"] == ["UC_Cam"]
    only_conditions = _preset(devices=[{"device": "UC_Cam"}, {"device": "U_Gauge"}])
    assert "required" not in expand_preset(only_conditions, device_tree=tree).kwargs


def test_a_non_identifier_device_is_classed_by_its_namespace_binding() -> None:
    """The tree names the binding (``uc_cam_2``), never the GEECS spelling."""
    preset = _preset(
        devices=[{"device": "UC-Cam 2"}, {"device": "UC_Slow", "required": False}]
    )
    tree = {"uc_cam_2.acq_timestamp", "UC_Slow.hdf"}
    item = expand_preset(preset, device_tree=tree)
    assert item.kwargs["required"] == ["uc_cam_2"]


def test_all_required_preset_carries_no_required_keyword() -> None:
    item = expand_preset(_preset())
    assert "required" not in item.kwargs and "acquisition" not in item.kwargs


def test_non_essential_scalars_only_streams_its_view() -> None:
    """2026-09-26: a non-essential with save_images off is its ``.scalars`` view.

    It streams its scalars by stamp (no files) — the refusal this replaces
    said a scalars-only device "cannot fly".
    """
    item = expand_preset(
        _preset(
            devices=[
                {"device": "UC_A"},
                {"device": "UC_Cam", "required": False, "save_images": False},
            ]
        )
    )
    assert item.args == [["UC_A", "UC_Cam.scalars"]]
    assert item.kwargs["required"] == ["UC_A"]
    assert item.references[:2] == ["UC_A", "UC_Cam.scalars"]


def test_a_fly_preset_keeps_its_mode_and_tick_period() -> None:
    preset = _preset(
        plan={
            "name": "count",
            "kwargs": {"num": 5, "acquisition": "fly", "shot_period": 0.5},
        }
    )
    item = expand_preset(preset)
    assert item.kwargs["acquisition"] == "fly"
    assert item.kwargs["shot_period"] == 0.5


def test_bad_acquisition_is_refused() -> None:
    with pytest.raises(GeecsConfigurationError, match="acquisition='sloppy'"):
        expand_preset(
            _preset(plan={"name": "count", "kwargs": {"acquisition": "sloppy"}})
        )


def test_generic_reference_resolution_preserves_literal_strings():
    from geecs_bluesky.qs_client.presets import _resolve

    references = []
    result = [
        _resolve(value, CATALOG, references)
        for value in ["U_S1H:Enable_Output", ["on", "off"], "EMQ1 Current", "on"]
    ]
    assert result == [
        "U_S1H.enable_output",
        ["on", "off"],
        "U_EMQTripletBipolar.current_limit_ch1",
        "on",
    ]
    assert references == [
        "U_S1H.enable_output",
        "U_EMQTripletBipolar.current_limit_ch1",
    ]


# -- a native EPICS camera's refused run shapes, in the worker's words ---------

#: The worker's bind-time sentence (``devices/native.refuse_native_detectors``).
STRICT_ONLY = (
    "ADTEST_CAM1: native EPICS detectors run in strict and fly scans only for now — "
)


def _native_preset(device: dict, **kwargs) -> Preset:
    return Preset.model_validate(
        {
            "name": "native",
            "devices": [{"device": "UC_Other"}, device],
            "plan": {"name": "count", "kwargs": {"num": 2, **kwargs}},
        }
    )


@pytest.mark.parametrize(
    "device",
    [{"device": "ADTEST_CAM1"}, {"device": "UC_Cam"}],
    ids=["native-camera", "gateway-device"],
)
def test_a_gated_preset_is_refused_as_retired_at_expansion(device: dict) -> None:
    """The retired mode's own reason, before any device rule could give another one."""
    with pytest.raises(GeecsConfigurationError) as info:
        expand_preset(
            _native_preset(device, acquisition="gated"),
            native_devices={"adtest_cam1"},
        )
    assert str(info.value) == (
        "preset 'native': acquisition='gated' is retired: strict is the one "
        "box-driven mode (a sweep may run under 1 Hz) — use "
        "acquisition='strict'"
    )


def test_an_unknown_acquisition_is_refused_at_expansion() -> None:
    with pytest.raises(GeecsConfigurationError, match="is not one of"):
        expand_preset(_native_preset({"device": "UC_Cam"}, acquisition="batch"))


def test_a_strict_native_camera_expands_required_or_not() -> None:
    loose = _native_preset({"device": "ADTEST_CAM1", "required": False})
    assert expand_preset(loose, native_devices={"ADTEST_CAM1"}).kwargs["required"] == [
        "UC_Other"
    ]
    item = expand_preset(
        _native_preset({"device": "ADTEST_CAM1"}), native_devices={"ADTEST_CAM1"}
    )
    assert item.args[0] == ["UC_Other", "ADTEST_CAM1"]


def test_a_native_positioner_takes_none_of_the_cameras_rules() -> None:
    """The registry judged by kind: a motor is a scan axis, never a stackless camera."""
    from geecs_schemas import NativeDevices

    registry = NativeDevices.model_validate(
        {
            "devices": {
                "ADTEST_CAM1": {"kind": "aravis_camera", "trigger_source": "software"},
                "SimMotor1": {"kind": "epics_motor", "axes": ["m1"]},
            }
        }
    ).devices
    # A per-row scalar device, with or without its scalars view, in any shape.
    item = expand_preset(
        _native_preset(
            {"device": "SimMotor1", "save_images": False}, acquisition="fly"
        ),
        native_devices=registry,
    )
    assert item.args[0] == ["UC_Other", "SimMotor1.scalars"]
    # And its axis is a scan variable spelled like a DB device's settable.
    assert scan_variable_reference("SimMotor1:m1") == "SimMotor1.m1"
    # The camera in the same registry keeps its refusals.
    with pytest.raises(GeecsConfigurationError, match="no scalars-only view"):
        expand_preset(
            _native_preset({"device": "ADTEST_CAM1", "save_images": False}),
            native_devices=registry,
        )
    # A raw mapping (the YAML's shape) is judged by its "kind" key the same way.
    raw = {"SimMotor1": {"kind": "epics_motor", "axes": ["m1"]}}
    assert expand_preset(
        _native_preset({"device": "SimMotor1", "save_images": False}),
        native_devices=raw,
    ).args[0] == ["UC_Other", "SimMotor1.scalars"]


def test_an_optimize_preset_with_a_native_camera_is_refused_at_expansion() -> None:
    from types import SimpleNamespace

    from geecs_schemas import OptimizerConfig

    config = OptimizerConfig(
        vocs={
            "variables": {"Motor:Current": [-1, 1]},
            "objectives": {"score": "MINIMIZE"},
        },
        measurements={"score": {"signal": "Meter:Value"}},
        generator={"name": "random"},
        run={"max_iterations": 3, "shots_per_step": 2},
    )
    resolver = SimpleNamespace(
        resolve_optimizer_config=lambda _: config,
        resolve_native_devices=lambda: SimpleNamespace(devices={"ADTEST_CAM1": None}),
    )
    preset = Preset(
        name="opt",
        devices=[{"device": "ADTEST_CAM1"}],
        plan={"name": "optimize", "kwargs": {"optimizer_config": "test"}},
    )
    with pytest.raises(GeecsConfigurationError) as info:
        expand_preset(preset, resolver=resolver)
    assert str(info.value) == (
        STRICT_ONLY + "not in optimize (its live frames are matched on gateway PVs)"
    )


def test_an_optimize_preset_passes_required_through_like_count() -> None:
    """``required`` rides as ``required=`` for optimize too; the objective's device is merged in."""
    from types import SimpleNamespace

    from geecs_schemas import OptimizerConfig

    config = OptimizerConfig(
        vocs={
            "variables": {"Motor:Current": [-1, 1]},
            "objectives": {"score": "MINIMIZE"},
        },
        measurements={"score": {"signal": "Meter:Value"}},
        generator={"name": "random"},
        run={"max_iterations": 3, "shots_per_step": 2},
    )
    resolver = SimpleNamespace(resolve_optimizer_config=lambda _: config)
    preset = Preset(
        name="opt",
        devices=[
            {"device": "Meter", "required": False},
            {"device": "UC_Slow", "required": False},
        ],
        plan={"name": "optimize", "kwargs": {"optimizer_config": "test"}},
    )
    item = expand_preset(preset, resolver=resolver)
    assert item.args[0] == ["Meter", "UC_Slow"]
    assert item.kwargs["required"] == ["Meter"]
    assert "non_essential" not in item.kwargs


class TestADeviceTheWorkerLacks:
    """A row the manager's tree does not have: left out unless the run requires it."""

    TREE = {"UC_Cam", "UC_Cam.acq_timestamp"}

    def test_one_not_required_is_left_out_of_the_item(self) -> None:
        preset = _preset(
            devices=[
                {"device": "UC_Cam"},
                {"device": "UC_Gone", "required": False, "save_images": False},
            ]
        )
        item = expand_preset(preset, device_tree=self.TREE)
        assert item.args[0] == ["UC_Cam"]
        assert item.left_out == ("UC_Gone",)
        assert "UC_Gone.scalars" not in item.references
        assert item.devices == ("UC_Cam",)
        assert "required" not in item.kwargs  # what is left is all required
        assert item.kwargs["md"]["geecs"]["devices_left_out"] == ["UC_Gone"]

    def test_a_required_one_stays_for_the_preflight_to_refuse(self) -> None:
        preset = _preset(
            devices=[{"device": "UC_Gone"}, {"device": "UC_Cam", "required": False}]
        )
        item = expand_preset(preset, device_tree=self.TREE)
        assert "UC_Gone" in item.args[0] and item.left_out == ()

    def test_without_a_tree_nothing_is_left_out(self) -> None:
        preset = _preset(
            devices=[{"device": "UC_Cam"}, {"device": "UC_Gone", "required": False}]
        )
        item = expand_preset(preset)
        assert item.args[0] == ["UC_Cam", "UC_Gone"] and item.left_out == ()

    def test_every_device_unknown_is_refused(self) -> None:
        preset = _preset(devices=[{"device": "UC_Gone", "required": False}])
        with pytest.raises(GeecsConfigurationError, match="knows none of its devices"):
            expand_preset(preset, device_tree=self.TREE)

    def test_the_tree_is_read_only_when_some_device_is_not_required(self) -> None:
        from geecs_bluesky.qs_client.presets import expand_against_tree

        asked: list[int] = []

        def tree() -> set[str]:
            asked.append(1)
            return self.TREE

        all_required = _preset(devices=[{"device": "UC_Cam"}])
        expand_against_tree(all_required, tree)
        assert asked == []
        some = _preset(
            devices=[{"device": "UC_Cam"}, {"device": "UC_Gone", "required": False}]
        )
        assert expand_against_tree(some, tree).left_out == ("UC_Gone",)
        assert asked == [1]

    def test_a_tree_that_cannot_be_read_leaves_the_plain_expansion(self) -> None:
        from geecs_bluesky.qs_client.presets import expand_against_tree

        def broken() -> set[str]:
            raise RuntimeError("manager unreachable")

        some = _preset(
            devices=[{"device": "UC_Cam"}, {"device": "UC_Gone", "required": False}]
        )
        item = expand_against_tree(some, broken)
        assert item.args[0] == ["UC_Cam", "UC_Gone"] and item.left_out == ()
