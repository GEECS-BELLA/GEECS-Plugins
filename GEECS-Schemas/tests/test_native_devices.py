"""NativeDevices — the native EPICS device registry (``native_devices.yaml``)."""

import pytest
from pydantic import ValidationError

from geecs_schemas import (
    DETECTOR_KINDS,
    SCHEMA_REGISTRY,
    AravisCamera,
    ArrayDetector,
    EpicsMotor,
    REGISTRY_KIND_FAMILIES,
    NativeDevices,
    FamilyFile,
    SetpointDevice,
    load_families,
)


def test_registered_as_a_document_kind() -> None:
    assert SCHEMA_REGISTRY["native_devices"] is NativeDevices


def test_a_registry_validates_and_round_trips() -> None:
    doc = {
        "schema_version": 1,
        "devices": {
            "UC_ExampleCam": {"kind": "aravis_camera", "trigger_source": "software"},
            "UC_Other": {"kind": "aravis_camera", "trigger_source": "line1"},
            "UC_Flir": {"kind": "aravis_camera", "trigger_source": "line0"},
        },
    }
    registry = NativeDevices.model_validate(doc)
    cam = registry.devices["UC_ExampleCam"]
    assert isinstance(cam, AravisCamera) and cam.trigger_source == "software"
    assert registry.devices["UC_Other"].trigger_source == "line1"
    assert registry.devices["UC_Flir"].trigger_source == "line0"
    assert registry.model_dump(mode="json") == doc


def test_a_motor_entry_names_its_axes_and_nothing_else() -> None:
    doc = {
        "schema_version": 1,
        "devices": {"U_ESP_JetXYZ": {"kind": "epics_motor", "axes": ["x", "y", "z"]}},
    }
    registry = NativeDevices.model_validate(doc)
    stage = registry.devices["U_ESP_JetXYZ"]
    assert isinstance(stage, EpicsMotor) and stage.axes == ["x", "y", "z"]
    assert registry.model_dump(mode="json") == doc


def test_an_array_detector_defaults_to_the_scope_contract_and_round_trips() -> None:
    doc = {
        "schema_version": 1,
        "devices": {
            "U_ExampleScope": {"kind": "array_detector", "trigger_source": "external"},
            "U_SimScope": {"kind": "array_detector", "trigger_source": "free_run"},
            "U_ExampleSpec": {
                "kind": "array_detector",
                "trigger_source": "external",
                "template": "spectrometer_contract",
            },
        },
    }
    registry = NativeDevices.model_validate(doc)
    scope = registry.devices["U_ExampleScope"]
    assert isinstance(scope, ArrayDetector) and scope.trigger_source == "external"
    assert scope.family_template == "scope_contract"  # the kind's default
    assert registry.devices["U_SimScope"].trigger_source == "free_run"
    # The spectrometer shares the kind through its family.
    assert registry.devices["U_ExampleSpec"].family_template == "spectrometer_contract"
    assert "array_detector" in DETECTOR_KINDS
    assert registry.model_dump(mode="json") == doc


@pytest.mark.parametrize(
    "entry, why",
    [
        ({"kind": "array_detector"}, "trigger_source"),  # required
        ({"kind": "array_detector", "trigger_source": "software"}, "external"),
        ({"kind": "array_detector", "trigger_source": "line1"}, "external"),
        (
            {"kind": "array_detector", "trigger_source": "external", "template": "ad_camera_chain"},
            "'aravis_camera' family, not 'array_detector'",
        ),  # another kind's family
        (
            {"kind": "aravis_camera", "trigger_source": "line1", "template": "scope_contract"},
            "'array_detector' family, not 'aravis_camera'",
        ),  # and the other way round
        (
            {"kind": "array_detector", "trigger_source": "external", "scalars": {}},
            "extra",
        ),  # not built: an unknown key bites
    ],
)  # fmt: skip
def test_a_bad_array_detector_is_refused(entry, why) -> None:
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"U_Scope": entry}})


def test_a_positioner_is_not_a_detector_kind() -> None:
    assert "aravis_camera" in DETECTOR_KINDS and "epics_motor" not in DETECTOR_KINDS


@pytest.mark.parametrize(
    "entry, why",
    [
        ({"kind": "epics_motor"}, "axes"),  # axes are required
        ({"kind": "epics_motor", "axes": []}, "at least 1"),  # and non-empty
        ({"kind": "epics_motor", "axes": ["x", " "]}, "record name"),
        ({"kind": "epics_motor", "axes": ["Axis 1"]}, "record name"),
        ({"kind": "epics_motor", "axes": ["m1", "M1"]}, "same axis"),  # one attribute
        ({"kind": "epics_motor", "axes": ["x"], "trigger_source": "line1"}, "extra"),
        (
            {"kind": "epics_motor", "axes": ["x"], "tolerance": 0.01},
            "extra",
        ),  # the record's
    ],
)
def test_a_bad_motor_entry_is_refused(entry, why) -> None:
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"U_Stage": entry}})


SUPPLY = {
    "kind": "setpoint_device",
    "settables": {"current": {"timeout": 10.0}},
    "readbacks": ["voltage"],
    "status": ["fault", "interlock"],
}


def test_a_setpoint_device_names_its_records_and_round_trips() -> None:
    doc = {"schema_version": 1, "devices": {"U_VS1H": SUPPLY}}
    registry = NativeDevices.model_validate(doc)
    supply = registry.devices["U_VS1H"]
    assert isinstance(supply, SetpointDevice)
    assert supply.settables["current"].timeout == 10.0
    assert supply.readbacks == ["voltage"] and supply.status == ["fault", "interlock"]
    assert supply.family_template == "easydriver"  # the kind's default
    assert registry.model_dump(mode="json") == doc


def test_a_setpoint_device_needs_only_its_settables() -> None:
    entry = {"kind": "setpoint_device", "settables": {"current": {}}}
    supply = NativeDevices.model_validate({"devices": {"U": entry}}).devices["U"]
    assert supply.settables["current"].timeout == 10.0
    assert supply.readbacks == [] and supply.status == []


def test_a_settable_that_still_gives_a_tolerance_is_refused() -> None:
    """The set tolerance is the IOC's record: a registry number is an unknown field, never ignored."""
    kept = {**SUPPLY, "settables": {"current": {"tolerance": 0.005, "timeout": 10.0}}}
    with pytest.raises(ValidationError, match=r"settables\.current\.tolerance\s+Extra"):
        NativeDevices.model_validate({"schema_version": 1, "devices": {"U": kept}})


def test_the_chicane_r56_is_a_setpoint_device_with_its_one_settable() -> None:
    """The soft R56 device: its settable r56 is written at r56:SP and confirmed within r56:TOL."""
    entry = {"kind": "setpoint_device", "template": "chicane_r56", "settables": {"r56": {"timeout": 30}}}  # fmt: skip
    r56 = NativeDevices.model_validate({"devices": {"U_ChicaneR56": entry}}).devices["U_ChicaneR56"]  # fmt: skip
    family = load_families()["chicane_r56"]
    assert r56.family_template == "chicane_r56" and r56.settables["r56"].timeout == 30
    assert r56.setpoint_records(family) == {"r56": "r56:SP"}
    assert family.tolerance_for("r56") == "r56:TOL"


def test_the_emq_triplet_is_a_setpoint_device_with_three_settables() -> None:
    """Each magnet: a settable named by its settled current, written at current_limit_chN:SP, confirmed within its :TOL."""
    channels = ("ch1", "ch2", "ch3")
    entry = {
        "kind": "setpoint_device",
        "template": "emq_triplet_bipolar",
        "settables": {f"current_settled_{ch}": {"timeout": 30} for ch in channels},
        "readbacks": [f"current_{ch}" for ch in channels],
    }
    emq = NativeDevices.model_validate({"devices": {"U_Triplet": entry}}).devices["U_Triplet"]  # fmt: skip
    family = load_families()["emq_triplet_bipolar"]
    assert emq.setpoint_records(family) == {f"current_settled_{ch}": f"current_limit_{ch}:SP" for ch in channels}  # fmt: skip
    assert emq.tolerance_records(family) == {f"current_settled_{ch}": f"current_settled_{ch}:TOL" for ch in channels}  # fmt: skip
    # the programmed current confirms no set: a registry still naming it is refused, not judged on it
    with pytest.raises(ValidationError, match="current_limit_ch1.*no setpoint role"):
        NativeDevices.model_validate({"devices": {"U_Triplet": entry | {"settables": {"current_limit_ch1": {}}}}})  # fmt: skip
    # busy is no fault bit: listed as a status bit it would fail every set (it rises while the sequence runs)
    with pytest.raises(ValidationError, match="busy_ch1.*is not a fault bit"):
        NativeDevices.model_validate({"devices": {"U_Triplet": entry | {"status": ["busy_ch1"]}}})  # fmt: skip
    # an output request has no set tolerance: no scan axis
    with pytest.raises(ValidationError, match="no such record|no setpoint role"):
        NativeDevices.model_validate({"devices": {"U_Triplet": entry | {"settables": {"output_ch1": {}}}}})  # fmt: skip


def test_a_tdk_chains_unit_is_a_settable_with_its_own_fault_bits() -> None:
    """The trim on the chain: its programmed current a settable, its fault and interlock bits the status."""
    entry = {
        "kind": "setpoint_device",
        "template": "tdk_zplus_chain",
        "settables": {"current_limit_ch4": {"timeout": 10}},
        "readbacks": ["current_ch4"],
        "status": ["fault_ch4", "interlock_ch4"],
    }
    trim = NativeDevices.model_validate({"devices": {"U_Chain": entry}}).devices["U_Chain"]  # fmt: skip
    family = load_families()["tdk_zplus_chain"]
    assert trim.setpoint_records(family) == {
        "current_limit_ch4": "current_limit_ch4:SP"
    }
    assert trim.tolerance_records(family) == {
        "current_limit_ch4": "current_limit_ch4:TOL"
    }
    # the front panel's output-off is no fault bit
    with pytest.raises(ValidationError, match="panel_off_ch4.*is not a fault bit"):
        NativeDevices.model_validate({"devices": {"U_Chain": entry | {"status": ["panel_off_ch4"]}}})  # fmt: skip


def test_a_delay_generator_is_a_setpoint_device_whose_delays_are_settables() -> None:
    """A delay generator's delay is written at <CH>:Delay and confirmed within <CH>:Delay_RBV:TOL; a set waits on Unverified_RBV."""
    entry = {
        "kind": "setpoint_device",
        "template": "delay_generator",
        "settables": {"C:Delay_RBV": {"timeout": 15}},
        "readbacks": ["A:Delay_RBV", "D:Delay_RBV"],
        "status": ["Unverified_RBV"],
    }
    dg = NativeDevices.model_validate({"devices": {"U_Box": entry}}).devices["U_Box"]
    family = load_families()["delay_generator"]
    assert dg.setpoint_records(family) == {"C:Delay_RBV": "C:Delay"}
    assert dg.tolerance_records(family) == {"C:Delay_RBV": "C:Delay_RBV:TOL"}
    # an amplitude has no set tolerance: no scan axis
    with pytest.raises(ValidationError, match="AB:Amplitude_RBV.*no setpoint role"):
        NativeDevices.model_validate({"devices": {"U_Box": entry | {"settables": {"AB:Amplitude_RBV": {}}}}})  # fmt: skip
    # the error code is no fault bit: listed as a status bit it would be refused
    with pytest.raises(ValidationError, match="Error_RBV.*is not a fault bit"):
        NativeDevices.model_validate({"devices": {"U_Box": entry | {"status": ["Error_RBV"]}}})  # fmt: skip


def test_a_setpoint_device_is_not_a_detector_kind() -> None:
    assert "setpoint_device" not in DETECTOR_KINDS


@pytest.mark.parametrize(
    "change, why",
    [
        ({"settables": {}}, "at least 1"),
        ({"settables": {"current": {"timeout": -1}}}, "greater"),
        ({"settables": {"current": {"timeout": float("inf")}}}, "finite"),
        ({"settables": {"current": {"timeout": float("nan")}}}, "finite"),
        ({"settables": {"current": {"units": "A"}}}, "extra"),
        ({"settables": {"output current": {}}}, "record name"),
        ({"readbacks": ["Current"]}, "same record"),  # a settable's readback again
        ({"status": ["fault", "Fault"]}, "same record"),
        ({"readbacks": ["voltage", " "]}, "record name"),
        ({"template": "motor_record"}, "'epics_motor' family"),  # another kind's
        ({"axes": ["x"]}, "extra"),
        (
            {"settables": {"a--b": {}}, "readbacks": ["a_b"]},
            "same record",
        ),
        ({"settables": {"current:SP": {}}}, "is a setpoint record"),
        ({"readbacks": ["current:SP"]}, "has it as a setpoint"),  # the family's
        # Checked against the family: a settable is a readback it writes
        # through a setpoint role with a set-tolerance record (a read-only
        # role is none, nor is a record it does not name), a bit is no
        # readback, and a status bit is one of the family's faults.
        (
            {"settables": {"voltage": {}}, "readbacks": []},
            "'easydriver' has it as readback role 'voltage' and no setpoint role",
        ),
        (
            {"settables": {"slewrate": {}}},
            "'easydriver' names no such record and no setpoint role",
        ),
        ({"readbacks": ["enable_output"]}, "a bit, not a readback"),
        ({"status": ["enable_output"]}, "not a fault bit"),  # reads 1 when on
        ({"status": ["interlock"], "template": "fastps"}, "interlock_1, interlock_2"),
    ],
)
def test_a_bad_setpoint_device_is_refused(change, why) -> None:
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"U_VS1H": {**SUPPLY, **change}}})


def test_a_readback_the_family_does_not_name_is_the_templates_business() -> None:
    """easydriver.json omits the template's temperature record: a column, never a settable."""
    entry = {**SUPPLY, "readbacks": ["voltage", "temperature"]}
    supply = NativeDevices.model_validate({"devices": {"U": entry}}).devices["U"]
    family = load_families()["easydriver"]
    assert supply.setpoint_records(family) == {"current": "current:SP"}
    assert supply.tolerance_records(family) == {"current": "current:TOL"}


def _without_tolerance_by(template: str) -> dict:
    """The installed families, *template*'s setpoint roles stripped of their ``tolerance_by``."""
    families = dict(load_families())
    family = families[template]
    roles = [
        r.model_copy(update={"tolerance_by": None}) if r.type == "setpoint" else r
        for r in family.roles
    ]
    families[template] = family.model_copy(update={"roles": roles})
    return families


def test_a_setpoint_role_with_no_tolerance_record_refuses_its_settable() -> None:
    """The worker confirms within the IOC's record and has no other tolerance."""
    families = _without_tolerance_by("easydriver")
    with pytest.raises(
        ValidationError,
        match="family 'easydriver'.s setpoint role 'current_sp' names no "
        r"set-tolerance record \(tolerance_by\)",
    ):
        NativeDevices.model_validate(
            {"devices": {"U": SUPPLY}}, context={"families": families}
        )
    supply = NativeDevices.model_validate({"devices": {"U": SUPPLY}}).devices["U"]
    with pytest.raises(ValueError, match="'current_sp' names no set-tolerance"):
        supply.tolerance_records(families["easydriver"])
    with pytest.raises(ValueError, match="'current_sp' names no set-tolerance"):
        supply.setpoint_records(families["easydriver"])


def test_the_names_normalise_as_geecs_core_does() -> None:
    normalize_component = pytest.importorskip(
        "geecs_core.pv_naming"
    ).normalize_component
    from geecs_schemas.epics import _normalised

    for name in ("a--b", "Current", "_x_", "Position.Axis 1", "a__b", "m1"):
        assert _normalised(name) == normalize_component(name)


def test_the_fastps_family_writes_its_ramp_record() -> None:
    entry = {**SUPPLY, "template": "fastps", "status": ["interlock_1"]}
    supply = NativeDevices.model_validate({"devices": {"U": entry}}).devices["U"]
    families = load_families()
    assert families[supply.family_template].setpoint_for("current") == "current_ramp:SP"
    assert supply.setpoint_records(families["fastps"]) == {"current": "current_ramp:SP"}
    # One tolerance record for the ramped setpoint (and the IOC's plain
    # current:SP beside it, which no role writes).
    assert supply.tolerance_records(families["fastps"]) == {"current": "current:TOL"}
    assert families["fastps"].tolerance_for("current") == "current:TOL"
    assert families["easydriver"].setpoint_for("current") == "current:SP"
    assert families["easydriver"].tolerance_for("current") == "current:TOL"
    assert families["easydriver"].setpoint_for("voltage") is None  # read only
    assert families["easydriver"].tolerance_for("voltage") is None
    assert families["easydriver"].setpoint_for("slewrate") is None  # not a role
    assert families["easydriver"].tolerance_for("slewrate") is None


def test_an_empty_document_is_no_devices() -> None:
    assert NativeDevices.model_validate({}).devices == {}


@pytest.mark.parametrize(
    "entry",
    [
        {"kind": "basler_camera", "trigger_source": "line1"},  # unknown kind
        {"trigger_source": "line1"},  # no kind
        {"kind": "aravis_camera", "trigger_source": "Line2"},  # bad source
        {"kind": "aravis_camera"},  # source is required
        {"kind": "aravis_camera", "trigger_source": "line1", "prefix": "X:Y:"},
    ],
)
def test_a_bad_entry_is_refused(entry) -> None:
    with pytest.raises(ValidationError):
        NativeDevices.model_validate({"devices": {"UC_Cam": entry}})


@pytest.mark.parametrize("version", [0, 2])
def test_another_schema_version_is_refused(version) -> None:
    with pytest.raises(ValidationError, match="schema_version"):
        NativeDevices.model_validate({"schema_version": version, "devices": {}})


def test_a_blank_device_name_is_refused() -> None:
    entry = {"kind": "aravis_camera", "trigger_source": "line1"}
    with pytest.raises(ValidationError, match="blank"):
        NativeDevices.model_validate({"devices": {" ": entry}})


def test_template_defaults_from_the_kind_and_stays_out_of_the_dump() -> None:
    doc = {
        "schema_version": 1,
        "devices": {
            "U_Stage": {"kind": "epics_motor", "axes": ["x"]},
            "U_Named": {
                "kind": "epics_motor",
                "axes": ["x"],
                "template": "motor_record",
            },
            "UC_Cam": {"kind": "aravis_camera", "trigger_source": "line1"},
        },
    }
    registry = NativeDevices.model_validate(doc)
    assert {n: d.family_template for n, d in registry.devices.items()} == {
        "U_Stage": "motor_record",
        "U_Named": "motor_record",
        "UC_Cam": "ad_camera_chain",
    }
    # An entry without a template dumps as it was written: the worker reads this file.
    assert registry.model_dump(mode="json") == doc


@pytest.mark.parametrize(
    "extra, why",
    [
        ({"template": "no_such_family"}, "not an installed family"),
        ({"template": "easydriver"}, "'setpoint_device' family"),  # another kind's
        ({"template": "Motor"}, "pattern"),
        ({"family": "motor_record"}, "extra"),  # unknown keys still bite
    ],
)
def test_a_bad_template_is_refused(extra, why) -> None:
    entry = {"kind": "epics_motor", "axes": ["x"], **extra}
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"U_Stage": entry}})


def test_each_kind_defaults_to_a_family_of_its_own_kind() -> None:
    families = load_families()
    assert {kind: families[t].kind for kind, t in REGISTRY_KIND_FAMILIES.items()} == {
        kind: kind for kind in REGISTRY_KIND_FAMILIES
    }


# ---- the witness ------------------------------------------------------------


def test_a_witness_defaults_its_counter_and_domain_and_round_trips() -> None:
    from geecs_schemas import Witness

    doc = {"schema_version": 1, "devices": {"daqtest1": {"kind": "witness"}}}
    registry = NativeDevices.model_validate(doc)
    witness = registry.devices["daqtest1"]
    assert isinstance(witness, Witness)
    assert (witness.counter, witness.domain) == ("Counter1", "main")
    assert witness.family_template == "witness_counter"
    family = load_families()["witness_counter"]
    assert witness.records(family) == ("Counter1Counts", "WitnessEpoch")
    assert "witness" not in DETECTOR_KINDS
    assert NativeDevices.model_validate(registry.model_dump(mode="json")) == registry


@pytest.mark.parametrize(
    "entry, why",
    [
        ({"kind": "witness", "counter": "Counter 1"}, "pattern"),
        ({"kind": "witness", "domain": "Main Gate"}, "pattern"),
        ({"kind": "witness", "counter": "Counter2"}, "counts at 'Counter1Counts'"),
        ({"kind": "witness", "edges": 1}, "Extra inputs"),
    ],
)
def test_a_bad_witness_is_refused(entry, why) -> None:
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"daqtest1": entry}})


def test_a_witness_family_needs_a_count_and_a_string_epoch() -> None:
    family = load_families()["witness_counter"].model_dump(mode="json")
    family["roles"][1].pop("text")  # the epoch read as a number
    tiny = {"witness_counter": FamilyFile.model_validate(family)}
    with pytest.raises(ValidationError, match="string 'epoch' role"):
        NativeDevices.model_validate(
            {"devices": {"daqtest1": {"kind": "witness"}}}, context={"families": tiny}
        )


def test_two_witnesses_of_one_domain_are_refused_naming_both() -> None:
    devices = {
        "U_WitnessA": {"kind": "witness"},
        "U_WitnessB": {"kind": "witness", "domain": "main"},
    }
    with pytest.raises(ValidationError, match="U_WitnessA.*U_WitnessB.*one witness"):
        NativeDevices.model_validate({"devices": devices})
    devices["U_WitnessB"]["domain"] = "probe"
    assert len(NativeDevices.model_validate({"devices": devices}).devices) == 2


# ---- the sensor --------------------------------------------------------------


def test_a_sensor_names_its_family_and_readbacks_and_round_trips() -> None:
    from geecs_schemas import Sensor

    doc = {
        "devices": {
            "U_Probe": {
                "kind": "sensor",
                "template": "ls455",
                "readbacks": ["rawfield", "field"],
            }
        }
    }
    registry = NativeDevices.model_validate(doc)
    probe = registry.devices["U_Probe"]
    assert isinstance(probe, Sensor) and probe.readbacks == ["rawfield", "field"]
    assert probe.family_template == "ls455"
    # a row's scalars, never a detector: no stack, no stamp, no run-shape refusal
    assert "sensor" not in DETECTOR_KINDS
    assert NativeDevices.model_validate(registry.model_dump(mode="json")) == registry
    assert registry.model_dump(mode="json")["devices"]["U_Probe"]["template"] == "ls455"
    assert "sensor" not in REGISTRY_KIND_FAMILIES  # no default: the entry names it


@pytest.mark.parametrize(
    "entry, why",
    [
        ({"kind": "sensor", "template": "ls455"}, "readbacks"),
        ({"kind": "sensor", "readbacks": ["rawfield"]}, "template"),
        ({"kind": "sensor", "template": "ls455", "readbacks": []}, "at least 1"),
        (
            {"kind": "sensor", "template": "ls455", "readbacks": ["unit"]},
            "'unit'.*has it as a enum",
        ),
        (
            {"kind": "sensor", "template": "ls455", "readbacks": ["idn"]},
            "'idn'.*text readback",
        ),
        (
            {"kind": "sensor", "template": "ls455", "readbacks": ["opst_overload"]},
            "has it as a bit",
        ),
        (
            {"kind": "sensor", "template": "ls455", "readbacks": ["no_such"]},
            "names no such record",
        ),
        (
            {
                "kind": "sensor",
                "template": "ls455",
                "readbacks": ["rawfield", "RawField"],
            },
            "same record",
        ),
        (
            {
                "kind": "sensor",
                "template": "ls455",
                "readbacks": ["rawfield"],
                "settables": {},
            },
            "Extra inputs",
        ),
        (
            {"kind": "sensor", "template": "easydriver", "readbacks": ["current"]},
            "is a 'setpoint_device' family",
        ),  # fmt: skip
    ],
)
def test_a_bad_sensor_is_refused(entry, why) -> None:
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"U_Probe": entry}})


WFS_RESULTS = [
    "RoC_RBV",
    "RoCZernike_RBV",
    "MeanCurvature_RBV",
    "SpotsUsed_RBV",
    "BeamCentroidX_RBV",
    "BeamCentroidY_RBV",
]


def test_a_wavefront_sensors_results_are_a_sensors_readbacks() -> None:
    """A sensor may name a wavefront family: its results are row columns (a loop's calibration scan), the family's kind unchanged."""
    doc = {
        "devices": {
            "U_WFS": {
                "kind": "sensor",
                "template": "wfs_contract",
                "readbacks": WFS_RESULTS,
            }
        }
    }
    from geecs_schemas import Sensor

    wfs = NativeDevices.model_validate(doc).devices["U_WFS"]
    assert (
        isinstance(wfs, Sensor)
        and wfs.readbacks == WFS_RESULTS
        and wfs.family_template == "wfs_contract"
    )
    assert (
        load_families()["wfs_contract"].kind == "wavefront_sensor"
    )  # its page and every per-kind rule stay its own


@pytest.mark.parametrize(
    "entry, why",
    [
        ({"kind": "sensor", "template": "wfs_contract", "readbacks": ["LowPower_RBV"]}, "has it as a enum"),
        ({"kind": "sensor", "template": "wfs_contract", "readbacks": ["Exposure"]}, "names no such record"),
        ({"kind": "aravis_camera", "template": "wfs_contract", "trigger_source": "software"}, "is a 'wavefront_sensor' family, not 'aravis_camera'"),
    ],
)  # fmt: skip
def test_only_a_sensor_takes_a_wavefront_family(entry, why) -> None:
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"U_WFS": entry}})


def test_a_gaussmeter_is_no_setpoint_device() -> None:
    """The ls455 family is a sensor's: a setpoint_device entry naming it is refused, so its field is never a settable."""
    entry = {"kind": "setpoint_device", "template": "ls455", "settables": {"rawfield": {}}}  # fmt: skip
    with pytest.raises(ValidationError, match="'ls455' is a 'sensor' family"):
        NativeDevices.model_validate({"devices": {"U_Probe": entry}})


def test_aliases_name_scan_axes_and_round_trip() -> None:
    """A motor's axis and a setpoint device's settable take an operator's short name."""
    doc = {
        "schema_version": 1,
        "devices": {
            "U_ESP_JetXYZ": {
                "kind": "epics_motor",
                "axes": ["m1", "m2", "m3"],
                "aliases": {"m1": "Jet_X (mm)", "m3": "Jet_Z (mm)"},
            },
            "U_Box": {
                "kind": "setpoint_device",
                "template": "delay_generator",
                "settables": {"C:Delay_RBV": {"timeout": 10.0}},
                "readbacks": [],
                "status": [],
                "aliases": {"C:Delay_RBV": "gaia lamp timing"},
            },
        },
    }
    registry = NativeDevices.model_validate(doc)
    assert registry.devices["U_ESP_JetXYZ"].aliases == {
        "m1": "Jet_X (mm)",
        "m3": "Jet_Z (mm)",
    }
    assert registry.devices["U_ESP_JetXYZ"].scan_axes == ("m1", "m2", "m3")
    assert registry.devices["U_Box"].scan_axes == ("C:Delay_RBV",)
    assert registry.model_dump(mode="json") == doc


def test_no_aliases_stay_out_of_the_dump() -> None:
    # The deployed worker refuses unknown keys: an entry without aliases dumps as written.
    doc = {
        "schema_version": 1,
        "devices": {
            "U_Stage": {"kind": "epics_motor", "axes": ["x"]},
            "U_Named": {"kind": "epics_motor", "axes": ["x"], "aliases": {}},
        },
    }
    dumped = NativeDevices.model_validate(doc).model_dump(mode="json")
    assert dumped["devices"]["U_Stage"] == {"kind": "epics_motor", "axes": ["x"]}
    assert dumped["devices"]["U_Named"] == {"kind": "epics_motor", "axes": ["x"]}


@pytest.mark.parametrize(
    "entry, why",
    [
        (
            {"kind": "epics_motor", "axes": ["m1"], "aliases": {"m2": "Jet_Y"}},
            r"aliases name no scan axis of this device: \['m2'\] \(axes: m1\)",
        ),
        (
            {
                "kind": "aravis_camera",
                "trigger_source": "line0",
                "aliases": {"x": "Cam"},
            },
            "Extra inputs are not permitted",  # a kind with no scan axes has no such key
        ),
        (
            {"kind": "epics_motor", "axes": ["m1"], "aliases": {"m1": " "}},
            "blank or padded",
        ),
        (
            {"kind": "epics_motor", "axes": ["m1"], "aliases": {"m1": "Jet_X "}},
            "blank or padded",
        ),
        (
            {"kind": "epics_motor", "axes": ["m1"], "aliases": {"m1": "Jet\tX"}},
            "control or invisible character",
        ),
        (
            {"kind": "epics_motor", "axes": ["m1"], "aliases": {"m1": "Jet\nX"}},
            "control or invisible character",
        ),
        (
            {"kind": "epics_motor", "axes": ["m1"], "aliases": {"m1": "Jet\u00a0X"}},
            r"invisible character \(U\+00A0",
        ),
        (
            {"kind": "epics_motor", "axes": ["m1"], "aliases": {"m1": "Jet\u2028X"}},
            r"invisible character \(U\+2028",
        ),
        (
            {"kind": "epics_motor", "axes": ["m1"], "aliases": {"m1": "x" * 41}},
            "41 characters, over 40",
        ),
    ],
)
def test_a_bad_alias_is_refused(entry, why) -> None:
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"U_Dev": entry}})


def test_a_label_with_spaces_units_and_forty_characters_is_an_alias() -> None:
    aliases = {"m1": "Grating separation (um)", "m2": "y" * 40}
    entry = {"kind": "epics_motor", "axes": ["m1", "m2"], "aliases": aliases}
    registry = NativeDevices.model_validate({"devices": {"U_Dev": entry}})
    assert registry.devices["U_Dev"].aliases == aliases


def test_one_alias_names_one_axis_across_the_registry() -> None:
    doc = {
        "devices": {
            "U_A": {
                "kind": "epics_motor",
                "axes": ["m1"],
                "aliases": {"m1": "TargetIn"},
            },
            "U_B": {
                "kind": "epics_motor",
                "axes": ["m2"],
                "aliases": {"m2": "targetin"},
            },
        }
    }
    with pytest.raises(
        ValidationError, match="'targetin' names both U_A:m1 and U_B:m2"
    ):
        NativeDevices.model_validate(doc)


# ----------------------------------------------------------------- open loop
JET = {
    "kind": "setpoint_device",
    "template": "niusb_621x",
    "settables": {"Ao2": {"timeout": 10.0, "confirm": "none", "settle": 1.0}},
    "readbacks": [],
    "status": [],
}


def test_an_open_loop_settable_writes_its_own_record_and_has_no_tolerance() -> None:
    """A DAQ's analog output nothing reads back: the put, then the settle."""
    doc = {"schema_version": 1, "devices": {"U_HP_Daq": JET}}
    registry = NativeDevices.model_validate(doc)
    jet = registry.devices["U_HP_Daq"]
    family = load_families()["niusb_621x"]
    assert jet.settables["Ao2"].open_loop
    assert jet.setpoint_records(family) == {"Ao2": "Ao2"}
    assert jet.tolerance_records(family) == {}
    assert family.open_loop_role("Ao2").name == "ao2"
    assert family.open_loop_role("Ai1") is None  # a readback
    assert load_families()["easydriver"].open_loop_role("current:SP") is None
    assert jet.scan_axes == ("Ao2",)
    assert registry.model_dump(mode="json") == doc


def test_a_confirmed_settable_is_the_default_and_has_no_settle() -> None:
    supply = NativeDevices.model_validate({"devices": {"U": SUPPLY}}).devices["U"]
    assert supply.settables["current"].confirm == "readback"
    assert not supply.settables["current"].open_loop


def test_a_record_nothing_reads_back_names_the_open_loop_way_when_refused() -> None:
    entry = {**JET, "settables": {"Ao2": {}}}
    with pytest.raises(ValidationError, match="declare it open loop, confirm: none"):
        NativeDevices.model_validate({"devices": {"U": entry}})


@pytest.mark.parametrize(
    "entry, why",
    [
        # anything that can be confirmed is confirmed, never trusted
        (
            {**SUPPLY, "settables": {"current": {"confirm": "none", "settle": 1}}},
            "reads it back for setpoint role 'current_sp'",
        ),
        (
            {
                "kind": "setpoint_device",
                "template": "delay_generator",
                "settables": {"A:Delay_RBV": {"confirm": "none", "settle": 1}},
            },
            "so a set on it can be confirmed",
        ),
        # only a writable setpoint record
        (
            {**JET, "settables": {"Ai1": {"confirm": "none", "settle": 1}}},
            "readback role 'ai1', not a writable setpoint",
        ),
        (
            {**JET, "settables": {"Bo1": {"confirm": "none", "settle": 1}}},
            "bit role 'bo1', not a writable setpoint",
        ),
        (
            {**JET, "settables": {"Ao9": {"confirm": "none", "settle": 1}}},
            "names no such record",
        ),
        # the settle goes with open loop, and only there
        ({**JET, "settables": {"Ao2": {"confirm": "none"}}}, "names its settle time"),
        (
            {**SUPPLY, "settables": {"current": {"settle": 1}}},
            "settle is for an open-loop settable",
        ),
        (
            {**JET, "settables": {"Ao2": {"confirm": "none", "settle": -1}}},
            "greater than or equal to 0",
        ),
        (
            {**JET, "settables": {"Ao2": {"confirm": "maybe", "settle": 1}}},
            "'readback' or 'none'",
        ),
    ],
)
def test_a_bad_open_loop_settable_is_refused(entry, why) -> None:
    with pytest.raises(ValidationError, match=why):
        NativeDevices.model_validate({"devices": {"U": entry}})
