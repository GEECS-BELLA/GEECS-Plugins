"""A line recipe on a scope's captures: the live charge is the scan reader's, bit for bit."""

from __future__ import annotations

import math
import re
import subprocess
import sys

import numpy as np
import pytest
import yaml
from geecs_analysis.engine.compiled import analyze_compiled
from geecs_data_utils.io.array1d import Data1DConfig, read_1d_data
from geecs_data_utils.io.scan_stack import ShotRef
from geecs_data_utils.testing import write_scope_stack
from p4p.nt import NTNDArray

from geecs_live_analysis.analysis import (
    FLAG_NO_RESULT,
    Analyzer,
    LiveRecipeError,
    RawFrame,
)
from geecs_live_analysis.config import load_config, read_recipe
from geecs_live_analysis.ioc import record_name, record_names
from geecs_live_analysis.source import frame_from_ntndarray

#: The B-cave ICT recipe in its native-stack form.
ICT_RECIPE = {
    "schema_version": 3,
    "device": "U_TestICT",
    "input": {
        "kind": "line",
        "file_tail": ".h5",
        "format": "device_hdf5",
        "loading": {"data_type": "pva_stack", "trace_index": 0},
    },
    "steps": [],
    "measure": {"kind": "ict", "calibration_factor": 0.1},
}
SAMPLES, PRE, INTERVAL = 3000, 1500, 4e-9


def captures(count: int = 3) -> np.ndarray:
    """``(N, samples, 2)`` volts: an ICT's negative pulse on A over a 50 Hz-like pickup, B quiet."""
    i = np.arange(SAMPLES)
    volts = np.zeros((count, SAMPLES, 2), dtype=np.float32)
    for n in range(count):
        pickup = 0.002 * np.sin(2 * np.pi * i / 2400 + n)
        pulse = -(0.03 + 0.01 * n) * np.exp(-((i - 1600) ** 2) / (2 * 15.0**2))
        volts[n, :, 0] = pickup + pulse
        volts[n, :, 1] = 0.0005 * np.sin(2 * np.pi * i / 700)
    return volts


def attributes(enabled_a: float = 1.0) -> dict[str, float]:
    """The capture's NDAttributes as the PicoScope driver serves them on the stream."""
    return {
        "SampleInterval": INTERVAL,
        "PreTriggerSamples": float(PRE),
        "ResolutionBits": 12.0,
        "RangeA": 0.1,
        "OffsetA": 0.0,
        "EnabledA": enabled_a,
        "RangeB": 0.1,
        "OffsetB": 0.0,
        "EnabledB": 1.0,
    }


@pytest.fixture
def ict_analyzer(tmp_path) -> Analyzer:
    (tmp_path / "U_TestICT.yaml").write_text(yaml.safe_dump(ICT_RECIPE))
    instance = {
        "schema_version": 1,
        "prefix": "test:testict_charge:",
        "stream": "test:u_testict:PVA:OUTPUT",
        "recipe": "U_TestICT.yaml",
        "sample": {"elements": ["charge_pC", "raw_max"]},
    }
    path = tmp_path / "instance.yaml"
    path.write_text(yaml.safe_dump(instance))
    config = load_config(path)
    return Analyzer(config, read_recipe(config.recipe))


def test_the_live_charge_is_the_stack_readers(tmp_path, ict_analyzer):
    """The stream's capture and the same capture read back from the scan's stack give one number."""
    volts = captures()
    stack = write_scope_stack(
        tmp_path / "U_TestICT.h5",
        volts,
        sample_interval=INTERVAL,
        pre_trigger_samples=PRE,
        enabled=[True, True],
        integer_attributes=True,
    )
    offline_config = Data1DConfig(data_type="pva_stack", trace_index=0)
    for n in range(volts.shape[0]):
        live = ict_analyzer.analyze(RawFrame(volts[n], n + 1, 1.8e9 + n, attributes()))
        trace = read_1d_data(ShotRef(stack, n), offline_config).data
        offline = analyze_compiled(trace, ict_analyzer.recipe)
        assert live.error == "" and live.flags == 0
        assert math.isfinite(live.scalars["charge_pC"])
        assert live.scalars["charge_pC"] == float(offline.scalars["charge_pC"])
        assert live.scalars["ICT Signal Peak_us"] == float(
            offline.scalars["ICT Signal Peak_us"]
        )
    # The host values read the measured channel, not the whole capture.
    assert live.host["raw_max"] == float(volts[-1, :, 0].max())


def test_a_capture_with_no_time_axis_is_no_result(ict_analyzer):
    bare = {k: v for k, v in attributes().items() if k != "SampleInterval"}
    result = ict_analyzer.analyze(RawFrame(captures(1)[0], 7, 1.8e9, bare))
    assert result.flags == FLAG_NO_RESULT
    assert result.error.startswith(
        "ValueError: stream: capture 7 has no usable SampleInterval"
    )
    assert math.isnan(result.scalars["charge_pC"])
    # No measured channel: the host values say nothing, never another channel's.
    assert math.isnan(result.host["raw_max"]) and result.host["saturated_pixels"] == 0


def test_the_measured_channel_off_is_no_result(ict_analyzer):
    volts = captures(1)[0].copy()
    volts[:, 0] = np.nan  # the driver writes a disabled channel as NaN
    result = ict_analyzer.analyze(RawFrame(volts, 8, 1.8e9, attributes(enabled_a=0.0)))
    assert result.flags == FLAG_NO_RESULT
    assert result.error.startswith("ValueError: channel A is not enabled in capture 8")
    assert math.isnan(result.host["raw_max"])


def test_the_stream_carries_the_scope_attributes():
    """The NTNDArray as the PicoScope serves it: dimensions [channels, samples], attributes by name."""
    volts = captures(1)[0]
    value = NTNDArray().wrap(np.ascontiguousarray(volts))
    value["uniqueId"] = 12
    value["attribute"] = [
        {"name": "SampleInterval", "value": INTERVAL},
        {"name": "PreTriggerSamples", "value": PRE},
        {"name": "EnabledA", "value": 1},
        {"name": "Model", "value": "5242D"},
    ]
    frame = frame_from_ntndarray(value)
    assert [int(d["size"]) for d in value["dimension"]] == [2, SAMPLES]
    assert frame.data.shape == (SAMPLES, 2)
    assert np.array_equal(frame.data, volts)
    assert frame.attributes == {
        "SampleInterval": INTERVAL,
        "PreTriggerSamples": float(PRE),
        "EnabledA": 1.0,
    }


def test_a_channel_past_z_is_refused_at_start(tmp_path):
    recipe = {
        **ICT_RECIPE,
        "input": {
            **ICT_RECIPE["input"],
            "loading": {"data_type": "pva_stack", "trace_index": 30},
        },
    }
    (tmp_path / "U_TestICT.yaml").write_text(yaml.safe_dump(recipe))
    instance = {
        "schema_version": 1,
        "prefix": "test:testict_charge:",
        "stream": "test:u_testict:PVA:OUTPUT",
        "recipe": "U_TestICT.yaml",
        "sample": {"elements": ["charge_pC"]},
    }
    path = tmp_path / "instance.yaml"
    path.write_text(yaml.safe_dump(instance))
    config = load_config(path)
    with pytest.raises(LiveRecipeError, match="U_TestICT.yaml: trace_index"):
        Analyzer(config, read_recipe(config.recipe))


#: A valid EPICS record name, prefix included (Application Developer's Guide).
VALID_RECORD = re.compile(r"^[A-Za-z0-9_\-+:\[\]<>;]+$")


def test_every_ict_scalar_has_a_valid_record(ict_analyzer):
    """The ict measure's ``ICT Signal Peak_us`` holds spaces a record name cannot."""
    names = record_names(ict_analyzer.keys)
    assert set(names) == set(ict_analyzer.keys)
    for name in names.values():
        assert VALID_RECORD.match(ict_analyzer.config.prefix + name), name
    assert names["ICT Signal Peak_us"] == "ICT_Signal_Peak_us_RBV"
    assert names["charge_pC"] == "charge_pC_RBV"


def test_scalars_that_would_share_a_record_are_refused():
    assert record_name("x CoM") == "x_CoM_RBV"
    assert record_name("a.b/c") == "a_b_c_RBV"
    with pytest.raises(LiveRecipeError, match="both be served as x_CoM_RBV"):
        record_names(("x CoM", "x_CoM"))


#: Build the ict instance's records and load them into EPICS: the database
#: loader is the judge of a record name (it refused 0.2.0's at start).
LOAD = """
import sys
from softioc import builder
from geecs_live_analysis.analysis import Analyzer
from geecs_live_analysis.config import load_config, read_recipe
from geecs_live_analysis.ioc import Records
from geecs_live_analysis.source import LatestSlot
config = load_config(sys.argv[1])
Records(Analyzer(config, read_recipe(config.recipe)), LatestSlot())
builder.LoadDatabase()
"""


def test_the_ict_records_load_into_epics(ict_analyzer, tmp_path):
    """EPICS loads every record the ict recipe makes, ``ICT Signal Peak_us``'s included."""
    run = subprocess.run(
        [sys.executable, "-c", LOAD, str(tmp_path / "instance.yaml")],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
