"""A measure's curves: one array of one frame, laid out as served beside it."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from geecs_analysis.registry import Curve
from geecs_live_analysis import curves
from geecs_live_analysis.analysis import FLAG_NO_RESULT, Analyzer, RawFrame
from geecs_live_analysis.config import load_config, read_recipe

from conftest import frog_trace


def unpack(layout: str, values) -> tuple[int, dict]:
    """As a page reads it: the layout alone says where each curve is."""
    at, found = curves.HEAD, {}
    for c in json.loads(layout):
        size = math.prod(c["shape"])
        data = np.reshape(values[at : at + size], c["shape"])
        at += size
        axes = []
        for n in c["shape"]:
            axes.append(np.asarray(values[at : at + n]))
            at += n
        found[c["name"]] = (data, axes, c)
    assert at == len(values)
    return int(values[0]), found


def test_a_frames_pulse_is_one_array_the_layout_explains(frog_path):
    config = load_config(frog_path)
    analyzer = Analyzer(config, read_recipe(config.recipe))
    result = analyzer.analyze(RawFrame(frog_trace(), 7, 100.0))
    assert result.error == "" and result.note == ""
    assert len(result.curves) == curves.length(analyzer.curves)
    shot, found = unpack(curves.layout(analyzer.curves), result.curves)
    assert shot == 7
    assert list(found) == ["temporal_intensity", "temporal_phase", "spectral_intensity", "spectral_phase", "measured_trace", "retrieved_trace"]  # fmt: skip
    intensity, (time,), entry = found["temporal_intensity"]
    assert entry["axes"] == [["time", "fs"]] and intensity.max() == 1
    half = time[intensity > 0.5]
    # the curve served is the pulse the numbers are of
    assert np.ptp(half) == pytest.approx(result.scalars["main_peak_fwhm"], abs=8)
    _, (wavelength,), _ = found["spectral_intensity"]
    assert (np.diff(wavelength) > 0).all() and 780 < np.nanmean(wavelength) < 830
    trace, (frequency, delay), _ = found["measured_trace"]
    assert trace.shape == (64, 64) == (len(frequency), len(delay))
    fit = found["retrieved_trace"][0]
    assert math.sqrt(np.mean((trace - fit) ** 2)) < 0.02


def test_a_frame_with_no_pulse_is_nan_and_says_why(frog_path):
    config = load_config(frog_path)
    analyzer = Analyzer(config, read_recipe(config.recipe))
    dark = analyzer.analyze(RawFrame(np.zeros((576, 768), np.uint8), 8, 101.0))
    assert dark.curves[0] == 8 and np.isnan(dark.curves[curves.HEAD :]).all()
    assert dark.note.startswith("no trace") and "onfinite" not in dark.note
    assert dark.error == "" and not dark.flags & FLAG_NO_RESULT
    refused = analyzer.analyze(RawFrame(np.zeros((0, 0), np.uint8), 9, 102.0))
    assert refused.flags & FLAG_NO_RESULT and refused.error and refused.note == ""
    assert refused.curves[0] == 9 and np.isnan(refused.curves[curves.HEAD :]).all()


def test_a_short_line_is_padded_and_a_long_one_refused():
    declared = {"line": Curve((3,), "", (("x", "mm"),))}

    def extra(n: int):
        return {"line": SimpleNamespace(data=np.ones(n), axes=(SimpleNamespace(values=np.arange(n)),))}  # fmt: skip

    short = curves.pack(declared, 5, extra(2))
    assert len(short) == curves.length(declared) == 8
    np.testing.assert_array_equal(short, [5, 0, 1, 1, math.nan, 0, 1, math.nan])
    with pytest.raises(ValueError, match="curve line"):
        curves.pack(declared, 5, extra(4))


def test_a_measure_without_curves_has_none(instance_path):
    config = load_config(instance_path)
    analyzer = Analyzer(config, read_recipe(config.recipe))
    result = analyzer.analyze(RawFrame(np.full((120, 160), 10, np.uint16), 1, 1.0))
    assert analyzer.curves == {} and result.curves is None


def test_a_curve_has_an_axis_per_dimension():
    with pytest.raises(ValueError, match="one axis per dimension"):
        Curve((3, 4), "", (("x", "mm"),))
