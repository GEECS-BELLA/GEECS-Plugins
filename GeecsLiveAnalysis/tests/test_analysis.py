"""The analyzer: the scan's numbers on live frames, the sample and its flags."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import yaml
from conftest import RECIPE, spot
from geecs_analysis.engine.compiled import analyze_compiled

import geecs_live_analysis.analysis as analysis_module
from geecs_live_analysis.analysis import (
    FLAG_EDITED,
    FLAG_NO_BEAM,
    FLAG_NO_RESULT,
    FLAG_SATURATED,
    Analyzer,
    LiveRecipeError,
    RawFrame,
)
from geecs_live_analysis.config import load_config, read_recipe


def make(instance_path) -> Analyzer:
    config = load_config(instance_path)
    return Analyzer(config, read_recipe(config.recipe))


def test_scalars_are_the_cores_own(instance_path):
    """The live value is the core's value for the same recipe and frame: no second copy."""
    analyzer = make(instance_path)
    data = spot()
    result = analyzer.analyze(RawFrame(data, 41, 1700000000.5))
    offline = analyze_compiled(data, analyzer.recipe)
    assert set(result.scalars) == set(
        analyzer.recipe.analysis.measure.emitted_scalars()
    )
    for key, value in result.scalars.items():
        assert value == pytest.approx(float(offline.scalars[key]), nan_ok=True), key
    assert result.scalars["x_CoM"] == pytest.approx(70.0, abs=0.5)
    assert result.scalars["y_CoM"] == pytest.approx(50.0, abs=0.5)


def test_sample_layout(instance_path):
    analyzer = make(instance_path)
    result = analyzer.analyze(RawFrame(spot(), 41, 1700000000.5))
    assert analyzer.sample_names == (
        "UniqueId",
        "Flags",
        "x_CoM",
        "y_CoM",
        "image_total",
        "saturated_pixels",
    )
    assert result.sample[0] == 41.0
    assert result.sample[1] == 0.0
    assert result.sample[2:5] == (
        result.scalars["x_CoM"],
        result.scalars["y_CoM"],
        result.scalars["image_total"],
    )
    assert result.flags == 0
    assert result.error == ""
    assert result.elapsed_ms > 0


def test_saturation_is_reported_not_judged(instance_path):
    """A saturated spot sets the flag and keeps its numbers: the client decides."""
    analyzer = make(instance_path)
    result = analyzer.analyze(RawFrame(spot(peak=9000.0), 1, 0.0))
    assert result.flags == FLAG_SATURATED
    assert result.host["saturated_pixels"] > 0
    assert result.sample[-1] == result.host["saturated_pixels"]
    assert math.isfinite(result.scalars["x_CoM"])


def test_no_beam(instance_path):
    analyzer = make(instance_path)
    result = analyzer.analyze(RawFrame(np.full((120, 160), 10, np.uint16), 2, 0.0))
    assert result.flags & FLAG_NO_BEAM


def test_a_failed_frame_is_a_flagged_result(instance_path):
    """An exception in the core is one frame's NoResult, never the IOC's end."""
    analyzer = make(instance_path)
    result = analyzer.analyze(RawFrame(np.zeros(5, np.uint16), 3, 0.0))
    assert (
        result.flags == FLAG_NO_RESULT
    )  # never also NoBeam: a broken analysis is not "no beam"
    assert result.error
    assert all(math.isnan(v) for v in result.scalars.values())
    assert result.sample[0] == 3.0


def test_a_nan_element_is_not_no_result(tmp_path, instance, monkeypatch):
    """NoResult never depends on the layout: a sometimes-NaN element sets no flag."""
    instance["sample"]["elements"] = ["x_CoM", "x_fwhm"]
    path = tmp_path / "nan.yaml"
    path.write_text(yaml.safe_dump(instance))
    analyzer = make(path)
    real = analysis_module.analyze_compiled

    def fwhm_undefined(*args, **kwargs):
        measurement = real(*args, **kwargs)
        return replace(measurement, scalars={**measurement.scalars, "x_fwhm": math.nan})

    monkeypatch.setattr(analysis_module, "analyze_compiled", fwhm_undefined)
    result = analyzer.analyze(RawFrame(spot(), 4, 0.0))
    assert math.isnan(result.sample[-1])
    assert result.flags == 0 and result.error == ""


def test_unknown_sample_element_is_refused(tmp_path, instance):
    instance["sample"]["elements"] = ["x_CoM", "x_centroid"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(instance))
    with pytest.raises(LiveRecipeError, match="x_centroid"):
        make(path)


def test_saturated_pixels_needs_a_level(tmp_path, instance):
    instance["saturation"] = None
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(instance))
    with pytest.raises(LiveRecipeError, match="saturation level"):
        make(path)


@pytest.mark.parametrize(
    "change, match",
    [
        (
            {
                "steps": [{"step": "background_frame", "source": "bg"}],
                "inputs": {"bg": {"path": "/data/bg.npy"}},
            },
            "need a source host",
        ),
        (
            {
                "input": {
                    "kind": "line",
                    "file_tail": ".txt",
                    "loading": {"data_type": "tsv"},
                },
                "steps": [],
                "measure": {"kind": "line"},
            },
            "scope's captures",
        ),
        (
            {
                "measure": {
                    "kind": "magspec",
                    "calibration": {"kind": "dnn_axis", "camera_number": 1},
                    "camera_table": "camera_table",
                    "trajectory_table": "trajectory_table",
                    "energy_range": [1.0, 100.0],
                    "magnetic_field_column": "Teslameter Field",
                },
                "inputs": {
                    "camera_table": {"table": "cal/camera.tsv"},
                    "trajectory_table": {"table": "cal/trajectory.tsv"},
                },
            },
            "need a source host",
        ),
    ],
    ids=["frame input", "a line recipe on files", "tables and a per-shot field"],
)
def test_recipes_this_host_cannot_bind_are_refused(tmp_path, instance, change, match):
    recipe = {**RECIPE, **change}
    (tmp_path / "UC_TestFocus.yaml").write_text(yaml.safe_dump(recipe))
    path = tmp_path / "instance.yaml"
    path.write_text(yaml.safe_dump(instance))
    with pytest.raises(LiveRecipeError, match=match):
        make(path)


def test_recipe_identity_changes_with_its_bytes(recipe_path):
    first = read_recipe(recipe_path).identity
    recipe_path.write_text(recipe_path.read_text() + "\n# tuned\n")
    second = read_recipe(recipe_path).identity
    assert first.startswith("UC_TestFocus.yaml@") and first != second


# ---- steps put while the analysis runs
EDIT = [
    {"step": "roi", "bounds": [[20, 100], [40, 140]]},
    {"step": "background_constant", "level": 25},
    {"step": "clip_below", "level": 0},
]


def test_steps_put_live_give_the_cores_numbers_for_the_edited_recipe(
    live_instance_path,
):
    import json

    from geecs_analysis.recipe import compile_document
    from geecs_schemas.analysis import load_analysis_document

    analyzer = make(live_instance_path)
    data = spot()
    before = analyzer.analyze(RawFrame(data, 1, 1700000000.0))
    assert not before.flags & FLAG_EDITED and analyzer.revision == 0
    assert analyzer.applied == analyzer.recipe_file.identity

    analyzer.apply_steps(json.dumps(EDIT))
    after = analyzer.analyze(RawFrame(data, 2, 1700000001.0))
    offline = analyze_compiled(
        data, compile_document(load_analysis_document({**RECIPE, "steps": EDIT}))
    )
    for key, value in after.scalars.items():
        assert value == pytest.approx(float(offline.scalars[key]), nan_ok=True)
    assert after.scalars["image_total"] != before.scalars["image_total"]
    assert after.flags & FLAG_EDITED and analyzer.edited and analyzer.revision == 1
    assert json.loads(analyzer.steps) == EDIT
    assert analyzer.applied.startswith(analyzer.recipe_file.identity + "+")
    assert (
        analyzer.keys == make(live_instance_path).keys
    )  # the scalars served are the file's


def test_a_refused_put_changes_nothing(live_instance_path):
    import json

    analyzer = make(live_instance_path)
    data = spot()
    analyzer.apply_steps(json.dumps(EDIT))
    held = analyzer.analyze(RawFrame(data, 1, 1700000000.0))
    for text, why in (
        ("not json", "not JSON"),
        ('{"step": "roi"}', "a JSON list"),
        ('[{"step": "no_such_step"}]', "no_such_step"),
        ('[{"step": "background_constant", "level": "high"}]', "level"),
        (
            json.dumps([{"step": "background_constant", "level": 1}] * 200),
            "longer than",
        ),
        # nested past the parser's depth: a refusal like any other
        ("[" * 3000, "not JSON"),
    ):
        with pytest.raises(LiveRecipeError, match=why):
            analyzer.apply_steps(text)
    again = analyzer.analyze(RawFrame(data, 2, 1700000001.0))
    assert analyzer.revision == 1 and json.loads(analyzer.steps) == EDIT
    assert again.scalars == held.scalars and again.flags == held.flags


def test_an_instance_takes_live_steps_only_when_it_says_so(instance_path):
    import json

    analyzer = make(instance_path)
    with pytest.raises(LiveRecipeError, match="live_steps: false"):
        analyzer.apply_steps(json.dumps(EDIT))
    assert analyzer.revision == 0 and not analyzer.edited


def test_revert_and_the_files_own_steps_put_back_are_the_file_again(live_instance_path):
    import json

    analyzer = make(live_instance_path)
    data = spot()
    file_result = analyzer.analyze(RawFrame(data, 1, 1700000000.0))
    analyzer.apply_steps(
        analyzer.steps
    )  # what already runs: no change, nothing counted
    assert analyzer.revision == 0
    analyzer.apply_steps(json.dumps(EDIT))
    analyzer.revert()
    back = analyzer.analyze(RawFrame(data, 2, 1700000001.0))
    assert analyzer.revision == 2 and not analyzer.edited
    assert back.scalars == file_result.scalars and not back.flags & FLAG_EDITED
    assert analyzer.applied == analyzer.recipe_file.identity
    analyzer.apply_steps(json.dumps(EDIT))
    analyzer.apply_steps(
        json.dumps(RECIPE["steps"])
    )  # the file's steps, put: not edited
    assert analyzer.revision == 4 and not analyzer.edited
    assert not analyzer.analyze(RawFrame(data, 3, 1700000002.0)).flags & FLAG_EDITED


def test_steps_are_compared_as_validated_not_as_written(live_instance_path):
    """The file's steps in another spelling are the file's: not edited, nothing counted."""
    import json

    analyzer = make(live_instance_path)
    spelled = [
        {"level": "10", "step": "background_constant"},  # a number as text
        {"step": "clip_below", "level": 0.0},
    ]
    analyzer.apply_steps(json.dumps(spelled, indent=2))
    assert analyzer.revision == 0 and not analyzer.edited
    assert analyzer.applied == analyzer.recipe_file.identity
    # and two spellings of one edit are one identity
    analyzer.apply_steps('[{"step": "background_constant", "level": 25}]')
    first = analyzer.applied
    analyzer.revert()
    analyzer.apply_steps('[ {"level": "25.0", "step": "background_constant"} ]')
    assert analyzer.applied == first and analyzer.edited


def test_a_frame_carries_the_revision_it_was_computed_with(live_instance_path):
    import json

    analyzer = make(live_instance_path)
    data = spot()
    assert analyzer.analyze(RawFrame(data, 1, 1700000000.0)).revision == 0
    analyzer.apply_steps(json.dumps(EDIT))
    result = analyzer.analyze(RawFrame(data, 2, 1700000001.0))
    assert result.revision == 1 and result.applied == analyzer.applied


def test_a_result_of_steps_changed_since_is_superseded(live_instance_path):
    import json

    analyzer = make(live_instance_path)
    data = spot()
    before = analyzer.analyze(RawFrame(data, 1, 1700000000.0))
    assert not analyzer.superseded(before)
    analyzer.apply_steps(json.dumps(EDIT))  # put while frame 1 was in analysis
    assert analyzer.superseded(before)  # not to be posted under revision 1
    after = analyzer.analyze(RawFrame(data, 2, 1700000001.0))
    assert not analyzer.superseded(after)
    analyzer.revert()  # edit to edit, or back to the file: the same rule
    assert analyzer.superseded(after)


def test_a_frame_too_long_in_analysis_is_overdue_only_with_steps_put(
    live_instance_path,
):
    analyzer = make(live_instance_path)
    analyzer._busy = (100.0, 0, False)  # a frame on the file's steps
    assert analyzer.overdue(200.0, 10.0) is None  # their cost is the file's
    analyzer._busy = (100.0, 1, True)  # a frame on steps put live
    assert analyzer.overdue(105.0, 10.0) is None and analyzer.overdue(111.0, 10.0) == 1
    analyzer._busy = None
    assert analyzer.overdue(1e9, 10.0) is None  # between frames


def test_steps_put_while_a_slow_frame_is_in_flight_are_not_the_ones_reverted(
    live_instance_path,
):
    import json

    analyzer = make(live_instance_path)
    analyzer.apply_steps(json.dumps(EDIT))  # revision 1: the slow steps
    analyzer._busy = (100.0, 1, True)  # a frame started with them, still in flight
    assert analyzer.overdue(111.0, 10.0) == 1
    assert analyzer.revert_if(1) and not analyzer.edited  # revision 2: the file's
    analyzer.apply_steps('[{"step": "background_constant", "level": 25}]')  # 3
    assert analyzer.overdue(112.0, 10.0) == 1  # the frame in flight is still slow
    assert not analyzer.revert_if(1) and analyzer.edited and analyzer.revision == 3
    # and steps put while a frame on the file's steps is slow are never timed by it
    analyzer._busy = (100.0, 2, False)
    assert analyzer.overdue(1e9, 10.0) is None


def test_a_file_too_long_to_serve_is_refused_only_with_live_steps(tmp_path, instance):
    steps = [{"step": "background_constant", "level": i} for i in range(160)]
    (tmp_path / "long.yaml").write_text(yaml.safe_dump({**RECIPE, "steps": steps}))
    plain = tmp_path / "plain.yaml"
    plain.write_text(yaml.safe_dump({**instance, "recipe": "long.yaml"}))
    assert make(plain).revision == 0  # runs, as it did before live steps existed
    live = tmp_path / "live.yaml"
    live.write_text(
        yaml.safe_dump({**instance, "recipe": "long.yaml", "live_steps": True})
    )
    with pytest.raises(LiveRecipeError, match="live_steps"):
        make(live)


def expecting(tmp_path, instance) -> Analyzer:
    """An analyzer whose recipe filters objects by size and says what beam it expects."""
    recipe = {
        **RECIPE,
        "steps": [
            {"step": "background_constant", "level": 10},
            {"step": "object_filter", "threshold": 100, "diameter": [10, 40]},
        ],
        "measure": {
            "kind": "beam",
            "expect": {"threshold": 100, "total": [1000, None]},
        },
    }
    (tmp_path / "expecting.yaml").write_text(yaml.safe_dump(recipe))
    instance["recipe"] = "expecting.yaml"
    instance["sample"]["elements"] = ["x_CoM", "y_CoM", "image_total", "beam_ok", "saturated_pixels"]  # fmt: skip
    path = tmp_path / "expecting-instance.yaml"
    path.write_text(yaml.safe_dump(instance))
    return make(path)


def test_the_expected_beam_posts_beam_ok(tmp_path, instance):
    """A recipe's verdict is a scalar and a sample element like any other."""
    analyzer = expecting(tmp_path, instance)
    assert analyzer.sample_names[2:] == ("x_CoM", "y_CoM", "image_total", "beam_ok", "saturated_pixels")  # fmt: skip
    data = spot()
    data[5, 5] = 4000  # a hot pixel the filter removes
    result = analyzer.analyze(RawFrame(data, 1, 0.0))
    assert result.flags == 0 and result.error == ""
    assert result.scalars["beam_ok"] == 1.0 and result.scalars["object_count"] == 1.0
    assert result.sample[5] == 1.0
    assert result.scalars["x_CoM"] == pytest.approx(70.0, abs=0.5)
    offline = analyze_compiled(data, analyzer.recipe)
    assert result.scalars["beam_ok"] == offline.scalars["beam_ok"]


def test_a_wrong_beam_is_a_sample_element_never_a_flag(tmp_path, instance):
    """Two spots: the analysis ran, no flag is set, beam_ok is 0 and every element is finite."""
    analyzer = expecting(tmp_path, instance)
    data = spot(centre=(40.0, 40.0)) + spot(centre=(120.0, 80.0)) - 10
    result = analyzer.analyze(RawFrame(data.astype(np.uint16), 2, 0.0))
    assert not result.flags & FLAG_NO_RESULT and result.error == ""
    assert result.flags == 0
    assert result.scalars["object_count"] == 2.0
    assert result.scalars["beam_ok"] == 0.0 and result.sample[5] == 0.0
    assert all(math.isfinite(element) for element in result.sample)


def test_an_empty_frame_is_no_beam_by_the_no_beam_rule(tmp_path, instance):
    """No beam stays the instance's rule on image_total; the verdict is 0 and finite."""
    analyzer = expecting(tmp_path, instance)
    result = analyzer.analyze(RawFrame(np.full((120, 160), 10, np.uint16), 3, 0.0))
    assert result.flags == FLAG_NO_BEAM and result.error == ""
    assert result.scalars["image_total"] == 0.0
    assert result.scalars["beam_ok"] == 0.0 and result.scalars["object_count"] == 0.0
    assert math.isfinite(result.sample[5])


def test_beam_ok_is_nan_on_a_frame_the_analysis_raised_on(tmp_path, instance):
    """NoResult: beam_ok is NaN like every recipe scalar, so a loop holds unless the element is 1."""
    analyzer = expecting(tmp_path, instance)
    result = analyzer.analyze(RawFrame(np.zeros((2, 3, 4), np.uint16), 4, 0.0))
    assert result.flags & FLAG_NO_RESULT
    assert math.isnan(result.scalars["beam_ok"]) and math.isnan(result.sample[5])
