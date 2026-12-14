"""input.sensor_offset at compile: what would not stay in sensor coordinates is refused."""

from __future__ import annotations

import pytest
from geecs_schemas.analysis import AnalysisRecipe

from geecs_analysis.recipe import RecipeError, compile_recipe

AXIS_ROI = {"step": "roi", "bounds": [[10, 20], [0, 9]], "units": "axis"}


def document(steps, measure=None, sensor_offset=True, inputs=None) -> AnalysisRecipe:
    return AnalysisRecipe.model_validate(
        {
            "device": "Cam",
            "inputs": inputs or {},
            "input": {
                "kind": "camera",
                "format": "device_hdf5",
                "sensor_offset": sensor_offset,
            },
            "steps": steps,
            "measure": measure or {"kind": "none"},
        }
    )


def test_an_axis_roi_compiles_with_its_origin_left_to_the_host():
    compiled = compile_recipe(document([AXIS_ROI]))
    assert compiled.sensor_offset
    assert compiled.frame_origin is None


def test_without_the_option_the_frame_is_in_its_own_pixels():
    compiled = compile_recipe(document([AXIS_ROI], sensor_offset=False))
    assert not compiled.sensor_offset
    assert compiled.frame_origin == (0, 0)


@pytest.mark.parametrize(
    "steps, measure, message",
    [
        ([{"step": "roi", "bounds": [[10, 20], [0, 10]]}], None, "units: axis"),
        (
            [{"step": "background_frame", "source": "dark"}],
            None,
            "background_frame",
        ),
        ([AXIS_ROI], {"kind": "beam"}, "beam measure resets"),
    ],
)
def test_what_would_leave_sensor_coordinates_is_refused(steps, measure, message):
    dark = {"dark": {"path": "{scan_dir}/dark.png"}}
    doc = document(steps, measure, inputs=dark if "background" in message else None)
    with pytest.raises(RecipeError, match=message):
        compile_recipe(doc, allow_file_backgrounds=True)
