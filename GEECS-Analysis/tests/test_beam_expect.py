"""The beam measure's verdict: does the processed frame hold the expected beam?"""

import numpy as np
import pytest
from geecs_schemas.analysis import AnalysisRecipe
from pydantic import ValidationError

from geecs_analysis.engine.compiled import analyze_compiled
from geecs_analysis.measures.beam import EXPECT_SCALAR_DOCS, BeamSpec
from geecs_analysis.recipe import compile_recipe
from geecs_analysis.run import analyze
from geecs_analysis.specs import Analysis
from geecs_data_utils.frames import Frame

SHAPE = (60, 80)
EXPECT = {"threshold": 50}
NEW = set(EXPECT_SCALAR_DOCS)


def spot(centre=(30, 40), sigma=4.0, peak=1000.0, shape=SHAPE):
    y, x = np.indices(shape)
    return peak * np.exp(
        -((y - centre[0]) ** 2 + (x - centre[1]) ** 2) / (2 * sigma**2)
    )


def measured(image, expect=EXPECT, **options):
    doc = Analysis.model_validate(
        {"measure": {"kind": "beam", "expect": expect, **options}}
    )
    return analyze(Frame.from_array(image), doc)


def verdict(image, **expect):
    scalars = measured(image, {**EXPECT, **expect}).scalars
    return scalars["object_count"], scalars["object_edge"], scalars["beam_ok"]


def test_one_good_spot_is_ok():
    assert verdict(spot()) == (1, 0, 1)


def test_no_spot_is_not_ok():
    assert verdict(np.zeros(SHAPE)) == (0, 0, 0)
    assert verdict(spot(peak=20.0)) == (0, 0, 0)  # under the threshold


def test_two_spots_are_not_ok_unless_two_are_expected():
    image = spot((15, 20)) + spot((45, 60))
    assert verdict(image) == (2, 0, 0)
    assert verdict(image, count=2) == (2, 0, 1)
    assert verdict(spot(), count=2) == (1, 0, 0)


def test_hot_pixels_are_not_counted():
    image = spot()
    image[2, 2] = image[50, 70] = 4000
    assert verdict(image) == (1, 0, 1)
    assert verdict(image, min_area=1) == (3, 0, 0)


def test_the_total_must_be_within_the_sides_that_are_set():
    image = spot()
    total = float(image.sum())
    assert verdict(image, total=[total * 0.9, total * 1.1]) == (1, 0, 1)
    assert verdict(image, total=[total, total]) == (1, 0, 1)  # inclusive
    assert verdict(image, total=[total * 1.1, None]) == (1, 0, 0)  # below
    assert verdict(image, total=[None, total * 0.9]) == (1, 0, 0)  # above
    assert verdict(image, total=[None, total * 1.1]) == (1, 0, 1)
    assert verdict(image, total=[total * 0.9, None]) == (1, 0, 1)


def test_a_spot_on_the_edge_is_not_ok_unless_allowed():
    image = spot(centre=(30, 1))
    assert verdict(image) == (1, 1, 0)
    assert verdict(image, allow_edge=True) == (1, 1, 1)
    assert verdict(spot(), allow_edge=True) == (1, 0, 1)


@pytest.mark.parametrize(
    "image",
    [
        spot(),
        spot((15, 20)) + spot((45, 60)),
        spot(centre=(30, 1)),
        np.zeros(SHAPE),
        np.full(SHAPE, np.nan),
    ],
    ids=["one", "two", "edge", "zeros", "nan"],
)
@pytest.mark.parametrize(
    "options",
    [{}, {"compute_slopes": True}, {"enabled_stats": ["x_CoM", "image_total"]}],
    ids=["default", "slopes", "selected"],
)
def test_the_beams_own_scalars_are_bit_identical_with_and_without_expect(
    image, options
):
    without = measured(image, None, **options)
    with_expect = measured(image, EXPECT, **options)
    assert set(with_expect.scalars) - set(without.scalars) == NEW
    for key, value in without.scalars.items():
        assert np.array(value).tobytes() == np.array(with_expect.scalars[key]).tobytes()
    np.testing.assert_array_equal(with_expect.frame.data, without.frame.data)
    assert [o.id for o in with_expect.overlays] == [o.id for o in without.overlays]
    for key in NEW:
        assert np.isfinite(with_expect.scalars[key]), key
        assert f"Nonfinite scalar: {key}" not in with_expect.notes


@pytest.mark.parametrize("expect", [None, EXPECT])
@pytest.mark.parametrize("enabled", [None, [], ["x_CoM"], ["beam_ok"]])
@pytest.mark.parametrize("slopes", [False, True])
def test_emitted_scalars_equal_the_result_keys(expect, enabled, slopes):
    spec = BeamSpec(enabled_stats=enabled, compute_slopes=slopes, expect=expect)
    result = analyze(Frame.from_array(spot()), Analysis(measure=spec))
    assert set(result.scalars) == spec.emitted_scalars()
    assert (NEW <= set(result.scalars)) == (expect is not None)
    if expect is None:
        assert not NEW & set(result.scalars)


def test_without_expect_the_spec_is_the_one_it_was():
    assert BeamSpec().expect is None
    assert len(BeamSpec().emitted_scalars()) == 18
    assert BeamSpec().model_dump(exclude_defaults=True) == {}


def test_an_all_nan_frame_reports_finite_zeros():
    assert verdict(np.full(SHAPE, np.nan)) == (0, 0, 0)
    assert verdict(np.full(SHAPE, np.nan), total=[1, None]) == (0, 0, 0)


def test_a_nan_total_is_within_no_side_that_is_set():
    image = spot()
    image[0, 0] = np.nan  # image_total is NaN, the spot is still one object
    assert verdict(image) == (1, 0, 1)
    assert verdict(image, total=[1, None]) == (1, 0, 0)
    assert verdict(image, total=[None, 1e12]) == (1, 0, 0)


@pytest.mark.parametrize(
    "expect",
    [
        {},
        {"threshold": 0},
        {"threshold": 5, "min_area": 0},
        {"threshold": 5, "count": 0},
        {"threshold": 5, "count": 1.5},
        {"threshold": 5, "total": [10, 1]},
        {"threshold": 5, "typo": True},
    ],
)
def test_invalid_expectations_are_refused(expect):
    with pytest.raises(ValidationError):
        Analysis.model_validate({"measure": {"kind": "beam", "expect": expect}})


def whole_recipe(**expect):
    return compile_recipe(
        AnalysisRecipe.model_validate(
            {
                "device": "D",
                "input": {"kind": "camera"},
                "steps": [
                    {"step": "roi", "bounds": [[10, 70], [20, 100]]},
                    {"step": "background_constant", "level": 10},
                    {"step": "object_filter", "threshold": 50, "diameter": [6, 30]},
                ],
                "measure": {
                    "kind": "beam",
                    "expect": {"threshold": 50, "total": [20000, None], **expect},
                },
            }
        )
    )


def raw(*centres, shape=(80, 120)):
    image = np.full(shape, 10.0)
    for centre in centres:
        image += spot(centre, shape=shape)
    return np.rint(image).astype(np.uint16)


def test_a_whole_recipe_filters_then_judges_the_final_frame():
    recipe = whole_recipe()
    assert NEW <= recipe.analysis.measure.emitted_scalars()
    good = raw((40, 60))
    good[30, 90] = 4000  # a hot pixel inside the crop
    good[5, 5] = 4000  # and one outside it
    result = analyze_compiled(good, recipe)
    scalars = result.scalars
    assert set(scalars) == recipe.analysis.measure.emitted_scalars()
    assert (scalars["object_count"], scalars["object_edge"], scalars["beam_ok"]) == (
        1,
        0,
        1,
    )
    # coordinates are the raw frame's: the crop does not reset them
    assert scalars["x_CoM"] == pytest.approx(60, abs=0.05)
    assert scalars["y_CoM"] == pytest.approx(40, abs=0.05)
    # the hot pixel and the floor are gone from the frame the beam was measured on
    kept = result.frame.data > 0
    assert result.frame.data[30 - 10, 90 - 20] == 0
    assert scalars["image_total"] == result.frame.data[kept].sum()

    two = analyze_compiled(raw((25, 45), (55, 85)), recipe).scalars
    assert (two["object_count"], two["beam_ok"]) == (2, 0)
    assert all(np.isfinite(v) for k, v in two.items() if k in NEW)

    empty = analyze_compiled(raw(), recipe).scalars
    assert (empty["object_count"], empty["object_edge"], empty["beam_ok"]) == (0, 0, 0)
    assert empty["image_total"] == 0

    # a spot cut by the crop's side: one object, on the edge
    cut = analyze_compiled(raw((40, 21)), whole_recipe(total=[None, None])).scalars
    assert (cut["object_count"], cut["object_edge"], cut["beam_ok"]) == (1, 1, 0)

    dim = analyze_compiled(raw((40, 60)), whole_recipe(total=[1e6, None])).scalars
    assert (dim["object_count"], dim["beam_ok"]) == (1, 0)
