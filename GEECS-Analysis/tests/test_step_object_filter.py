"""The object_filter step: the accepted objects' pixels as they were, every other pixel zero."""

import numpy as np
import pytest
from pydantic import ValidationError

from geecs_analysis.pipeline import apply_pipeline
from geecs_analysis.specs import Pipeline
from geecs_data_utils.frames import Axis, Frame, ShotMeta


def run(frame, **options):
    step = {"step": "object_filter", **options}
    return apply_pipeline(frame, Pipeline.model_validate({"steps": [step]}))


def disc(shape, centre, radius, value=100.0):
    y, x = np.indices(shape)
    return np.where(
        (y - centre[0]) ** 2 + (x - centre[1]) ** 2 <= radius**2, value, 0.0
    )


SHAPE = (60, 80)


def test_one_good_spot_keeps_its_values_and_everything_else_is_zero():
    rng = np.random.default_rng(3)
    spot = disc(SHAPE, (30, 40), 6) * rng.uniform(0.5, 1.0, SHAPE)
    image = spot + rng.uniform(0, 5, SHAPE)  # a floor below the threshold
    frame = Frame.from_array(
        image,
        axes=(
            Axis(values=np.arange(60) * 0.5 + 3, unit="mm"),
            Axis(values=np.arange(80) + 100, unit="px"),
        ),
        shot=ShotMeta("camera", 7, 12.3),
        unit="counts",
    )
    result = run(frame, threshold=20, diameter=[8, 20])
    inside = spot > 0
    np.testing.assert_array_equal(result.data[inside], image[inside])
    assert not result.data[~inside].any()
    assert result.axes[0] is frame.axes[0] and result.axes[1] is frame.axes[1]
    assert result.shot is frame.shot and result.unit == "counts"
    np.testing.assert_array_equal(frame.data, image)


def test_too_small_and_too_large_spots_are_removed():
    small = disc(SHAPE, (10, 10), 2)  # 13 px, diameter ~4.1
    good = disc(SHAPE, (30, 40), 6)  # 113 px, diameter ~12
    large = disc(SHAPE, (40, 65), 12)  # 441 px, diameter ~23.7
    result = run(Frame.from_array(small + good + large), threshold=50, diameter=[8, 20])
    np.testing.assert_array_equal(result.data, good)
    only_low = run(Frame.from_array(small + good + large), threshold=50, diameter=[8, None])  # fmt: skip
    np.testing.assert_array_equal(only_low.data, good + large)
    only_high = run(Frame.from_array(small + good + large), threshold=50, diameter=[None, 20])  # fmt: skip
    np.testing.assert_array_equal(only_high.data, small + good)


def test_keep_all_keeps_both_accepted_spots_and_largest_only_the_larger():
    first = disc(SHAPE, (15, 20), 5)
    second = disc(SHAPE, (40, 55), 7)
    frame = Frame.from_array(first + second)
    np.testing.assert_array_equal(run(frame, threshold=50).data, first + second)
    np.testing.assert_array_equal(run(frame, threshold=50, keep="largest").data, second)
    # the larger of the accepted objects, not of every object
    np.testing.assert_array_equal(
        run(frame, threshold=50, keep="largest", diameter=[None, 12]).data, first
    )


def test_hot_pixels_beside_a_spot_are_removed():
    good = disc(SHAPE, (30, 40), 6)
    image = good.copy()
    image[5, 5] = image[50, 70] = image[30, 60] = 4000
    image[10, 30:34] = 4000  # four in a row: still under min_area's 5
    np.testing.assert_array_equal(run(Frame.from_array(image), threshold=50).data, good)
    kept = run(Frame.from_array(image), threshold=50, min_area=4).data
    assert kept[10, 30:34].all() and not kept[5, 5]


@pytest.mark.parametrize(
    "image",
    [np.zeros(SHAPE), np.full(SHAPE, np.nan), np.full(SHAPE, -3.0)],
    ids=["empty", "nan", "negative"],
)
@pytest.mark.parametrize("fraction", [None, 0.5])
def test_a_frame_with_no_object_is_zeros_without_raising(image, fraction):
    result = run(Frame.from_array(image), threshold=10, fraction=fraction)
    assert result.data.shape == SHAPE and not result.data.any()
    assert np.isfinite(result.data).all()


def test_nan_pixels_outside_the_spot_become_zero():
    good = disc(SHAPE, (30, 40), 6)
    image = good.copy()
    image[2:5, 2:5] = np.nan
    np.testing.assert_array_equal(run(Frame.from_array(image), threshold=50).data, good)


@pytest.mark.parametrize("peak", [200.0, 1000.0, 3000.0])
def test_fraction_makes_the_kept_region_independent_of_peak_height(peak):
    y, x = np.indices(SHAPE)
    shape = np.exp(-((y - 30) ** 2 + (x - 40) ** 2) / (2 * 6.0**2))
    result = run(Frame.from_array(peak * shape), threshold=20, fraction=0.5)
    np.testing.assert_array_equal(result.data > 0, shape >= 0.5)
    # without it the threshold's region grows with the peak
    fixed = run(Frame.from_array(peak * shape), threshold=20)
    np.testing.assert_array_equal(fixed.data > 0, peak * shape >= 20)


def test_a_hot_pixel_never_sets_the_fractions_peak():
    """The peak a fraction is taken of is the kept objects', so one hot pixel does not blank the frame."""
    y, x = np.indices(SHAPE)
    spot = 1000.0 * np.exp(-((y - 30) ** 2 + (x - 40) ** 2) / (2 * 5.0**2))
    hit = spot.copy()
    hit[5, 5] = 4000.0  # an X-ray hit, far from the spot
    clean = run(Frame.from_array(spot), threshold=50, fraction=0.5).data
    with_hit = run(Frame.from_array(hit), threshold=50, fraction=0.5).data
    assert clean.sum() > 0 and np.array_equal(with_hit, clean)


def test_a_bright_rejected_object_never_sets_the_spots_level():
    """Each object is cut at the fraction of its own peak: a small bright reflection does not delete the spot."""
    y, x = np.indices(SHAPE)
    spot = 1000.0 * np.exp(-((y - 30) ** 2 + (x - 40) ** 2) / (2 * 5.0**2))
    both = spot.copy()
    both[5:8, 5:7] = 4000.0  # six pixels: past min_area, below the diameter range
    alone = run(Frame.from_array(spot), threshold=50, fraction=0.5, diameter=[6, 30]).data  # fmt: skip
    kept = run(Frame.from_array(both), threshold=50, fraction=0.5, diameter=[6, 30]).data  # fmt: skip
    assert alone.sum() > 0 and np.array_equal(kept, alone)
    assert np.all(alone[alone > 0] >= 500.0)  # the spot at its half maximum


def test_a_fraction_is_of_each_objects_own_peak_and_never_below_the_threshold():
    image = disc(SHAPE, (30, 40), 6, value=100.0) + disc(SHAPE, (10, 10), 4, value=30.0)
    frame = Frame.from_array(image)
    assert run(frame, threshold=20).data[10, 10] == 30  # both spots reach 20
    # the dim spot is cut at half of its own 30, not of the bright spot's 100
    assert run(frame, threshold=20, fraction=0.5).data[10, 10] == 30
    assert (
        run(frame, threshold=60, fraction=0.1).data[10, 10] == 0
    )  # below the threshold


def test_an_integer_image_is_filtered_as_the_float_frame_it_becomes():
    image = disc(SHAPE, (30, 40), 6, value=900).astype(np.uint16)
    image[3, 3] = 4095
    result = run(Frame.from_array(image), threshold=100)
    assert result.data.dtype == np.float64  # a Frame's samples always are
    assert result.data[3, 3] == 0 and result.data[30, 40] == 900


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"threshold": 0},
        {"threshold": -1},
        {"threshold": 5, "fraction": 0},
        {"threshold": 5, "fraction": 1},
        {"threshold": 5, "min_area": 0},
        {"threshold": 5, "min_area": 2.5},
        {"threshold": 5, "diameter": [10, 4]},
        {"threshold": 5, "diameter": [-5, -1]},
        {"threshold": 5, "diameter": [-1, None]},
        {"threshold": 5, "diameter": [10]},
        {"threshold": 5, "keep": "brightest"},
        {"threshold": 5, "typo": 1},
    ],
)
def test_invalid_parameters_are_refused(options):
    with pytest.raises(ValidationError):
        Pipeline.model_validate({"steps": [{"step": "object_filter", **options}]})


def test_a_trace_is_refused():
    with pytest.raises(ValueError, match="does not support"):
        run(Frame.from_array(np.ones(9)), threshold=1)
