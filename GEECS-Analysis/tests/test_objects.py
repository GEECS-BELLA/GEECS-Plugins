"""Connected objects of an image above a level: what both the filter and the verdict count."""

import numpy as np
import pytest

from geecs_analysis.algorithms.objects import find_objects


def blank(shape=(12, 14)):
    return np.zeros(shape)


def test_no_object_is_an_empty_answer_never_an_exception():
    found = find_objects(blank(), 1)
    assert found.objects == ()
    assert found.labels.shape == (12, 14) and not found.labels.any()
    assert not found.mask().any()


def test_one_object_reports_area_diameter_box_and_edge():
    image = blank()
    image[3:6, 4:8] = 10
    (item,) = find_objects(image, 5).objects
    assert item.area == 12
    assert item.diameter == pytest.approx(2 * np.sqrt(12 / np.pi))
    assert item.box == (slice(3, 6), slice(4, 8))
    assert not item.on_edge
    np.testing.assert_array_equal(find_objects(image, 5).mask(), image > 0)


def test_the_level_is_inclusive():
    image = blank()
    image[2, 2] = 5
    assert len(find_objects(image, 5).objects) == 1
    assert find_objects(image, 5.0001).objects == ()


def test_two_objects_are_labelled_apart_in_row_order():
    image = blank()
    image[1:3, 1:3] = 10
    image[7:10, 8:12] = 10
    found = find_objects(image, 5)
    assert [item.area for item in found.objects] == [4, 12]
    assert [item.label for item in found.objects] == [1, 2]
    np.testing.assert_array_equal(
        found.mask(found.objects[1:]), found.labels == found.objects[1].label
    )
    assert found.mask(()).sum() == 0


def test_objects_below_min_area_are_in_neither_the_list_nor_the_labels():
    image = blank()
    image[5:8, 5:8] = 10
    image[0, 13] = 4000  # hot pixels
    image[10, 2:4] = 4000
    found = find_objects(image, 5, min_area=3)
    assert [item.area for item in found.objects] == [9]
    assert found.mask().sum() == 9
    assert len(find_objects(image, 5).objects) == 3


def test_a_nan_pixel_is_never_above_and_splits_an_object():
    image = blank()
    image[4, 2:9] = 10
    image[4, 5] = np.nan
    found = find_objects(image, 5)
    assert [item.area for item in found.objects] == [3, 3]
    assert find_objects(np.full((5, 5), np.nan), 1).objects == ()
    assert find_objects(np.ones((5, 5)), np.nan).objects == ()


@pytest.mark.parametrize(
    "where",
    [
        (slice(0, 2), slice(4, 6)),
        (slice(10, 12), slice(4, 6)),
        (slice(4, 6), slice(0, 2)),
        (slice(4, 6), slice(12, 14)),
    ],
)
def test_an_object_reaching_the_first_or_last_row_or_column_is_on_the_edge(where):
    image = blank()
    image[where] = 10
    (item,) = find_objects(image, 5).objects
    assert item.on_edge
    inside = blank()
    inside[1:3, 1:3] = 10
    assert not find_objects(inside, 5).objects[0].on_edge


def test_pixels_touching_by_a_corner_are_one_object():
    image = blank()
    image[3, 3] = image[4, 4] = image[5, 5] = (
        10  # a diagonal: 4-connectivity sees three
    )
    (item,) = find_objects(image, 5).objects
    assert item.area == 3


def test_integer_images_and_the_input_are_left_alone():
    image = np.zeros((6, 6), np.uint16)
    image[2:4, 2:4] = 300
    before = image.copy()
    assert find_objects(image, 100).objects[0].area == 4
    np.testing.assert_array_equal(image, before)
    with pytest.raises(ValueError, match="2D"):
        find_objects(np.zeros(5), 1)
