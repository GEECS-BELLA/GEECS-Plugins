"""A fractional sample index mapped onto an axis's coordinates."""

from __future__ import annotations

import math

import numpy as np
import pytest

from geecs_analysis.algorithms.axis_coordinates import coordinate_at


@pytest.mark.parametrize(
    "values, index, expected",
    [
        ([150.0, 151.0, 152.0], 1.25, 151.25),  # a crop's offset
        ([10.0, 8.0, 6.0], 0.5, 9.0),  # descending
        ([0.0, 1.0, 3.0], 1.5, 2.0),  # nonuniform
        ([0.0, 1.0, 3.0], -1.0, -1.0),  # beyond the ends, the spacing there
        ([0.0, 1.0, 3.0], 3.0, 5.0),
        ([7.0], 4.0, 7.0),
    ],
)
def test_an_index_maps_onto_the_axis(values, index, expected):
    assert coordinate_at(np.array(values), index) == pytest.approx(expected)


def test_nan_stays_nan():
    assert math.isnan(coordinate_at(np.arange(3.0), math.nan))
    assert math.isnan(coordinate_at(np.array([7.0]), math.nan))
