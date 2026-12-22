"""Fractional sample indices as the coordinates of an axis."""

from __future__ import annotations

import numpy as np


def coordinate_at(values: np.ndarray, index: float) -> float:
    """The coordinate at a fractional sample index of an axis.

    A position found on an array is reported through this, so a crop or a
    calibration that the axis carries is in the number. Linear between
    samples and, beyond either end, along the last spacing there; the axis
    may descend or be nonuniform.

    Parameters
    ----------
    values : numpy.ndarray
        The axis's coordinates, one per sample.
    index : float
        The position in samples; NaN stays NaN.

    Returns
    -------
    float
        The coordinate; a one-sample axis has only its own.
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n == 0 or np.isnan(index):
        return float("nan")
    if n == 1:
        return float(values[0])
    if 0 <= index <= n - 1:
        return float(np.interp(index, np.arange(n), values))
    end = 0 if index < 0 else n - 1
    step = values[1] - values[0] if index < 0 else values[-1] - values[-2]
    return float(values[end] + (index - end) * step)
