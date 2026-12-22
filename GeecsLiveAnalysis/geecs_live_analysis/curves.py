"""A measure's curves as one array: what a page draws, all of one frame.

A recipe whose measure declares curves (``MeasureSpec.emitted_curves``: a
pulse, a spectrum, a trace) is served with them in one record, so a reader
never puts one frame's phase on another's intensity. The layout is fixed at
start and served beside it as JSON.
"""

from __future__ import annotations

import json
import math
from typing import Mapping

import numpy as np
from geecs_analysis.registry import Curve

#: The elements before the first curve: the frame's id, and the count of frames analysed with it.
HEAD = 2


def layout(curves: Mapping[str, Curve]) -> str:
    """Where each curve is in the array: ``[{"name", "unit", "shape", "axes": [[label, unit], ...]}, ...]``.

    Elements 0 and 1 are the frame's ``UniqueId`` and the ``Analysed_RBV`` it was
    posted with; then each curve in order, its values (rows first) and the points
    of each of its axes.
    """
    return json.dumps(
        [
            {"name": name, "unit": c.unit, "shape": c.shape, "axes": c.axes}
            for name, c in curves.items()
        ],
        separators=(",", ":"),
    )


def length(curves: Mapping[str, Curve]) -> int:
    """How many values the array holds."""
    return HEAD + sum(math.prod(c.shape) + sum(c.shape) for c in curves.values())


def pack(curves: Mapping[str, Curve], unique_id: int, extras: Mapping) -> np.ndarray:
    """One frame's array, its count left 0 for whoever posts it; a curve the frame does not have, or the end of a short line, is NaN.

    Raises
    ------
    ValueError
        When an extra does not fit the shape its measure declared.
    """
    parts = [np.array([float(unique_id), 0.0])]
    for name, curve in curves.items():
        frame = extras.get(name)
        if frame is None:
            parts.append(np.full(math.prod(curve.shape) + sum(curve.shape), math.nan))
            continue
        data = np.asarray(frame.data, dtype=float)
        fits = data.shape == curve.shape or (
            data.ndim == len(curve.shape) == 1 and data.size < curve.shape[0]
        )
        if not fits:
            raise ValueError(f"curve {name}: {data.shape}, declared {curve.shape}")
        for values, size in (
            (data.ravel(), math.prod(curve.shape)),
            *(
                (np.asarray(a.values, float), n)
                for a, n in zip(frame.axes, curve.shape)
            ),
        ):
            parts.append(
                np.pad(values, (0, size - values.size), constant_values=math.nan)
            )
    return np.concatenate(parts)
