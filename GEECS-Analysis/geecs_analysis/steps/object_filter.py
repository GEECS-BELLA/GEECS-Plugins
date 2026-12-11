"""Keep the objects of an image whose size is the expected one; zero the rest."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Self

from pydantic import Field, model_validator

from geecs_analysis.registry import StepSpec, step

if TYPE_CHECKING:
    from geecs_data_utils.frames import Frame


class ObjectFilterSpec(StepSpec):
    """Zero every pixel outside the connected objects of an accepted size.

    An object is a group of pixels at or above the level that touch by a
    side or a corner. Kept pixels keep their values; a frame with no
    accepted object is all zeros.
    """

    step: Literal["object_filter"] = "object_filter"
    threshold: float = Field(
        gt=0,
        description=(
            "Counts, after the earlier steps, a pixel must reach to belong to an object."
        ),
    )
    fraction: float | None = Field(
        None,
        gt=0,
        lt=1,
        description=(
            "Also require this fraction of the peak of the objects found at the "
            "threshold (a hot pixel smaller than min_area is not the peak): the "
            "level is the larger of the two (unset: the threshold alone)."
        ),
    )
    min_area: int = Field(
        5,
        ge=1,
        strict=True,
        description="Objects of fewer pixels are never kept (hot pixels).",
    )
    diameter: tuple[float | None, float | None] = Field(
        (None, None),
        description=(
            "Accepted equivalent diameter (low, high) in pixels, the diameter of "
            "the disc of the object's area; null leaves that side open."
        ),
    )
    keep: Literal["all", "largest"] = Field(
        "all",
        description=(
            "Of the accepted objects, keep 'all' of them or only the 'largest' by area."
        ),
    )

    @model_validator(mode="after")
    def ordered_diameter(self) -> Self:
        """Reject a diameter range whose low side is above its high side."""
        low, high = self.diameter
        if any(bound is not None and bound < 0 for bound in (low, high)):
            raise ValueError("Diameter bounds must not be negative")
        if low is not None and high is not None and low > high:
            raise ValueError("Diameter lower bound must not exceed upper bound")
        return self


@step(ObjectFilterSpec, ndim={2})
def object_filter(frame: Frame, spec: ObjectFilterSpec) -> Frame:
    """Zero the pixels outside the accepted objects, keeping the axes.

    The level is the threshold, or the fraction of the peak when that is
    higher. The peak is the largest pixel of the objects found at the
    threshold, so a hot pixel that ``min_area`` drops never sets the level
    (one that touches the spot is part of it: a ``median`` step before
    this one removes those). Of two accepted objects of one area,
    ``largest`` keeps the one met first, row by row.
    """
    import numpy as np

    from geecs_analysis.algorithms.objects import find_objects

    found = find_objects(frame.data, spec.threshold, spec.min_area)
    if spec.fraction is not None and found.objects:
        peak = float(np.max(frame.data[found.mask()]))
        level = spec.fraction * peak
        if np.isfinite(level) and level > spec.threshold:
            found = find_objects(frame.data, level, spec.min_area)
    low, high = spec.diameter
    accepted = tuple(
        item
        for item in found.objects
        if (low is None or item.diameter >= low)
        and (high is None or item.diameter <= high)
    )
    if spec.keep == "largest" and accepted:
        accepted = (max(accepted, key=lambda item: item.area),)
    data = frame.data.copy()
    data[~found.mask(accepted)] = 0
    return frame.replace(data=data)
