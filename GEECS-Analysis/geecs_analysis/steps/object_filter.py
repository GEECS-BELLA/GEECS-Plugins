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
            "Also require, of each object found at the threshold, this fraction "
            "of that object's own peak: 0.5 sizes each object at its half "
            "maximum, and one object's brightness never decides another's "
            "(unset: the threshold alone)."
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

    Objects are found at the threshold. With a fraction, each is then cut
    to its pixels at or above that fraction of its own peak, and the
    objects are found again in what is left: sizes are measured there. A
    bright object elsewhere (a hot pixel, a reflection) never sets another
    object's level; a hot pixel that touches the spot is part of it and
    sets the spot's (a ``median`` step before this one removes those). An
    object whose peak is not finite is left as found. Of two accepted
    objects of one area, ``largest`` keeps the one met first, row by row.
    """
    import numpy as np

    from geecs_analysis.algorithms.objects import find_objects

    found = find_objects(frame.data, spec.threshold, spec.min_area)
    if spec.fraction is not None and found.objects:
        from scipy import ndimage

        ids = [item.label for item in found.objects]
        levels = np.full(found.labels.max() + 1, -np.inf)
        peaks = np.asarray(ndimage.maximum(frame.data, found.labels, ids), dtype=float)
        levels[ids] = np.where(np.isfinite(peaks), spec.fraction * peaks, -np.inf)
        cut = (found.labels > 0) & (frame.data >= levels[found.labels])
        found = find_objects(
            np.where(cut, frame.data, np.nan), spec.threshold, spec.min_area
        )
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
