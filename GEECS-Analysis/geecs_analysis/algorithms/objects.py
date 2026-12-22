"""The connected objects of an image above a level, with each one's size."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np


@dataclass(frozen=True)
class ImageObject:
    """One connected object of an image.

    Attributes
    ----------
    label : int
        The object's value in :attr:`ImageObjects.labels`.
    area : int
        Its pixels.
    diameter : float
        Its equivalent diameter in pixels, ``2 * sqrt(area / pi)``: the
        diameter of the disc of the same area.
    on_edge : bool
        Whether its bounding box reaches the image's first or last row or
        column.
    box : tuple of slice
        Its bounding box, rows then columns.
    """

    label: int
    area: int
    diameter: float
    on_edge: bool
    box: tuple[slice, slice]


@dataclass(frozen=True)
class ImageObjects:
    """The objects kept, and the image's pixels labelled by object.

    ``labels`` has the image's shape: 0 where a pixel belongs to no kept
    object, else that object's ``label``. ``objects`` is in label order
    (the order their first pixel is met, row by row).
    """

    labels: np.ndarray
    objects: tuple[ImageObject, ...]

    def mask(self, objects: tuple[ImageObject, ...] | None = None) -> np.ndarray:
        """The pixels of *objects* (every kept object when ``None``), as booleans."""
        if objects is None:
            return self.labels > 0
        return np.isin(self.labels, [item.label for item in objects])


def find_objects(image: np.ndarray, level: float, min_area: int = 1) -> ImageObjects:
    """Label the 8-connected objects of the pixels at or above *level*.

    A pixel belongs to an object when ``image >= level``; a NaN pixel never
    does, and a NaN level leaves no object. Pixels that touch by a side or
    by a corner are one object. An object of fewer than *min_area* pixels is
    dropped: it is in neither ``objects`` nor ``labels``.

    Parameters
    ----------
    image : numpy.ndarray
        A 2-D image.
    level : float
        The value a pixel must reach, in the image's own counts.
    min_area : int
        The fewest pixels an object may have.

    Returns
    -------
    ImageObjects
        The kept objects and their label image; no object is an empty tuple
        and an all-zero label image, never an exception.
    """
    from scipy import ndimage

    data = np.asarray(image)
    if data.ndim != 2:
        raise ValueError("Objects are found in a 2D image")
    with np.errstate(invalid="ignore"):
        above = data >= level
    labels, count = ndimage.label(above, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return ImageObjects(np.zeros(data.shape, dtype=np.int32), ())
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    kept = areas >= max(int(min_area), 1)
    kept[0] = False
    labels = np.where(kept[labels], labels, 0)
    rows, columns = data.shape
    objects = tuple(
        ImageObject(
            label=label,
            area=int(areas[label]),
            diameter=2.0 * sqrt(int(areas[label]) / pi),
            on_edge=(
                box[0].start == 0
                or box[0].stop == rows
                or box[1].start == 0
                or box[1].stop == columns
            ),
            box=box,
        )
        for label, box in enumerate(ndimage.find_objects(labels, count), start=1)
        if box is not None
    )
    return ImageObjects(labels, objects)
