"""The two edges of a slit gap from one column profile across the jaws.

Plain functions over arrays, usable outside any analyzer. The image is
expected straight already (the jaws along the rows, a static ``rotate``
step) and the profile is the mean over a band of rows along the jaw
(:func:`jaw_profile`). Two kinds of light are read:

``bright_gap``
    Laser light through the gap: a bright stripe on a dark field. The
    edges are the outermost crossings of fractions of the stripe's height.
``dark_gap``
    The jaw faces lit from the front (a flashlight): the gap is a dark
    band between two lit faces. Each edge is where the profile climbs from
    the bottom of the band to a fraction of its own side's face level.

Both detrend the profile with a straight line through two background
windows a fixed distance outside the gap found by :func:`find_gap`, never
at fixed columns, so one set of settings holds wherever the slit sits.
Positions are sample indices, interpolated to sub-sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

Polarity = Literal["bright_gap", "dark_gap"]

#: Samples of the median filter :func:`find_gap` locates the gap on; it
#: removes isolated spikes (sparkle, hot columns) and keeps edges.
LOCATE_MEDIAN = 5
#: Width of the running median :func:`find_gap` takes as the local level,
#: in samples; wider than twice the widest gap (≈ 90 px on UC_ChicaneSlit).
LOCAL_LEVEL = 201


def jaw_profile(image: np.ndarray, rows: tuple[int, int] | slice) -> np.ndarray:
    """Mean of ``image`` over a band of rows: one value per column.

    ``rows`` is a half-open ``(start, stop)`` pair of row indices or a
    slice. An empty band raises ``ValueError``.
    """
    band = image[rows if isinstance(rows, slice) else slice(*rows)]
    if band.shape[0] == 0:
        raise ValueError(f"no rows in the band {rows}")
    return np.asarray(band, dtype=float).mean(axis=0)


@dataclass(frozen=True)
class Gap:
    """A gap located in a profile, in sample indices.

    ``centre`` is the extreme of the gap feature; ``left`` and ``right``
    the outermost samples near it still past half of its height (a rough
    extent, used to place the background windows).
    """

    centre: int
    left: int
    right: int


def _oriented(profile: np.ndarray, polarity: Polarity) -> np.ndarray:
    if polarity == "bright_gap":
        return profile
    if polarity == "dark_gap":
        return -profile
    raise ValueError(f"unknown polarity {polarity!r}")


def find_gap(profile: np.ndarray, polarity: Polarity) -> Gap:
    """Locate the gap anywhere in ``profile``.

    The profile is median-filtered over :data:`LOCATE_MEDIAN` samples
    (spikes out), oriented so the gap is positive (``dark_gap`` negates
    it), and its running median over :data:`LOCAL_LEVEL` samples is
    subtracted as the local level. The gap is the highest point of what
    remains; its extent runs to the outermost samples above half that
    height within half a :data:`LOCAL_LEVEL` of it, so the two horns of a
    wide gap are one gap.
    """
    from scipy.ndimage import median_filter

    p = np.asarray(profile, dtype=float)
    if p.ndim != 1 or p.size < 3:
        raise ValueError("find_gap needs a profile of at least three samples")
    s = _oriented(median_filter(p, LOCATE_MEDIAN, mode="nearest"), polarity)
    h = s - median_filter(s, min(LOCAL_LEVEL, p.size), mode="nearest")
    c = int(np.argmax(h))
    if not h[c] > 0:
        raise ValueError(f"no {polarity} feature in the profile")
    lo, hi = max(c - LOCAL_LEVEL // 2, 0), min(c + LOCAL_LEVEL // 2 + 1, p.size)
    above = lo + np.flatnonzero(h[lo:hi] > 0.5 * h[c])
    return Gap(c, int(above[0]), int(above[-1]))


@dataclass(frozen=True)
class Crossings:
    """Outermost crossings of one level: indices, the level, and a split flag.

    ``split`` is true when the profile falls back below the level between
    the two crossings (two horns, or two features merged): the outermost
    pair then spans more than one gap.
    """

    left: float
    right: float
    level: float
    split: bool


def edge_crossings(
    profile: np.ndarray,
    levels: Sequence[float],
    window: tuple[int, int] | None = None,
    top: float | None = None,
) -> list[Crossings]:
    """Outermost crossings of fractions of ``top`` in a positive feature.

    ``profile`` is detrended, the feature positive on a zero base. For each
    fraction ``f`` in ``levels`` the level is ``f × top`` (``top`` defaults
    to the profile's maximum in ``window``); the left crossing is before
    the first sample above it in ``window``, the right one after the last,
    both linearly interpolated. A level no sample in the window exceeds,
    or one the window's ends already exceed, has NaN crossings.
    """
    q = np.asarray(profile, dtype=float)
    lo, hi = window if window is not None else (0, q.size)
    lo, hi = max(int(lo), 0), min(int(hi), q.size)
    if hi - lo < 3:
        raise ValueError("edge_crossings needs a window of at least three samples")
    seg = q[lo:hi]
    peak = float(np.max(seg)) if top is None else float(top)
    out = []
    for f in levels:
        level = f * peak
        above = np.flatnonzero(seg > level)
        if above.size == 0 or above[0] == 0 or above[-1] == seg.size - 1:
            out.append(Crossings(np.nan, np.nan, level, False))
            continue
        a, b = int(above[0]), int(above[-1])
        left = a - 1 + (level - seg[a - 1]) / (seg[a] - seg[a - 1])
        right = b + (seg[b] - level) / (seg[b] - seg[b + 1])
        split = bool(np.any(seg[a : b + 1] <= level))
        out.append(Crossings(lo + left, lo + right, level, split))
    return out


@dataclass(frozen=True)
class SlitEdges:
    """Both gap edges of one profile, in sample indices.

    ``left``/``right`` are the medians of the levels' crossings; ``contrast``
    the gap's signal (stripe height, or band depth) over the background
    line's level at the gap; ``split`` true when any level's crossings
    enclose a second crossing (:class:`Crossings`). ``detrended`` is the
    profile less the background line (oriented and normalised for
    ``dark_gap``: 0 at the faces, 1 at the bottom of the band).
    ``normalised`` is the profile as a fraction of the way from the gap's
    feature to its reference, so each level ``f`` is crossed at ``f``:
    ``bright_gap`` 0 on the background and 1 at the stripe's top,
    ``dark_gap`` 0 at the bottom of the band and 1 at each side's face.
    ``levels`` are the fractions the crossings were read at, in order.
    """

    left: float
    right: float
    contrast: float
    split: bool
    gap: Gap
    background: tuple[tuple[int, int], tuple[int, int]]
    crossings: tuple[Crossings, ...]
    detrended: np.ndarray
    normalised: np.ndarray
    levels: tuple[float, ...]


def _window(lo: int, hi: int, n: int) -> tuple[int, int]:
    return max(lo, 0), min(hi, n)


def slit_edges(
    profile: np.ndarray,
    polarity: Polarity,
    levels: Sequence[float] = (0.5,),
    background_offset: int = 75,
    background_width: int = 80,
) -> SlitEdges:
    """Find the gap, detrend around it and read its two edges.

    The background windows are ``background_width`` samples each, starting
    ``background_offset`` samples outside the gap's rough extent
    (:func:`find_gap`); a straight line fitted through both is subtracted.
    ``bright_gap``: the crossings of fractions of the stripe's height
    between the windows. ``dark_gap``: each side is normalised between its
    own face level (the median between the gap and that side's window) and
    the bottom of the band, so a level ``f`` is crossed where the profile
    has climbed ``f`` of the way to the face; the crossings are of that
    normalised depth at ``1 − f``. Raises ``ValueError`` when the profile cuts
    either window to less than half its width.
    """
    p = np.asarray(profile, dtype=float)
    n = p.size
    gap = find_gap(p, polarity)
    lw = _window(
        gap.left - background_offset - background_width, gap.left - background_offset, n
    )
    rw = _window(
        gap.right + background_offset + 1,
        gap.right + background_offset + 1 + background_width,
        n,
    )
    least = max(2, (background_width + 1) // 2)
    if lw[1] - lw[0] < least or rw[1] - rw[0] < least:
        raise ValueError(
            f"background windows {lw}, {rw} fall off the profile: each needs "
            f"{least} of its {background_width} samples (gap at {gap.left}–{gap.right})"
        )
    x = np.arange(n, dtype=float)
    xs = np.r_[x[lw[0] : lw[1]], x[rw[0] : rw[1]]]
    ys = np.r_[p[lw[0] : lw[1]], p[rw[0] : rw[1]]]
    line = np.polyval(np.polyfit(xs, ys, 1), x)
    q = p - line
    inner = (lw[1], rw[0])
    base = float(line[gap.centre])
    if polarity == "bright_gap":
        top = float(np.max(q[inner[0] : inner[1]]))
        signal, d = top, q
        normalised = q / top if top else np.full_like(q, np.nan)
        crossings = edge_crossings(q, levels, inner, top)
    else:
        bottom_i = inner[0] + int(np.argmin(q[inner[0] : inner[1]]))
        bottom = float(q[bottom_i])
        face_l = float(np.median(q[inner[0] : max(gap.left, inner[0] + 1)]))
        face_r = float(np.median(q[min(gap.right + 1, inner[1] - 1) : inner[1]]))
        face = np.where(x < bottom_i, face_l, face_r)
        d = (face - q) / (face - bottom)
        signal = 0.5 * (face_l + face_r) - bottom
        normalised = 1.0 - d
        crossings = edge_crossings(d, [1.0 - f for f in levels], inner, 1.0)
    left = float(np.median([c.left for c in crossings]))
    right = float(np.median([c.right for c in crossings]))
    return SlitEdges(
        left=left,
        right=right,
        contrast=signal / base if base else float("nan"),
        split=any(c.split for c in crossings),
        gap=gap,
        background=(lw, rw),
        crossings=tuple(crossings),
        detrended=d,
        normalised=normalised,
        levels=tuple(float(f) for f in levels),
    )
