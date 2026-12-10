"""Hardware-free expansion of a Sweep, shared by preview and execution.

Only this module turns the schema into numerical positions. NumPy supplies
range/log spacing, and Bluesky's plan_patterns owns every traversal and
spiral. A browser draws the resulting coordinates; it never expands them. A random
order is a seeded permutation of the authored positions, applied here too.

Relative coordinates remain offsets here. The plan applies the starting
readbacks and restores the relative axes through Bluesky preprocessors;
preview can therefore work without a live readback, namespace or gateway.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from functools import reduce
from operator import add
from typing import TypeVar

import numpy as np
from bluesky import plan_patterns
from cycler import Cycler, cycler
from geecs_schemas.sweep import (
    Axis,
    AxisSweep,
    FermatSpiralSweep,
    ListAxis,
    LogAxis,
    RangeAxis,
    SpiralSweep,
    SquareSpiralSweep,
    Sweep,
    X2XSweep,
)

AxisKey = TypeVar("AxisKey", bound=Hashable)


@dataclass(frozen=True)
class _Ref:
    """Movable/readable stand-in for Bluesky's pattern type checks."""

    name: str

    def set(self, value: float) -> None:
        raise NotImplementedError("Trajectory expansion never moves an axis.")

    def read(self) -> dict[str, object]:
        return {}

    def describe(self) -> dict[str, object]:
        return {}


def axis_positions(axis: Axis) -> list[float]:
    """Expand one axis, refusing unrepresentable positions before execution.

    A list is copied without sorting or deduplication. Log bounds are decade
    exponents, including when the resulting values are relative offsets.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if isinstance(axis, RangeAxis):
            points = np.linspace(axis.start, axis.stop, axis.num)
        elif isinstance(axis, LogAxis):
            points = np.logspace(axis.start_exp, axis.stop_exp, axis.num)
        elif isinstance(axis, ListAxis):
            points = np.asarray(axis.positions, dtype=float)
        else:
            raise TypeError(f"Unsupported sweep axis: {type(axis).__name__}")
    if not np.isfinite(points).all() or (
        isinstance(axis, LogAxis) and (points <= 0).any()
    ):
        raise ValueError(f"Axis {axis.axis!r} produces unrepresentable positions.")
    return points.tolist()


def with_seed(sweep: Sweep) -> Sweep:
    """The sweep with its random order fixed: a seed drawn when none was authored.

    The executing plan calls this once, before expansion, and records the
    result, so the run's metadata names the order it ran. An authored sweep,
    or one with a seed, comes back unchanged.
    """
    if sweep.order != "random" or sweep.seed is not None:
        return sweep
    return sweep.model_copy(update={"seed": secrets.randbelow(2**32)})


def center_out_order(positions: Sequence[float], center: float) -> list[int]:
    """Zero-based indices of *positions* visited outward from *center*.

    The position nearest *center* first (the earliest of equals), then
    alternately the nearest at or below that start and the nearest above it,
    until both sides are spent; a side that runs out leaves the rest to the
    other. Equal positions keep their authored order.
    """
    if not positions:
        return []
    first = min(range(len(positions)), key=lambda i: (abs(positions[i] - center), i))
    origin = positions[first]
    rest = [i for i in range(len(positions)) if i != first]
    below = sorted(
        (i for i in rest if positions[i] <= origin),
        key=lambda i: (origin - positions[i], i),
    )
    above = sorted(
        (i for i in rest if positions[i] > origin),
        key=lambda i: (positions[i] - origin, i),
    )
    order = [first]
    for k in range(max(len(below), len(above))):
        order.extend(side[k] for side in (below, above) if k < len(side))
    return order


def visit_order(sweep: Sweep, n: int) -> list[int]:
    """Zero-based authored indices in the order a sweep of *n* positions visits them.

    The identity for ``order="authored"``; a seeded permutation for
    ``order="random"`` (a sweep without a seed gets a fresh one, as a
    preview does — the plan fixes it first with :func:`with_seed`);
    :func:`center_out_order` over the first axis's positions for
    ``order="center_out"``. The authored index is the position's bin:
    ``index + 1``.
    """
    if sweep.order == "center_out":
        trajectory = sweep.trajectory
        if not isinstance(trajectory, AxisSweep) or sweep.center is None:
            raise ValueError("A center_out order needs an axis sweep and a center.")
        positions = axis_positions(trajectory.axes[0])
        if len(positions) != n:
            raise ValueError("A center_out order needs one position per step.")
        return center_out_order(positions, sweep.center)
    if sweep.order != "random":
        return list(range(n))
    seed = with_seed(sweep).seed
    return np.random.default_rng(seed).permutation(n).tolist()


def sweep_to_cycler(  # noqa: C901, PLR0912
    sweep: Sweep, resolve: Callable[[str], AxisKey]
) -> Cycler[AxisKey, float]:
    """Build the same ordered trajectory for a preview or a stock scan_nd.

    Parameters
    ----------
    sweep : Sweep
        Validated payload. Relative values remain offsets.
    resolve : callable
        Maps authored axis references to hashable keys. Preview may pass
        ``str``; execution passes its namespace lookup. No device method
        is invoked. Aliases resolving to the same key are refused.

    Returns
    -------
    Cycler
        Positions keyed by the resolved axes, in Bluesky traversal order,
        then in :func:`visit_order` for a random or center-out sweep.

    Notes
    -----
    This function materializes trajectories. Callers serving untrusted or
    interactive input must enforce their resource budget before expansion;
    ``Sweep.n_steps`` provides a cheap exact count for axes and square/x2x
    patterns. Curved patterns require a separate expansion budget.
    """
    axes = sweep.axis_references()
    keys = [resolve(axis.axis) for axis in axes]
    if len(set(keys)) != len(keys):
        raise ValueError("Two sweep axes resolve to the same movable.")
    refs = [_Ref(axis.axis) for axis in axes]
    trajectory = sweep.trajectory
    if isinstance(trajectory, AxisSweep):
        args = []
        for ref, axis in zip(refs, trajectory.axes):
            args.extend((ref, axis_positions(axis)))
        if trajectory.combine == "zip":
            result = plan_patterns.inner_list_product(args)
        else:
            result = plan_patterns.outer_list_product(args, trajectory.snake)
    elif isinstance(trajectory, X2XSweep):
        # The stock x2x_scan is this relative inner product (Y = X / 2).
        result = plan_patterns.inner_product(
            trajectory.num,
            [
                refs[0],
                trajectory.start,
                trajectory.stop,
                refs[1],
                trajectory.start / 2,
                trajectory.stop / 2,
            ],
        )
    else:
        args = [
            *refs,
            trajectory.x_center,
            trajectory.y_center,
            trajectory.x_range,
            trajectory.y_range,
        ]
        if isinstance(trajectory, SquareSpiralSweep):
            result = plan_patterns.spiral_square_pattern(
                *args, trajectory.x_num, trajectory.y_num
            )
        elif isinstance(trajectory, SpiralSweep):
            result = plan_patterns.spiral(
                *args,
                trajectory.dr,
                trajectory.nth,
                dr_y=trajectory.dr_y,
                tilt=trajectory.tilt,
            )
        elif isinstance(trajectory, FermatSpiralSweep):
            result = plan_patterns.spiral_fermat(
                *args,
                trajectory.dr,
                trajectory.factor,
                dr_y=trajectory.dr_y,
                tilt=trajectory.tilt,
            )
        else:
            raise TypeError(f"Unsupported trajectory: {type(trajectory).__name__}")
    if not len(result):
        raise ValueError("The requested pattern produces no positions.")
    for ref, values in result.by_key().items():
        if not np.isfinite(values).all():
            raise ValueError(f"Axis {ref.name!r} produces unrepresentable positions.")
    if sweep.order != "authored":
        by_key = result.by_key()
        order = visit_order(sweep, len(result))
        result = reduce(add, (cycler(r, [by_key[r][i] for i in order]) for r in refs))
    for ref, key in zip(refs, keys):
        result.change_key(ref, key)
    return result
