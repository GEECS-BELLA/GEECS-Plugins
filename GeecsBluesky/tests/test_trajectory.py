"""Parity with upstream patterns and preview/device key equivalence."""

from dataclasses import dataclass

import numpy as np
import pytest
from bluesky import plan_patterns as patterns
from geecs_schemas import AxisSweep, ListAxis, LogAxis, RangeAxis, Sweep

from geecs_bluesky.trajectory import axis_positions, sweep_to_cycler


@dataclass(frozen=True)
class Motor:
    name: str

    def set(self, value):
        raise AssertionError("Trajectory generation must not touch hardware")

    def read(self):
        raise AssertionError("Trajectory generation must not read hardware")

    def describe(self):
        raise AssertionError("Trajectory generation must not describe hardware")


def assert_same(actual, expected):
    assert actual.keys == expected.keys
    assert len(actual) == len(expected)
    for key in actual.keys:
        np.testing.assert_allclose(
            actual.by_key()[key], expected.by_key()[key], rtol=0, atol=0
        )


@pytest.mark.parametrize("dimensions", [1, 2, 3, 5])
@pytest.mark.parametrize("num", [1, 2, 7])
def test_correlated_ranges_match_stock_inner_product(dimensions, num):
    motors = [Motor(f"axis_{i}") for i in range(dimensions)]
    axes = [
        RangeAxis(axis=m.name, start=i, stop=-i - 2, num=num)
        for i, m in enumerate(motors)
    ]
    sweep = Sweep(trajectory=AxisSweep(axes=axes))
    args = [item for m, a in zip(motors, axes) for item in (m, a.start, a.stop)]
    assert_same(
        sweep_to_cycler(sweep, {m.name: m for m in motors}.__getitem__),
        patterns.inner_product(num, args),
    )


@pytest.mark.parametrize("dimensions", [1, 2, 3, 5])
@pytest.mark.parametrize("snake", [False, True])
def test_range_grid_matches_stock_outer_product(dimensions, snake):
    motors = [Motor(f"axis_{i}") for i in range(dimensions)]
    axes = [
        RangeAxis(axis=m.name, start=i, stop=i + 2, num=2 + i % 2)
        for i, m in enumerate(motors)
    ]
    args = []
    for i, (motor, axis) in enumerate(zip(motors, axes)):
        args.extend([motor, axis.start, axis.stop, axis.num])
        if i:
            args.append(snake)
    sweep = Sweep(trajectory=AxisSweep(axes=axes, combine="product", snake=snake))
    actual = sweep_to_cycler(sweep, {m.name: m for m in motors}.__getitem__)
    assert_same(actual, patterns.outer_product(args))
    assert len(actual) == sweep.n_steps()


def test_five_lists_move_together_without_sorting_or_dropping_repeats():
    axes = [ListAxis(axis=f"x{i}", positions=[i + 3, i + 1, i + 1]) for i in range(5)]
    sweep = Sweep(trajectory=AxisSweep(axes=axes))
    rows = list(sweep_to_cycler(sweep, str))
    assert len(rows) == 3
    assert rows[0] == {f"x{i}": i + 3 for i in range(5)}
    assert rows[1] == rows[2] == {f"x{i}": i + 1 for i in range(5)}


def test_mixed_grid_matches_explicit_upstream_lists_and_device_preview_agree():
    sweep = Sweep(
        trajectory=AxisSweep(
            combine="product",
            snake=True,
            axes=[
                RangeAxis(axis="x", start=3, stop=1, num=3, relative=True),
                ListAxis(axis="y", positions=[8, 6]),
                LogAxis(axis="z", start_exp=-1, stop_exp=1, num=3),
            ],
        )
    )
    expected = patterns.outer_list_product(
        ["x", [3.0, 2.0, 1.0], "y", [8.0, 6.0], "z", np.logspace(-1, 1, 3)], True
    )
    preview = sweep_to_cycler(sweep, str)
    assert_same(preview, expected)
    motors = {name: Motor(name) for name in ("x", "y", "z")}
    execution = sweep_to_cycler(sweep, motors.__getitem__)
    assert [{m.name: v for m, v in row.items()} for row in execution] == list(preview)
    assert sweep.trajectory.axes[0].relative  # expansion did not consume/change it


@pytest.mark.parametrize("start, stop", [(-2, 2), (2, -2), (0, 0)])
def test_log_bounds_are_decade_exponents(start, stop):
    axis = LogAxis(axis="x", start_exp=start, stop_exp=stop, num=5)
    np.testing.assert_array_equal(axis_positions(axis), np.logspace(start, stop, 5))


@pytest.mark.parametrize(
    "axis",
    [
        LogAxis(axis="x", start_exp=400, stop_exp=500, num=2),
        LogAxis(axis="x", start_exp=-500, stop_exp=-400, num=2),
        RangeAxis(axis="x", start=-1e308, stop=1e308, num=3),
    ],
)
def test_numerical_overflow_and_underflow_are_refused(axis):
    with pytest.raises(ValueError, match="unrepresentable"):
        sweep_to_cycler(Sweep(trajectory=AxisSweep(axes=[axis])), str)


def test_aliases_to_one_movable_are_refused_before_numerical_expansion():
    sweep = Sweep(
        trajectory=AxisSweep(
            axes=[
                RangeAxis(axis="alias", start=0, stop=1, num=10**12),
                RangeAxis(axis="device:current", start=0, stop=1, num=10**12),
            ]
        )
    )
    with pytest.raises(ValueError, match="same movable"):
        sweep_to_cycler(sweep, lambda name: "one_movable")


@pytest.mark.parametrize(
    "kind, params, stock",
    [
        ("spiral", dict(dr=0.3, nth=6, dr_y=0.2, tilt=0.2), patterns.spiral),
        (
            "spiral_fermat",
            dict(dr=0.3, factor=1.3, dr_y=0.2, tilt=0.2),
            patterns.spiral_fermat,
        ),
        ("spiral_square", dict(x_num=6, y_num=3), patterns.spiral_square_pattern),
    ],
)
def test_typed_patterns_match_bluesky(kind, params, stock):
    sweep = Sweep.model_validate(
        {
            "trajectory": dict(
                kind=kind,
                x={"axis": "x", "relative": True},
                y={"axis": "y"},
                x_center=1,
                y_center=-2,
                x_range=4,
                y_range=2,
                **params,
            )
        }
    )
    actual = sweep_to_cycler(sweep, str)
    expected = stock("x", "y", 1, -2, 4, 2, **params)
    assert_same(actual, expected)


@pytest.mark.parametrize("x_num", [2, 3, 6, 9])
@pytest.mark.parametrize("y_num", [2, 3, 6, 9])
def test_square_count_matches_bluesky_for_even_odd_and_unequal_sizes(x_num, y_num):
    sweep = Sweep.model_validate(
        {
            "trajectory": dict(
                kind="spiral_square",
                x={"axis": "x"},
                y={"axis": "y"},
                x_center=0,
                y_center=0,
                x_range=4,
                y_range=2,
                x_num=x_num,
                y_num=y_num,
            )
        }
    )
    assert len(sweep_to_cycler(sweep, str)) == sweep.n_steps()


def test_x2x_y_traverses_half_of_x_and_both_are_relative():
    sweep = Sweep.model_validate(
        {
            "trajectory": dict(
                kind="x2x",
                x={"axis": "x"},
                y={"axis": "y"},
                start=-4,
                stop=2,
                num=4,
            )
        }
    )
    assert_same(
        sweep_to_cycler(sweep, str), patterns.inner_product(4, ["x", -4, 2, "y", -2, 1])
    )
    assert all(a.relative for a in sweep.axis_references())


def _shuffled(seed=None, **trajectory):
    return Sweep.model_validate(
        {
            "trajectory": {"kind": "axes", **trajectory},
            "order": "random",
            **({} if seed is None else {"seed": seed}),
        }
    )


def test_random_order_permutes_the_authored_positions_by_its_seed():
    from geecs_bluesky.trajectory import visit_order

    axes = [{"kind": "range", "axis": "x", "start": 0, "stop": 9, "num": 10}]
    sweep = _shuffled(seed=7, axes=axes)
    order = visit_order(sweep, 10)
    assert sorted(order) == list(range(10)) and order != list(range(10))
    # the same seed, the same order: preview and execution agree
    assert visit_order(_shuffled(seed=7, axes=axes), 10) == order
    assert visit_order(_shuffled(seed=8, axes=axes), 10) != order
    positions = sweep_to_cycler(sweep, str).by_key()["x"]
    assert positions == [float(i) for i in order]


def test_random_grid_keeps_every_combination_and_zip_keeps_axes_paired():
    grid = _shuffled(
        seed=3,
        combine="product",
        axes=[
            {"kind": "list", "axis": "x", "positions": [1, 2, 3]},
            {"kind": "list", "axis": "y", "positions": [10, 20]},
        ],
    )
    by = sweep_to_cycler(grid, str).by_key()
    pairs = list(zip(by["x"], by["y"]))
    assert sorted(pairs) == sorted((a, b) for a in (1, 2, 3) for b in (10, 20))
    assert len(pairs) == 6
    zipped = _shuffled(
        seed=3,
        axes=[
            {"kind": "list", "axis": "x", "positions": [1, 2, 3, 4]},
            {"kind": "list", "axis": "y", "positions": [10, 20, 30, 40]},
        ],
    )
    by = sweep_to_cycler(zipped, str).by_key()
    assert all(y == 10 * x for x, y in zip(by["x"], by["y"]))


def test_with_seed_draws_one_only_when_needed():
    from geecs_bluesky.trajectory import with_seed

    axes = [{"kind": "range", "axis": "x", "start": 0, "stop": 1, "num": 3}]
    drawn = with_seed(_shuffled(axes=axes))
    assert isinstance(drawn.seed, int) and 0 <= drawn.seed < 2**32
    kept = _shuffled(seed=5, axes=axes)
    assert with_seed(kept) is kept
    authored = Sweep.model_validate({"trajectory": {"kind": "axes", "axes": axes}})
    assert with_seed(authored) is authored


def test_center_out_starts_nearest_the_center_then_alternates_below_and_above():
    from geecs_bluesky.trajectory import center_out_order

    positions = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert center_out_order(positions, 3.2) == [3, 2, 4, 1, 5, 0, 6]
    # one side runs out: the rest of the other side follows in order
    assert center_out_order(positions, 1.0) == [1, 0, 2, 3, 4, 5, 6]
    # a centre outside the range starts at the nearest end
    assert center_out_order(positions, 9.0) == [6, 5, 4, 3, 2, 1, 0]
    # a descending authored axis is ordered by value, not by index
    assert center_out_order([5.0, 4.0, 3.0, 2.0], 3.0) == [2, 3, 1, 0]
    # repeats: the earlier index first, every index once
    order = center_out_order([1.0, 2.0, 2.0, 3.0], 2.0)
    assert order[:2] == [1, 2] and sorted(order) == [0, 1, 2, 3]


def test_a_center_out_sweep_visits_its_positions_nearest_first():
    from geecs_bluesky.trajectory import visit_order

    sweep = Sweep.model_validate(
        {
            "trajectory": {
                "kind": "axes",
                "axes": [
                    {"kind": "range", "axis": "x", "start": 0, "stop": 4, "num": 5},
                    {"kind": "range", "axis": "y", "start": 0, "stop": 40, "num": 5},
                ],
            },
            "order": "center_out",
            "center": 2.4,
        }
    )
    assert visit_order(sweep, 5) == [2, 1, 3, 0, 4]
    by = sweep_to_cycler(sweep, str).by_key()
    assert by["x"] == [2.0, 1.0, 3.0, 0.0, 4.0]
    assert by["y"] == [10 * x for x in by["x"]]
