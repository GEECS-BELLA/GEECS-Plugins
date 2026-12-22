"""Scan product plans preserve bin/scalar membership and waterfall ordering."""

import numpy as np
import pandas as pd
import pytest
from geecs_analysis.engine.stream import ShotGroup, UnitResult
from geecs_analysis.measurement import Measurement
from geecs_data_utils.frames import Frame
from geecs_analysis.recipe import compile_recipe
from geecs_schemas.analysis import AnalysisRecipe

from scan_analysis.core_products import plan_products


CAMERA = {
    "input": {"kind": "camera"},
    "measure": {"kind": "beam"},
    "figure": {"imshow": {"vmin": 0}, "fig": {"dpi": 150}},
    "summaries": [
        {"kind": "image_grid", "panel_size": [6.0, 6.0]},
        {"kind": "average"},
    ],
}
LINE = {
    "input": {"kind": "line", "loading": {"data_type": "npy"}, "label": "x vs y"},
    "measure": {"kind": "line"},
    "figure": {"fig": {"dpi": 150}},
    "summaries": [{"kind": "waterfall"}, {"kind": "average"}],
}


def recipe(line=False, **patch):
    return compile_recipe(
        AnalysisRecipe.model_validate(
            {"device": "Device", **(LINE if line else CAMERA), **patch}
        )
    )


def outcome(key, value, *, line=False, members=None, shape=None):
    if shape is not None:
        frame = Frame.from_array(np.full(shape, value))
    elif line:
        frame = Frame.from_trace([[1, value], [2, value + 1], [3, value + 2]])
    else:
        frame = Frame.from_array(np.full((2, 2), value))
    return UnitResult(
        ShotGroup(key, members or (key,)), (key,), Measurement({"signal": value}, frame)
    )


def rows():
    return pd.DataFrame(
        {
            "Shotnumber": [1, 2, 3, 4, 5, 6],
            "Bin #": [1, 1, 2, 2, 3, 3],
            "motor": [10, 12, 20, 22, 30, 32],
        }
    )


@pytest.mark.parametrize("line", [False, True])
def test_scanned_per_shot_bins_use_all_scalar_rows_for_positions(line):
    outcomes = [outcome(n, n, line=line) for n in (5, 1, 3)]
    frame = rows()
    original = frame.copy(deep=True)
    plan = plan_products(
        recipe(line),
        outcomes,
        frame,
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
    )
    assert [p.identifier for p in plan.singles] == [1, 2, 3]
    assert [p.position for p in plan.singles] == [11, 21, 31]
    assert [p.measurement.scalars["signal"] for p in plan.singles] == [1, 3, 5]
    assert plan.position_label == "motor"
    pd.testing.assert_frame_equal(frame, original)


def test_preanalyzed_raw_bins_are_reused_without_second_average():
    outcomes = [outcome(n, n * 10, members=(2 * n - 1, 2 * n)) for n in (3, 1, 2)]
    plan = plan_products(
        recipe(),
        outcomes,
        rows(),
        average_before_analysis=True,
        noscan=False,
        parameter_column="motor",
    )
    assert [p.measurement.scalars["signal"] for p in plan.singles] == [10, 20, 30]
    assert plan.singles[0].measurement is outcomes[1].measurement
    assert [p.position for p in plan.singles] == [11, 21, 31]


@pytest.mark.parametrize("line", [False, True])
def test_noscan_average_uses_all_units_while_waterfall_orders_by_key(line):
    outcomes = [outcome(n, n, line=line) for n in (3, 1, 2)]
    plan = plan_products(
        recipe(line), outcomes, rows(), average_before_analysis=False, noscan=True
    )
    assert plan.singles[0].identifier == "average"
    assert plan.singles[0].measurement.scalars["signal"] == 2
    assert not plan.singles[0].measurement.overlays
    if line:
        assert [p.identifier for p in plan.summary] == [1, 2, 3]
        assert [p.position for p in plan.summary] == [1, 2, 3]
        assert plan.position_label == "Shot Number"
    else:
        assert not plan.summary


def test_sort_key_bypasses_scan_bins_and_filters_only_the_waterfall():
    outcomes = [outcome(n, n, line=True) for n in range(1, 7)]
    frame = rows().assign(charge=[3, np.nan, 1, 100, 2, np.inf])
    plan = plan_products(
        recipe(True),
        outcomes,
        frame,
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        sort_requested=True,
        sort_column="charge",
        sort_bounds=(1, 3),
        sort_sigma=0,
    )
    assert [p.identifier for p in plan.summary] == [3, 5, 1]
    assert [p.position for p in plan.summary] == [1, 2, 3]
    assert plan.singles[0].identifier == "average"
    assert plan.singles[0].measurement.scalars["signal"] == 3.5
    assert plan.notes == ("Waterfall sort excluded 3 units",)


def test_sigma_filter_uses_finite_values_and_population_std():
    outcomes = [outcome(n, n, line=True) for n in range(1, 7)]
    frame = rows().assign(charge=[1, 2, 3, 4, 100, np.nan])
    plan = plan_products(
        recipe(True),
        outcomes,
        frame,
        average_before_analysis=False,
        noscan=True,
        sort_column="charge",
        sort_sigma=1,
    )
    assert [p.identifier for p in plan.summary] == [1, 2, 3, 4]
    assert plan.notes == ("Waterfall sort excluded 2 units",)


def test_unresolved_sort_request_still_bypasses_bins_and_uses_shot_order():
    outcomes = [outcome(n, n, line=True) for n in (3, 1, 2)]
    plan = plan_products(
        recipe(True),
        outcomes,
        rows(),
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        sort_requested=True,
    )
    assert plan.singles[0].identifier == "average"
    assert [p.position for p in plan.summary] == [1, 2, 3]


def test_legacy_minimum_counts_successful_units_not_requested_shots():
    outcomes = [
        outcome(1, 1),
        outcome(2, 2),
        UnitResult(ShotGroup(3, (3,)), (), None, error="missing"),
    ]
    plan = plan_products(
        recipe(), outcomes, rows(), average_before_analysis=False, noscan=True
    )
    assert not plan.singles and not plan.summary
    assert "more than two" in plan.notes[0]


def test_mixed_shapes_skip_average_without_discarding_line_summary_members():
    outcomes = [
        outcome(1, 1, line=True),
        outcome(2, 2, line=True),
        outcome(3, 3, shape=(4,)),
    ]
    plan = plan_products(
        recipe(True), outcomes, rows(), average_before_analysis=False, noscan=True
    )
    assert not plan.singles
    assert len(plan.summary) == 3
    assert "incompatible result shapes" in plan.notes[0]


def test_missing_scan_parameter_omits_products_explicitly():
    outcomes = [outcome(n, n) for n in (1, 2, 3)]
    plan = plan_products(
        recipe(), outcomes, rows(), average_before_analysis=False, noscan=False
    )
    assert not plan.singles and not plan.summary
    assert "missing bin or parameter" in plan.notes[0]


def test_duplicate_unit_keys_are_not_silently_overwritten():
    with pytest.raises(ValueError, match="repeat"):
        plan_products(
            recipe(),
            [outcome(1, 1), outcome(1, 2), outcome(2, 3)],
            rows(),
            average_before_analysis=False,
            noscan=True,
        )


#: What the retired legacy ``Array2DScanAnalyzer.get_binned_data`` returned
#: for the outcomes below (#1039, tag ``legacy-analysis-final``): bin → (the
#: bin's mean motor position, the value of its product). Per shot, units 5,
#: 1, 3 (values 15, 3, 9) land in bins 3, 1, 2; per bin, units keyed 3, 1, 2
#: (values 9, 3, 6) are the bins.
LEGACY_BINS = {
    False: {1: (11.0, 3.0), 2: (21.0, 9.0), 3: (31.0, 15.0)},
    True: {1: (11.0, 3.0), 2: (21.0, 6.0), 3: (31.0, 9.0)},
}


@pytest.mark.parametrize("averaged", [False, True])
def test_scanned_products_match_the_legacy_bin_adapter(averaged):
    scan = {"scan": {"average_frames_first": True}} if averaged else {}
    outcomes = [outcome(n, n * 3) for n in ((3, 1, 2) if averaged else (5, 1, 3))]
    expected = LEGACY_BINS[averaged]
    plan = plan_products(
        recipe(**scan),
        outcomes,
        rows(),
        average_before_analysis=averaged,
        noscan=False,
        parameter_column="motor",
    )
    assert [p.identifier for p in plan.singles] == list(expected)
    for product in plan.singles:
        position, value = expected[product.identifier]
        assert product.position == position
        assert dict(product.measurement.scalars) == {"signal": value}
        np.testing.assert_array_equal(
            product.measurement.frame.data, np.full((2, 2), value)
        )


def test_fractional_bin_ids_are_refused_not_truncated():
    """Bin membership is group_shots' rule: a fractional bin is an error, never bin 1."""
    frame = rows().assign(**{"Bin #": [1.0, 1.5, 2.0, 2.0, 3.0, 3.0]})
    with pytest.raises(ValueError, match="Bin #"):
        plan_products(
            recipe(),
            [outcome(n, float(n)) for n in range(1, 7)],
            frame,
            average_before_analysis=False,
            noscan=False,
            parameter_column="motor",
        )


def test_bins_fold_in_row_order_whatever_order_the_outcomes_arrive():
    """Five same-bin outcomes in shuffled order average exactly as in row order."""
    rng = np.random.default_rng(3)
    values = rng.uniform(0, 1, (5, 4, 4))
    frame = pd.DataFrame(
        {"Shotnumber": [1, 2, 3, 4, 5, 6], "Bin #": [1] * 5 + [2], "motor": range(6)}
    )

    def result(n):
        data = values[n - 1] if n <= 5 else np.zeros((4, 4))
        return UnitResult(
            ShotGroup(n, (n,)),
            (n,),
            Measurement({"s": float(n)}, Frame.from_array(data)),
        )

    kwargs = dict(average_before_analysis=False, noscan=False, parameter_column="motor")
    shuffled = plan_products(
        recipe(), [result(n) for n in (5, 3, 1, 6, 4, 2)], frame, **kwargs
    )
    ordered = plan_products(recipe(), [result(n) for n in range(1, 7)], frame, **kwargs)
    np.testing.assert_array_equal(
        shuffled.singles[0].measurement.frame.data, np.nanmean(values, axis=0)
    )
    np.testing.assert_array_equal(
        shuffled.singles[0].measurement.frame.data,
        ordered.singles[0].measurement.frame.data,
    )


def long_outcome(key, size, value=1.0):
    x = np.arange(size, dtype=float)
    frame = Frame.from_trace(np.column_stack([x, x * 0 + value + key]))
    return UnitResult(ShotGroup(key, (key,)), (key,), Measurement({"s": key}, frame))


def test_noscan_waterfall_rows_keep_display_resolution_and_the_average_full():
    from geecs_analysis.summaries.waterfall import MAX_COLUMNS

    size = MAX_COLUMNS * 4
    outcomes = [long_outcome(n, size) for n in (1, 2, 3)]
    plan = plan_products(
        recipe(True), outcomes, rows(), average_before_analysis=False, noscan=True
    )
    assert [p.measurement.frame.data.shape for p in plan.summary] == [
        (MAX_COLUMNS,)
    ] * 3
    np.testing.assert_array_equal(plan.summary[1].measurement.frame.data, 3.0)
    average = plan.singles[0].measurement.frame
    assert average.data.shape == (size,)
    np.testing.assert_array_equal(average.data, 3.0)


def test_short_noscan_waterfall_rows_are_the_measurements_themselves():
    outcomes = [outcome(n, n, line=True) for n in (1, 2, 3)]
    plan = plan_products(
        recipe(True), outcomes, rows(), average_before_analysis=False, noscan=True
    )
    by_key = {o.group.key: o.measurement for o in outcomes}
    assert all(p.measurement is by_key[p.identifier] for p in plan.summary)


def test_unequal_long_recordings_skip_the_waterfall_rows():
    """Block means of 5000- and 6000-sample traces share a length; stay refused."""
    from geecs_analysis.summaries.waterfall import MAX_COLUMNS

    outcomes = [
        long_outcome(1, MAX_COLUMNS + 900),
        long_outcome(2, MAX_COLUMNS + 900),
        long_outcome(3, MAX_COLUMNS + 1900),
    ]
    plan = plan_products(
        recipe(True), outcomes, rows(), average_before_analysis=False, noscan=True
    )
    assert not plan.summary
    assert "Skipped waterfall: traces of different lengths" in plan.notes


def test_a_long_line_noscan_holds_display_rows_not_recordings():
    """300 traces of 50k float64 samples were 240 MB held; rows are ~10 MB."""
    import gc
    import tracemalloc

    from scan_analysis.core_products import ProductCollector

    collector = ProductCollector(
        recipe(True),
        pd.DataFrame({"Shotnumber": range(1, 301), "Bin #": 1}),
        average_before_analysis=False,
        noscan=True,
    )
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for key in range(1, 301):
            collector.add(long_outcome(key, 50_000))
        gc.collect()
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert held < 25e6, f"{held / 1e6:.1f} MB held after 300 traces"
    plan = collector.plan(pd.DataFrame({"Shotnumber": range(1, 301), "Bin #": 1}))
    assert len(plan.summary) == 300


def test_scanned_plan_consumes_the_bin_accumulators_once():
    from scan_analysis.core_products import ProductCollector

    collector = ProductCollector(
        recipe(True), rows(), average_before_analysis=False, noscan=False
    )
    for n in range(1, 7):
        collector.add(outcome(n, n, line=True))
    plan = collector.plan(rows(), parameter_column="motor")
    assert [p.identifier for p in plan.singles] == [1, 2, 3]
    assert not collector._bins  # every accumulator released into its average
    with pytest.raises(RuntimeError, match="plans once"):
        collector.plan(rows(), parameter_column="motor")


def test_an_odd_length_unit_the_sort_drops_does_not_skip_the_waterfall():
    """Only the rows the sort keeps must agree in recorded length."""
    from geecs_analysis.summaries.waterfall import MAX_COLUMNS

    size = MAX_COLUMNS + 904
    outcomes = [long_outcome(n, size) for n in range(1, 5)]
    outcomes.append(long_outcome(5, size + 50))
    frame = rows().assign(charge=[1, 2, 3, 4, np.nan, 6])
    plan = plan_products(
        recipe(True),
        outcomes,
        frame,
        average_before_analysis=False,
        noscan=True,
        sort_requested=True,
        sort_column="charge",
        sort_sigma=None,
    )
    assert [p.identifier for p in plan.summary] == [1, 2, 3, 4]
    assert "Skipped waterfall: traces of different lengths" not in plan.notes


# ------------------------------------------------------------- band shots


def band_outcome(key, value):
    frame = Frame.from_trace([[1, value], [2, value * 2], [3, value * 3]])
    return UnitResult(ShotGroup(key, (key,)), (key,), Measurement({"s": value}, frame))


def test_band_shots_are_kept_only_when_a_kind_consumes_them():
    outcomes = [band_outcome(n, n) for n in range(1, 7)]
    for noscan in (False, True):
        plan = plan_products(
            recipe(True),
            outcomes,
            rows(),
            average_before_analysis=False,
            noscan=noscan,
            parameter_column="motor",
        )
        assert plan.shots == ()


def test_scanned_band_shots_carry_their_bins_position():
    outcomes = [band_outcome(n, n) for n in (6, 1, 4, 2, 3)]  # shot 5 failed/missing
    plan = plan_products(
        recipe(True),
        outcomes,
        rows(),
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        keep_shots=True,
    )
    assert [(p.identifier, p.position) for p in plan.shots] == [
        (1, 11.0),
        (2, 11.0),
        (3, 21.0),
        (4, 21.0),
        (6, 31.0),
    ]
    by_key = {o.group.key: o.measurement for o in outcomes}
    assert all(p.measurement is by_key[p.identifier] for p in plan.shots)
    # the bin panels are unchanged by keeping shots
    assert [p.position for p in plan.summary] == [11, 21, 31]


def test_noscan_band_shots_are_one_group():
    outcomes = [band_outcome(n, n) for n in (3, 1, 2)]
    plan = plan_products(
        recipe(True),
        outcomes,
        rows(),
        average_before_analysis=False,
        noscan=True,
        keep_shots=True,
    )
    assert [(p.identifier, p.position) for p in plan.shots] == [
        (1, None),
        (2, None),
        (3, None),
    ]


def test_band_shots_are_display_traces_and_refused_for_unequal_long_recordings():
    from geecs_analysis.summaries.waterfall import MAX_COLUMNS

    outcomes = [long_outcome(n, MAX_COLUMNS * 2) for n in (1, 2, 3)]
    plan = plan_products(
        recipe(True),
        outcomes,
        rows(),
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        keep_shots=True,
    )
    assert [p.measurement.frame.data.shape for p in plan.shots] == [(MAX_COLUMNS,)] * 3
    # shots 1 and 2 share bin 1 but not a recorded length; bin 2 stands
    outcomes = [
        long_outcome(1, MAX_COLUMNS + 900),
        long_outcome(2, MAX_COLUMNS + 1900),
        long_outcome(3, MAX_COLUMNS + 1900),
        long_outcome(4, MAX_COLUMNS + 1900),
    ]
    plan = plan_products(
        recipe(True),
        outcomes,
        rows(),
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        keep_shots=True,
    )
    assert [(p.identifier, p.position) for p in plan.shots] == [(3, 21.0), (4, 21.0)]
    assert (
        "summary_band: motor = 11: traces of different lengths; not drawn" in plan.notes
    )


def test_camera_runs_keep_their_shots_and_raw_bin_runs_none():
    camera = plan_products(
        recipe(),
        [outcome(n, n) for n in range(1, 7)],
        rows(),
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        keep_shots=True,
    )
    raw = plan_products(
        recipe(True),
        [outcome(n, n, line=True, members=(2 * n - 1, 2 * n)) for n in (1, 2, 3)],
        rows(),
        average_before_analysis=True,
        noscan=False,
        parameter_column="motor",
        keep_shots=True,
    )
    assert [(p.identifier, p.position) for p in camera.shots] == [
        (1, 11.0),
        (2, 11.0),
        (3, 21.0),
        (4, 21.0),
        (5, 31.0),
        (6, 31.0),
    ]
    assert raw.shots == ()


def test_camera_shots_past_the_byte_budget_are_none(monkeypatch):
    import scan_analysis.core_products as core_products

    outcomes = [outcome(n, n) for n in range(1, 7)]
    one = outcomes[0].measurement.frame.data.nbytes
    monkeypatch.setattr(core_products, "KEEP_SHOTS_BYTES", 5 * one)
    plan = plan_products(
        recipe(),
        outcomes,
        rows(),
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        keep_shots=True,
    )
    assert plan.shots == ()
    assert any("none kept" in note for note in plan.notes)


def test_a_sorted_waterfall_on_a_scan_keeps_the_band_per_bin():
    """The sort makes the run unbinned for the waterfall; the band stays per bin."""
    frame = rows().assign(charge=[6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    plan = plan_products(
        recipe(True),
        [band_outcome(n, n) for n in range(1, 7)],
        frame,
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        sort_requested=True,
        sort_column="charge",
        keep_shots=True,
    )
    assert [p.position for p in plan.summary] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert [(p.identifier, p.position) for p in plan.shots] == [
        (1, 11.0),
        (2, 11.0),
        (3, 21.0),
        (4, 21.0),
        (5, 31.0),
        (6, 31.0),
    ]


def test_a_scan_without_a_parameter_column_keeps_no_band_shots():
    plan = plan_products(
        recipe(True),
        [band_outcome(n, n) for n in range(1, 7)],
        rows(),
        average_before_analysis=False,
        noscan=False,
        parameter_column=None,
        sort_requested=True,
        sort_column=None,
        keep_shots=True,
    )
    assert plan.shots == ()
    assert "summary_band: missing bin or parameter column; not drawn" in plan.notes


def test_a_sorted_waterfall_without_a_band_never_reads_the_bins():
    """Only a band asks a sorted run for its bins (a fractional Bin # refuses)."""
    frame = rows().assign(**{"Bin #": [1, 1.5, 2, 2, 3, 3], "charge": range(6)})
    kwargs = dict(
        average_before_analysis=False,
        noscan=False,
        parameter_column="motor",
        sort_requested=True,
        sort_column="charge",
    )
    outcomes = [band_outcome(n, n) for n in range(1, 7)]
    plan = plan_products(recipe(True), outcomes, frame, **kwargs)
    assert len(plan.summary) == 6 and plan.shots == ()
    with pytest.raises(ValueError, match="integers"):
        plan_products(recipe(True), outcomes, frame, keep_shots=True, **kwargs)


SLIT = compile_recipe(
    AnalysisRecipe.model_validate(
        {
            "device": "Device",
            "input": {"kind": "camera"},
            "measure": {
                "kind": "slit_edges",
                "rows": [10, 49],
                "mm_per_px": 0.1,
                "background_offset_mm": 2.0,
                "background_width_mm": 3.0,
            },
        }
    )
)


def slit_shot(key: int, left: float):
    """One synthetic slit shot through the slit_edges measure: a blurred stripe."""
    from scipy.special import erf

    from geecs_analysis.engine.compiled import analyze_compiled

    x = np.arange(400, dtype=float)
    stripe = 0.5 * (erf((x - left) / 2.0) - erf((x - left - 30) / 2.0))
    image = np.tile(1000.0 - 0.5 * x + 500.0 * stripe, (60, 1))
    return UnitResult(ShotGroup(key, (key,)), (key,), analyze_compiled(image, SLIT))


def test_a_noscan_average_with_a_layout_is_re_measured_for_its_figure_only():
    shots = [slit_shot(n, left) for n, left in ((1, 180.0), (2, 182.0), (3, 184.0))]
    plan = plan_products(
        SLIT, shots, rows(), average_before_analysis=False, noscan=True
    )
    average = plan.singles[0].measurement
    assert average.layout == "slit_edges.bright_gap"
    ids = {o.id for o in average.overlays}
    assert {"high_energy_edge", "low_energy_edge", "jaw_profile"} <= ids
    # The scalars stay the means of the shots', never the averaged frame's.
    left = [s.measurement.scalars["high_energy_edge_mm"] for s in shots]
    assert average.scalars["high_energy_edge_mm"] == pytest.approx(np.mean(left))
    edge = next(o for o in average.overlays if o.id == "high_energy_edge")
    assert edge.x0 == pytest.approx(182.0, abs=0.5)  # the averaged frame's edge
