"""The shot table: records assigned to shots over both run layouts, and the audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from geecs_data_utils.io.scan_stack import LABVIEW_EPOCH_OFFSET
from geecs_data_utils.shot_join import (
    FrameColumns,
    join_frames_to_shots,
    row_windows,
    clock_stamps,
    shot_clock_column,
    to_labview_epoch,
)
from geecs_data_utils.shot_table import (
    ASYNCHRONOUS,
    DeviceRecords,
    frame_for,
    shot_table,
)
from geecs_data_utils.tiled_export import join_frame_columns

T0 = 1_780_000_000.0  # Unix seconds
LV = float(LABVIEW_EPOCH_OFFSET)
START = {
    "layout": "shot-table/1",
    "per_shot_streams": ["cam_stream"],
    "required": ["cam"],
    "shot_clock_column": "witness_stamp",
    "shot_period": 1.0,
}


def _rows(n: int = 8, *, per_shot: int = 1, lead: float = 0.3) -> pd.DataFrame:
    """A witnessed shot table: one count per fire (*per_shot* for a doubled edge)."""
    stamps = T0 + np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "shot_index": np.arange(1, n + 1),
            "witness_epoch": ["e1"] * n,
            "witness_count": 100.0 + per_shot * np.arange(1, n + 1),
            "witness_stamp": stamps,
            "fire_stamp": stamps - lead,
            "complete": [True] * n,
        }
    )


def _cam(
    rows: pd.DataFrame,
    *,
    drop: tuple[int, ...] = (),
    offset: float = 0.05,
    counter_on_drop: bool = False,
    attribute: bool = True,
) -> DeviceRecords:
    """A camera with one frame per row, LabVIEW stamps; *drop* removes rows' frames."""
    stamps, counter, attr, value, number = [], [], [], [], 0
    for k, stamp in enumerate(rows["witness_stamp"]):
        if k in drop:
            number += counter_on_drop
            continue
        number += 1
        stamps.append(stamp + LV + offset)
        counter.append(number)
        attr.append(rows["witness_count"][k])
        value.append(10.0 * k)
    return _device("cam", stamps, counter, attr if attribute else None, value)


def _device(name, stamps, counter=None, attr=None, value=None, **kwargs):
    stamps = np.asarray(stamps, dtype=float)
    columns = {f"{name}-acq_timestamp": stamps}
    if value is not None:
        columns[f"{name}-meancounts"] = np.asarray(value, dtype=float)
    return DeviceRecords(
        stream=f"{name}_stream",
        records=FrameColumns(name, stamps, columns),
        counter=None if counter is None else np.asarray(counter, dtype=float),
        witness_count=None if attr is None else np.asarray(attr, dtype=float),
        **kwargs,
    )


def _flagged(table, flag: str) -> list[int]:
    """The 1-based shots carrying *flag*."""
    return [k + 1 for k, flags in enumerate(table.flags) if flag in flags]


# ------------------------------------------------------------ shot_join growth
def test_a_start_document_may_name_a_non_device_clock() -> None:
    columns = ["witness_stamp", "fire_stamp", "uc_cam-acq_timestamp"]
    assert (
        shot_clock_column({"shot_clock_column": "witness_stamp"}, columns)
        == "witness_stamp"
    )
    assert (
        shot_clock_column({"shot_clock_column": "fire_stamp"}, columns[1:2])
        == "fire_stamp"
    )
    # an unnamed non-device column is never a clock; a device stamp still wins
    assert shot_clock_column({}, columns) == "uc_cam-acq_timestamp"
    assert shot_clock_column({"shot_clock_column": "fire_stamp"}, ["x"]) is None


def test_the_one_epoch_conversion_shifts_only_unix_columns() -> None:
    assert to_labview_epoch("witness_stamp", [1.0])[0] == 1.0 + LV
    assert to_labview_epoch("fire_stamp", [1.0])[0] == 1.0 + LV
    assert to_labview_epoch("uc_cam-acq_timestamp", [1.0])[0] == 1.0
    assert to_labview_epoch(None, [1.0])[0] == 1.0


# ------------------------------------------------------------ assignment
def test_a_clean_run_assigns_frame_k_to_shot_k_unflagged() -> None:
    rows = _rows()
    table = shot_table(START, rows, [_cam(rows)])
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert all(flags == () for flags in table.flags)
    assert frame_for(table, "cam", 3) == ("cam_stream", 2)
    assert frame_for(table, "cam", 0) is None and frame_for(table, "cam", 9) is None
    assert list(table.rows["cam-meancounts"]) == [10.0 * k for k in range(8)]


@pytest.mark.parametrize(
    "counter_on_drop", [False, True], ids=["missed-edge", "lost-record"]
)
def test_a_miss_is_a_gap_and_shifts_nothing(counter_on_drop: bool) -> None:
    """A missed edge or a dropped buffer: a gap in time, later frames stay put."""
    rows = _rows()
    table = shot_table(
        START, rows, [_cam(rows, drop=(2,), counter_on_drop=counter_on_drop)]
    )
    assert table.record_for_shot["cam"] == (0, 1, None, 2, 3, 4, 5, 6)
    assert _flagged(table, "missing:cam") == [3]
    assert np.isnan(table.rows["cam-meancounts"][2])
    assert _flagged(table, "audit-mismatch:cam") == []
    assert _flagged(table, "complete-mismatch") == [3]  # the plan said complete


def test_an_extra_record_is_kept_out_and_its_counter_flags_both_ends() -> None:
    rows = _rows()
    cam = _cam(rows)
    stamps = np.insert(cam.records.stamps, 2, rows["witness_stamp"][1] + LV + 0.4)
    counter = np.arange(1.0, 10.0)
    extra = _device("cam", stamps, counter, np.insert(cam.witness_count, 2, 102.0))
    table = shot_table(START, rows, [extra])
    assert table.record_for_shot["cam"] == (0, 1, 3, 4, 5, 6, 7, 8)
    assert table.extras["cam"] == (2,)
    assert _flagged(table, "audit-mismatch:cam") == [2, 3]


def test_a_doubled_edge_flags_every_acquisition() -> None:
    rows = _rows(per_shot=2)
    cam = _cam(rows)
    table = shot_table(
        START, rows, [DeviceRecords("cam_stream", cam.records, cam.counter)]
    )
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert _flagged(table, "audit-mismatch:cam") == list(range(1, 9))


def test_a_counter_reset_re_anchors_the_audit() -> None:
    rows = _rows()
    cam = _cam(rows)
    counter = np.array([5, 6, 7, 0, 1, 2, 3, 4], dtype=float)
    table = shot_table(START, rows, [DeviceRecords("cam_stream", cam.records, counter)])
    assert _flagged(table, "counter-reset:cam") == [4]
    assert _flagged(table, "audit-mismatch:cam") == []


def test_a_clock_step_inside_the_window_moves_nothing() -> None:
    rows = _rows()
    cam = _cam(rows)
    stamps = cam.records.stamps + np.where(np.arange(8) >= 4, 0.3, 0.0)
    table = shot_table(
        START, rows, [_device("cam", stamps, cam.counter, cam.witness_count)]
    )
    assert table.record_for_shot["cam"] == tuple(range(8))


def test_a_clock_step_is_flagged_where_it_appears() -> None:
    """A jump in residual is *clock-step*; the attribute verifies the rows after it."""
    rows = _rows()
    cam = _cam(rows)
    stamps = cam.records.stamps + np.where(np.arange(8) >= 4, 0.3, 0.0)
    table = shot_table(
        START, rows, [_device("cam", stamps, cam.counter, cam.witness_count)]
    )
    assert _flagged(table, "clock-step:cam") == [5]
    assert [f for row in table.flags for f in row] == ["clock-step:cam"]


def _stepped(
    attribute: bool = True, step: float = 0.8
) -> tuple[pd.DataFrame, DeviceRecords]:
    """100 shots at 1 Hz; the camera's stamps jump *step* s from frame 91 on."""
    rows = _rows(100)
    cam = _cam(rows)
    stamps = cam.records.stamps + np.where(np.arange(100) >= 90, step, 0.0)
    attr = cam.witness_count if attribute else None
    return rows, _device("cam", stamps, cam.counter, attr, np.arange(100.0))


@pytest.mark.parametrize("attribute", [True, False], ids=["attribute", "counter-only"])
def test_a_clock_step_that_moves_records_flags_every_moved_row(attribute) -> None:
    """The step lands frames 91.. on shots 92..: one gap, then nine wrong rows.

    The counters advance once over the gap, as for a missed edge, so only
    the witness attribute (one behind on every moved row) or, without it,
    the displaced residual can say the rows after the step are suspect.
    """
    rows, cam = _stepped(attribute)
    table = shot_table(START, rows, [cam])
    assert table.record_for_shot["cam"][89:] == (89, None) + tuple(range(90, 99))
    assert _flagged(table, "missing:cam") == [91]
    # With the attribute the stretch's edge row before the gap is flagged
    # too; without it the step's own row opens the stretch.
    edge = [90] if attribute else []
    assert _flagged(table, "clock-step:cam") == [*edge, *range(92, 101)]
    assert table.device_flags == {}


@pytest.mark.parametrize("step", [1.0, 0.95, 1.05])
def test_a_whole_period_step_is_flagged_by_the_attribute(step) -> None:
    """The residual does not move; the attribute lags one more on every moved row."""
    rows, cam = _stepped(step=step)
    table = shot_table(START, rows, [cam])
    assert table.record_for_shot["cam"][90:] == (None,) + tuple(range(90, 99))
    assert _flagged(table, "clock-step:cam") == [90, *range(92, 101)]


def test_a_whole_period_step_without_the_attribute_is_not_detected() -> None:
    """The operating limit: −1 s moves records as a missed edge would; no flag says so."""
    rows, cam = _stepped(attribute=False, step=-1.0)
    table = shot_table(START, rows, [cam])
    assert table.record_for_shot["cam"][90:99] == tuple(range(91, 100))
    assert _flagged(table, "clock-step:cam") == []


def test_a_lone_late_record_is_no_clock_step() -> None:
    rows = _rows(20)
    cam = _cam(rows)
    stamps = cam.records.stamps.copy()
    stamps[7] += 0.3
    table = shot_table(
        START, rows, [_device("cam", stamps, cam.counter, cam.witness_count)]
    )
    assert table.record_for_shot["cam"] == tuple(range(20))
    assert all(flags == () for flags in table.flags)


@pytest.mark.parametrize(
    ("lag_rows", "drop", "flagged"),
    [
        ((5, 6), (), []),  # two adjacent poll lags
        ((0, 1), (), []),  # at the run's start
        ((18, 19), (), []),  # at its end
        ((6,), (5,), []),  # a missed frame, then one poll lag
        ((7,), (5, 6), []),  # two missed, then one poll lag
        ((5, 6, 7), (), [5, 6, 7, 8, 9]),  # a sustained run, edges and all
        ((6, 7), (5,), [5, 7, 8, 9]),  # two after a gap: a forward step
    ],
)
def test_sporadic_poll_lag_is_no_clock_step_a_sustained_run_is(
    lag_rows, drop, flagged
) -> None:
    rows = _rows(20)
    cam = _cam(rows, drop=drop)
    attr = cam.witness_count.copy()
    kept = [k for k in range(20) if k not in drop]
    for k in lag_rows:
        attr[kept.index(k)] -= 1
    table = shot_table(
        START,
        rows,
        [
            _device(
                "cam",
                cam.records.stamps,
                cam.counter,
                attr,
                np.arange(float(len(kept))),
            )
        ],
    )
    assert _flagged(table, "clock-step:cam") == flagged


def test_residual_dither_within_the_stamp_budget_is_no_clock_step() -> None:
    rows = _rows(60)
    cam = _cam(rows)
    dither = np.random.default_rng(3).uniform(-0.03, 0.03, 60)
    attr = cam.witness_count - np.isin(np.arange(60), [9, 33]).astype(float)
    table = shot_table(
        START,
        rows,
        [_device("cam", cam.records.stamps + dither, cam.counter, attr)],
    )
    assert all(flags == () for flags in table.flags)


def test_shots_sharing_a_witness_stamp_take_records_in_counter_order() -> None:
    """A +2 update: shots 4 and 5 share one stamp; time cannot order them."""
    rows = _rows()
    rows.loc[4, "witness_stamp"] = rows["witness_stamp"][3]
    cam = _cam(rows)
    stamps = cam.records.stamps.copy()
    stamps[3], stamps[4] = stamps[3] + 0.04, stamps[3] - 0.02  # frame 5 nearer
    table = shot_table(
        START, rows, [_device("cam", stamps, cam.counter, cam.witness_count)]
    )
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert _flagged(table, "witness-stamp-shared") == [4, 5]


def test_a_witness_outage_falls_back_to_fire_intervals_unaudited() -> None:
    rows = _rows()
    rows.loc[3:5, ["witness_count", "witness_stamp"]] = np.nan
    rows["unwitnessed"] = np.arange(8) >= 3
    rows.loc[6:, "unwitnessed"] = False
    cam = _cam(_rows())
    attr = cam.witness_count.copy()
    attr[3:6] = attr[2]  # the camera keeps the last count while the IOC is down
    table = shot_table(
        START, rows, [_device("cam", cam.records.stamps, cam.counter, attr)]
    )
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert _flagged(table, "unwitnessed") == [4, 5, 6]
    assert [f for flags in table.flags for f in flags if f != "unwitnessed"] == []


def test_a_fire_nobody_saw_keeps_the_previous_row_its_edge_and_frame() -> None:
    """Sim-bench scan 4: row 5 fired, the witness did not count, the camera wrote nothing.

    Row 5 repeats row 4's count and stamp.  It has no edge of its own, so it
    is timed by its fire and flagged unwitnessed; row 4 keeps its frame.
    """
    clean = _rows()
    rows = clean.copy()
    rows.loc[4, ["witness_count", "witness_stamp"]] = rows.loc[
        3, ["witness_count", "witness_stamp"]
    ].to_numpy()
    rows.loc[4, "fire_stamp"] = rows["witness_stamp"][3] + 0.07  # after row 4's edge
    rows.loc[4, "complete"] = False
    rows["witness_late"] = False
    cam = _cam(clean, drop=(4,))
    table = shot_table(START, rows, [cam])
    assert table.record_for_shot["cam"] == (0, 1, 2, 3, None, 4, 5, 6)
    assert _flagged(table, "unwitnessed") == [5]
    assert not any("witness-stamp-shared" in f for row in table.flags for f in row)
    assert table.held.get("cam", ()) == () and table.extras["cam"] == ()
    assert [f for row in table.flags for f in row] == ["unwitnessed", "missing:cam"]
    assert list(table.rows["cam-meancounts"][:4]) == [0.0, 10.0, 20.0, 30.0]
    # the old layout never reads the witness columns
    old = {key: v for key, v in START.items() if key != "layout"}
    assert not any("unwitnessed" in row for row in shot_table(old, rows, [cam]).flags)


def test_a_failed_witness_read_does_not_hide_a_repeated_count() -> None:
    """Row 4 counted, row 5's witness read failed (NaN, ""), row 6 repeats row 4."""
    clean = _rows()
    rows = clean.copy()
    rows.loc[4, ["witness_count", "witness_stamp"]] = np.nan
    rows.loc[4, "witness_epoch"] = ""
    rows.loc[5, ["witness_count", "witness_stamp"]] = rows.loc[
        3, ["witness_count", "witness_stamp"]
    ].to_numpy()
    rows.loc[6:, "witness_count"] -= 1
    rows.loc[5, "fire_stamp"] = rows["witness_stamp"][3] + 1.7
    rows.loc[5, "complete"] = False
    cam = _cam(clean, drop=(5,), attribute=False)
    table = shot_table(START, rows, [cam])
    assert table.record_for_shot["cam"][3] == 3  # row 4 keeps its frame
    assert _flagged(table, "unwitnessed") == [5, 6]
    assert not any("witness-stamp-shared" in f for row in table.flags for f in row)
    assert table.held.get("cam", ()) == ()


def test_an_equal_count_across_an_epoch_change_is_a_restart_not_a_repeat() -> None:
    """The witness restarted: row 5's count equals row 4's in a new epoch."""
    rows = _rows()
    rows.loc[4:, "witness_epoch"] = "e2"
    rows.loc[4:, "witness_count"] = rows["witness_count"][3] + np.arange(4.0)
    table = shot_table(START, rows, [_cam(_rows(), attribute=False)])
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert _flagged(table, "unwitnessed") == []


@pytest.mark.parametrize("late", [True, False])
def test_a_dropped_witness_count_times_its_row_by_the_fire(late: bool) -> None:
    """Sim-bench scan 3: the witness missed row 5's edge; the camera took it.

    Flagged ``witness_late`` by the plan or not, the repeated count is no
    edge: row 5 takes its own frame by its fire interval, row 4 keeps its.
    """
    clean = _rows()
    rows = clean.copy()
    rows.loc[4:, "witness_count"] -= 1  # one count lost from row 5 on
    rows.loc[4, "witness_stamp"] = rows["witness_stamp"][3]
    rows["witness_late"] = [k == 4 and late for k in range(8)]
    cam = _cam(clean, attribute=False)
    table = shot_table(START, rows, [cam])
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert _flagged(table, "unwitnessed") == [5]
    assert not any("witness-stamp-shared" in f for row in table.flags for f in row)


def test_unwitnessed_assigns_by_interval_not_nearest() -> None:
    """The fire leads its edge by up to a period: here 0.7 s, nearer the next fire."""
    rows = _rows(lead=0.7).drop(columns=["witness_count", "witness_stamp"])
    start = {**START, "shot_clock_column": "fire_stamp"}
    cam = _cam(_rows(lead=0.7), offset=0.0)
    table = shot_table(start, rows, [cam])
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert _flagged(table, "unwitnessed") == list(range(1, 9))
    late = _device("cam", cam.records.stamps[1:], value=np.arange(7.0))
    assert shot_table(start, rows, [late]).record_for_shot["cam"][0] is None


def test_an_unwitnessed_last_row_keeps_a_record_later_than_a_period() -> None:
    """Gated fires seconds apart, the record 1.6 s after each: the last row keeps its own.

    A delayed trigger puts a device's record more than a period after its
    fire; every row's interval runs to the next fire, so only the last
    row's — which once closed a period after its fire — could lose it.
    """
    n = 5
    fires = T0 + 10.0 * np.arange(n)
    rows = pd.DataFrame(
        {"shot_index": np.arange(1, n + 1), "fire_stamp": fires, "complete": [True] * n}
    )
    start = {**START, "shot_clock_column": "fire_stamp", "required": []}
    scope = _device("scope", fires + LV + 1.6, value=np.arange(float(n)))
    table = shot_table(start, rows, [scope])
    assert table.record_for_shot["scope"] == tuple(range(n))
    assert _flagged(table, "missing:scope") == []


def test_an_unwitnessed_last_row_without_a_record_still_reads_missing() -> None:
    n = 5
    fires = T0 + 10.0 * np.arange(n)
    rows = pd.DataFrame(
        {"shot_index": np.arange(1, n + 1), "fire_stamp": fires, "complete": [True] * n}
    )
    start = {**START, "shot_clock_column": "fire_stamp", "required": []}
    scope = _device("scope", fires[:-1] + LV + 1.6, value=np.arange(n - 1.0))
    table = shot_table(start, rows, [scope])
    assert table.record_for_shot["scope"] == (0, 1, 2, 3, None)
    assert _flagged(table, "missing:scope") == [n]


@pytest.mark.parametrize(("lag", "kept"), [(0.5, True), (1.6, False)])
def test_a_row_before_a_fire_never_sent_still_closes_a_period_after_its_own(
    lag, kept
) -> None:
    """Only the last row is open: a row whose next fire is unrecorded keeps the period."""
    fires = np.array([T0, T0 + 10.0, np.nan])
    rows = pd.DataFrame(
        {"shot_index": [1, 2, 3], "fire_stamp": fires, "complete": [True] * 3}
    )
    start = {**START, "shot_clock_column": "fire_stamp", "required": []}
    scope = _device("scope", fires[:2] + LV + lag, value=np.arange(2.0))
    table = shot_table(start, rows, [scope])
    assert table.record_for_shot["scope"][:2] == (0, 1 if kept else None)


# ------------------------------------------------------- the witness attribute
def test_an_attribute_one_behind_is_the_measured_lag_not_a_mismatch() -> None:
    rows = _rows(60)
    cam = _cam(rows)
    attr = cam.witness_count.copy()
    attr[[7, 23, 41]] -= 1  # ~1.7 % of frames carry the previous count
    table = shot_table(
        START, rows, [_device("cam", cam.records.stamps, cam.counter, attr)]
    )
    assert all(flags == () for flags in table.flags)


def test_a_frozen_attribute_while_the_witness_advances_is_witness_stale() -> None:
    rows = _rows()
    cam = _cam(rows)
    attr = cam.witness_count.copy()
    attr[4:] = attr[4]  # the camera stopped seeing the witness after shot 5
    table = shot_table(
        START, rows, [_device("cam", cam.records.stamps, cam.counter, attr)]
    )
    assert _flagged(table, "witness-stale:cam") == [7, 8]  # shot 6 is a lag of one
    assert _flagged(table, "audit-mismatch:cam") == []


def test_an_attribute_off_by_more_than_one_is_an_audit_mismatch() -> None:
    rows = _rows()
    cam = _cam(rows)
    attr = cam.witness_count + np.where(np.arange(8) == 5, 3.0, 0.0)
    table = shot_table(
        START, rows, [_device("cam", cam.records.stamps, cam.counter, attr)]
    )
    assert _flagged(table, "audit-mismatch:cam") == [6]


def test_a_camera_booted_without_the_witness_has_no_attribute_audit() -> None:
    rows = _rows()
    cam = _cam(rows)
    nan = np.full(8, np.nan)
    table = shot_table(
        START, rows, [_device("cam", cam.records.stamps, cam.counter, nan)]
    )
    assert table.device_flags == {"cam": ("no-attribute-audit",)}
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert all(flags == () for flags in table.flags)


def test_complete_disagreeing_with_the_join_is_flagged_both_ways() -> None:
    rows = _rows()
    rows.loc[1, "complete"] = False  # the plan refired, but a frame did land
    table = shot_table(START, rows, [_cam(rows, drop=(5,))])
    assert _flagged(table, "complete-mismatch") == [2, 6]


# ------------------------------------------------------------ fly mode
def test_soft_tick_pressed_by_stamp_free_running_last_before_and_stale() -> None:
    rows = _rows(6)
    start = {**START, "clock": "soft-tick", "required": ["cam", "gauge"]}
    gauge_stamps = T0 + LV + np.array([-0.5, 1.2, 1.9])  # then nothing
    gauge = _device(
        "gauge",
        gauge_stamps,
        value=[1.0, 2.0, 3.0],
        sync_class=ASYNCHRONOUS,
        stale_after=2.5,
    )
    cam = _cam(
        rows
    )  # its witness attribute is the idle hardware counter's, not the tick's
    cam = _device("cam", cam.records.stamps, cam.counter, np.full(6, 7.0))
    table = shot_table(start, rows, [cam, gauge])
    assert all(
        not f.startswith("audit-mismatch") for flags in table.flags for f in flags
    )
    assert table.record_for_shot["cam"] == tuple(range(6))
    assert table.record_for_shot["gauge"] == (0, 0, 2, 2, 2, 2)
    assert table.ages["gauge"] == pytest.approx([0.5, 1.5, 0.1, 1.1, 2.1, 3.1])
    assert _flagged(table, "stale:gauge") == [6]
    assert list(table.rows["gauge-meancounts"]) == [1.0, 1.0, 3.0, 3.0, 3.0, 3.0]
    assert "gauge" not in table.extras


# ------------------------------------------------------------ the old layouts
def _old_rows(n: int = 5) -> pd.DataFrame:
    stamps = T0 + LV + np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "uc_cam-acq_timestamp": stamps,
            "uc_cam-meancounts": np.arange(n, dtype=float),
            "bin_number": 1,
        }
    )


def test_old_strict_is_positional_in_primary_and_joined_elsewhere() -> None:
    rows = _old_rows()
    stack = DeviceRecords("primary", FrameColumns("uc_cam", np.full(4, np.nan)))
    side = _device(
        "uc_haso", rows["uc_cam-acq_timestamp"][[0, 2, 3]] + 0.05, value=[7.0, 8.0, 9.0]
    )
    start = {"detectors": ["uc_cam"]}
    table = shot_table(start, rows, [stack, side], drain_offsets={"uc_haso": 0.05})
    assert [frame_for(table, "uc_cam", s) for s in (1, 4, 5)] == [
        ("primary", 0),
        ("primary", 3),
        None,
    ]
    assert table.record_for_shot["uc_haso"] == (0, None, 1, 2, None)
    expected = join_frame_columns(
        start, rows, [side.records], drain_offsets={"uc_haso": 0.05}
    )
    pd.testing.assert_frame_equal(table.rows, expected)


def test_old_gated_reproduces_the_s_file_join() -> None:
    rows = _old_rows(6).drop(columns=["uc_cam-meancounts"])
    stamps = rows["uc_cam-acq_timestamp"].to_numpy()
    frames = _device("uc_probe", np.delete(stamps, 3) + 0.02, value=np.arange(5.0))
    start = {"shot_clock_column": "uc_cam-acq_timestamp", "shot_period": 1.0}
    table = shot_table(start, rows, [frames], row_stream="shots")
    join = join_frames_to_shots(
        stamps, frames.records.stamps, windows=row_windows(stamps, 1.0)
    )
    assert (
        table.record_for_shot["uc_probe"]
        == join.frame_for_shot
        == (0, 1, 2, None, 3, 4)
    )
    assert frame_for(table, "uc_probe", 5) == ("uc_probe_stream", 3)
    pd.testing.assert_frame_equal(
        table.rows, join_frame_columns(start, rows, [frames.records])
    )


# ------------------------------------------------------------ review round 1
def test_clock_stamps_reads_frames_and_document_rows_in_one_epoch() -> None:
    frame = pd.DataFrame({"witness_stamp": [1.0], "uc_a-acq_timestamp": [2.0]})
    assert clock_stamps(frame, "witness_stamp")[0] == 1.0 + LV
    assert (
        clock_stamps([{"uc_a-acq_timestamp": 2.0}, {}], "uc_a-acq_timestamp")[0] == 2.0
    )
    assert np.isnan(clock_stamps([{}], "fire_stamp")[0])


@pytest.mark.parametrize(
    "lead, skew", [(0.0005, -0.002), (0.003, -0.005), (0.0005, 0.002)]
)
def test_an_interval_keeps_a_record_stamped_just_before_its_fire(lead, skew) -> None:
    """A small lead and a few ms of skew either way: the record stays with its fire."""
    rows = _rows(6, lead=lead).drop(columns=["witness_count", "witness_stamp"])
    start = {**START, "shot_clock_column": "fire_stamp"}
    stamps = T0 + LV + np.arange(6.0) + skew
    table = shot_table(start, rows, [_device("cam", np.delete(stamps, 2))])
    assert table.record_for_shot["cam"] == (0, 1, None, 2, 3, 4)
    assert table.extras["cam"] == ()


def test_a_free_running_device_is_sampled_at_the_fire_on_loose_rows() -> None:
    rows = _rows()
    rows.loc[3:5, ["witness_count", "witness_stamp"]] = np.nan
    rows["unwitnessed"] = [k in (3, 4, 5) for k in range(8)]
    gauge = _device(
        "gauge",
        T0 + LV + np.arange(8) - 0.2,
        value=np.arange(8.0),
        sync_class=ASYNCHRONOUS,
    )
    table = shot_table(START, rows, [gauge])
    # fire = stamp - 0.3: the sample 0.2 s before the edge is not yet there
    assert table.record_for_shot["gauge"] == (0, 1, 2, 2, 3, 4, 6, 7)
    assert table.ages["gauge"][3] == pytest.approx(
        0.93, abs=1e-6
    )  # (fire + m) − the last sample


def test_soft_tick_pressed_frames_late_in_the_period_stay_on_their_own_tick() -> None:
    """A frame 0.6 P after its tick is that tick's, not the nearest (next) tick's."""
    rows = _rows(5)
    start = {**START, "clock": "soft-tick"}
    cam = _cam(rows, offset=0.6)
    cam = _device("cam", cam.records.stamps, cam.counter, None, np.arange(5.0))
    table = shot_table(start, rows, [cam])
    assert table.record_for_shot["cam"] == (0, 1, 2, 3, 4)
    assert not any(table.flags) and table.extras["cam"] == ()
    # a missed press is a gap on its own row, never a shift
    cam = _cam(rows, offset=0.6, drop=(2,))
    cam = _device("cam", cam.records.stamps, cam.counter, None, np.arange(4.0))
    table = shot_table(start, rows, [cam])
    assert table.record_for_shot["cam"] == (0, 1, None, 2, 3)
    assert _flagged(table, "missing:cam") == [3]


@pytest.mark.parametrize("n", [4, 3])
def test_soft_tick_a_held_ticks_late_frame_never_displaces_the_next_rows_own(n) -> None:
    """Row 2's press lands just before tick 3: row 3 keeps its own, later frame.

    ``n == 3`` is the case the counter audit cannot see (the last row).
    """
    rows = _rows(n)
    rows["complete"] = [k != 1 for k in range(n)]
    start = {**START, "clock": "soft-tick"}
    t = rows["witness_stamp"].to_numpy() + LV
    stamps = [t[0] + 0.05, t[2] - 0.01, t[2] + 0.05] + ([t[3] + 0.05] if n == 4 else [])
    cam = _device("cam", stamps, np.arange(1.0, n + 1), None, np.arange(float(n)))
    table = shot_table(start, rows, [cam])
    assert table.record_for_shot["cam"] == (0, None, 2, 3)[:n]
    assert table.extras["cam"] == (1,)


def test_a_stale_required_free_running_record_does_not_complete_a_row() -> None:
    rows = _rows(6)
    start = {**START, "clock": "soft-tick", "required": ["gauge"]}
    gauge = _device(
        "gauge",
        T0 + LV + np.array([-0.5, 0.5]),
        value=[1.0, 2.0],
        sync_class=ASYNCHRONOUS,
    )
    table = shot_table(start, rows, [gauge])
    assert _flagged(table, "stale:gauge") == [4, 5, 6]
    assert _flagged(table, "complete-mismatch") == [4, 5, 6]


def test_required_matches_ignoring_case_and_flags_an_unknown_name_once() -> None:
    rows = _rows()
    start = {**START, "required": ["UC-Cam", "u_gone"]}
    cam = _cam(rows)
    named = DeviceRecords("uc_cam_stream", FrameColumns("uc_cam", cam.records.stamps))
    table = shot_table(start, rows, [named])
    assert table.device_flags == {"u_gone": ("required-unresolved",)}
    assert all(flags == () for flags in table.flags)


def _stalled(
    drop: tuple[int, ...] = (), counter=None
) -> tuple[pd.DataFrame, DeviceRecords]:
    """Shots 4 and 5 coalesced into one +2 update stamped at shot 5's poll."""
    truth = _rows()
    rows = truth.copy()
    rows.loc[3, "witness_stamp"] = rows["witness_stamp"][4]
    cam = _cam(truth, drop=drop)
    counter = cam.counter if counter is None else np.asarray(counter, dtype=float)
    return rows, _device("cam", cam.records.stamps, counter, cam.witness_count)


def test_a_stalled_group_is_filled_when_its_counters_account_for_every_row() -> None:
    rows, cam = _stalled()
    table = shot_table(START, rows, [cam])
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert _flagged(table, "witness-stamp-shared") == [4, 5]
    assert table.extras["cam"] == ()


@pytest.mark.parametrize(
    "drop, counter",
    [((3,), None), ((), [1, 2, 3, 4, 6, 7, 8, 9])],
    ids=["one-record-short", "counters-skip"],
)
def test_a_stalled_group_that_does_not_add_up_is_left_unresolved(drop, counter) -> None:
    rows, cam = _stalled(drop, counter)
    table = shot_table(START, rows, [cam])
    assert table.record_for_shot["cam"][3:5] == (None, None)
    assert _flagged(table, "witness-stamp-shared-unresolved:cam") == [4, 5]
    assert _flagged(table, "missing:cam") == []
    assert set(table.extras["cam"]) == ({3} if drop else {3, 4})


def test_a_run_filed_one_shot_late_is_attribute_lag_systematic() -> None:
    rows = _rows(30)
    cam = _cam(rows)
    late = _device("cam", cam.records.stamps + 1.0, cam.counter, cam.witness_count)
    assert shot_table(START, rows, [late]).device_flags == {
        "cam": ("attribute-lag-systematic",)
    }
    attr = cam.witness_count - np.isin(np.arange(30), [3, 17]).astype(float)
    ontime = _device("cam", cam.records.stamps, cam.counter, attr)
    assert shot_table(START, rows, [ontime]).device_flags == {}


def test_old_layout_rows_match_the_s_file_join_exactly() -> None:
    """Positional stacks add no columns; rows without a clock get nothing joined."""
    rows = _old_rows(3).drop(columns=["uc_cam-meancounts"])
    stack = DeviceRecords(
        "primary",
        FrameColumns("uc_cam", np.full(3, np.nan), {"uc_cam-frame_recv_x": np.ones(3)}),
    )
    table = shot_table({"detectors": ["uc_cam"]}, rows, [stack])
    pd.testing.assert_frame_equal(table.rows, join_frame_columns({}, rows, []))
    bare = pd.DataFrame({"bin_number": [1, 1, 1]}, index=[5, 6, 7])
    side = _device("uc_haso", T0 + LV + np.arange(3.0), value=[1.0, 2.0, 3.0])
    table = shot_table({}, bare, [side])
    pd.testing.assert_frame_equal(
        table.rows, join_frame_columns({}, bare, [side.records])
    )
    assert frame_for(table, "uc_haso", 1) is None


# ------------------------------------------------------------ review round 2
FIRE_CLOCK = {**START, "shot_clock_column": "fire_stamp"}


@pytest.mark.parametrize("drop", [(), (2,)], ids=["every-row", "a-miss"])
def test_a_phase_locked_loop_keeps_each_record_on_its_own_fire(drop) -> None:
    """Fire k+1 waits for the slowest device: the edge sits 25 ms (< m) before it."""
    rows = _rows(6, lead=0.975).drop(columns=["witness_count", "witness_stamp"])
    stamps = np.delete(T0 + LV + np.arange(6.0), drop)
    table = shot_table(FIRE_CLOCK, rows, [_device("cam", stamps)])
    expected = tuple(range(6)) if not drop else (0, 1, None, 2, 3, 4)
    assert table.record_for_shot["cam"] == expected
    assert table.extras["cam"] == ()


def test_an_overlap_record_after_a_filled_row_goes_to_the_next_row() -> None:
    rows = _rows(6, lead=0.0).drop(columns=["witness_count", "witness_stamp"])
    stamps = T0 + LV + np.arange(6.0) + 0.002
    stamps[3] -= 0.012  # 10 ms before its own fire, inside row 2's overlap
    table = shot_table(FIRE_CLOCK, rows, [_device("cam", stamps)])
    assert table.record_for_shot["cam"] == tuple(range(6))


def test_an_overlap_record_after_a_missed_row_with_no_evidence_is_ambiguous() -> None:
    """A witness outage that opens on a miss: whose is the record before fire 5?

    Nothing in the outage tells a late record from the next row's early one,
    so every overlap after the miss stays ambiguous (the rows' baselines would decide).
    """
    rows = _rows(8, lead=0.975)
    rows.loc[3:, ["witness_count", "witness_stamp"]] = np.nan
    rows["unwitnessed"] = np.arange(8) >= 3
    stamps = np.delete(T0 + LV + np.arange(8.0), 3)
    table = shot_table(START, rows, [_device("cam", stamps)])
    assert table.record_for_shot["cam"] == (0, 1, 2) + (None,) * 5
    assert _flagged(table, "interval-ambiguous:cam") == [5, 6, 7, 8]
    assert _flagged(table, "missing:cam") == [4]
    assert table.extras["cam"] == (3, 4, 5, 6)


@pytest.mark.parametrize("step", [1.0, 0.95, 1.05])
def test_an_early_whole_period_step_cannot_become_the_reference(step) -> None:
    """Shifted records outnumbering the true ones still read as moved."""
    rows = _rows(100)
    cam = _cam(rows)
    stamps = cam.records.stamps + np.where(np.arange(100) >= 10, step, 0.0)
    table = shot_table(
        START, rows, [_device("cam", stamps, cam.counter, cam.witness_count)]
    )
    wrong = [
        k
        for k, i in enumerate(table.record_for_shot["cam"])
        if i is not None and i != k
    ]
    assert len(wrong) == 89
    assert all("clock-step:cam" in table.flags[k] for k in wrong)


@pytest.mark.parametrize("step", [1.0, 0.95, 1.05])
def test_a_startup_poll_lag_does_not_hide_a_later_clock_step(step) -> None:
    """The reference is the contract lag, not the run's first agreeing rows."""
    rows = _rows(100)
    cam = _cam(rows)
    attribute = cam.witness_count.copy()
    attribute[2] -= 1
    stamps = cam.records.stamps + np.where(np.arange(100) >= 5, step, 0.0)
    table = shot_table(START, rows, [_device("cam", stamps, cam.counter, attribute)])
    wrong = [
        k
        for k, i in enumerate(table.record_for_shot["cam"])
        if i is not None and i != k
    ]
    assert len(wrong) == 94
    assert all("clock-step:cam" in table.flags[k] for k in wrong)
    assert "clock-step:cam" not in table.flags[2]  # the poll lag itself


def test_a_run_filed_one_shot_late_from_its_start_flags_every_moved_row() -> None:
    rows = _rows(30)
    cam = _cam(rows)
    late = _device("cam", cam.records.stamps + 1.0, cam.counter, cam.witness_count)
    table = shot_table(START, rows, [late])
    wrong = [
        k
        for k, i in enumerate(table.record_for_shot["cam"])
        if i is not None and i != k
    ]
    assert wrong and all("clock-step:cam" in table.flags[k] for k in wrong)


@pytest.mark.parametrize("step", [-1.0, -0.8, 1.0])
def test_a_poll_lag_inside_a_moved_stretch_does_not_verify_its_row(step) -> None:
    """A record moved early that also poll-lags reads as equal; its stretch decides."""
    rows = _rows(100)
    cam = _cam(rows)
    attribute = cam.witness_count.copy()
    attribute[[30, 60]] -= 1
    stamps = cam.records.stamps + np.where(np.arange(100) >= 10, step, 0.0)
    table = shot_table(START, rows, [_device("cam", stamps, cam.counter, attribute)])
    wrong = [
        k
        for k, i in enumerate(table.record_for_shot["cam"])
        if i is not None and i != k
    ]
    assert wrong and all("clock-step:cam" in table.flags[k] for k in wrong)


def test_a_poll_lag_on_a_backward_stretchs_last_row_is_flagged_with_it() -> None:
    """The stretch's edge row, which its window reads as on the contract, is flagged."""
    rows = _rows(100)
    cam = _cam(rows)
    attribute = cam.witness_count.copy()
    attribute[47] -= 1
    moved = (np.arange(100) >= 40) & (np.arange(100) <= 47)
    stamps = cam.records.stamps + np.where(moved, -1.0, 0.0)
    table = shot_table(START, rows, [_device("cam", stamps, cam.counter, attribute)])
    wrong = [
        k
        for k, i in enumerate(table.record_for_shot["cam"])
        if i is not None and i != k
    ]
    assert wrong and all("clock-step:cam" in table.flags[k] for k in wrong)


def test_frequent_poll_lag_qualifies_the_run_instead_of_flagging_rows() -> None:
    """A slow witness poll lags often; the attribute then audits no row."""
    rows = _rows(100)
    cam = _cam(rows)
    attribute = cam.witness_count.copy()
    attribute[np.random.default_rng(5).random(100) < 0.5] -= 1
    table = shot_table(
        START, rows, [_device("cam", cam.records.stamps, cam.counter, attribute)]
    )
    assert "attribute-lag-noisy" in table.device_flags["cam"]
    assert _flagged(table, "clock-step:cam") == []


def test_a_frozen_witness_attribute_is_no_poll_noise() -> None:
    """A stalled attribute climbs past one behind; a later step is still flagged."""
    rows = _rows(200)
    cam = _cam(rows)
    attribute = cam.witness_count.copy()
    attribute[20:45] = attribute[19]  # frozen for 25 rows while the count runs
    attribute[180:] -= 1  # every record from 180 one shot late
    table = shot_table(
        START, rows, [_device("cam", cam.records.stamps, cam.counter, attribute)]
    )
    assert "attribute-lag-noisy" not in table.device_flags.get("cam", ())
    assert all("clock-step:cam" in table.flags[k] for k in range(181, 200))


# ------------------------------ rows that name the record that answered the fire
# Two real unwitnessed strict runs, every row complete in the plan, whose
# stamps the fire interval misfiles; times relative to the first fire (s).
#: A camera triggered at 1 Hz: each frame is stamped 25-60 ms before the
#: *next* fire, so it sits in two intervals' overlap.
PHASE_LOCKED = {
    "fires": [0.0, 0.447, 1.404, 2.368, 3.37, 4.376, 5.372, 6.396, 7.38, 8.377],
    "records": [0.346, 1.346, 2.344, 3.344, 4.344, 5.343, 6.343, 7.342, 8.342, 9.341],
}
#: A scan-mode exposure sweep: stamps 0.10-0.26 s before their fire (two
#: just after it), one stamp 1 ms behind the record before it.
_EARLY = np.array([-0.04, -0.035, 0.127, 0.095, 0.247, 0.103, 0.257, 0.101])
_BEFORE = 0.3 * np.arange(8) - _EARLY
_BEFORE[2] = _BEFORE[1] - 0.001
STAMPED_EARLY = {"fires": list(0.3 * np.arange(8)), "records": list(_BEFORE)}
#: What the fire interval makes of each (the rule a run without the column keeps).
BY_INTERVAL = {
    "phase-locked": (0, 1, None, 2, 3, None, 5, 7, 8, 9),
    "stamped-early": (0, 2, 3, 4, 5, 6, 7, None),
}
RUNS = {"phase-locked": PHASE_LOCKED, "stamped-early": STAMPED_EARLY}


def _answered_run(
    run, *, missed: tuple[int, ...] = (), name: str = "cam"
) -> tuple[pd.DataFrame, np.ndarray]:
    """An unwitnessed strict run as the plan writes it, and the device's stamps.

    Each row carries the stamp *name* answered its fire with
    (``<name>-answered``) and the one it held before (``-baseline``); a
    *missed* row answered nothing (``NaN``) and has no record.
    """
    n = len(run["fires"])
    own = T0 + LV + np.asarray(run["records"], dtype=float)
    answered = np.where(np.isin(np.arange(n), missed), np.nan, own)
    last, baseline = np.nan, []
    for k in range(n):
        baseline.append(last)
        last = last if k in missed else own[k]
    rows = pd.DataFrame(
        {
            "shot_index": np.arange(1, n + 1),
            "fire_stamp": T0 + np.asarray(run["fires"], dtype=float),
            "unwitnessed": [True] * n,
            "complete": [k not in missed for k in range(n)],
            "missing": [name if k in missed else "" for k in range(n)],
            f"{name}-baseline": baseline,
            f"{name}-answered": answered,
        }
    )
    return rows, own[np.isfinite(answered)]


@pytest.mark.parametrize("shape", list(RUNS))
def test_a_row_naming_its_record_gets_exactly_that_record(shape) -> None:
    rows, stamps = _answered_run(RUNS[shape])
    value = 10.0 * np.arange(len(stamps))
    table = shot_table(FIRE_CLOCK, rows, [_device("cam", stamps, value=value)])
    assert table.record_for_shot["cam"] == tuple(range(len(rows)))
    assert table.extras["cam"] == ()
    assert list(table.rows["cam-meancounts"]) == list(value)
    assert all(flags == ("unwitnessed",) for flags in table.flags)
    assert "cam" not in table.device_flags


@pytest.mark.parametrize("shape", list(RUNS))
def test_a_run_without_the_column_keeps_the_fire_interval(shape) -> None:
    """The gate: a run recorded before the column is joined as it always was."""
    rows, stamps = _answered_run(RUNS[shape])
    table = shot_table(
        FIRE_CLOCK, rows.drop(columns="cam-answered"), [_device("cam", stamps)]
    )
    assert table.record_for_shot["cam"] == BY_INTERVAL[shape]


@pytest.mark.parametrize("shape", list(RUNS))
def test_a_row_that_answered_nothing_gets_no_record_and_later_rows_keep_theirs(
    shape,
) -> None:
    rows, stamps = _answered_run(RUNS[shape], missed=(3,))
    table = shot_table(FIRE_CLOCK, rows, [_device("cam", stamps)])
    expected = (0, 1, 2, None, *range(3, len(rows) - 1))
    assert table.record_for_shot["cam"] == expected
    assert _flagged(table, "missing:cam") == [4]
    assert _flagged(table, "complete-mismatch") == []


def test_a_device_that_is_not_required_keeps_the_fire_interval() -> None:
    """The plan names no record for it: the same stamps, filed by the clock."""
    rows, stamps = _answered_run(STAMPED_EARLY)
    start = {**FIRE_CLOCK, "per_shot_streams": ["cam_stream", "mon_stream"]}
    table = shot_table(start, rows, [_device("cam", stamps), _device("mon", stamps)])
    assert table.record_for_shot["cam"] == tuple(range(8))
    assert table.record_for_shot["mon"] == BY_INTERVAL["stamped-early"]


def test_the_named_stamp_is_matched_uncorrected_whatever_the_drain_offset() -> None:
    """The row and the record hold one number; the offset only times records."""
    rows, stamps = _answered_run(PHASE_LOCKED)
    table = shot_table(
        FIRE_CLOCK, rows, [_device("cam", stamps)], drain_offsets={"cam": 0.2}
    )
    assert table.record_for_shot["cam"] == tuple(range(10))


def test_a_named_record_the_stream_lost_is_a_miss_the_row_says_so() -> None:
    rows, stamps = _answered_run(STAMPED_EARLY)
    table = shot_table(FIRE_CLOCK, rows, [_device("cam", np.delete(stamps, 4))])
    assert table.record_for_shot["cam"] == (0, 1, 2, 3, None, 4, 5, 6)
    assert _flagged(table, "missing:cam") == [5]
    assert _flagged(table, "complete-mismatch") == [5]


def test_of_two_records_in_one_wait_the_row_keeps_the_one_it_names() -> None:
    """The plan read the later stamp: the earlier record stays an extra."""
    rows, stamps = _answered_run(PHASE_LOCKED)
    doubled = np.insert(stamps, 4, stamps[4] - 0.02)
    table = shot_table(FIRE_CLOCK, rows, [_device("cam", doubled)])
    assert table.record_for_shot["cam"] == (0, 1, 2, 3, 5, 6, 7, 8, 9, 10)
    assert table.extras["cam"] == (4,)


def test_a_witnessed_row_keeps_the_witness_whatever_the_row_names() -> None:
    """The name is read only where no witness times the row."""
    rows = _rows(6)
    cam = _cam(rows)
    stamps = cam.records.stamps
    named = rows.assign(**{"cam-answered": np.roll(stamps, 1)})  # every name wrong
    table = shot_table(START, named, [cam])
    assert table.record_for_shot == shot_table(START, rows, [cam]).record_for_shot
    assert table.record_for_shot["cam"] == tuple(range(6))
    assert table.flags == shot_table(START, rows, [cam]).flags


def test_a_witness_late_row_of_a_witnessed_run_is_filed_by_its_name() -> None:
    """Per row: the row the witness did not time takes the record it names."""
    rows = _rows(6)
    rows["witness_late"] = np.arange(6) == 3
    stamps = rows["witness_stamp"].to_numpy() + LV + 0.05
    stamps[3] -= 0.6  # stamped before its own fire: no fire interval holds it
    cam = _device("cam", stamps)
    assert shot_table(START, rows, [cam]).record_for_shot["cam"][3] is None
    named = rows.assign(**{"cam-answered": stamps})
    assert shot_table(START, named, [cam]).record_for_shot["cam"] == tuple(range(6))


def test_a_stamp_the_stream_repeats_goes_to_each_row_naming_it_in_order() -> None:
    """A, B, A again: the second row naming A takes the later record."""
    rows, stamps = _answered_run(PHASE_LOCKED)
    stamps = stamps[:4].copy()
    stamps[2] = stamps[0]
    rows = rows.iloc[:4].assign(**{"cam-answered": stamps})
    value = [10.0, 11.0, 12.0, 13.0]
    table = shot_table(FIRE_CLOCK, rows, [_device("cam", stamps, value=value)])
    assert table.record_for_shot["cam"] == (0, 1, 2, 3)
    assert list(table.rows["cam-meancounts"]) == value


def _late_record(witnessed: bool) -> tuple[dict, pd.DataFrame, DeviceRecords]:
    """Shot 2's record lands after its timeout, just after the refire's baseline read.

    Edges at 0, 1, 5, 6, 7 s, one record 50 ms after each.  The plan saw
    row 2 miss, then the late record answer the refire (row 3), and each
    later row answered by the record of the fire before it.
    """
    edges = np.array([0.0, 1.0, 5.0, 6.0, 7.0])
    stamps = T0 + LV + edges + 0.05
    rows = pd.DataFrame(
        {
            "shot_index": np.arange(1, 6),
            "attempt": [1, 1, 2, 1, 1],
            "fire_stamp": T0 + edges - 0.3,
            "unwitnessed": [not witnessed] * 5,
            "complete": [True, False, True, True, True],
            "missing": ["", "cam", "", "", ""],
            "cam-answered": [stamps[0], np.nan, stamps[1], stamps[2], stamps[3]],
        }
    )
    if witnessed:
        rows["witness_epoch"] = "e1"
        rows["witness_count"] = 100.0 + np.arange(1, 6)
        rows["witness_stamp"] = T0 + edges
    return (START if witnessed else FIRE_CLOCK), rows, _device("cam", stamps)


def test_a_late_record_answering_the_refire_is_filed_as_named_and_flagged() -> None:
    """Unwitnessed: nothing contradicts the plan, so the refire's row says where a shift may start."""
    start, rows, cam = _late_record(witnessed=False)
    table = shot_table(start, rows, [cam])
    assert table.record_for_shot["cam"] == (0, None, 1, 2, 3)
    assert table.extras["cam"] == (4,)
    assert _flagged(table, "answer-after-miss:cam") == [3]
    assert _flagged(table, "missing:cam") == [2]
    assert _flagged(table, "complete-mismatch") == []


def test_the_witness_files_the_same_late_record_on_its_true_row() -> None:
    start, rows, cam = _late_record(witnessed=True)
    table = shot_table(start, rows, [cam])
    assert table.record_for_shot["cam"] == (0, 1, 2, 3, 4)
    assert _flagged(table, "complete-mismatch") == [2]
    assert _flagged(table, "answer-after-miss:cam") == []


def test_an_answer_after_a_miss_is_matched_by_name_ignoring_case_and_separators() -> (
    None
):
    start, rows, cam = _late_record(witnessed=False)
    rows.loc[1, "missing"] = "other_cam,CAM"
    assert _flagged(shot_table(start, rows, [cam]), "answer-after-miss:cam") == [3]
    rows.loc[1, "missing"] = "other_cam"
    assert _flagged(shot_table(start, rows, [cam]), "answer-after-miss:cam") == []


def test_a_first_attempt_after_an_exhausted_shots_miss_is_flagged_too() -> None:
    """The late record can answer the next shot's first attempt: no refire is needed."""
    start, rows, cam = _late_record(witnessed=False)
    rows["attempt"] = [1, 1, 1, 1, 1]
    assert _flagged(shot_table(start, rows, [cam]), "answer-after-miss:cam") == [3]


def _stalled_with_a_late_row_naming_the_groups_record():
    """A stamp-shared witnessed group (shots 4, 5); shot 6 is witness-late and names shot 5's record."""
    rows, cam = _stalled()
    rows["witness_late"] = np.arange(len(rows)) == 5
    answered = np.array(cam.records.stamps, dtype=float)
    answered[5] = answered[4]
    return rows, rows.assign(**{"cam-answered": answered}), cam


def test_a_stamp_shared_witnessed_group_keeps_its_records_from_a_row_naming_one() -> (
    None
):
    """The witness wins a contested record in a shared group as on any witnessed row."""
    plain, named, cam = _stalled_with_a_late_row_naming_the_groups_record()
    table = shot_table(START, named, [cam])
    assert table.record_for_shot["cam"] == (0, 1, 2, 3, 4, None, 6, 7)
    assert table.extras["cam"] == (5,)
    assert _flagged(table, "missing:cam") == [6]
    assert _flagged(table, "witness-stamp-shared-unresolved:cam") == []
    # The group resolves exactly as it does in a run without the column.
    assert shot_table(START, plain, [cam]).record_for_shot["cam"][:5] == (0, 1, 2, 3, 4)


def test_an_unresolved_shared_groups_held_records_are_not_given_to_a_naming_row() -> (
    None
):
    """A group one record short is left unresolved; what it holds back stays held."""
    rows, cam = _stalled(drop=(3,))
    rows["witness_late"] = np.arange(len(rows)) == 5
    answered = np.full(len(rows), np.nan)
    answered[5] = cam.records.stamps[3]  # shot 5's record, held by the group
    table = shot_table(START, rows.assign(**{"cam-answered": answered}), [cam])
    assert table.record_for_shot["cam"][3:6] == (None, None, None)
    assert table.held["cam"] == (3,)


def test_an_old_layout_run_never_reads_the_column() -> None:
    rows, stamps = _answered_run(PHASE_LOCKED)
    old = {"shot_clock_column": "fire_stamp", "shot_period": 1.0}
    cam = _device("cam", stamps)
    with_column = shot_table(old, rows, [cam], row_stream="primary")
    without = shot_table(
        old, rows.drop(columns="cam-answered"), [cam], row_stream="primary"
    )
    assert with_column.record_for_shot == without.record_for_shot
