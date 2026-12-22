"""The shared progress reduction every queue client renders (no zmq, no threads)."""

from __future__ import annotations

import math

import pytest

from geecs_bluesky.log_markers import AUTO_PAUSE_LOG_PREFIX
from geecs_bluesky.qs_client import FAILED_MOVE_LOG_PREFIX
from geecs_bluesky.qs_client.progress import ProgressStream, RunProgress


def test_row_streams_are_the_sfile_writers() -> None:
    from geecs_bluesky.callbacks import ROW_STREAMS as ENGINE_ROWS
    from geecs_bluesky.qs_client.progress import ROW_STREAMS

    assert tuple(ROW_STREAMS) == tuple(ENGINE_ROWS)


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _strict_run(stream: ProgressStream) -> None:
    """A strict run: rows on ``primary``, a device stream's pages beside them."""
    stream.on_document(
        "start",
        {
            "uid": "run-s",
            "scan_number": 7,
            "plan_name": "sweep",
            "num_points": 3,
            "shots_per_step": 4,
            "scan_folder": "/data/Scan007",
            "scan_tag": {"year": 2026, "month": 10, "day": 13},
        },
    )
    stream.on_document("descriptor", {"uid": "p", "name": "primary"})
    stream.on_document("descriptor", {"uid": "c", "name": "uc_cam_stream"})
    stream.on_document("descriptor", {"uid": "b", "name": "baseline"})
    for seq in range(1, 10):
        stream.on_document("event", {"descriptor": "p", "seq_num": seq})
        stream.on_document("event_page", {"descriptor": "c", "seq_num": [seq + 20]})
    stream.on_document("event", {"descriptor": "b", "seq_num": 99})


def test_a_strict_run_counts_its_primary_rows() -> None:
    stream = ProgressStream(clock=lambda: 3.0)
    _strict_run(stream)
    snap = stream.snapshot()
    assert snap.shots_done == 9  # a device stream's seq (29) never wins
    assert snap.planned_total == 12
    assert snap.day == "2026-10-13" and snap.scan_folder == "/data/Scan007"
    assert snap.run_uid == "run-s" and snap.state == "running"
    stream.on_document("stop", {"run_start": "run-s", "exit_status": "success"})
    assert stream.snapshot().state == "done"


def test_a_failed_move_pauses_until_the_next_row() -> None:
    clock = _Clock()
    stream = ProgressStream(clock=clock)
    _strict_run(stream)
    stream.on_console_line(
        f"{FAILED_MOVE_LOG_PREFIX}: U_Hexapod did not reach 1.0", FAILED_MOVE_LOG_PREFIX
    )
    snap = stream.snapshot()
    assert (
        snap.state == "paused" and snap.paused_reason == "U_Hexapod did not reach 1.0"
    )
    clock.t += 10
    stream.on_document("event", {"descriptor": "p", "seq_num": 10})
    snap = stream.snapshot()
    assert snap.state == "running" and snap.paused_reason is None


@pytest.mark.parametrize(
    "reason",
    [
        "2 shots in a row exhausted their refires (no record from SCOPE-A)",
        "shot gate 10.0.0.1:5002: no permission to fire for 60 s — not safe",
        "required device(s) CAM-A report down — check them, then resume",
    ],
)
@pytest.mark.parametrize("after_pause", [False, True, None])
def test_a_self_pause_of_any_cause_holds_until_a_row_after_the_grace(
    reason, after_pause
) -> None:
    clock = _Clock()
    stream = ProgressStream(clock=clock)
    _strict_run(stream)
    line = f"ERROR:geecs_bluesky.plans.on_demand:{AUTO_PAUSE_LOG_PREFIX}: {reason}"
    stream.on_console_line(line, FAILED_MOVE_LOG_PREFIX)
    snap = stream.snapshot()
    assert snap.state == "paused" and snap.paused_reason == reason
    # The row written just before the pause, trailing its line — whatever its
    # after_pause says (a first-fire-after-resume row says true; a fly row has none).
    data = {} if after_pause is None else {"after_pause": after_pause}
    clock.t += 0.2
    stream.on_document("event", {"descriptor": "p", "seq_num": 10, "data": data})
    assert stream.snapshot().state == "paused"
    # The operator resumes; the next row — even one before any fire set
    # after_pause (a pause before the run's first fire) — clears it.
    clock.t += 10
    stream.on_document("event", {"descriptor": "p", "seq_num": 11, "data": data})
    snap = stream.snapshot()
    assert snap.state == "running" and snap.paused_reason is None


def test_a_second_pause_after_a_resume_pauses_again() -> None:
    clock = _Clock()
    stream = ProgressStream(clock=clock)
    _strict_run(stream)
    line = f"{AUTO_PAUSE_LOG_PREFIX}: the fire was not seen"
    stream.on_console_line(line, FAILED_MOVE_LOG_PREFIX)
    clock.t += 10
    stream.on_console_line(line, FAILED_MOVE_LOG_PREFIX)  # resumed; failed again
    clock.t += 0.1
    stream.on_document(
        "event", {"descriptor": "p", "seq_num": 10, "data": {"after_pause": True}}
    )
    assert stream.snapshot().state == "paused"
    assert stream.snapshot().pauses == 2


def test_an_ordinary_console_line_pauses_nothing() -> None:
    stream = ProgressStream()
    _strict_run(stream)
    stream.on_console_line("INFO: shot 3 of 10", FAILED_MOVE_LOG_PREFIX)
    assert stream.snapshot().state == "running"


def test_a_stop_for_another_run_is_ignored() -> None:
    stream = ProgressStream()
    _strict_run(stream)
    stream.on_document("stop", {"run_start": "other", "exit_status": "fail"})
    assert stream.snapshot().exit_status is None


def test_a_malformed_document_is_skipped() -> None:
    stream = ProgressStream()
    stream.on_document("start", {"uid": "r", "num_points": "eleven"})
    stream.on_document("event", {"descriptor": None, "seq_num": object()})
    assert stream.snapshot().planned_total is None


def test_the_snapshot_is_a_copy() -> None:
    stream = ProgressStream()
    snap = stream.snapshot()
    snap.shots_done = 5
    assert stream.snapshot().shots_done == 0
    assert isinstance(snap, RunProgress)


def _rows(stream: ProgressStream, rows: list[dict]) -> None:
    stream.on_document("start", {"uid": "r", "plan_name": "count", "num_points": 9})
    stream.on_document("descriptor", {"uid": "p", "name": "primary"})
    for seq, data in enumerate(rows, start=1):
        stream.on_document("event", {"descriptor": "p", "seq_num": seq, "data": data})


def _row(fire: float, device: str = "", delay: float = math.nan, **extra) -> dict:
    return {
        "fire_stamp": fire,
        "bin_number": extra.pop("bin_number", 1),
        "slowest_device": device,
        "slowest_s": delay,
        **extra,
    }


def test_the_last_device_to_deliver_and_the_rate() -> None:
    """Timings as a strict run makes them: each delay, then the worker's 0.3 s, then the next fire."""
    stream = ProgressStream(clock=lambda: 3.0)
    _rows(
        stream,
        [
            _row(100.0, "CAM-Wedge", 2.5),
            _row(102.8, "CAM-Wedge", 2.5),  # 2.5 + 0.3 after the previous fire
            _row(105.6, "CAM-Ghost", 0.6),
        ],
    )
    mid = stream.snapshot()
    assert abs(mid.current_rate_hz - 1 / 2.8) < 1e-9
    assert abs(mid.worker_s - 0.3) < 1e-9  # the period less row 2's 2.5 s wait
    # the latest row's last device to deliver, whatever its delay
    assert (mid.waiting_on, mid.waiting_s) == ("CAM-Ghost", 0.6)
    # an event page (columns of lists) of the fourth row
    stream.on_document(
        "event_page",
        {
            "descriptor": "p",
            "seq_num": [4],
            "data": {
                "fire_stamp": [106.5],
                "bin_number": [1],
                "slowest_device": ["CAM-Wedge"],
                "slowest_s": [0.5],
            },
        },
    )
    snap = stream.snapshot()
    assert abs(snap.current_rate_hz - 1 / 0.9) < 1e-9
    assert abs(snap.worker_s - 0.3) < 1e-9
    assert (snap.waiting_on, snap.waiting_s) == ("CAM-Wedge", 0.5)
    assert [(d.device, d.held) for d in snap.slowest] == [
        ("CAM-Wedge", 3),
        ("CAM-Ghost", 1),
    ]
    # a new run starts clean
    stream.on_document("start", {"uid": "r2"})
    fresh = stream.snapshot()
    assert fresh.current_rate_hz is None and fresh.slowest == []


def test_no_period_spans_a_step_a_pause_or_an_interrupted_row() -> None:
    """Periods within a bin only, the gate hold included; a pause or an interrupted row breaks them."""
    stream = ProgressStream(clock=lambda: 3.0)
    _rows(
        stream,
        [
            _row(100.0),
            _row(101.5, gate_hold_s=0.5),  # 1.5 s fire to fire, the gate's 0.5 included
            _row(110.0, bin_number=2),  # a step move: no period
            _row(111.0, bin_number=2, after_pause=True),  # across a pause
            _row(112.0, "CAM-Wedge", 5.0, bin_number=2, interrupted=True),
            _row(113.0, bin_number=2),  # after an interrupted row
        ],
    )
    snap = stream.snapshot()
    assert snap.current_rate_hz == pytest.approx(
        1 / 1.5
    )  # still the first bin's period
    assert snap.worker_s == pytest.approx(1.0)  # the hold is not the worker's time
    assert snap.gate_hold_s == 0.5  # shown beside it, so the gap is accounted for
    assert snap.slowest == []  # the interrupted row's arrivals say nothing
    stream.on_document(
        "event",
        {"descriptor": "p", "seq_num": 7, "data": _row(114.25, bin_number=2)},
    )
    assert stream.snapshot().current_rate_hz == 0.8


def test_no_period_spans_a_lost_row() -> None:
    """The feed is best-effort: a row missing from it (a pause marker among them) breaks the period."""
    stream = ProgressStream(clock=lambda: 3.0)
    stream.on_document("start", {"uid": "r", "plan_name": "count", "num_points": 9})
    stream.on_document("descriptor", {"uid": "p", "name": "primary"})

    def event(seq: int, data: dict) -> None:
        stream.on_document("event", {"descriptor": "p", "seq_num": seq, "data": data})

    event(1, _row(100.0, "CAM-Wedge", 0.8))
    event(3, _row(102.0, "CAM-Wedge", 0.8))  # row 2 lost: 1 Hz, not 0.5
    assert stream.snapshot().current_rate_hz is None
    event(4, _row(103.0, "CAM-Wedge", 0.8))
    snap = stream.snapshot()
    assert snap.current_rate_hz == 1.0 and abs(snap.worker_s - 0.2) < 1e-9
    # row 5 carried after_pause and was lost: row 6 must not bridge the pause
    event(6, _row(160.0, "CAM-Wedge", 0.8))
    assert stream.snapshot().current_rate_hz == 1.0


def test_a_run_without_timing_columns_has_no_rates() -> None:
    stream = ProgressStream(clock=lambda: 3.0)
    _strict_run(stream)
    snap = stream.snapshot()
    assert snap.current_rate_hz is None
    assert snap.waiting_on is None and snap.slowest == []


def _two_axis_sweep(stream: ProgressStream) -> None:
    """A shuffled two-motor sweep: bins 3, 1, 2, two shots each."""
    stream.on_document(
        "start",
        {
            "uid": "run-p",
            "plan_name": "sweep",
            "motors": ["jet_x", "jet_y"],
            "num_points": 3,
            "shots_per_step": 2,
            "geecs_scalar_headers": {
                "jet_x": "U_ESP_JetXYZ Position.Axis 1",
                "jet_y-position": "U_ESP_JetXYZ Position.Axis 2",
            },
        },
    )
    stream.on_document(
        "descriptor",
        {
            "uid": "p",
            "name": "primary",
            "data_keys": {
                "jet_x": {},
                "jet_x-setpoint": {},
                "jet_y-setpoint": {},
                "jet_y-position": {},
                "bin_number": {},
            },
            # jet_x hinted; jet_y found by the key it owns that is a column
            "hints": {"jet_x": {"fields": ["jet_x"]}},
            "object_keys": {"jet_y": ["jet_y-position"]},
        },
    )


def test_a_sweep_reports_where_it_is() -> None:
    stream = ProgressStream()
    _two_axis_sweep(stream)
    snap = stream.snapshot()
    assert snap.num_points == 3 and snap.step is None
    assert [(p.label, p.value) for p in snap.positions] == [
        ("U_ESP_JetXYZ Position.Axis 1", None),
        ("U_ESP_JetXYZ Position.Axis 2", None),
    ]
    seq = 0
    for bin_number, x, y in ((3, 1.5, -2.0), (1, 0.5, 0.0), (2, 1.0, -1.0)):
        for _ in range(2):
            seq += 1
            stream.on_document(
                "event",
                {
                    "descriptor": "p",
                    "seq_num": seq,
                    "data": {
                        "jet_x": x,
                        "jet_x-setpoint": 99.0,
                        "jet_y-position": y,
                        "bin_number": bin_number,
                    },
                },
            )
        if bin_number == 1:
            snap = stream.snapshot()
            # the second visit, in bin 1 of the authored order
            assert (snap.step, snap.bin_number) == (2, 1)
            assert [p.value for p in snap.positions] == [0.5, 0.0]
    snap = stream.snapshot()
    assert (snap.step, snap.bin_number) == (3, 2)
    assert [p.value for p in snap.positions] == [1.0, -1.0]


def test_an_event_page_moves_the_position_to_its_last_row() -> None:
    stream = ProgressStream()
    _two_axis_sweep(stream)
    stream.on_document(
        "event_page",
        {
            "descriptor": "p",
            "seq_num": [1, 2, 3],
            "data": {
                "jet_x": [1.5, 1.5, 0.5],
                "jet_y-position": [-2.0, -2.0, float("nan")],
                "bin_number": [3, 3, 1],
            },
        },
    )
    snap = stream.snapshot()
    assert (snap.step, snap.bin_number) == (2, 1)
    assert snap.positions[0].value == 0.5 and snap.positions[1].value is None


def test_a_new_run_resets_the_position() -> None:
    stream = ProgressStream()
    _two_axis_sweep(stream)
    stream.on_document(
        "event",
        {"descriptor": "p", "seq_num": 1, "data": {"jet_x": 1.0, "bin_number": 1}},
    )
    stream.on_document("start", {"uid": "run-c", "plan_name": "count"})
    snap = stream.snapshot()
    assert snap.positions == [] and snap.step is None and snap.bin_number is None


def test_a_count_reports_no_position() -> None:
    stream = ProgressStream()
    stream.on_document("start", {"uid": "c", "plan_name": "count", "num_points": 10})
    stream.on_document("descriptor", {"uid": "p", "name": "primary"})
    stream.on_document(
        "event", {"descriptor": "p", "seq_num": 1, "data": {"bin_number": 1}}
    )
    snap = stream.snapshot()
    assert snap.shots_done == 1
    assert (snap.num_points, snap.step, snap.bin_number) == (None, None, None)
    assert snap.positions == []


def _fire(attempt: int, complete: bool) -> dict:
    return {"attempt": attempt, "complete": complete, "shot_index": 0}


def test_shots_done_counts_finished_shots_never_refires() -> None:
    """The planned total counts shots; a refire's row is a fire, not a shot."""
    stream = ProgressStream()
    _rows(stream, [_fire(1, True), _fire(1, False)])
    snap = stream.snapshot()
    # shot 2 missed its device and is being fired again: not finished yet
    assert (snap.shots_done, snap.refires) == (1, 0)
    stream.on_document(
        "event", {"descriptor": "p", "seq_num": 3, "data": _fire(2, False)}
    )
    stream.on_document(
        "event", {"descriptor": "p", "seq_num": 4, "data": _fire(3, True)}
    )
    snap = stream.snapshot()
    assert (snap.shots_done, snap.refires) == (2, 2)
    # a shot out of refires (its last row incomplete) is finished by the next
    # shot's first row; an event page carries several rows as columns
    stream.on_document(
        "event_page",
        {
            "descriptor": "p",
            "seq_num": [5, 6, 7],
            "data": {
                "attempt": [1, 2, 1],
                "complete": [False, False, True],
                "shot_index": [5, 6, 7],
            },
        },
    )
    snap = stream.snapshot()
    assert (snap.shots_done, snap.refires) == (4, 3)


def test_a_successful_end_finishes_an_exhausted_last_shot() -> None:
    """The last planned shot out of refires: the plan ended, so it is finished."""
    stream = ProgressStream()
    stream.on_document("start", {"uid": "r", "plan_name": "count", "num_points": 2})
    stream.on_document("descriptor", {"uid": "p", "name": "primary"})
    for seq, row in enumerate([_fire(1, True), _fire(1, False), _fire(2, False)], 1):
        stream.on_document("event", {"descriptor": "p", "seq_num": seq, "data": row})
    assert stream.snapshot().shots_done == 1
    stream.on_document("stop", {"run_start": "r", "exit_status": "success"})
    assert stream.snapshot().shots_done == 2


def test_stop_leaves_the_cut_shot_unfinished() -> None:
    """Stop ends a run in ``success`` too: a shot it cut short of the plan is not finished."""
    stream = ProgressStream()
    _rows(stream, [_fire(1, True), _fire(1, False)])  # 9 planned
    stream.on_document("stop", {"run_start": "r", "exit_status": "success"})
    assert stream.snapshot().shots_done == 1


def test_an_aborted_stop_leaves_the_cut_shot_unfinished() -> None:
    stream = ProgressStream()
    _rows(stream, [_fire(1, True), _fire(1, False)])
    stream.on_document("stop", {"run_start": "r", "exit_status": "abort"})
    assert stream.snapshot().shots_done == 1


def test_a_lost_row_is_healed_by_the_next() -> None:
    """The feed is best-effort: a first-attempt row lost still counts from seq_num."""
    stream = ProgressStream()
    _rows(stream, [_fire(1, True)])
    stream.on_document(
        "event", {"descriptor": "p", "seq_num": 3, "data": _fire(1, True)}
    )
    assert stream.snapshot().shots_done == 3


def test_a_new_run_resets_the_shot_count() -> None:
    stream = ProgressStream()
    _rows(stream, [_fire(1, True), _fire(2, True)])
    assert stream.snapshot().refires == 1
    _rows(stream, [_fire(1, True)])
    snap = stream.snapshot()
    assert (snap.shots_done, snap.refires) == (1, 0)
