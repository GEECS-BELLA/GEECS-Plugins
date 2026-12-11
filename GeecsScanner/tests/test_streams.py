"""The document reduction: totals from the start doc, shots from primary events, exits."""

from __future__ import annotations

from geecs_scanner.service.streams import StreamCache


def test_start_seeds_total_and_never_inherits_the_previous_run() -> None:
    c = StreamCache(clock=lambda: 5.0)
    c.on_document(
        "start",
        {
            "scan_number": 12,
            "plan_name": "scan",
            "num_points": 11,
            "shots_per_step": 10,
        },
    )
    assert c.snapshot().planned_total == 110 and c.snapshot().scan_number == 12
    c.on_document("descriptor", {"uid": "d1", "name": "primary"})
    c.on_document("descriptor", {"uid": "d2", "name": "baseline"})
    c.on_document("event", {"descriptor": "d1", "seq_num": 7})
    c.on_document("event", {"descriptor": "d2", "seq_num": 99})  # not primary: ignored
    assert c.snapshot().shots_done == 7
    # an adaptive plan: max_iterations stands in for num_points
    c.on_document(
        "start",
        {
            "scan_number": 13,
            "plan_name": "optimize",
            "max_iterations": 25,
            "shots_per_step": 1,
        },
    )
    s = c.snapshot()
    assert s.planned_total == 25 and s.shots_done == 0 and s.state == "running"
    # unknown totals reset the picture rather than keeping 25
    c.on_document("start", {"scan_number": 14, "plan_name": "x"})
    assert c.snapshot().planned_total is None


def test_only_primary_rows_count_never_a_device_streams_pages() -> None:
    c = StreamCache()
    c.on_document(
        "start",
        {"scan_number": 5, "plan_name": "scan", "num_points": 3, "shots_per_step": 4},
    )
    c.on_document("descriptor", {"uid": "p", "name": "primary"})
    c.on_document("descriptor", {"uid": "c", "name": "uc_cam_stream"})
    c.on_document("event", {"descriptor": "p", "seq_num": 1})
    c.on_document("event", {"descriptor": "p", "seq_num": 2})
    assert c.snapshot().shots_done == 2
    # a device stream's events arrive as pages; they are never rows
    c.on_document("event_page", {"descriptor": "c", "seq_num": [1, 2, 3, 4, 5]})
    assert c.snapshot().shots_done == 2
    c.on_document("event_page", {"descriptor": "p", "seq_num": []})  # no rows
    assert c.snapshot().shots_done == 2


def test_count_total_is_its_num() -> None:
    c = StreamCache()
    c.on_document(
        "start",
        {"scan_number": 1, "plan_name": "count", "num_points": 50, "shots_per_step": 1},
    )
    assert c.snapshot().planned_total == 50


def test_stop_records_exit_and_console_prefix_sets_the_paused_reason() -> None:
    now = [1.0]
    c = StreamCache(clock=lambda: now[0])
    c.on_document(
        "start",
        {"scan_number": 3, "plan_name": "scan", "num_points": 2, "shots_per_step": 2},
    )
    c.push_console_line(
        "FAILED MOVE - pausing for operator: U_Hexapod did not reach 1.0",
        "FAILED MOVE - pausing for operator",
    )
    s = c.snapshot()
    assert s.state == "paused" and s.paused_reason == "U_Hexapod did not reach 1.0"
    # the next row after the grace proves the resume: the reason and the word go
    now[0] = 20.0
    c.on_document("descriptor", {"uid": "d", "name": "primary"})
    c.on_document("event", {"descriptor": "d", "seq_num": 1})
    s = c.snapshot()
    assert s.state == "running" and s.paused_reason is None
    c.on_document("stop", {"exit_status": "abort", "reason": "halted"})
    s = c.snapshot()
    assert s.state == "aborted" and s.exit_status == "abort"
    lines = c.console_since(0)
    assert [ln.seq for ln in lines] == [1] and c.console_since(1) == []


def test_version_changes_with_every_update() -> None:
    c = StreamCache()
    v0 = c.version()
    c.push_console_line("hello")
    assert c.version() > v0
    c.mark_available(True, "")
    assert c.snapshot().available is True


def test_the_progress_wire_keys() -> None:
    from geecs_scanner.service.models import ProgressOut

    c = StreamCache(clock=lambda: 2.0)
    c.on_document("start", {"uid": "r", "scan_number": 1, "plan_name": "count"})
    assert list(ProgressOut.of(c.snapshot()).model_dump()) == [
        "available",
        "detail",
        "scan_number",
        "plan_name",
        "planned_total",
        "shots_done",
        "refires",
        "pauses",
        "state",
        "exit_status",
        "paused_reason",
        "updated_at",
        "scan_folder",
        "day",
        "current_rate_hz",
        "waiting_on",
        "waiting_s",
        "worker_s",
        "gate_hold_s",
        "slowest",
        "num_points",
        "step",
        "bin_number",
        "positions",
    ]


def test_the_rows_timing_reaches_the_page() -> None:
    """The shared reducer's rates and slowest devices, in the page's answer."""
    from geecs_scanner.service.models import ProgressOut

    c = StreamCache(clock=lambda: 2.0)
    c.on_document("start", {"uid": "r", "scan_number": 1, "plan_name": "count"})
    c.on_document("descriptor", {"uid": "p", "name": "primary"})
    for seq, (fire, delay) in enumerate(((10.0, 1.9), (12.0, 1.8)), start=1):
        c.on_document(
            "event",
            {
                "descriptor": "p",
                "seq_num": seq,
                "data": {
                    "fire_stamp": fire,
                    "bin_number": 1,
                    "slowest_device": "CAM-Wedge",
                    "slowest_s": delay,
                },
            },
        )
    out = ProgressOut.of(c.snapshot())
    assert out.current_rate_hz == 0.5
    assert abs(out.worker_s - 0.1) < 1e-9  # 2.0 s less the first row's 1.9 s wait
    assert (out.waiting_on, out.waiting_s) == ("CAM-Wedge", 1.8)
    assert [(d.device, d.held) for d in out.slowest] == [("CAM-Wedge", 2)]
