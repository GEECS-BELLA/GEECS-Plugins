"""Reading stock plan items back into a line and a shot count."""

from __future__ import annotations

import pytest

from geecs_scanner.service.summaries import exit_word, summarize_item


def _item(name: str, args: list, **kwargs) -> dict:
    return {"name": name, "args": args, "kwargs": kwargs, "user": "u", "item_uid": "x"}


def test_scan_triplet_with_trailing_num() -> None:
    s = summarize_item(
        _item(
            "scan",
            [["UC_A", "U_ICT.scalars"], "U_S1H.current", 0, 2, 11],
            shots_per_step=10,
            acquisition="fly",
            trigger_profile="standard_1hz",
        )
    )
    assert s.text == "scan U_S1H.current 0 → 2 · 11 steps · 10 shots/step · fly"
    assert s.steps == 11 and s.shots_per_step == 10 and s.planned_shots == 110
    assert (
        s.detectors == ["UC_A", "U_ICT.scalars"] and s.trigger_profile == "standard_1hz"
    )


def test_native_image_save_off_is_said_and_unset_is_silent() -> None:
    """#738: the run-level switch shows only when the item turns the PNGs off."""
    off = summarize_item(
        _item("count", [["UC_A"]], num=3, acquisition="strict", native_image_save=False)
    )
    assert off.native_image_save is False
    assert off.text == "count · 3 shots · strict · no LabVIEW files"
    unset = summarize_item(_item("count", [["UC_A"]], num=3, acquisition="strict"))
    assert unset.native_image_save is None and "LabVIEW" not in unset.text
    on = summarize_item(_item("count", [["UC_A"]], num=3, native_image_save=True))
    assert on.native_image_save is True and "LabVIEW" not in on.text


def test_grid_scan_multiplies_steps() -> None:
    s = summarize_item(
        _item(
            "grid_scan",
            [["UC_A"], "U_S1H.current", -1, 1, 5, "U_Hexapod.xpos", 0, 4, 3],
            shots_per_step=2,
            acquisition="strict",
        )
    )
    assert "U_S1H.current -1 → 1 × U_Hexapod.xpos 0 → 4" in s.text
    assert s.steps == 15 and s.planned_shots == 30


def test_list_scan_counts_points() -> None:
    s = summarize_item(
        _item(
            "list_scan", [["UC_A"], "U_S1H.current", [0.1, 0.2, 0.5]], shots_per_step=4
        )
    )
    assert "U_S1H.current [3 pts]" in s.text and s.planned_shots == 12


def test_count_reads_num() -> None:
    s = summarize_item(
        _item(
            "count",
            [["UC_A"]],
            num=50,
            acquisition="strict",
            md={"description": "darks"},
        )
    )
    assert s.text == 'count · 50 shots · strict — "darks"'
    assert s.planned_shots == 50


def test_preset_name_and_description_from_md() -> None:
    s = summarize_item(
        _item(
            "count",
            [["UC_A"]],
            num=3,
            md={"description": "align", "geecs": {"preset": "eb_align_1hz"}},
        )
    )
    assert s.preset == "eb_align_1hz" and s.description == "align"


def test_non_scan_items_and_unknown_shapes_never_raise() -> None:
    assert (
        summarize_item(_item("mv", ["U_S1H.current", 0.5])).text
        == "move U_S1H.current → 0.5"
    )
    assert (
        summarize_item(_item("apply_setup", ["shutters_closed"])).text
        == "setup shutters_closed"
    )
    assert (
        summarize_item({"name": "spiral", "args": [["UC_A"], "a", "b"]}).text
        == "spiral"
    )
    assert summarize_item({}).text == "?"


@pytest.mark.parametrize(
    "status,expected",
    [
        ("completed", ("ok", "ok")),
        ("failed", ("failed", "failed")),
        ("stopped", ("stopped", "degraded")),
        ("aborted", ("aborted", "degraded")),
        ("abort", ("aborted", "degraded")),
        ("halted", ("halted", "failed")),
        (None, ("unknown", "unknown")),
    ],
)
def test_exit_words(status, expected) -> None:
    assert exit_word(status) == expected


@pytest.mark.parametrize(
    "spec,expected",
    [
        ({"kind": "range", "start": 2, "stop": 5, "num": 7}, "sweep M 2 → 5 · 7 steps"),
        ({"kind": "range", "start": 9, "stop": 1, "num": 7}, "sweep M 9 → 1 · 7 steps"),
        ({"kind": "list", "positions": [2, 1, 2]}, "sweep M [3 pts] · 3 steps"),
        (
            {"kind": "log", "start_exp": -2, "stop_exp": 1, "num": 4, "relative": True},
            "sweep M (relative) 10^-2 → 10^1 · 4 steps",
        ),
    ],
)
def test_sweep_summary_retains_axis_range_or_list_count(spec, expected):
    summary = summarize_item(
        _item(
            "sweep",
            [[]],
            sweep={"trajectory": {"kind": "axes", "axes": [{"axis": "M", **spec}]}},
            shots_per_step=2,
        )
    )
    assert summary.text.startswith(expected)
    assert summary.planned_shots == summary.steps * 2


def test_a_random_order_sweep_says_so_in_its_line():
    summary = summarize_item(
        _item(
            "sweep",
            [[]],
            sweep={
                "trajectory": {
                    "kind": "axes",
                    "axes": [
                        {"axis": "M", "kind": "range", "start": 0, "stop": 1, "num": 3}
                    ],
                },
                "order": "random",
            },
            shots_per_step=2,
        )
    )
    assert summary.text.startswith(
        "sweep M 0 → 1 · 3 steps · random order · 2 shots/step"
    )
    assert summary.planned_shots == 6


def test_a_center_out_sweep_names_its_center():
    summary = summarize_item(
        _item(
            "sweep",
            [[]],
            sweep={
                "trajectory": {
                    "kind": "axes",
                    "axes": [
                        {"axis": "M", "kind": "range", "start": 0, "stop": 1, "num": 3}
                    ],
                },
                "order": "center_out",
                "center": 0.5,
            },
            shots_per_step=1,
        )
    )
    assert "center-out from 0.5" in summary.text
