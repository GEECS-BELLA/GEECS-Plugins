"""The environment stamp: what the worker loaded at open, against the configs on disk."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from geecs_bluesky.config_resolver import ConfigsRepoResolver
from geecs_bluesky.environment_stamp import (
    STAMP_FILENAME,
    EnvironmentStamp,
    changes,
    read_stamp,
    stamp_path,
    unknown_profile_message,
    write_stamp,
)
from geecs_bluesky.qs_client import PreflightReport, check_worker_configs

P = "shot_control_configurations/"
OPENED = "2026-12-01T14:18:03-08:00"


def _stamp(**inputs: str) -> EnvironmentStamp:
    return EnvironmentStamp(
        experiment="Exp",
        opened_at=OPENED,
        profiles=["Normal", "NoGate"],
        default_profile="Normal",
        inputs=dict(inputs)
        or {
            f"{P}Normal.yaml": "a",
            f"{P}NoGate.yaml": "b",
            "experiment_defaults.yaml": "c",
        },  # fmt: skip
    )


# ------------------------------------------------------------------- changes


def test_nothing_changed_is_no_change() -> None:
    s = _stamp()
    assert changes(s, dict(s.inputs), "Normal") == []


def test_the_scans_own_profile_edited_counts_another_profile_never() -> None:
    s = _stamp()
    edited = {**s.inputs, f"{P}Normal.yaml": "a2", f"{P}NoGate.yaml": "b2"}
    assert changes(s, edited, "Normal") == [f"{P}Normal.yaml"]
    assert changes(s, edited, "NoGate") == [f"{P}NoGate.yaml"]


def test_a_new_profile_counts_only_for_the_scan_that_names_it() -> None:
    s = _stamp()
    added = {**s.inputs, f"{P}Continuous-1Hz.yaml": "d"}
    assert changes(s, added, "Continuous-1Hz") == [f"{P}Continuous-1Hz.yaml"]
    assert changes(s, added, "Normal") == []  # a colleague's new profile reopens no one


def test_a_yml_spelling_counts_as_the_profile() -> None:
    s = _stamp()
    assert changes(s, {**s.inputs, f"{P}Other.yml": "e"}, "Other") == [f"{P}Other.yml"]  # fmt: skip


def test_shared_inputs_count_added_edited_or_removed() -> None:
    s = _stamp()
    current = dict(s.inputs)
    current["experiment_defaults.yaml"] = "c2"
    current["scan_devices/scan_variables.yaml"] = "new"
    assert changes(s, current, "Normal") == [
        "experiment_defaults.yaml",
        "scan_devices/scan_variables.yaml",
    ]
    del current["experiment_defaults.yaml"]
    assert "experiment_defaults.yaml" in changes(s, current, "Normal")


def test_no_profile_named_stands_for_the_loaded_default() -> None:
    s = _stamp()
    edited = {**s.inputs, f"{P}Normal.yaml": "a2"}
    assert changes(s, edited, None) == [f"{P}Normal.yaml"]


# ---------------------------------------------------------------- the file


def test_the_stamp_round_trips_and_lives_in_the_engine_state_dir(tmp_path: Path) -> None:  # fmt: skip
    path = stamp_path({"GEECS_TILED_WRITER_STATE": str(tmp_path)})
    assert path == tmp_path / STAMP_FILENAME
    write_stamp(path, _stamp())
    assert read_stamp(path) == _stamp()
    assert _stamp().opened_hhmm == "14:18"


def test_no_stamp_or_an_unreadable_one_reads_none(tmp_path: Path) -> None:
    assert read_stamp(tmp_path / "missing.json") is None
    bad = tmp_path / STAMP_FILENAME
    bad.write_text("{not json")
    assert read_stamp(bad) is None


def test_the_message_names_what_loaded_when_and_the_reopen() -> None:
    m = unknown_profile_message("Continuous-1Hz", ["NoGate", "Normal"], OPENED)
    assert "'Continuous-1Hz'" in m and "NoGate, Normal" in m and "at 14:18" in m
    assert "reopen" in m and "submit it again" in m


# ---------------------------------------------------------- what an open reads


def _experiment(tmp_path: Path) -> Path:
    root = tmp_path / "Exp"
    (root / "shot_control_configurations").mkdir(parents=True)
    (root / "shot_control_configurations" / "Normal.yaml").write_text("a: 1\n")
    (root / "shot_control_configurations" / "notes.txt").write_text("ignored\n")
    (root / "experiment_defaults.yaml").write_text("schema_version: 1\n")
    (root / "presets").mkdir()
    (root / "presets" / "p.yaml").write_text("read per scan\n")
    return root


def test_environment_inputs_digest_the_open_time_files_only(tmp_path: Path) -> None:
    root = _experiment(tmp_path)
    resolver = ConfigsRepoResolver("Exp", experiments_root=tmp_path)
    inputs = resolver.environment_inputs()
    assert sorted(inputs) == ["experiment_defaults.yaml#trigger_profile", f"{P}Normal.yaml"]  # fmt: skip
    (root / "shot_control_configurations" / "Normal.yaml").write_text("a: 2\n")
    (root / "shot_offsets.yaml").write_text("devices: {}\n")
    after = resolver.environment_inputs()
    assert after[f"{P}Normal.yaml"] != inputs[f"{P}Normal.yaml"]
    assert "shot_offsets.yaml" in after


def test_the_panel_file_is_an_open_time_input_of_every_scan(tmp_path: Path) -> None:
    root = _experiment(tmp_path)
    resolver = ConfigsRepoResolver("Exp", experiments_root=tmp_path)
    assert "panel_devices.yaml" not in resolver.environment_inputs()  # absent: left out
    panel = root / "panel_devices.yaml"
    panel.write_text("schema_version: 1\n")
    loaded = _stamp(**resolver.environment_inputs())
    assert "panel_devices.yaml" in loaded.inputs
    panel.write_text("schema_version: 1\ndevices: {}\n")
    edited = resolver.environment_inputs()
    assert changes(loaded, edited, "Normal") == ["panel_devices.yaml"]
    assert changes(loaded, edited, None) == ["panel_devices.yaml"]


def test_a_stamp_without_the_panel_file_reads_it_as_added_once(tmp_path: Path) -> None:
    root = _experiment(tmp_path)
    resolver = ConfigsRepoResolver("Exp", experiments_root=tmp_path)
    (root / "panel_devices.yaml").write_text("schema_version: 1\n")
    current = resolver.environment_inputs()
    old = _stamp(**{k: v for k, v in current.items() if k != "panel_devices.yaml"})
    write_stamp(tmp_path / STAMP_FILENAME, old)
    stamp = read_stamp(tmp_path / STAMP_FILENAME)
    assert stamp is not None
    assert changes(stamp, current, "Normal") == ["panel_devices.yaml"]
    assert changes(_stamp(**current), current, "Normal") == []  # the reopen's own stamp


def test_of_the_defaults_only_the_default_profile_counts(tmp_path: Path) -> None:
    root = _experiment(tmp_path)
    resolver = ConfigsRepoResolver("Exp", experiments_root=tmp_path)
    key = "experiment_defaults.yaml#trigger_profile"
    before = resolver.environment_inputs()[key]
    (root / "experiment_defaults.yaml").write_text(
        "schema_version: 1\necs_live_dump: true\n"
    )
    assert resolver.environment_inputs()[key] == before  # read per run: no reopen
    (root / "experiment_defaults.yaml").write_text(
        "schema_version: 1\ntrigger_profile: Normal\n"
    )
    assert resolver.environment_inputs()[key] != before
    (root / "experiment_defaults.yaml").write_text("{ not: yaml: [\n")
    assert resolver.environment_inputs()[key] not in (before,)


def test_an_unreachable_experiment_raises_never_reads_empty(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        ConfigsRepoResolver("Gone", experiments_root=tmp_path).environment_inputs()


# ----------------------------------------------------- the pre-submit check


def _check(preset_profile, stamp, current, **kw) -> PreflightReport:
    report = PreflightReport()
    preset = SimpleNamespace(trigger_profile=preset_profile)
    check_worker_configs(report, preset, stamp, lambda: current, **kw)
    return report


def _outcome(report: PreflightReport):
    [o] = [o for o in report.outcomes if o.check == "worker_configs"]
    return o


def test_no_stamp_is_skipped() -> None:
    r = _check("Normal", None, {})
    assert _outcome(r).result.value == "skipped" and r.refusal is None


def test_unchanged_passes() -> None:
    s = _stamp()
    r = _check("Normal", s, dict(s.inputs))
    assert _outcome(r).result.value == "passed" and not r.questions


def test_a_profile_the_worker_did_not_load_is_refused_with_the_fix() -> None:
    s = _stamp()
    r = _check("Continuous-1Hz", s, {**s.inputs, f"{P}Continuous-1Hz.yaml": "d"})
    assert r.refusal is not None and "next environment reopen" in r.refusal


def test_a_reopen_first_passes_a_change_and_names_it() -> None:
    s = _stamp()
    r = _check("Continuous-1Hz", s, {**s.inputs, f"{P}Continuous-1Hz.yaml": "d"}, reopens_first=True)  # fmt: skip
    o = _outcome(r)
    assert r.refusal is None and o.result.value == "passed" and "reopens" in o.detail


def test_an_edited_profile_while_busy_is_a_question() -> None:
    s = _stamp()
    r = _check(None, s, {**s.inputs, f"{P}Normal.yaml": "a2"})
    assert r.refusal is None
    [q] = r.questions
    assert q.check == "worker_configs" and "runs the versions it loaded" in q.message
    assert f"{P}Normal.yaml" in q.message and "14:18" in q.message


def test_a_disk_that_does_not_read_is_skipped() -> None:
    report = PreflightReport()

    def boom():
        raise OSError("share gone")

    check_worker_configs(report, SimpleNamespace(trigger_profile="Normal"), _stamp(), boom)  # fmt: skip
    assert _outcome(report).result.value == "skipped" and "share gone" in _outcome(report).detail  # fmt: skip


def test_the_worker_refuses_an_unknown_profile_with_the_same_words() -> None:
    from geecs_bluesky.exceptions import GeecsConfigurationError
    from geecs_bluesky.plans.registry import TriggerProfiles

    profiles = TriggerProfiles({})
    profiles.opened_at = OPENED
    with pytest.raises(GeecsConfigurationError) as err:
        profiles.resolve("Continuous-1Hz")
    assert str(err.value) == unknown_profile_message("Continuous-1Hz", [], OPENED)
