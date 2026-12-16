"""The run records: one file per run that changed anything, never another run's."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from functools import partial
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from geecs_data_utils import ScanPaths, ScanTag
from geecs_data_utils.testing import make_scan_folder, write_sfile
from geecs_schemas.analysis import AnalysisRecipe, ScalarJob
from geecs_schemas.analysis.recipe import CameraInput

from geecs_analysis.engine import stream
from geecs_analysis.registry import SiblingOutput

from scan_analysis import base, core_analyzer, core_sink, recipe_record
from scan_analysis.base import DataUnavailableWarning
from scan_analysis.core_analyzer import CoreScanAnalyzer
from scan_analysis.config.diagnostic_factory import create_scan_analyzer

TAG = ScanTag(year=2026, month=3, day=10, number=12, experiment="Test")
RECIPE = {
    "schema_version": 3,
    "device": "Camera",
    "description": "what the operator wrote",
    "input": {"kind": "camera", "file_tail": ".npy"},
    "steps": [{"step": "background_constant", "level": 5.0}],
    "measure": {"kind": "beam"},
}
JOB = {
    "kind": "scalar_columns",
    "columns": [{"name": "twice", "expr": "a * 2", "inputs": {"a": "A"}}],
}


@pytest.fixture
def scan(tmp_path, monkeypatch) -> Path:
    rows = pd.DataFrame(
        {"Shotnumber": [1, 2, 3], "Bin #": [1, 1, 1], "A": [1.0, 2.0, 3.0]}
    )
    folder = make_scan_folder(
        ScanPaths.get_scan_folder_path(tag=TAG, base_directory=tmp_path),
        scan_info='[Scan Info]\nScan No = "12"\nScan Parameter = "noscan"\n',
        scan_data=rows,
    )
    write_sfile(folder, rows)
    device = folder / "Camera"
    device.mkdir()
    yy, xx = np.mgrid[:24, :24]
    for shot in (1, 2, 3):
        image = 200 * np.exp(-((xx - 6 - shot) ** 2 + (yy - 12) ** 2) / 8) + 5
        np.save(device / f"Scan012_Camera_{shot:03d}.npy", image)
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=tmp_path))
    return folder


def run(document, id="Diag"):
    analyzer = create_scan_analyzer(document, id=id)
    analyzer.run_analysis(TAG)
    return analyzer


def recipe(**changes) -> AnalysisRecipe:
    return AnalysisRecipe.model_validate({**RECIPE, **changes})


def level(value: float) -> AnalysisRecipe:
    return recipe(steps=[{"step": "background_constant", "level": value}])


def files(scan: Path) -> list[Path]:
    folder = scan.parent.parent / "analysis" / "Scan012"
    return sorted(folder.glob("*_recipe_*")) if folder.is_dir() else []


def records(scan: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in files(scan)]


def table(scan: Path) -> pd.DataFrame:
    return pd.read_csv(scan.parent.parent / "analysis" / "s12.txt", sep="\t")


def spoil(scan: Path, shot: int) -> None:
    (scan / "Camera" / f"Scan012_Camera_{shot:03d}.npy").write_bytes(b"unreadable")


def maker(found: list[dict], column: str, shot: int) -> dict:
    """The documented rule: which run last wrote this s-file value."""
    return [
        r
        for r in found
        if r["sfile"] == "written"
        and column in r["columns"]
        and shot in r["shots_written"] + r["shots_blanked"]
    ][-1]


def test_a_run_records_what_ran_and_what_it_wrote(scan, monkeypatch):
    monkeypatch.setattr(recipe_record, "CODE_COMMIT", "c0de")
    monkeypatch.setattr(recipe_record, "git_commit", lambda folder: "c0nf")
    monkeypatch.setattr(
        recipe_record, "scan_analysis_config", SimpleNamespace(base_dir=Path("configs"))
    )
    before = set(table(scan).columns)
    document = recipe(steps=[{"step": "median"}])
    run(document)
    (record,) = records(scan)
    assert (record["format"], record["analyzer"], record["units"]) == (
        1,
        "Diag",
        "shot",
    )
    assert (record["code_commit"], record["configs_commit"]) == ("c0de", "c0nf")
    assert (record["state"], record["degraded"], record["sfile"]) == (
        "done",
        False,
        "written",
    )
    assert record["counts"]["units_succeeded"] == 3 and record["finished"]
    assert record["shots_written"] == [1, 2, 3] and record["shots_blanked"] == []
    assert set(record["columns"]) == set(table(scan).columns) - before != set()
    # every file it lists is there, and it lists every file but itself and the s-file
    day = scan.parent.parent
    on_disk = {
        p.relative_to(day).as_posix()
        for p in (day / "analysis").rglob("*")
        if p.is_file() and p.name != "s12.txt" and p not in files(scan)
    }
    assert set(record["outputs"]) == on_disk and len(on_disk) > 1
    # the recipe runs again as it is; what it compiled to has the registry's defaults
    assert AnalysisRecipe.model_validate(record["recipe"]) == document
    assert "kernel" not in record["recipe"]["steps"][0]
    assert record["resolved"]["steps"][0]["kernel"] == 3
    assert record["resolved"]["measure"]["kind"] == "beam"


def test_a_recipe_built_in_python_is_saved_loadable(scan):
    """The input kind is a default here, never set: it must still be saved."""
    document = AnalysisRecipe(
        device="Camera", input=CameraInput(file_tail=".npy"), measure={"kind": "beam"}
    )
    run(document)
    (record,) = records(scan)
    assert AnalysisRecipe.model_validate(record["recipe"]).input == document.input


def test_a_partial_rerun_leaves_both_records_and_each_value_finds_its_own(scan):
    run(level(5.0))
    first = files(scan)[0].read_bytes()
    old = table(scan)
    spoil(scan, 2)
    run(level(9.0))
    assert files(scan)[0].read_bytes() == first
    found = records(scan)
    assert [r["shots_written"] for r in found] == [[1, 2, 3], [1, 3]]
    assert found[1]["degraded"] and found[1]["shots_blanked"] == []
    column = next(
        c for c in found[1]["columns"] if table(scan)[c].iloc[0] != old[c].iloc[0]
    )
    assert table(scan)[column].iloc[1] == old[column].iloc[1]
    made = {n: maker(found, column, n)["recipe"]["steps"][0]["level"] for n in (1, 2)}
    assert made == {1: 9.0, 2: 5.0}


def test_a_run_that_only_blanks_values_is_recorded(scan, monkeypatch):
    run(level(5.0))

    def fail(*args, **kwargs):
        raise ValueError("no fit")

    monkeypatch.setattr(stream, "analyze_compiled", fail)
    run(level(9.0))
    found = records(scan)
    assert len(found) == 2 and found[1]["state"] == "failed"
    assert found[1]["shots_written"] == [] and found[1]["shots_blanked"] == [1, 2, 3]
    for column in found[1]["columns"]:
        assert table(scan)[column].isna().all()
        assert maker(found, column, 1) is found[1]
    assert found[1]["columns"]


def test_a_run_that_changes_nothing_leaves_no_record(scan):
    for shot in (1, 2, 3):
        spoil(scan, shot)
    assert run(level(5.0)).outcome.units_failed == 3
    with pytest.raises(DataUnavailableWarning):
        run(recipe(device="Absent"))
    assert files(scan) == []


def test_a_run_that_measures_and_saves_nothing_leaves_no_record(scan):
    analyzer = run(recipe(measure={"kind": "none"}, scan={"save": False}))
    assert analyzer.outcome.units_succeeded == 3
    assert files(scan) == []


def test_two_runs_at_the_same_instant_keep_their_own_files(scan, monkeypatch):
    class Stopped(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 3, 10, 12, 0, 0, 5, tzinfo=timezone.utc)

    monkeypatch.setattr(recipe_record, "datetime", Stopped)
    run(level(5.0))
    run(level(9.0))
    assert len(files(scan)) == 2
    assert sorted(r["recipe"]["steps"][0]["level"] for r in records(scan)) == [5, 9]
    assert all("_recipe_20260310T120000.000005Z-" in p.name for p in files(scan))


@pytest.mark.parametrize(
    "document",
    [level(5.0), ScalarJob.model_validate(JOB)],
    ids=["recipe", "scalar job"],
)
def test_a_run_that_dies_midway_leaves_its_record(scan, monkeypatch, document):
    """The process is killed while the s-file is merged: no handler runs."""
    seen = []

    def killed(*args, **kwargs):
        seen.extend(records(scan))
        raise RuntimeError("stands for the kill")

    monkeypatch.setattr(base, "merge_sfile", killed)
    with pytest.raises(RuntimeError, match="stands for the kill"):
        run(document)
    (at_death,) = seen
    assert (at_death["state"], at_death["sfile"]) == ("in_progress", "writing")
    assert at_death["counts"] is None and at_death["degraded"] is None
    assert at_death["shots_written"] == [1, 2, 3] and at_death["columns"]
    # this one did get to its handler
    (after,) = records(scan)
    assert (after["state"], after["sfile"]) == ("failed", "failed")
    assert "stands for the kill" in after["message"]


def test_the_record_is_there_before_the_first_output(scan, monkeypatch):
    real, seen = CoreScanAnalyzer._write_siblings, []
    analysis = scan.parent.parent / "analysis"
    before = {p for p in analysis.rglob("*") if p.is_file()}

    def spy(self, *args):
        seen.append({p for p in analysis.rglob("*") if p.is_file()} - before)
        return real(self, *args)

    monkeypatch.setattr(CoreScanAnalyzer, "_write_siblings", spy)
    original = core_analyzer.measure_definition
    monkeypatch.setattr(
        core_analyzer,
        "measure_definition",
        lambda spec: replace(
            original(spec), sibling_outputs=(SiblingOutput("-x", "frame", "png16"),)
        ),
    )
    run(level(5.0))
    assert len(seen) == 3 and seen[0] == set(files(scan))
    assert [o for o in records(scan)[0]["outputs"] if o.startswith("scans/")] == [
        f"scans/Scan012/Camera-x/Scan012_Camera_{n:03d}.png" for n in (1, 2, 3)
    ]


def test_a_run_killed_among_its_figures_says_the_cells_changed(scan, monkeypatch):
    seen = []

    def killed(*args, **kwargs):
        seen.extend(records(scan))
        raise RuntimeError("stands for the kill")

    monkeypatch.setattr(core_analyzer, "save_products", killed)
    with pytest.raises(RuntimeError, match="stands for the kill"):
        run(level(5.0))
    assert (seen[0]["state"], seen[0]["sfile"]) == ("in_progress", "written")
    assert set(seen[0]["columns"]) < set(table(scan).columns)


def test_a_product_error_hides_no_file_the_run_rewrote(scan, monkeypatch):
    summaries = [{"kind": "average"}]
    run(recipe(summaries=summaries))
    products = {o for o in records(scan)[0]["outputs"] if "ScanAnalyzer/" in o}
    assert any(name.endswith(".h5") for name in products)

    def full(fig, path):
        raise OSError("no space left")

    monkeypatch.setattr(core_sink, "_save_figure", full)
    with pytest.raises(OSError, match="no space left"):
        run(recipe(summaries=summaries))
    failed = records(scan)[1]
    assert (failed["state"], failed["sfile"]) == ("failed", "written")
    listed = {o for o in failed["outputs"] if "ScanAnalyzer/" in o}
    # the data file, rewritten whole, and the figure that was begun
    assert {Path(name).suffix for name in listed} == {".h5", ".png"}


def test_a_failed_second_sibling_does_not_hide_the_first(scan, monkeypatch):
    original = core_analyzer.measure_definition
    outputs = (
        SiblingOutput("-x", "frame", "png16"),
        SiblingOutput("-y", "absent", "tsv"),
    )
    monkeypatch.setattr(
        core_analyzer,
        "measure_definition",
        lambda spec: replace(original(spec), sibling_outputs=outputs),
    )
    run(recipe(measure={"kind": "none"}, scan={"save": False}))
    (record,) = records(scan)
    assert record["degraded"] and len(record["outputs"]) == 3
    assert all(name.startswith("scans/Scan012/Camera-x/") for name in record["outputs"])


def test_a_scalar_job_still_drops_a_row_without_a_shot_number(scan):
    sfile = scan.parent.parent / "analysis" / "s12.txt"
    rows = table(scan)
    rows.loc[3] = [np.nan, 1, 4.0]
    rows.to_csv(sfile, sep="\t", index=False)
    run(ScalarJob.model_validate(JOB))
    assert records(scan)[0]["shots_written"] == [1, 2, 3]
    assert table(scan)["twice"].iloc[:3].tolist() == [2.0, 4.0, 6.0]


def test_a_scalar_job_whose_table_fails_never_reached_the_sfile(scan, monkeypatch):
    def full(self, updates):
        raise OSError("no space left")

    monkeypatch.setattr(base.ScanAnalyzer, "write_scalar_sidecar", full)
    with pytest.raises(OSError, match="no space left"):
        run(ScalarJob.model_validate(JOB))
    (record,) = records(scan)
    assert (record["state"], record["sfile"]) == ("failed", None)
    assert record["outputs"] == ["analysis/Scan012/Scan012_Diag.txt"]  # begun


def test_a_refused_merge_is_not_a_written_value(scan, monkeypatch):
    run(ScalarJob.model_validate(JOB))
    run(level(5.0))
    monkeypatch.setattr(base, "merge_sfile", lambda *args, **kwargs: None)
    run(level(9.0))
    changed = {**JOB, "columns": [{**JOB["columns"][0], "expr": "a * 3"}]}
    with pytest.raises(RuntimeError, match="nothing was changed"):
        run(ScalarJob.model_validate(changed))
    found = records(scan)
    assert [r["sfile"] for r in found] == ["written", "written", "refused", "refused"]
    assert [r["state"] for r in found] == ["done", "done", "done", "failed"]
    assert maker(found, "twice", 1) is found[0]


def test_a_failed_save_keeps_the_last_version_and_costs_only_itself(scan, monkeypatch):
    run(level(5.0))
    before = files(scan)[0].read_bytes()
    real, calls = os.replace, []

    def full(src, dst):
        if "_recipe_" in str(dst):
            calls.append(dst)
            if len(calls) > 2:
                raise OSError("no space left")
        return real(src, dst)

    monkeypatch.setattr(recipe_record.os, "replace", full)
    analyzer = run(level(9.0))
    monkeypatch.undo()
    assert len(calls) > 2 and analyzer.outcome.product_write_failures == 1
    old, new = files(scan)  # no temporary file is left either
    assert old.read_bytes() == before
    assert json.loads(new.read_text())["state"] == "in_progress"
    assert not list(new.parent.glob(".*"))
    assert len(table(scan).columns) > 3


def test_a_record_that_can_never_be_saved_costs_only_itself(scan, monkeypatch):
    def refuse(self, *args, **kwargs):
        if "_recipe_" in self.name:
            raise OSError("no space left")
        return real(self, *args, **kwargs)

    real = Path.write_text
    monkeypatch.setattr(Path, "write_text", refuse)
    analyzer = run(level(5.0))
    assert analyzer.outcome.product_write_failures == 1 and files(scan) == []
    assert len(table(scan).columns) > 3


def test_a_per_bin_run_says_so(scan):
    run(recipe(scan={"average_frames_first": True}))
    (record,) = records(scan)
    assert record["units"] == "bin" and record["shots_written"] == [1, 2, 3]


def test_a_scalar_job_records_its_formulas(scan):
    run(ScalarJob.model_validate(JOB))
    (record,) = records(scan)
    assert ScalarJob.model_validate(record["recipe"]) == ScalarJob.model_validate(JOB)
    assert "resolved" not in record and record["columns"] == ["twice"]
    assert record["outputs"] == ["analysis/Scan012/Scan012_Diag.txt"]


def test_the_commit_is_the_checkouts_or_none(tmp_path):
    assert recipe_record.git_commit(tmp_path / "absent") is None
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)
    assert recipe_record.git_commit(tmp_path) is None  # nothing committed
    subprocess.run(
        [*git, "commit", "-q", "--allow-empty", "--no-gpg-sign", "-m", "x"],
        cwd=tmp_path,
        check=True,
    )
    assert len(recipe_record.git_commit(tmp_path)) == 40
