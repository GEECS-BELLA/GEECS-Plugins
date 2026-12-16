"""The recipe record: the whole recipe and two commits beside each run's outputs."""

from __future__ import annotations

import json
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from geecs_data_utils import ScanPaths, ScanTag
from geecs_data_utils.testing import make_scan_folder, write_sfile
from geecs_schemas.analysis import AnalysisRecipe, ScalarJob
from geecs_schemas.analysis.recipe import CameraInput

from scan_analysis import base, recipe_record
from scan_analysis.base import DataUnavailableWarning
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
    rows = pd.DataFrame({"Shotnumber": [1, 2], "Bin #": [1, 1], "A": [1.0, 2.0]})
    folder = make_scan_folder(
        ScanPaths.get_scan_folder_path(tag=TAG, base_directory=tmp_path),
        scan_info='[Scan Info]\nScan No = "12"\nScan Parameter = "noscan"\n',
        scan_data=rows,
    )
    write_sfile(folder, rows)
    device = folder / "Camera"
    device.mkdir()
    yy, xx = np.mgrid[:24, :24]
    for shot in (1, 2):
        image = 200 * np.exp(-((xx - 6 - shot) ** 2 + (yy - 12) ** 2) / 8) + 5
        np.save(device / f"Scan012_Camera_{shot:03d}.npy", image)
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=tmp_path))
    return folder


def run(document):
    analyzer = create_scan_analyzer(document, id="Diag")
    analyzer.run_analysis(TAG)
    return analyzer


def record_path(scan: Path) -> Path:
    return scan.parent.parent / "analysis" / "Scan012" / "Scan012_Diag_recipe.json"


def test_a_recipe_run_saves_its_whole_recipe_and_both_commits(scan, monkeypatch):
    monkeypatch.setattr(recipe_record, "CODE_COMMIT", "c0de")
    monkeypatch.setattr(recipe_record, "git_commit", lambda folder: "c0nf")
    monkeypatch.setattr(
        recipe_record, "scan_analysis_config", SimpleNamespace(base_dir=Path("configs"))
    )
    run(AnalysisRecipe.model_validate(RECIPE))
    record = json.loads(record_path(scan).read_text())
    assert record["analyzer"] == "Diag"
    assert (record["code_commit"], record["configs_commit"]) == ("c0de", "c0nf")
    assert "engine_files" not in record
    # what was saved runs again as it is, the defaults it ran with included
    document = AnalysisRecipe.model_validate(RECIPE)
    assert AnalysisRecipe.model_validate(record["recipe"]) == document
    assert record["recipe"]["scan"]["save"] is document.scan.save


def test_a_recipe_built_in_python_is_saved_loadable(scan):
    """The input kind is a default here, never set: it must still be saved."""
    document = AnalysisRecipe(
        device="Camera", input=CameraInput(file_tail=".npy"), measure={"kind": "beam"}
    )
    run(document)
    saved = json.loads(record_path(scan).read_text())["recipe"]
    assert AnalysisRecipe.model_validate(saved).input == document.input


def test_a_scalar_job_saves_its_formulas(scan):
    run(ScalarJob.model_validate(JOB))
    record = json.loads(record_path(scan).read_text())
    assert ScalarJob.model_validate(record["recipe"]) == ScalarJob.model_validate(JOB)


def test_a_rerun_replaces_the_record_and_a_run_without_data_keeps_it(scan):
    run(AnalysisRecipe.model_validate(RECIPE))
    changed = {**RECIPE, "steps": [{"step": "background_constant", "level": 9.0}]}
    run(AnalysisRecipe.model_validate(changed))
    kept = record_path(scan).read_text()
    assert json.loads(kept)["recipe"]["steps"][0]["level"] == 9.0
    with pytest.raises(DataUnavailableWarning):
        run(AnalysisRecipe.model_validate({**RECIPE, "device": "Absent"}))
    assert record_path(scan).read_text() == kept


def test_a_run_whose_every_shot_fails_keeps_the_record_of_what_is_on_disk(scan):
    run(AnalysisRecipe.model_validate(RECIPE))
    kept = record_path(scan).read_text()
    for shot in (scan / "Camera").iterdir():
        shot.write_bytes(b"unreadable")
    changed = {**RECIPE, "steps": [{"step": "background_constant", "level": 9.0}]}
    analyzer = run(AnalysisRecipe.model_validate(changed))
    assert analyzer.outcome.units_succeeded == 0
    assert record_path(scan).read_text() == kept


def test_a_scalar_job_refused_by_the_sfile_keeps_the_record(scan, monkeypatch):
    run(ScalarJob.model_validate(JOB))
    kept = record_path(scan).read_text()
    monkeypatch.setattr(base, "merge_sfile", lambda *args, **kwargs: None)
    changed = {**JOB, "columns": [{**JOB["columns"][0], "expr": "a * 3"}]}
    with pytest.raises(RuntimeError, match="nothing was changed"):
        run(ScalarJob.model_validate(changed))
    assert record_path(scan).read_text() == kept


def test_the_record_comes_before_any_other_output(scan, monkeypatch):
    analysis = scan.parent.parent / "analysis"
    before = sorted(p for p in analysis.rglob("*") if p.is_file())
    seen = []
    real = base.write_recipe_record

    def spy(*args):
        seen.append(sorted(p for p in analysis.rglob("*") if p.is_file()))
        return real(*args)

    monkeypatch.setattr(base, "write_recipe_record", spy)
    run(AnalysisRecipe.model_validate(RECIPE))
    assert seen == [before]


def test_a_record_that_cannot_be_written_costs_only_itself(scan):
    record_path(scan).mkdir(parents=True)  # the write meets a directory
    analyzer = run(AnalysisRecipe.model_validate(RECIPE))
    assert analyzer.outcome.product_write_failures == 1
    table = pd.read_csv(scan.parent.parent / "analysis" / "s12.txt", sep="\t")
    assert len(table.columns) > 3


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
