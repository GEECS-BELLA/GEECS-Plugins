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
    assert record["recipe"] == RECIPE
    assert "engine_files" not in record
    # what was saved runs again as it is
    AnalysisRecipe.model_validate(record["recipe"])


def test_a_scalar_job_saves_its_formulas(scan):
    run(ScalarJob.model_validate(JOB))
    record = json.loads(record_path(scan).read_text())
    assert record["recipe"]["columns"] == JOB["columns"]


def test_a_rerun_replaces_the_record_and_a_run_without_data_keeps_it(scan):
    run(AnalysisRecipe.model_validate(RECIPE))
    changed = {**RECIPE, "steps": [{"step": "background_constant", "level": 9.0}]}
    run(AnalysisRecipe.model_validate(changed))
    kept = record_path(scan).read_text()
    assert json.loads(kept)["recipe"]["steps"] == changed["steps"]
    with pytest.raises(DataUnavailableWarning):
        run(AnalysisRecipe.model_validate({**RECIPE, "device": "Absent"}))
    assert record_path(scan).read_text() == kept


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
