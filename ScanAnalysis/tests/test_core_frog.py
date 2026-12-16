"""FROG on the core route: the host builds the retriever, scalars persist, lineouts sit beside each shot."""

from __future__ import annotations

import importlib
import json
import textwrap
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from geecs_data_utils import ScanPaths, ScanTag
from geecs_data_utils.testing import make_scan_folder, write_sfile
from geecs_data_utils.io.scan_stack import ShotRef
from geecs_schemas.analysis import AnalysisRecipe

import scan_analysis.base as base
from geecs_analysis.measures.beam import BeamSpec
from geecs_analysis.measures.frog import FrogSpec
from scan_analysis import core_services, core_workers
from scan_analysis.core_analyzer import CoreScanAnalyzer
from scan_analysis.core_sink import shot_table_path

TAG = ScanTag(year=2026, month=1, day=1, number=1, experiment="Test")
SHOTS = 6
LEGACY_COLUMNS = [
    "time_fs",
    "temporal_intensity",
    "temporal_phase",
    "wavelength_nm",
    "spectral_intensity",
    "spectral_phase",
]

# The retriever travels to spawned pool workers, which import its module by
# name, so it lives in a real module on sys.path (see GEECS-Analysis's
# test_engine_pool). Its time and wavelength grids differ in length, as the
# DLL's do, so the table's padding is exercised.
HELPER = textwrap.dedent(
    '''
    """A picklable stand-in for FrogDllRetrieval."""
    import numpy as np


    class Result:
        def __init__(self, trace):
            total = float(trace.sum())
            self.temporal_fwhm = total % 97.0
            self.spectral_fwhm = float(trace.max())
            self.frog_error = 1.0 / (1.0 + total)
            self.num_iterations = 11
            self.retrieved_trace = trace[:6, :6] * 2.0
            self.time = np.linspace(-10.0, 10.0, 5)
            self.temporal_intensity = np.linspace(0.0, 1.0, 5) + total
            self.temporal_phase = np.zeros(5)
            self.wavelength = np.linspace(399.0, 401.0, 8)
            self.spectral_intensity = np.ones(8)
            self.spectral_phase = np.linspace(-1.0, 1.0, 8)
            self.tw_per_joule = 2.5


    class Retriever:
        def retrieve_pulse(self, trace, **parameters):
            return Result(trace)
    '''
)


@pytest.fixture
def helper(tmp_path, monkeypatch):
    (tmp_path / "frog_host_helper.py").write_text(HELPER)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    module = importlib.import_module("frog_host_helper")
    monkeypatch.setitem(
        core_services.SERVICE_FACTORIES, "frog", lambda data_dir: module.Retriever()
    )
    yield module
    monkeypatch.delitem(importlib.sys.modules, "frog_host_helper", raising=False)


def document(**scan) -> AnalysisRecipe:
    return AnalysisRecipe.model_validate(
        {
            "device": "Camera",
            "input": {"kind": "camera", "file_tail": ".npy"},
            "measure": {"kind": "frog", "max_iterations": 300},
            "scan": {"save": False, **scan},
            "figure": {"imshow": {"vmin": 0}, "fig": {"dpi": 150}},
            "summaries": [
                {"kind": "image_grid", "panel_size": [6.0, 6.0]},
                {"kind": "average"},
            ],
        }
    )


def build_scan(base_dir: Path) -> Path:
    scan = make_scan_folder(
        ScanPaths.get_scan_folder_path(tag=TAG, base_directory=base_dir),
        devices=["Camera"],
        scan_info='[Scan Info]\nScan No = "1"\nScan Parameter = "noscan"\n',
    )
    device = scan / "Camera"
    for shot in range(1, SHOTS + 1):
        np.save(
            device / f"Scan001_Camera_{shot:03d}.npy",
            np.full((10, 12), shot, dtype=np.uint16),
        )
    write_sfile(
        scan, pd.DataFrame({"Shotnumber": range(1, SHOTS + 1), "Bin #": [1] * SHOTS})
    )
    return scan


def run(monkeypatch, base_dir: Path, doc) -> Path:
    scan = build_scan(base_dir)
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=base_dir))
    analyzer = CoreScanAnalyzer(doc, id="Camera", priority=1)
    try:
        analyzer.run_analysis(TAG)
    finally:
        analyzer.cleanup()
    return scan


def test_a_frog_diagnostic_builds_on_the_core():
    from scan_analysis.config import create_scan_analyzer

    assert isinstance(create_scan_analyzer(document()), CoreScanAnalyzer)


def test_scalars_persist_and_each_shot_gets_its_legacy_lineout_table(
    tmp_path, monkeypatch, helper
):
    scan = run(monkeypatch, tmp_path, document())
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    for key in (
        "temporal_fwhm",
        "spectral_fwhm",
        "frog_error",
        "frog_iterations",
        "tw_per_joule",
    ):
        assert f"Camera_{key}" in rows.columns
    assert rows["Camera_frog_iterations"].tolist() == [11.0] * SHOTS
    np.testing.assert_allclose(
        rows["Camera_spectral_fwhm"], np.arange(1, SHOTS + 1, dtype=float)
    )
    device = scan / "Camera"
    for shot in range(1, SHOTS + 1):
        table = pd.read_csv(
            device / f"Scan001_Camera_{shot:03d}_retrieved_lineouts.tsv",
            sep="\t",
            float_precision="round_trip",
        )
        assert list(table.columns) == LEGACY_COLUMNS
        assert len(table) == 8
        expected = helper.Result(np.full((10, 12), shot, dtype=np.float64))
        np.testing.assert_array_equal(table["time_fs"][:5], expected.time)
        assert table["time_fs"][5:].isna().all()
        np.testing.assert_array_equal(
            table["temporal_intensity"][:5], expected.temporal_intensity
        )
        np.testing.assert_array_equal(table["wavelength_nm"], expected.wavelength)
    # save: false writes no products; the only analysis files are the scalars.
    written = sorted(
        p.relative_to(scan.parent.parent / "analysis").as_posix()
        for p in (scan.parent.parent / "analysis").rglob("*")
        if p.is_file()
    )
    (record,) = [name for name in written if "_recipe_" in name]
    assert written == ["Scan001/Scan001_Camera.txt", record, "s1.txt"]
    # and the run's record lists the tables written beside the raw shots
    outputs = json.loads((scan.parent.parent / "analysis" / record).read_text())[
        "outputs"
    ]
    assert sum(name.startswith("scans/Scan001/") for name in outputs) == SHOTS


def test_a_pooled_frog_run_writes_what_the_serial_run_writes(
    tmp_path, monkeypatch, helper, caplog
):
    import logging

    monkeypatch.setattr(core_workers, "MIN_UNITS_FOR_POOL", 1)
    monkeypatch.setattr(CoreScanAnalyzer, "worker_cap", 2)
    recipe = document()
    pooled = recipe.model_copy(
        update={"scan": recipe.scan.model_copy(update={"workers": 2})}
    )
    serial_scan = run(monkeypatch, tmp_path / "serial", recipe)
    with caplog.at_level(logging.INFO, logger="scan_analysis.core_analyzer"):
        pooled_scan = run(monkeypatch, tmp_path / "pooled", pooled)
    assert any(r.getMessage().endswith("units, 2 workers") for r in caplog.records)

    def outputs(scan: Path) -> dict[str, str]:
        root = scan.parent.parent
        return {
            p.relative_to(root).as_posix(): p.read_text()
            for p in sorted(root.rglob("*.t*"))
            if p.suffix in {".tsv", ".txt"}
        }

    assert outputs(serial_scan) == outputs(pooled_scan)
    assert len([k for k in outputs(pooled_scan) if k.endswith(".tsv")]) == SHOTS


def test_services_are_built_only_for_a_measure_that_names_one(monkeypatch):
    built = []
    monkeypatch.setitem(
        core_services.SERVICE_FACTORIES,
        "frog",
        lambda data_dir: built.append(1) or "retriever",
    )
    assert core_services.services_for(BeamSpec()) == {}
    assert core_services.services_for(FrogSpec()) == {"frog": "retriever"}
    assert built == [1]
    monkeypatch.delitem(core_services.SERVICE_FACTORIES, "frog")
    with pytest.raises(LookupError, match="does not provide"):
        core_services.services_for(FrogSpec())


def test_a_host_without_the_dll_fails_when_the_run_is_prepared(tmp_path, monkeypatch):
    def unconfigured(data_dir):
        raise FileNotFoundError("frog_dll_path not found in config.ini")

    monkeypatch.setitem(core_services.SERVICE_FACTORIES, "frog", unconfigured)
    scan = build_scan(tmp_path)
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=tmp_path))
    analyzer = CoreScanAnalyzer(document(), id="Camera", priority=1)
    with pytest.raises(FileNotFoundError, match="frog_dll_path"):
        analyzer.run_analysis(TAG)
    assert not list((scan / "Camera").glob("*.tsv"))


def test_shot_table_paths_sit_beside_the_file_or_the_stack():
    assert shot_table_path(Path("/d/Dev/Scan001_Dev_004.png"), 4, "t") == Path(
        "/d/Dev/Scan001_Dev_004_t.tsv"
    )
    assert shot_table_path(ShotRef("/d/scans/Scan007/Dev/Dev.h5", 3), 4, "t") == Path(
        "/d/scans/Scan007/Dev/Scan007_Dev_004_t.tsv"
    )
    with pytest.raises(ValueError, match="ScanNNN"):
        shot_table_path(ShotRef("/d/Dev/Dev.h5", 3), 4, "t")
    with pytest.raises(ValueError):
        shot_table_path(Path("/d/x.png"), 1, "../escape")


def test_a_per_request_view_never_starts_the_dll_but_the_explicit_preview_does(
    monkeypatch, helper
):
    from geecs_analysis.engine.compiled import UnsupportedRecipe

    from scan_analysis.core_inputs import ServicesNotRequested
    from scan_analysis.core_preview import prepare_document, preview_frame

    built = []

    def factory(data_dir):
        built.append(1)
        return helper.Retriever()

    monkeypatch.setitem(core_services.SERVICE_FACTORIES, "frog", factory)
    # The portal's shot browser prepares without services: refused as an
    # unported recipe, so it keeps its old route (which refuses FROG too).
    with pytest.raises(ServicesNotRequested) as refused:
        prepare_document(document())
    assert isinstance(refused.value, UnsupportedRecipe)
    assert built == []
    # The editor's preview is an explicit request: the retrieval runs.
    figure = preview_frame(document(), np.full((10, 12), 3, dtype=np.uint16))
    assert built == [1]
    assert figure.axes


@pytest.mark.parametrize("stack", [False, True])
def test_a_written_table_maps_back_to_its_shot(tmp_path, stack):
    """A follow-on recipe reading the tables (input ``folder``) finds each one."""
    from geecs_data_utils.frames import Axis, Frame
    from geecs_data_utils.shot_files import map_shot_files

    from geecs_analysis.measurement import Measurement
    from scan_analysis.core_sink import write_shot_table

    device = tmp_path / "scans" / "Scan007" / "Dev"
    device.mkdir(parents=True)  # fixture acquisition
    time = Axis(np.linspace(-1.0, 1.0, 4), label="time", unit="fs")
    measurement = Measurement(
        scalars={},
        frame=Frame.from_array(np.zeros((2, 2))),
        extras={"temporal_intensity": Frame.from_array(np.ones(4), axes=(time,))},
    )
    rows = pd.DataFrame({"Shotnumber": [1, 2], "Dev acq_timestamp": [11.5, 12.5]})
    for shot, ts in ((1, 11.5), (2, 12.5)):
        if stack:
            reference = ShotRef(device / "Dev.h5", shot - 1)
        else:
            reference = device / f"Dev_{ts}.png"
        write_shot_table(measurement, reference, shot, "retrieved_lineouts")
    mapped = map_shot_files(
        device, rows, device="Dev", file_tail="_retrieved_lineouts.tsv"
    )
    assert sorted(mapped) == [1, 2]
    assert all(
        path.name.endswith("_retrieved_lineouts.tsv") for path in mapped.values()
    )


def test_a_stack_table_maps_back_through_the_announced_shot(tmp_path):
    """Scan mode: a rewind leaves the announced shot ahead of ``Shotnumber``."""
    from geecs_data_utils.frames import Axis, Frame
    from geecs_data_utils.shot_files import map_shot_files

    from geecs_analysis.measurement import Measurement
    from scan_analysis.core_scan import file_numbers
    from scan_analysis.core_sink import write_shot_table

    device = tmp_path / "scans" / "Scan007" / "Dev"
    device.mkdir(parents=True)  # fixture acquisition
    time = Axis(np.linspace(-1.0, 1.0, 4), label="time", unit="fs")
    # Shot 4's announced cell is blank: its name could only collide.
    rows = pd.DataFrame(
        {"Shotnumber": [1, 2, 3, 4], "Announced Shot": [2, 3, 4, np.nan]}
    )
    numbers = file_numbers(rows)
    for shot in (1, 2, 3, 4):
        measurement = Measurement(
            scalars={},
            frame=Frame.from_array(np.zeros((2, 2))),
            extras={
                "temporal_intensity": Frame.from_array(
                    np.full(4, float(shot)), axes=(time,)
                )
            },
        )
        reference = ShotRef(device / "Dev.h5", shot - 1)
        if shot == 4:
            with pytest.raises(ValueError, match="no announced shot"):
                write_shot_table(
                    measurement, reference, shot, "retrieved_lineouts", numbers
                )
            continue
        write_shot_table(measurement, reference, shot, "retrieved_lineouts", numbers)
    mapped = map_shot_files(
        device, rows, device="Dev", file_tail="_retrieved_lineouts.tsv"
    )
    assert sorted(mapped) == [1, 2, 3]
    for shot, path in mapped.items():
        table = pd.read_csv(path, sep="\t")
        assert (table["temporal_intensity"] == shot).all(), "each row reads its own"
