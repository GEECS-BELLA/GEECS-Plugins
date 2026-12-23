"""The per-shot tables of the FROG and spectrometer measures, run over a scan and read back.

Each measure runs on its own module's synthetic scan. The numbers read back,
through the Data Portal's loader and as a recipe's ``analysis:`` input, are
held to the measurement the run handed the writer.
"""

from __future__ import annotations

import importlib.util
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from geecs_analysis.measurement import Measurement
from geecs_analysis.registry import AnalysisImage, AnalysisTable
from geecs_data_utils import ScanPaths
from geecs_data_utils.frames import Axis, Frame
from geecs_data_utils.io.shot_traces import load_row_trace, read_text_table
from geecs_schemas.analysis import AnalysisRecipe

import scan_analysis.base as base
from scan_analysis import core_analyzer, core_services, core_workers
from scan_analysis import core_sink
from scan_analysis.core_sink import write_analysis_table
from scan_analysis.core_source import prepare_source

_ROOT = Path(__file__).parents[2]


def _load(path: Path):
    """Another test module, for its synthetic scans (the suite's import mode has no path)."""
    spec = importlib.util.spec_from_file_location(f"helper_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


frog = _load(_ROOT / "ScanAnalysis/tests/test_core_frog.py")
ptycho = _load(_ROOT / "ScanAnalysis/tests/test_core_frog_ptycho.py")
magspec = _load(_ROOT / "ScanAnalysis/tests/test_core_magspec.py")
columns = _load(_ROOT / "GEECS-Analysis/tests/test_magspec_columns.py")

SPECTRUM = ("wavelength [nm]", "spectral_intensity [norm.]", "spectral_phase [rad]")
#: Each measure's tables: the header, by folder.
TABLES = {
    "frog": {
        "Camera-spectrum": SPECTRUM,
        "Camera-temporal": (
            "time [fs]",
            "temporal_intensity [norm.]",
            "temporal_phase [rad]",
        ),
    },
    "frog_ptycho": {
        "FROG-spectrum": SPECTRUM,
        "FROG-temporal": ("time [fs]", "power_tw_per_j [TW/J]", "temporal_phase [rad]"),
    },
    "magspec_columns": {
        "Camera-energy_per_column": (
            "x [px]",
            "Energy [MeV]",
            "p/B [MeV/c/T]",
            "Column sum [counts]",
            "Spectrum [counts/MeV]",
        ),
    },
    "magspec": {"TestCam-interpSpec": ("Energy [MeV]", "Charge Density [pC/MeV]")},
}


def columns_scan(base_dir: Path) -> Path:
    scan = frog.build_scan(base_dir)
    for path in (scan / "Camera").iterdir():
        np.save(path, columns.beam())
    return scan


def columns_recipe(root: Path, camera: str, output: str = "Camera") -> AnalysisRecipe:
    root.mkdir(exist_ok=True)
    document = columns.recipe(
        columns.write_tables(root), camera, field_column=None, field_t=0.8
    ).model_dump(exclude_none=True)
    document.update(device="Camera", output_name=output, scan={"save": False})
    document["input"]["file_tail"] = ".npy"
    return AnalysisRecipe.model_validate(document)


def frog_retriever(data_dir):
    namespace: dict = {}
    exec(frog.HELPER, namespace)
    return namespace["Retriever"]()


def case(measure: str, tmp_path: Path) -> tuple[Path, AnalysisRecipe, object]:
    """``(scan, recipe, tag)``: the measure's scan, and its recipe with ``save`` off."""
    if measure == "frog":
        return frog.build_scan(tmp_path), frog.document(), frog.TAG
    if measure == "magspec_columns":
        recipe = columns_recipe(tmp_path / "tables", "SideCam")
        return columns_scan(tmp_path), recipe, frog.TAG
    if measure == "magspec":
        recipe = magspec.diagnostic(None, dark=False, save=False)
        return magspec.build_scan(tmp_path), recipe, magspec.TAG
    recipe = ptycho.document(compressor=False, iterations=10, constrained=False)
    recipe = recipe.model_copy(
        update={"inputs": {}, "scan": recipe.scan.model_copy(update={"save": False})}
    )
    return ptycho.build_scan(tmp_path, noscan=True), recipe, ptycho.TAG


@pytest.fixture
def analyze(tmp_path, monkeypatch):
    """Run a recipe; the measurements it gave the table writer, by ``(folder, shot)``."""
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=tmp_path))
    monkeypatch.setitem(core_services.SERVICE_FACTORIES, "frog", frog_retriever)
    given: dict = {}

    def spy(measurement, table, folder, shot, *args):
        given[folder.name, shot] = (measurement, table)
        return write_analysis_table(measurement, table, folder, shot, *args)

    monkeypatch.setattr(core_analyzer, "write_analysis_table", spy)

    def run(recipe, tag) -> dict:
        given.clear()
        analyzer = core_analyzer.CoreScanAnalyzer(recipe, id="Diag", priority=1)
        try:
            analyzer.run_analysis(tag)
            assert analyzer.outcome.verdict()[:2] == ("done", False)
        finally:
            analyzer.cleanup()
        return dict(given)

    return run


def listing(scan: Path) -> dict[str, bytes]:
    return {
        path.relative_to(scan).as_posix(): path.read_bytes() if path.is_file() else b""
        for path in scan.rglob("*")
    }


def line(folder: str, **inp) -> AnalysisRecipe:
    loading = {"data_type": "tsv", **inp.pop("loading", {})}
    return AnalysisRecipe.model_validate(
        {
            "device": "Second",
            "input": {"kind": "line", "folder": folder, "loading": loading, **inp},
            "measure": {"kind": "line"},
            "scan": {"save": False},
        }
    )


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("measure", TABLES)
def test_a_run_leaves_the_scan_folder_as_acquired_and_its_tables_read_back(
    tmp_path, analyze, monkeypatch, measure, save
):
    """The tables are written whatever ``save`` says; nothing goes into ``scans/``.

    A saving run uses two workers, but ``frog``'s, whose fake does not pickle.
    """
    scan, recipe, tag = case(measure, tmp_path)
    acquired = listing(scan)
    monkeypatch.setattr(core_workers, "MIN_UNITS_FOR_POOL", 1)
    monkeypatch.setattr(core_analyzer.CoreScanAnalyzer, "worker_cap", 2)
    workers = 2 if save and measure != "frog" else 1
    options = recipe.scan.model_copy(update={"save": save, "workers": workers})
    given = analyze(recipe.model_copy(update={"scan": options}), tag)
    assert listing(scan) == acquired
    analysis = scan.parent.parent / "analysis" / scan.name
    saved = {recipe.device, *(["TestCam-interp"] if measure == "magspec" else [])}
    folders = set(TABLES[measure]) | (saved if save else set())
    assert {p.name for p in analysis.iterdir() if p.is_dir()} == folders
    rows = pd.DataFrame({"Shotnumber": range(1, 7)})
    for folder, header in TABLES[measure].items():
        files = sorted((analysis / folder).iterdir())
        assert [p.name for p in files] == [
            f"{scan.name}_{folder}_{shot:03d}.txt" for shot in range(1, 7)
        ]
        assert read_text_table(files[0])[0] == header
        measurement, table = given[folder, 2]
        for channel, key in enumerate(table.columns):
            extra = measurement.extras[key]
            expected = np.column_stack([extra.axes[0].values, extra.data])
            for reference, column, fraction in table.undefined_below:
                if reference == key:
                    level = measurement.extras[column].data
                    expected[level < fraction * level.max(), 1] = np.nan
            drawn = load_row_trace(scan, rows, f"analysis:{folder}", 2, channel)
            source = prepare_source(
                line(f"analysis:{folder}", loading={"y_column": channel + 1}),
                scan,
                rows,
            )
            for found in (drawn.result.data, source.load(2)):
                np.testing.assert_allclose(found, expected, rtol=1e-8)


def test_two_cameras_energy_tables_stitch_into_one_spectrum(tmp_path, analyze):
    scan = columns_scan(tmp_path)
    parts = []
    for camera in ("SideCam", "FrontCam"):
        given = analyze(columns_recipe(tmp_path / "tables", camera, camera), frog.TAG)
        extras = given[f"{camera}-energy_per_column", 3][0].extras
        parts.append(np.column_stack([extras["energy"].data, extras["density"].data]))
    joined = np.concatenate(parts)
    recipe = line(
        "analysis:SideCam-energy_per_column",
        siblings=["analysis:FrontCam-energy_per_column"],
        loading={"x_column": 1, "y_column": 4},
    )
    rows = pd.DataFrame({"Shotnumber": range(1, 7)})
    np.testing.assert_allclose(
        prepare_source(recipe, scan, rows).load(3),
        joined[joined[:, 0].argsort(kind="stable")],
        rtol=1e-8,
    )


def test_the_spectral_phase_recipe_reads_the_frog_spectrum_table(tmp_path, analyze):
    scan, recipe, tag = case("frog", tmp_path)
    analyze(recipe, tag)
    loading = {"y_column": 2, "auxiliary_columns": {"weights": 1}}
    follow = line("analysis:Camera-spectrum", loading=loading).model_dump()
    follow["measure"] = {
        "kind": "frog_spectral_phase",
        "fit_order": 1,
        "reference_wavelength_nm": 400.0,
        "sign_reference_order": None,
    }
    analyze(AnalysisRecipe.model_validate(follow), tag)
    sfile = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    # The helper's phase runs 2 rad over 2 nm at 400 nm: d(phase)/d(omega).
    assert sfile["Second_gd_fs"].to_numpy() == pytest.approx(-84.94, rel=1e-3)


def test_an_optional_column_is_written_when_the_measurement_has_it(tmp_path):
    table = AnalysisTable("-t", ("a",), optional_columns=("b",))
    axis = Axis(np.arange(3.0), "px", "x")
    extras = {key: Frame.from_array(np.ones(3), axes=(axis,)) for key in ("a", "b")}
    folder = tmp_path / "analysis" / "Scan001" / "D-t"
    for keys in (("a",), ("a", "b")):
        held = {key: extras[key] for key in keys}
        path = write_analysis_table(
            Measurement({}, extras["a"], extras=held), table, folder, 1
        )
        assert read_text_table(path)[0] == ("x [px]", *(f"{key} []" for key in keys))


@pytest.mark.parametrize("writer", ["table", "image", "stack"])
def test_no_writer_takes_a_folder_in_the_scan(tmp_path, writer):
    """``scans/ScanNNN`` is named as ``analysis/ScanNNN`` is, and is refused."""
    folder = tmp_path / "scans" / "Scan001" / "D-t"
    held = Measurement({}, Frame.from_array(np.ones((2, 2))), extras={"a": Frame.from_array(np.ones(3))})  # fmt: skip
    with pytest.raises(ValueError, match="not under an analysis/ScanNNN folder"):
        if writer == "table":
            write_analysis_table(held, AnalysisTable("-t", ("a",)), folder, 1)
        elif writer == "image":
            core_sink.write_analysis_image(held, AnalysisImage("-t"), folder, 1)
        else:
            core_sink.AnalysisImageStack(folder)
    assert not (tmp_path / "scans").exists()
