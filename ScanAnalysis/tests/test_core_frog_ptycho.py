"""The pure-Python FROG on the core route: every shot retrieved, the compressor fit optional.

A synthetic compressor scan is written in the GEECS layout — GRENOUILLE
frames made from the grating-pair model at three stage positions, two shots
each — and run through ``CoreScanAnalyzer``. Every shot is retrieved
(scalars in the s-file, lineouts beside the shot); the ``frog_compressor``
summary gets its spectrum table from the configs root through the prepared
recipe and writes its fit beside its figure. The same recipe on a noscan
skips the summary with a note and still retrieves every shot.
"""

from __future__ import annotations

import importlib.util
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from geecs_data_utils import ScanPaths, ScanTag
from geecs_data_utils.config_roots import scan_analysis_config
from geecs_data_utils.testing import make_scan_folder, write_sfile
from geecs_schemas.analysis import AnalysisRecipe

import scan_analysis.base as base
from scan_analysis.core_analyzer import CoreScanAnalyzer
from scan_analysis.core_sink import shot_table_path
from geecs_data_utils.io.shot_traces import column_name, read_text_table, trace_device

_HELPER = Path(__file__).parents[2] / "GEECS-Analysis" / "tests" / "synthetic_frog.py"
_spec = importlib.util.spec_from_file_location("synthetic_frog", _HELPER)
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

TAG = ScanTag(year=2026, month=1, day=1, number=1, experiment="Test")
STAGE_COLUMN = "STAGE-Compressor Position.Axis 1 Alias:Compression"
POSITIONS = (4.8, 5.0, 5.2)
STAGE0, COEFFS = 5.03, (2.0e4, 1.0e5)
N, BIN_DELAY = 64, 4
CALIBRATION = {
    "delay_fs_per_pixel": 2.0,
    "sh_nm_per_pixel": -0.085,
    "sh_nm_at_pixel0": 437.7,
    "lambda0_nm": synth.CARRIER_NM,
}
DT = BIN_DELAY * CALIBRATION["delay_fs_per_pixel"]


def direction_reference() -> dict:
    """The measure's reference from the scan's own model: stage0, input phase, rates."""
    model = synth.compressor_scan(
        [STAGE0], stage0=STAGE0, coeffs=COEFFS, n=N, dt_fs=DT
    )[1]
    gdd_rate, tod_rate = model.stage_rates()
    return {
        "reference_tod_fs3": COEFFS[0], "reference_fod_fs4": COEFFS[1],
        "stage_column": STAGE_COLUMN, "stage0_mm": STAGE0,
        "gdd_fs2_per_mm": gdd_rate, "tod_fs3_per_mm": tod_rate,
    }  # fmt: skip


def document(
    *,
    compressor: bool = True,
    direction: bool = False,
    iterations: int = 30,
    constrained: bool = True,
    window: bool = False,
) -> AnalysisRecipe:
    summaries = [{"kind": "average"}]
    if compressor:
        summaries.append(
            {
                "kind": "frog_compressor",
                "stage_variable": "STAGE-Compressor:Position.Axis 1",
                "spectrum": "spectrum",
                "groove_density_per_mm": synth.PAIR.groove_density_per_mm,
                "alpha_deg": synth.PAIR.alpha_deg,
                "separation_m": synth.PAIR.separation_m,
                "design_wavelength_nm": synth.PAIR.design_wavelength_nm,
                "beta_offset_deg": synth.BETA_OFFSET_DEG,
            }
        )
    return AnalysisRecipe.model_validate(
        {
            "device": "FROG",
            "input": {"kind": "camera", "file_tail": ".npy"},
            "inputs": {"spectrum": {"table": "calibrations/frog/spectrum.tsv"}},
            "steps": [
                {"step": "frog_grid", "n": N, "bin_delay": BIN_DELAY, **CALIBRATION}
            ],
            "measure": {
                "kind": "frog_ptycho",
                "iterations": iterations,
                "spectrum": "spectrum" if constrained else None,
                **(direction_reference() if direction else {}),
                **(
                    {"window_material": "MgF2_o", "window_thickness_mm": 12.7}
                    if window
                    else {}
                ),
            },
            "scan": {"save": True},
            "summaries": summaries,
        }
    )


@pytest.fixture
def configs(tmp_path, monkeypatch) -> Path:
    """The analysis-configs root with the fundamental spectrum the recipe binds."""
    root = tmp_path / "configs"
    table = synth.spectrum_table()
    path = root / "calibrations" / "frog" / "spectrum.tsv"
    path.parent.mkdir(parents=True)
    lines = ["\t".join(table.columns)] + ["\t".join(row) for row in table.rows]
    path.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(scan_analysis_config, "_base_dir", root)
    return root


def build_scan(base_dir: Path, *, noscan: bool) -> Path:
    stage = [p for p in POSITIONS for _ in range(2)]
    parameter = "noscan" if noscan else "STAGE-Compressor:Position.Axis 1"
    scan = make_scan_folder(
        ScanPaths.get_scan_folder_path(tag=TAG, base_directory=base_dir),
        devices=["FROG"],
        scan_info=f'[Scan Info]\nScan No = "1"\nScan Parameter = "{parameter}"\n',
    )
    traces_model = synth.compressor_scan(
        stage, stage0=STAGE0, coeffs=COEFFS, n=N, dt_fs=DT
    )[1]
    for shot, x in enumerate(stage, start=1):
        field = traces_model.field(x, STAGE0, COEFFS)
        frame = synth.camera_frame(
            field, DT, shape=(200, 800), centre_row=99.6, **CALIBRATION
        )
        np.save(scan / "FROG" / f"Scan001_FROG_{shot:03d}.npy", frame)
    write_sfile(
        scan,
        pd.DataFrame(
            {
                "Shotnumber": range(1, len(stage) + 1),
                "Bin #": [1] * len(stage)
                if noscan
                else [1 + i // 2 for i in range(len(stage))],
                STAGE_COLUMN: stage,
            }
        ),
    )
    return scan


def run(monkeypatch, base_dir: Path, doc, *, noscan: bool = False) -> Path:
    scan = build_scan(base_dir, noscan=noscan)
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=base_dir))
    analyzer = CoreScanAnalyzer(doc, id="FROG", priority=1)
    try:
        analyzer.run_analysis(TAG)
    finally:
        analyzer.cleanup()
    return scan


def test_every_shot_is_retrieved_and_the_compressor_is_fitted(
    tmp_path, monkeypatch, configs
):
    scan = run(monkeypatch, tmp_path, document())
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    errors = rows["FROG_frog_error"].to_numpy()
    assert errors.size == 6 and np.all(errors < 0.03)
    assert np.all(rows["FROG_frog_iterations"] > 15)
    # shot to shot: the duration follows the stage, and repeats within a bin
    fwhm = rows["FROG_temporal_fwhm"].to_numpy()
    assert np.allclose(fwhm[0::2], fwhm[1::2], rtol=0.02)
    assert np.ptp(fwhm[0::2]) > 2.0
    lineouts = pd.read_csv(shot_table_path(scan / "FROG" / "Scan001_FROG_001.npy", 1, "retrieved_lineouts"), sep="\t")  # fmt: skip
    # the legacy layout, which frog_spectral_phase recipes read by position
    assert list(lineouts.columns) == [
        "time_fs", "temporal_intensity", "temporal_phase", "wavelength_nm",
        "spectral_intensity", "spectral_phase", "power_tw_per_j",
    ]  # fmt: skip

    # The per-shot tables under analysis/, as the portal's reader sees them.
    day = scan.parent.parent
    for folder, columns in (
        (
            "FROG-spectrum",
            ("wavelength [nm]", "spectral_intensity [norm.]", "spectral_phase [rad]"),
        ),
        (
            "FROG-temporal",
            ("time [fs]", "power_tw_per_j [TW/J]", "temporal_phase [rad]"),
        ),
    ):
        device = trace_device(scan, f"analysis:{folder}")
        assert device.kind and device.channels == columns[1:]
        files = sorted((day / "analysis" / "Scan001" / folder).glob("*.txt"))
        assert [f.name for f in files] == [
            f"Scan001_{folder}_{k:03d}.txt" for k in range(1, 7)
        ]
        names, values = read_text_table(files[0])
        assert names == columns and values.shape == (N, 3)
        # read back as the portal labels them
        assert column_name(names[1]) == tuple(columns[1][:-1].split(" [", 1))
        # the phase is blank where there is no light, the intensity never
        assert np.isnan(values[:, 2]).any() and np.isfinite(values[:, 1]).all()
    names, values = read_text_table(files[0])
    # TW/J integrates over fs to 1 J = 1e3 TW fs; its peak is the scalar
    assert np.trapezoid(values[:, 1], values[:, 0]) == pytest.approx(1e3, rel=1e-3)
    assert values[:, 1].max() == pytest.approx(rows["FROG_tw_per_joule"][0], rel=1e-9)

    analysis = scan.parent.parent / "analysis" / "Scan001" / "FROG"
    sidecar = json.loads(
        next(analysis.rglob("*summary_frog_compressor*.json")).read_text()
    )
    assert sidecar["scalars"]["stage0_mm"] == pytest.approx(STAGE0, abs=0.01)
    assert sidecar["scalars"]["phi_3_fs3"] == pytest.approx(COEFFS[0], rel=0.2)
    assert sidecar["scalars"]["positions"] == 3
    assert next(analysis.rglob("*summary_frog_compressor*.png")).stat().st_size > 0


def test_a_window_writes_the_corrected_pulse_beside_the_retrieved_one(
    tmp_path, monkeypatch, configs
):
    """The plain columns and tables stay the retrieval; the corrected pulse is added."""
    plain_scan = run(monkeypatch, tmp_path / "plain", document(compressor=False))
    scan = run(
        monkeypatch, tmp_path / "window", document(compressor=False, window=True)
    )
    plain = pd.read_csv(plain_scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    for key in ("temporal_fwhm", "tw_per_joule", "spectral_fwhm", "edge_fraction"):
        np.testing.assert_array_equal(rows[f"FROG_{key}"], plain[f"FROG_{key}"])
        assert rows[f"FROG_{key}_corrected"].notna().all(), key
    assert not any(c.endswith("_corrected") for c in plain.columns)
    lineouts = pd.read_csv(shot_table_path(scan / "FROG" / "Scan001_FROG_001.npy", 1, "retrieved_lineouts"), sep="\t")  # fmt: skip
    assert list(lineouts.columns)[:7] == [
        "time_fs", "temporal_intensity", "temporal_phase", "wavelength_nm",
        "spectral_intensity", "spectral_phase", "power_tw_per_j",
    ]  # fmt: skip
    assert "spectral_phase_corrected" in lineouts.columns
    analysis = scan.parent.parent / "analysis" / "Scan001"
    for folder in ("FROG-spectrum", "FROG-temporal"):
        assert len(list((analysis / f"{folder}-corrected").glob("*.txt"))) == 6
        assert not (
            plain_scan.parent.parent / "analysis" / "Scan001" / f"{folder}-corrected"
        ).exists()
    names, _ = read_text_table(
        sorted((analysis / "FROG-spectrum-corrected").glob("*.txt"))[0]
    )
    assert names == (
        "wavelength [nm]",
        "spectral_intensity_corrected [norm.]",
        "spectral_phase_corrected [rad]",
    )
    # The run's record lists each per-shot table it wrote.
    (record,) = analysis.glob("*_recipe_*")
    tables = {
        p.relative_to(scan.parent.parent).as_posix()
        for p in analysis.glob("FROG-*/*.txt")
    }
    assert len(tables) == 24 and tables <= set(
        json.loads(record.read_text())["outputs"]
    )


def test_a_noscan_skips_the_fit_and_still_retrieves_every_shot(
    tmp_path, monkeypatch, configs
):
    scan = run(monkeypatch, tmp_path, document(), noscan=True)
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    assert rows["FROG_frog_error"].notna().sum() == 6
    analysis = scan.parent.parent / "analysis" / "Scan001" / "FROG"
    assert not list(analysis.rglob("*summary_frog_compressor*"))
    assert list(analysis.rglob("*average*"))


def test_without_the_summary_the_table_still_reaches_the_measure(
    tmp_path, monkeypatch, configs
):
    scan = run(monkeypatch, tmp_path, document(compressor=False))
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    assert rows["FROG_center_wavelength"].between(800, 815).all()


def test_a_compressor_scan_puts_every_shot_on_the_true_branch(
    tmp_path, monkeypatch, configs
):
    """GDD changes sign through stage0; the drifting reference follows it shot by shot."""
    scan = run(
        monkeypatch,
        tmp_path,
        document(direction=True, iterations=150, constrained=False),
    )
    stage = [p for p in POSITIONS for _ in range(2)]
    model = synth.compressor_scan(stage, stage0=STAGE0, coeffs=COEFFS, n=N, dt_fs=DT)[1]
    carrier = float(synth.frog_ptycho.angular_frequency(synth.CARRIER_NM))
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    assert np.all(rows["FROG_direction_overlap"] > 0.5)
    for shot, x in enumerate(stage, start=1):
        table = pd.read_csv(shot_table_path(scan / "FROG" / f"Scan001_FROG_{shot:03d}.npy", shot, "retrieved_lineouts"), sep="\t")  # fmt: skip
        omega = (
            2e-6 * np.pi * synth.frog_ptycho.C_LIGHT / table["wavelength_nm"].to_numpy()
            - carrier
        )
        lit = table["spectral_intensity"].to_numpy() > 0.05
        truth = model.phase(x, STAGE0, COEFFS)
        order = np.argsort(model.grid)
        expected = np.interp(omega[lit], model.grid[order], truth[order])
        got = table["spectral_phase"].to_numpy()[lit]
        w = table["spectral_intensity"].to_numpy()[lit]

        x = omega[lit]
        a, b = (
            v - np.polyval(np.polyfit(x, v, 1, w=np.sqrt(w)), x)
            for v in (got, expected)
        )
        assert (
            np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)) > 0.8
        ), shot


def test_the_compressor_summary_reports_the_reference_rates(
    tmp_path, monkeypatch, configs
):
    scan = run(monkeypatch, tmp_path, document())
    analysis = scan.parent.parent / "analysis" / "Scan001" / "FROG"
    scalars = json.loads(
        next(analysis.rglob("*summary_frog_compressor*.json")).read_text()
    )["scalars"]
    gdd_rate, tod_rate = (
        direction_reference()["gdd_fs2_per_mm"],
        direction_reference()["tod_fs3_per_mm"],
    )
    assert scalars["gdd_fs2_per_mm"] == pytest.approx(gdd_rate, rel=1e-6)
    assert scalars["tod_fs3_per_mm"] == pytest.approx(tod_rate, rel=1e-6)
