"""The frog_transfer tool: two FROGs' -spectrum tables in, a transfer table out."""

from __future__ import annotations

import json

import numpy as np
import pytest
from geecs_data_utils.io.tables import read_table

from scan_analysis.tools import frog_transfer


def _write_tables(folder, phases, lam, intensity):
    folder.mkdir(parents=True)
    tag = "_corrected" if folder.name.endswith("-corrected") else ""
    for shot, phase in enumerate(phases, start=1):
        rows = "\n".join(f"{a}\t{b}\t{c}" for a, b, c in zip(lam, intensity, phase))
        (folder / f"Scan001_{folder.name}_{shot:03d}.txt").write_text(
            f"wavelength [nm]\tspectral_intensity{tag} [norm.]\tspectral_phase{tag} [rad]\n"
            + rows
            + "\n"
        )


def _gdd(table):
    w = table.floats("wavelength_nm")
    xw = 2.0 * np.pi * 299.792458 * (1 / w - 1 / 805.0)
    return 2.0 * np.polyfit(xw, table.floats("phase_rad"), 2)[0]


def test_the_wanted_frog_is_read_corrected_and_the_measured_as_retrieved(
    tmp_path, capsys
):
    """The vacuum pulse is the wanted FROG's corrected one; the measured FROG's is as retrieved."""
    lam = np.linspace(760.0, 850.0, 200)
    x = 2.0 * np.pi * 299.792458 * (1 / lam - 1 / 805.0)
    intensity = np.exp(-(((lam - 805.0) / 18.0) ** 2))
    rng = np.random.default_rng(1)
    common = [0.5 * rng.normal(0, 50) * x**2 for _ in range(8)]
    analysis = tmp_path / "26_0101" / "analysis" / "Scan001"
    scan = tmp_path / "26_0101" / "scans" / "Scan001"
    scan.mkdir(parents=True)
    # wanted: retrieved carries a +250 fs² window, the corrected one does not
    _write_tables(analysis / "A-spectrum", [c + 0.5 * 370 * x**2 for c in common], lam, intensity)  # fmt: skip
    _write_tables(analysis / "A-spectrum-corrected", [c + 0.5 * 120 * x**2 for c in common], lam, intensity)  # fmt: skip
    # measured: as retrieved, and a corrected decoy (an older table applied)
    _write_tables(analysis / "B-spectrum", common, lam, intensity)
    _write_tables(analysis / "B-spectrum-corrected", [c + 0.5 * 100 * x**2 for c in common], lam, intensity)  # fmt: skip
    out = tmp_path / "t.tsv"
    frog_transfer.main(
        [str(scan), "--wanted", "A", "--measured", "B", "--out", str(out)]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["wanted_tables"] == "A-spectrum-corrected"
    assert summary["measured_tables"] == "B-spectrum"
    assert _gdd(read_table(out)) == pytest.approx(120.0, rel=1e-3)


def test_the_tool_writes_a_table_the_measure_reads(tmp_path, capsys):
    lam = np.linspace(760.0, 850.0, 200)
    x = 2.0 * np.pi * 299.792458 * (1 / lam - 1 / 805.0)
    intensity = np.exp(-(((lam - 805.0) / 18.0) ** 2))
    rng = np.random.default_rng(0)
    common = [0.5 * rng.normal(0, 50) * x**2 for _ in range(12)]
    static = 0.5 * 120.0 * x**2
    day = tmp_path / "26_0101"
    scan = day / "scans" / "Scan001"
    scan.mkdir(parents=True)
    _write_tables(day / "analysis" / "Scan001" / "B-spectrum", common, lam, intensity)
    _write_tables(
        day / "analysis" / "Scan001" / "A-spectrum",
        [c + static for c in common],
        lam,
        intensity,
    )
    out = tmp_path / "transfer.tsv"
    assert (
        frog_transfer.main(
            [str(scan), "--wanted", "A", "--measured", "B", "--out", str(out)]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["shots"] == 12 and summary["flipped"] == 0
    table = read_table(out)
    assert table.columns == ("wavelength_nm", "phase_rad", "amplitude_ratio")
    w = table.floats("wavelength_nm")
    xw = 2.0 * np.pi * 299.792458 * (1 / w - 1 / 805.0)
    assert 2.0 * np.polyfit(xw, table.floats("phase_rad"), 2)[0] == pytest.approx(
        120.0, rel=1e-3
    )


def test_the_tool_creates_no_folder(tmp_path):
    with pytest.raises(SystemExit, match="creates no folders"):
        frog_transfer.main(
            [
                str(tmp_path),
                "--wanted",
                "A",
                "--measured",
                "B",
                "--out",
                str(tmp_path / "no" / "t.tsv"),
            ]
        )
    assert not (tmp_path / "no").exists()


def test_the_tool_refuses_to_overwrite_a_table(tmp_path):
    out = tmp_path / "t.tsv"
    out.write_text("old\n")
    with pytest.raises(SystemExit, match="--replace"):
        frog_transfer.main(
            [str(tmp_path), "--wanted", "A", "--measured", "B", "--out", str(out)]
        )
    assert out.read_text() == "old\n"


def test_stale_corrected_tables_are_refused(tmp_path):
    """Corrected tables older than the retrieved ones are leftovers of an earlier run."""
    import os

    lam = np.linspace(760.0, 850.0, 50)
    intensity = np.exp(-(((lam - 805.0) / 18.0) ** 2))
    analysis = tmp_path / "26_0101" / "analysis" / "Scan001"
    scan = tmp_path / "26_0101" / "scans" / "Scan001"
    scan.mkdir(parents=True)
    _write_tables(analysis / "A-spectrum-corrected", [0 * lam] * 3, lam, intensity)
    _write_tables(analysis / "A-spectrum", [0 * lam] * 3, lam, intensity)
    _write_tables(analysis / "B-spectrum", [0 * lam] * 3, lam, intensity)
    for path in (analysis / "A-spectrum-corrected").glob("*.txt"):
        os.utime(path, (1.0, 1.0))  # written long before the retrieved ones
    with pytest.raises(ValueError, match="leftovers"):
        frog_transfer.transfer_for_scan(scan, "A", "B")
