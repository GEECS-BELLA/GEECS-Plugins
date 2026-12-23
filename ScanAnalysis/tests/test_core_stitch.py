"""The line stitcher on the core route: the source joins sibling traces, as the legacy stitcher did (its tree pinned)."""

from __future__ import annotations

import json
import logging
import shutil
import pickle
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from geecs_analysis.measurement import Measurement
from geecs_analysis.registry import AnalysisTable
from geecs_data_utils import ScanPaths, ScanTag
from geecs_data_utils.frames import Axis, Frame
from geecs_data_utils.testing import make_scan_folder, write_sfile
from geecs_schemas.analysis import AnalysisRecipe

import scan_analysis.base as base
from scan_analysis import core_workers
from scan_analysis.config import create_scan_analyzer
from scan_analysis.core_analyzer import CoreScanAnalyzer
from scan_analysis.core_sink import write_analysis_table
from scan_analysis.core_source import (
    OutputUnavailable,
    prepare_source,
    stitch_window,
)
from scan_analysis.route_compare import (
    GOLDEN_RTOL,
    WIDTH_COLUMN_SUFFIXES,
    compare_snapshots,
    snapshot_analysis_tree,
)

TAG = ScanTag(year=2026, month=1, day=1, number=1, experiment="Test")
SHOTS = 6
SUFFIX = "-interpSpec"
DEVICES = ("MagSpec1", "MagSpec2", "MagSpec3")
#: Each camera covers its own stretch of the energy axis; 2 and 3 overlap.
RANGES = {"MagSpec1": (0.0, 10.0), "MagSpec2": (10.0, 22.0), "MagSpec3": (18.0, 30.0)}


def trace(device: str, shot: int) -> np.ndarray:
    lo, hi = RANGES[device]
    x = np.linspace(lo, hi, 25)
    y = (1 + shot / 10) * np.exp(-((x - 12 - shot) ** 2) / 30) + 0.1 * (
        DEVICES.index(device) + 1
    )
    return np.column_stack([x, y])


def document(device=None, **inp) -> AnalysisRecipe:
    if device is not None:
        inp["folder"] = device
    return AnalysisRecipe.model_validate(
        {
            "device": f"MagSpec1{SUFFIX}",
            "input": {
                "kind": "line",
                "file_tail": ".tsv",
                "loading": {"data_type": "tsv"},
                "x_unit": "MeV",
                "label": "Charge density vs Energy",
                "siblings": [f"MagSpec2{SUFFIX}", f"MagSpec3{SUFFIX}"],
                **inp,
            },
            "steps": [
                {"step": "roi", "bounds": [[4, 26]], "units": "axis"},
                {"step": "median"},
                {"step": "clip_below", "level": 0},
            ],
            "measure": {"kind": "line"},
            "figure": {"fig": {"dpi": 30}},
            "summaries": [{"kind": "waterfall"}, {"kind": "average"}],
        }
    )


def build_scan(base_dir: Path, *, native: bool = False, skip=()) -> Path:
    """A completed scan: one folder per camera, legacy or native file names.

    ``skip`` lists ``(device, shot)`` files that were never written.
    """
    scan = make_scan_folder(
        ScanPaths.get_scan_folder_path(tag=TAG, base_directory=base_dir),
        scan_info='[Scan Info]\nScan No = "1"\nScan Parameter = "U_Motor:Position"\n'
        'Start = "1"\nEnd = "3"\nStep size = "1"\nShots per step = "2"\n',
    )
    rows = {
        "Shotnumber": list(range(1, SHOTS + 1)),
        "Bin #": [1 + i // 2 for i in range(SHOTS)],
        "U_Motor Position Alias:motor": [1.0 + i // 2 for i in range(SHOTS)],
    }
    for k, device in enumerate(DEVICES):
        folder = scan / f"{device}{SUFFIX}"
        folder.mkdir()
        stamps = [3800000000.0 + 10 * shot + 0.25 * k for shot in range(1, SHOTS + 1)]
        if native:
            rows[f"{device} acq_timestamp"] = stamps
        for shot, stamp in zip(range(1, SHOTS + 1), stamps, strict=True):
            if (device, shot) in skip:
                continue
            # A native file carries its folder's name (the device's variant)
            # and the device's own timestamp; a legacy one the shot number.
            name = (
                f"{device}{SUFFIX}_{stamp:.3f}.tsv"
                if native
                else f"Scan001_{device}_{shot:03d}.tsv"
            )
            np.savetxt(folder / name, trace(device, shot), delimiter="\t")
    write_sfile(scan, pd.DataFrame(rows))
    return scan


def run(monkeypatch, base_dir: Path, doc, **build) -> Path:
    scan = build_scan(base_dir, **build)
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=base_dir))
    analyzer = CoreScanAnalyzer(doc, id="Stitch", priority=1)
    try:
        analyzer.run_analysis(TAG)
    finally:
        analyzer.cleanup()
    return scan


def snapshot(scan: Path) -> dict:
    return snapshot_analysis_tree(scan.parent.parent / "analysis")


def stitched(scan: Path, shot: int, doc=None) -> np.ndarray:
    """The source's joined trace for one shot, before any processing."""
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    return prepare_source(doc or document(), scan, rows).load(shot)


def test_a_stitcher_diagnostic_builds_on_the_core():
    assert isinstance(create_scan_analyzer(document()), CoreScanAnalyzer)


def test_the_core_route_writes_the_golden_tree(tmp_path, monkeypatch, golden):
    """The retired legacy stitcher's tree, exact — but for the widths.

    A joined trace is unevenly spaced, and the core measures its widths over
    MeV (GEECS-Analysis 0.26.0, #1029) where the legacy analyzer counted
    samples times the spacing at the centroid: the golden holds the core's
    widths, matched to the legacy tree under ``route_compare``'s
    nonuniform-axis allowance (the two width columns by presence) when the
    two were compared, everything else exact.
    """
    core = run(monkeypatch, tmp_path / "core", document())
    new = snapshot(core)
    expected = golden("stitch/scan", new)
    assert sorted(new) == sorted(expected.files)
    assert any(name.endswith(".h5") for name in new)
    columns = new["s1.txt"][1].columns
    assert any(c.startswith(f"MagSpec1{SUFFIX}_") for c in columns)
    assert len([c for c in columns if c.endswith(WIDTH_COLUMN_SUFFIXES)]) == 2
    assert (
        compare_snapshots(expected.files, new, average_ulps=0, rtol=GOLDEN_RTOL) == []
    )


def test_the_joined_trace_is_every_segment_sorted_by_x(tmp_path):
    scan = build_scan(tmp_path)
    joined = stitched(scan, 3)
    expected = np.concatenate([trace(d, 3) for d in DEVICES])
    # A stable sort: a grid point two cameras share keeps segment order.
    expected = expected[expected[:, 0].argsort(kind="stable")]
    np.testing.assert_array_equal(joined, expected)


def test_siblings_join_by_their_own_timestamps_on_native_file_names(tmp_path):
    """Every camera stamps its own files: the legacy filename swap finds none.

    The device-named shape (``device`` the device, ``input.folder`` its folder)
    joins the input by its timestamp column; each sibling's device is its
    folder less the same suffix, so its own column joins it.
    """
    scan = build_scan(tmp_path, native=True)
    doc = document(device=f"MagSpec1{SUFFIX}")
    doc = doc.model_copy(update={"device": "MagSpec1"})
    joined = stitched(scan, 2, doc)
    assert len(joined) == 3 * 25
    np.testing.assert_array_equal(np.sort(joined[:, 0]), joined[:, 0])


def test_a_shot_a_sibling_lacks_is_stitched_without_it(tmp_path, caplog):
    scan = build_scan(tmp_path, skip={("MagSpec3", 4)})
    with caplog.at_level(logging.WARNING, logger="scan_analysis.core_source"):
        joined = stitched(scan, 4)
    assert len(joined) == 2 * 25
    assert any(f"MagSpec3{SUFFIX}" in r.getMessage() for r in caplog.records)
    assert len(stitched(scan, 5)) == 3 * 25


def test_a_missing_sibling_folder_stitches_the_rest(tmp_path, caplog):
    scan = build_scan(tmp_path)
    for f in (scan / f"MagSpec3{SUFFIX}").iterdir():
        f.unlink()
    (scan / f"MagSpec3{SUFFIX}").rmdir()
    with caplog.at_level(logging.WARNING, logger="scan_analysis.core_source"):
        joined = stitched(scan, 1)
    assert len(joined) == 2 * 25
    assert not (scan / f"MagSpec3{SUFFIX}").exists()


def test_the_source_pickles_with_its_siblings(tmp_path):
    scan = build_scan(tmp_path)
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    source = prepare_source(document(), scan, rows)
    copy = pickle.loads(pickle.dumps(source))
    np.testing.assert_array_equal(copy.load(2), source.load(2))


def test_a_pooled_stitch_writes_the_serial_tree(tmp_path, monkeypatch, caplog):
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
    assert (
        compare_snapshots(snapshot(serial_scan), snapshot(pooled_scan), average_ulps=0)
        == []
    )


def test_the_core_route_writes_nothing_into_the_scan(tmp_path, monkeypatch):
    """The legacy stitched TSVs are dropped (owner ruling 2026-09-27)."""
    scan = build_scan(tmp_path / "pre")
    before = sorted(p.relative_to(scan) for p in scan.rglob("*"))
    scan = run(monkeypatch, tmp_path / "run", document())
    after = sorted(p.relative_to(scan) for p in scan.rglob("*"))
    assert after == before


@pytest.mark.parametrize(
    "siblings,message",
    [
        (["B", "B"], "repeats"),
        (["A"], "own folder"),
        (["x/y"], "one folder"),
    ],
)
def test_a_recipe_refuses_bad_siblings(siblings, message):
    with pytest.raises(ValueError, match=message):
        AnalysisRecipe.model_validate(
            {
                "schema_version": 3,
                "device": "A",
                "input": {
                    "kind": "line",
                    "loading": {"data_type": "tsv"},
                    "siblings": siblings,
                },
            }
        )


def test_a_stack_only_sibling_without_a_stack_is_stitched_around(tmp_path, caplog):
    """A pva_stack input whose sibling folder holds no stack keeps running."""
    from scan_analysis import core_source

    scan = build_scan(tmp_path)
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    from dataclasses import replace

    spec = replace(core_source._resolved(document()), prefer_stack=True)
    with caplog.at_level(logging.WARNING, logger="scan_analysis.core_source"):
        refs = core_source._sibling_references(
            spec, f"MagSpec2{SUFFIX}", scan, rows, stacks_only=True
        )
    assert refs == {}
    assert any("stitching without it" in r.getMessage() for r in caplog.records)


#: Cuts between the three cameras: MagSpec1 below 10, MagSpec2 [10, 20),
#: MagSpec3 from 20, so the 18-22 overlap of 2 and 3 is cut at 20.
CUTS = [10.0, 20.0]


def windowed(shot: int, cuts=CUTS, devices=DEVICES) -> np.ndarray:
    """The expected cut join: each camera's own window, then sorted by x."""
    edges = [-np.inf, *cuts, np.inf]
    parts = []
    for device in devices:
        k = DEVICES.index(device)
        t = trace(device, shot)
        parts.append(t[(t[:, 0] >= edges[k]) & (t[:, 0] < edges[k + 1])])
    joined = np.concatenate(parts)
    return joined[joined[:, 0].argsort(kind="stable")]


def test_stitch_at_cuts_the_overlap_to_one_camera(tmp_path):
    scan = build_scan(tmp_path)
    joined = stitched(scan, 3, document(stitch_at=CUTS))
    np.testing.assert_allclose(joined, windowed(3))
    # Uncut, the 18-22 overlap carries both cameras' samples.
    uncut = stitched(scan, 3)
    in_overlap = (joined[:, 0] >= 18) & (joined[:, 0] <= 22)
    assert in_overlap.sum() < ((uncut[:, 0] >= 18) & (uncut[:, 0] <= 22)).sum()
    assert len(np.unique(joined[:, 0])) == len(joined)


def test_a_missing_segment_leaves_the_others_windows(tmp_path, caplog):
    scan = build_scan(tmp_path, skip={("MagSpec2", 4)})
    with caplog.at_level(logging.WARNING, logger="scan_analysis.core_source"):
        joined = stitched(scan, 4, document(stitch_at=CUTS))
    np.testing.assert_allclose(joined, windowed(4, devices=("MagSpec1", "MagSpec3")))
    assert not np.any((joined[:, 0] >= 10) & (joined[:, 0] < 20))


def test_the_source_pickles_with_its_cuts(tmp_path):
    scan = build_scan(tmp_path)
    rows = pd.read_csv(scan.parent.parent / "analysis" / "s1.txt", sep="\t")
    source = prepare_source(document(stitch_at=CUTS), scan, rows)
    copy = pickle.loads(pickle.dumps(source))
    assert copy.stitch_at == tuple(CUTS)
    np.testing.assert_array_equal(copy.load(2), source.load(2))


def test_a_sample_at_a_cut_belongs_to_the_higher_segment():
    assert stitch_window([10.0, 20.0], 0) == (-np.inf, 10.0)
    assert stitch_window([10.0, 20.0], 1) == (10.0, 20.0)
    assert stitch_window([10.0, 20.0], 2) == (20.0, np.inf)
    with pytest.raises(IndexError):
        stitch_window([10.0], 2)


@pytest.mark.parametrize(
    "inp,message",
    [
        ({"siblings": ["B", "C"], "stitch_at": [1.0]}, "2 sibling"),
        ({"siblings": ["B", "C"], "stitch_at": [2.0, 1.0]}, "increase"),
        ({"siblings": ["B", "C"], "stitch_at": [1.0, 1.0]}, "increase"),
        ({"siblings": ["B"], "stitch_at": [float("nan")]}, "finite"),
        ({"stitch_at": [1.0]}, "0 sibling"),
    ],
)
def test_a_recipe_refuses_bad_stitch_cuts(inp, message):
    with pytest.raises(ValueError, match=message):
        AnalysisRecipe.model_validate(
            {
                "schema_version": 3,
                "device": "A",
                "input": {"kind": "line", "loading": {"data_type": "tsv"}, **inp},
            }
        )


def build_tables(base_dir: Path, *, skip=()) -> Path:
    """Three cameras' spectra as analysis tables, by the real writer, and as device folders.

    The device files are the tables' own bytes; ``skip`` drops a
    ``(device, shot)`` from both.
    """
    scan = build_scan(base_dir, skip=skip)
    for device in DEVICES:
        table = AnalysisTable(SUFFIX, ("spectrum",))
        folder = scan.parent.parent / "analysis" / scan.name / f"{device}{SUFFIX}"
        for shot in range(1, SHOTS + 1):
            if (device, shot) in skip:
                continue
            x, y = trace(device, shot).T
            spectrum = Frame.from_array(y, axes=(Axis(x, "MeV", "Energy"),))
            measurement = Measurement({}, spectrum, extras={"spectrum": spectrum})
            path = write_analysis_table(measurement, table, folder, shot)
            copy = scan / folder.name / f"Scan001_{device}_{shot:03d}.tsv"
            copy.write_bytes(path.read_bytes())
    return scan


def output_document(**inp) -> AnalysisRecipe:
    """:func:`document` reading the three cameras' analysis tables."""
    names = [f"analysis:{device}{SUFFIX}" for device in DEVICES]
    recipe = document().model_dump(exclude_none=True)
    del recipe["input"]["file_tail"]
    recipe["device"] = "Stitched"
    recipe["input"].update(folder=names[0], siblings=names[1:], **inp)
    return AnalysisRecipe.model_validate(recipe)


@pytest.mark.parametrize("cuts", [None, CUTS], ids=["joined", "cut"])
def test_analysis_tables_stitch_as_the_same_device_files_do(tmp_path, cuts):
    scan = build_tables(tmp_path)
    for shot in (1, SHOTS):
        joined = stitched(scan, shot, output_document(stitch_at=cuts))
        np.testing.assert_array_equal(
            joined, stitched(scan, shot, document(stitch_at=cuts))
        )
        assert joined[0, 0] == 0.0 and joined[-1, 0] == 30.0, "every camera is in"


def test_a_shot_an_analysis_sibling_lacks_is_stitched_without_it(tmp_path, caplog):
    """As a device sibling: a warning naming it, the other segments joined."""
    scan = build_tables(tmp_path, skip={("MagSpec3", 4)})
    with caplog.at_level(logging.WARNING, logger="scan_analysis.core_source"):
        joined = stitched(scan, 4, output_document())
    np.testing.assert_array_equal(joined, stitched(scan, 4))
    assert len(joined) == 2 * 25
    assert f"no analysis:MagSpec3{SUFFIX} trace" in caplog.text
    assert "not analysed" not in caplog.text, "the shot is analysed, less a segment"


@pytest.mark.parametrize("name", ["analysis:absent", "analysis:../x"])
def test_an_analysis_sibling_this_scan_lacks_stitches_the_rest(tmp_path, caplog, name):
    """An absent output, or a name reaching outside the analysis folder, maps no shots."""
    from dataclasses import replace

    from scan_analysis.core_recipe import scan_recipe

    scan = build_tables(tmp_path)
    analysis = scan.parent.parent / "analysis"
    # Readable tables at the name that leaves the scan's analysis folder.
    for path in (analysis / scan.name / f"MagSpec2{SUFFIX}").iterdir():
        shutil.copy(path, analysis / f"Scan001_x_{path.stem[-3:]}.txt")
    before = sorted(tmp_path.rglob("*"))
    spec = replace(scan_recipe(output_document()), siblings=(name,))
    with caplog.at_level(logging.WARNING, logger="scan_analysis.core_source"):
        assert len(stitched(scan, 1, spec)) == 25
    assert "stitching without it" in caplog.text
    assert sorted(tmp_path.rglob("*")) == before


def test_a_run_without_a_sibling_output_is_degraded_and_names_it(tmp_path, monkeypatch):
    """Its producer may not have run yet. A missing shot, or a camera that was off, is no fault."""
    scan = build_tables(tmp_path, skip={("MagSpec2", 4)})
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=tmp_path))
    analysis = scan.parent.parent / "analysis" / scan.name

    def verdict(doc, name):
        analyzer = CoreScanAnalyzer(doc, id=name, priority=1)
        try:
            analyzer.run_analysis(TAG)
            assert analyzer.outcome.units_succeeded == SHOTS
            degraded = analyzer.outcome.report()["degraded"]
        finally:
            analyzer.cleanup()
        (record,) = analysis.glob(f"*_{name}_recipe_*")
        content = json.loads(record.read_text())
        assert content["state"] == "done" and content["degraded"] == degraded
        return degraded, content["message"]

    assert verdict(output_document(), "Whole") == (False, None)
    shutil.rmtree(analysis / f"MagSpec3{SUFFIX}")
    shutil.rmtree(scan / f"MagSpec3{SUFFIX}")
    degraded, message = verdict(output_document(), "Absent")
    assert degraded and f"analysis:MagSpec3{SUFFIX}" in message
    assert "MagSpec2" not in message
    assert verdict(document(), "Device") == (False, None)


@pytest.mark.parametrize("camera", ["MagSpec1", "MagSpec3"], ids=["input", "sibling"])
def test_an_output_linked_from_outside_the_scan_is_not_read(tmp_path, camera):
    """Tables another place holds, under this scan's name, are not this scan's shots."""
    scan = build_tables(tmp_path)
    linked = scan.parent.parent / "analysis" / scan.name / f"{camera}{SUFFIX}"
    outside = linked.rename(tmp_path / "outside")
    try:
        linked.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"no symlinks here: {exc}")
    if camera == "MagSpec1":
        with pytest.raises(OutputUnavailable):
            stitched(scan, 1, output_document())
    else:
        assert len(stitched(scan, 1, output_document())) == 2 * 25
