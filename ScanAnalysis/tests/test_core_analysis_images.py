"""A measure's analysis images: per-shot PNGs or one stack under analysis/ScanNNN, never under scans/."""

import h5py
import numpy as np
import pytest
from geecs_analysis.measurement import Measurement
from geecs_analysis.registry import AnalysisImage
from geecs_data_utils.frames import Frame
from geecs_data_utils.io.analysis_outputs import resolve_output
from geecs_data_utils.io.images import read_imaq_png_image
from geecs_data_utils.io.scan_stack import (
    FRAMES_DATASET,
    ShotRef,
    find_stack_file,
    read_stack_timestamps,
)
from geecs_schemas.analysis import AnalysisRecipe

from scan_analysis.core_recipe import scan_recipe
from scan_analysis.core_sink import (
    AnalysisImageStack,
    analysis_image_folder,
    write_analysis_image,
)

IMAGE = AnalysisImage("-recon")


def recipe():
    return scan_recipe(
        AnalysisRecipe.model_validate(
            {
                "device": "Cam",
                "output_name": "Output",
                "input": {"kind": "camera"},
                "measure": {"kind": "beam"},
            }
        )
    )


def measurement(value: float, shape=(4, 5)) -> Measurement:
    return Measurement({}, Frame.from_array(np.full(shape, value)))


def scan_folder(tmp_path):
    scan = tmp_path / "scans" / "Scan007"
    scan.mkdir(parents=True)
    return scan


def test_a_per_shot_png_is_named_as_every_analysis_output_and_reads_back(tmp_path):
    scan = scan_folder(tmp_path)
    folder = analysis_image_folder(recipe(), scan, IMAGE)
    assert folder == tmp_path / "analysis" / "Scan007" / "Output-recon"
    path = write_analysis_image(measurement(1234.7), IMAGE, folder, 3)
    assert path == folder / "Scan007_Output-recon_003.png"
    assert (read_imaq_png_image(path) == 1234).all()
    # The portal finds it as an analysis output series by its folder name.
    series = resolve_output(scan, "analysis:Output-recon")
    assert series is not None and series.shot_file(3) == path


def test_values_are_clipped_to_sixteen_bits(tmp_path):
    folder = analysis_image_folder(recipe(), scan_folder(tmp_path), IMAGE)
    data = np.array([[-5.0, 70000.0]])
    path = write_analysis_image(
        Measurement({}, Frame.from_array(data)), IMAGE, folder, 1
    )
    assert read_imaq_png_image(path).tolist() == [[0, 65535]]


def test_a_scan_mode_shot_takes_its_announced_number(tmp_path):
    folder = analysis_image_folder(recipe(), scan_folder(tmp_path), IMAGE)
    path = write_analysis_image(measurement(1), IMAGE, folder, 2, {2: 5})
    assert path.name == "Scan007_Output-recon_005.png"
    with pytest.raises(ValueError, match="announced"):
        write_analysis_image(measurement(1), IMAGE, folder, 3, {2: 5})


def test_a_missing_scan_folder_is_refused_and_nothing_is_created(tmp_path):
    scan = tmp_path / "scans" / "Scan007"
    with pytest.raises(FileNotFoundError):
        analysis_image_folder(recipe(), scan, IMAGE)
    assert not (tmp_path / "scans").exists() and not (tmp_path / "analysis").exists()


def test_a_missing_extra_or_a_trace_is_refused(tmp_path):
    folder = analysis_image_folder(recipe(), scan_folder(tmp_path), IMAGE)
    with pytest.raises(ValueError, match="extra"):
        write_analysis_image(measurement(1), AnalysisImage("-x", "nope"), folder, 1)
    trace = Measurement({}, Frame.from_trace([[1, 2], [2, 3]]))
    with pytest.raises(ValueError, match="image"):
        write_analysis_image(trace, IMAGE, folder, 1)
    assert not folder.exists()


def source_stack(scan, stamps):
    device = scan / "Cam"
    device.mkdir()
    path = device / "Cam.h5"
    with h5py.File(path, "w") as f:
        f[FRAMES_DATASET] = np.zeros((len(stamps), 4, 5), dtype=np.uint16)
        f["/entry/instrument/NDAttributes/Cam-hdf-image-frame_acq_timestamp"] = (
            np.asarray(stamps, dtype=float)
        )
    return path


def test_a_stack_source_gets_a_stack_with_the_source_stamps(tmp_path):
    scan = scan_folder(tmp_path)
    source = source_stack(scan, [100.0, 101.0, 102.0])
    folder = analysis_image_folder(recipe(), scan, IMAGE)
    stack = AnalysisImageStack(folder)
    assert stack.close() is None and not folder.exists()  # nothing written
    stack = AnalysisImageStack(folder)
    for index, value in ((2, 30.0), (0, 10.0)):
        stack.add(measurement(value), IMAGE, ShotRef(source, index))
    assert stack.part.exists() and not stack.path.exists()
    assert stack.close() == folder / "Output-recon.h5"
    assert find_stack_file(folder) == stack.path
    assert read_stack_timestamps(stack.path).tolist() == [102.0, 100.0]
    with h5py.File(stack.path) as f:
        frames = f[FRAMES_DATASET]
        assert frames.dtype == np.uint16 and frames.chunks == (1, 4, 5)
        assert frames[:, 0, 0].tolist() == [30, 10]
        assert f.attrs["finalized"]
    # The raw stack is untouched.
    with h5py.File(source) as f:
        assert (f[FRAMES_DATASET][:] == 0).all()


def test_a_stack_refuses_a_second_writer_and_a_shape_change(tmp_path):
    scan = scan_folder(tmp_path)
    source = source_stack(scan, [1.0, 2.0])
    folder = analysis_image_folder(recipe(), scan, IMAGE)
    first = AnalysisImageStack(folder)
    first.add(measurement(1), IMAGE, ShotRef(source, 0))
    with pytest.raises(OSError, match="exists"):
        AnalysisImageStack(folder).add(measurement(1), IMAGE, ShotRef(source, 1))
    with pytest.raises(ValueError, match="shape"):
        first.add(measurement(1, (3, 3)), IMAGE, ShotRef(source, 1))
    assert first.close(keep=False) is None
    assert not first.part.exists() and not first.path.exists()


# -- end to end: a scan through the aperture_beam measure ---------------------

HOLE = {"hole_x": 40.0, "hole_y": 50.0, "hole_rx": 20.0, "hole_ry": 20.0}
CONSTANTS = {"edge_width": 1.5, "transmission": 1.0, "scatter_sigma": 15.0}


def aperture_document(**scan):
    return AnalysisRecipe.model_validate(
        {
            "device": "Cam",
            "output_name": "Diag",
            "input": {"kind": "camera", "file_tail": ".npy"},
            "measure": {
                "kind": "aperture_beam",
                **HOLE,
                **CONSTANTS,
                "binning": 2,
                "median": 1,
            },
            "scan": scan,
            "figure": {"fig": {"dpi": 20}},
            "summaries": [],
        }
    )


def aperture_shot(shot: int) -> np.ndarray:
    from geecs_analysis.algorithms.aperture_beam import (
        Aperture,
        ApertureModel,
        BeamFit,
    )

    model = ApertureModel(
        (100, 80),
        Aperture(HOLE["hole_x"], HOLE["hole_y"], 20.0, 20.0, 1.5),
        1.0,
        15.0,
        binning=2,
    )
    fit = BeamFit(1000.0, 40.0 + 3 * shot, 40.0, 8.0, 6.0, 5.0, 1.0)
    return model.screen(fit)


def run_aperture(tmp_path, monkeypatch, **scan_options):
    from functools import partial

    import pandas as pd
    from geecs_data_utils import ScanPaths, ScanTag
    from geecs_data_utils.testing import make_scan_folder, write_sfile

    import scan_analysis.base as base
    from scan_analysis.core_analyzer import CoreScanAnalyzer

    tag = ScanTag(year=2026, month=1, day=1, number=4, experiment="Test")
    scan = make_scan_folder(
        ScanPaths.get_scan_folder_path(tag=tag, base_directory=tmp_path),
        devices=["Cam"],
        scan_info='[Scan Info]\nScan No = "4"\nScan Parameter = "Shotnumber"\n',
    )
    for shot in (1, 2, 3):
        np.save(scan / "Cam" / f"Scan004_Cam_{shot:03d}.npy", aperture_shot(shot))
    write_sfile(scan, pd.DataFrame({"Shotnumber": [1, 2, 3], "Bin #": [1, 1, 1]}))
    monkeypatch.setattr(base, "ScanPaths", partial(ScanPaths, base_directory=tmp_path))
    analyzer = CoreScanAnalyzer(
        aperture_document(**scan_options), id="Diag", priority=1
    )
    try:
        analyzer.run_analysis(tag)
    finally:
        analyzer.cleanup()
    return scan, analyzer.outcome


def test_a_scan_run_writes_one_reconstruction_per_shot(tmp_path, monkeypatch):
    scan, outcome = run_aperture(tmp_path, monkeypatch)
    assert outcome.units_failed == 0 and outcome.product_write_failures == 0
    recon = scan.parent.parent / "analysis" / "Scan004" / "Diag-recon"
    assert sorted(p.name for p in recon.iterdir()) == [
        f"Scan004_Diag-recon_{shot:03d}.png" for shot in (1, 2, 3)
    ]
    raw = np.load(scan / "Cam" / "Scan004_Cam_002.npy")
    written = read_imaq_png_image(recon / "Scan004_Diag-recon_002.png")
    yy, xx = np.indices(raw.shape)
    inside = np.hypot(xx - 40, yy - 50) < 20
    assert (written[inside] == np.clip(raw[inside], 0, 65535).astype(np.uint16)).all()
    # Nothing beside the raw folders: the images are the analysis tree's.
    assert not list(scan.rglob("*recon*"))
    # The run's record lists every file it wrote under analysis/ (all but
    # itself and the s-file copy), the reconstructions among them.
    import json

    day = scan.parent.parent
    (record,) = (day / "analysis" / "Scan004").glob("*_recipe_*")
    on_disk = {
        p.relative_to(day).as_posix()
        for p in (day / "analysis").rglob("*")
        if p.is_file() and p != record and p.name != "s4.txt"
    }
    assert set(json.loads(record.read_text())["outputs"]) == on_disk
    assert len([o for o in on_disk if "/Diag-recon/" in o]) == 3


def test_no_images_without_save_or_on_averaged_bins(tmp_path, monkeypatch):
    _, outcome = run_aperture(tmp_path / "a", monkeypatch, save=False)
    assert outcome.units_failed == 0
    assert not list((tmp_path / "a").rglob("*-recon"))
    _, outcome = run_aperture(tmp_path / "b", monkeypatch, average_frames_first=True)
    assert outcome.units_failed == 0
    assert not list((tmp_path / "b").rglob("*-recon"))


@pytest.mark.parametrize("fails", ["write", "remove", "every remove"])
def test_a_per_shot_run_removes_the_stack_an_earlier_run_left(
    tmp_path, monkeypatch, fails
):
    """The old stack goes once an image is written, though the first call *fails*.

    One that never goes hides this run's images: counted once, and named.
    """
    import json

    from geecs_data_utils import ScanPaths, ScanTag

    import scan_analysis.core_analyzer as core_analyzer

    tag = ScanTag(year=2026, month=1, day=1, number=4, experiment="Test")
    scan = ScanPaths.get_scan_folder_path(tag=tag, base_directory=tmp_path)
    recon = scan.parent.parent / "analysis" / "Scan004" / "Diag-recon"
    other = scan_folder(tmp_path / "raw")
    stack = AnalysisImageStack(recon)
    stack.add(measurement(7), IMAGE, ShotRef(source_stack(other, [100.0]), 0))
    assert stack.close() == recon / "Diag-recon.h5"
    (recon / "other.h5").write_bytes(b"not this output's stack")
    calls = {"write": [], "remove": []}  # each call: is the old stack there?

    def spy(kind, name):
        real = getattr(core_analyzer, name)

        def call(*args):
            calls[kind].append((recon / "Diag-recon.h5").exists())
            if fails == f"every {kind}" or (fails == kind and len(calls[kind]) == 1):
                raise OSError("share")
            return real(*args)

        monkeypatch.setattr(core_analyzer, name, call)

    spy("write", "write_analysis_image")
    spy("remove", "remove_analysis_stack")
    scan, outcome = run_aperture(tmp_path, monkeypatch)
    if fails == "every remove":
        assert calls["remove"] == [True, True, True]
        (record,) = recon.parent.glob("*_recipe_*")
        content = json.loads(record.read_text())
        assert content["counts"]["product_write_failures"] == 1
        assert (
            content["degraded"] and str(recon / "Diag-recon.h5") in content["message"]
        )
        return
    assert calls["write"] == [True, True, False]
    # Tried until it succeeds, then not again.
    assert calls["remove"] == ([True] if fails == "write" else [True, True])
    shots = (2, 3) if fails == "write" else (1, 2, 3)
    assert outcome.product_write_failures == 3 - len(shots)
    assert sorted(p.name for p in recon.iterdir()) == [
        *(f"Scan004_Diag-recon_{shot:03d}.png" for shot in shots),
        "other.h5",
    ]
    assert resolve_output(scan, "analysis:Diag-recon").stack is None
