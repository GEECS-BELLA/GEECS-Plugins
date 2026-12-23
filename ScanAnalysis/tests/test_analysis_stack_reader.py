"""An analysis image's capture stack read back: by the shot loaders and as a recipe's input.

The stack is the writer's own (``AnalysisImageStack``), short of one shot, and
its frames join the scan's rows on the source camera's stamps, never by order.
"""

import h5py
import numpy as np
import pandas as pd
import pytest
from geecs_analysis.measurement import Measurement
from geecs_analysis.registry import AnalysisImage
from geecs_data_utils.frames import Frame
from geecs_data_utils.io import analysis_outputs, shot_images
from geecs_data_utils.io.images import write_png16
from geecs_data_utils.io.scan_stack import (
    FRAMES_DATASET,
    SOURCE_DEVICE_ATTRIBUTE,
    ShotRef,
)
from geecs_data_utils.scan_info import LABVIEW_EPOCH_OFFSET
from geecs_data_utils.testing import make_scan_folder
from geecs_schemas.analysis import AnalysisRecipe

from scan_analysis.core_sink import AnalysisImageStack
from scan_analysis.core_source import OutputUnavailable, prepare_source

#: The recipe's output name is not the camera's, so the folder does not name it.
NAME = "analysis:Diag-recon"
UNIX = 1_790_000_000.0
IMAGE = AnalysisImage("-recon")


def write_output(scan, shots, scale=10, folder="Diag-recon"):
    """The analysis stack of *shots* (shot N's pixels are ``N * scale``), by the real writer."""
    source = scan / "Cam" / "Cam.h5"
    stack = AnalysisImageStack(scan.parent.parent / "analysis" / scan.name / folder)
    for shot in shots:
        image = Frame.from_array(np.full((4, 5), float(shot * scale)))
        stack.add(Measurement({}, image), IMAGE, ShotRef(source, shot - 1))
    return stack.close()


@pytest.fixture
def scan(tmp_path):
    """Four shots of a camera's stack, and an analysis stack without shot 2."""
    folder = make_scan_folder(tmp_path / "day" / "scans" / "Scan007", devices=["Cam"])
    with h5py.File(folder / "Cam" / "Cam.h5", "w") as f:
        f[FRAMES_DATASET] = np.zeros((4, 4, 5), dtype=np.uint16)
        f["/entry/instrument/NDAttributes/cam-hdf-image-frame_acq_timestamp"] = (
            UNIX + np.arange(1.0, 5.0)
        )
    write_output(folder, (1, 3, 4))
    return folder


@pytest.fixture
def rows():
    return pd.DataFrame(
        {
            "Shotnumber": [1, 2, 3, 4],
            "Cam acq_timestamp": UNIX + LABVIEW_EPOCH_OFFSET + np.arange(1.0, 5.0),
        }
    )


def recipe(folder=NAME):
    return AnalysisRecipe.model_validate(
        {"device": "Second", "input": {"kind": "camera", "folder": folder}}
    )


@pytest.mark.parametrize("name", [NAME, f"{NAME}/Diag-recon"])
def test_each_shot_loads_its_own_frame_and_the_missing_one_none(scan, rows, name):
    before = sorted(scan.parent.parent.rglob("*"))
    assert shot_images.device_kind(scan, name).kind == "stack"
    for shot in (1, 3, 4):
        found = shot_images.load_row_array(scan, rows, name, shot)
        assert found.kind == "stack" and (found.array == shot * 10).all()
        assert not found.cacheable  # a re-run replaces it
    missing = shot_images.load_row_array(scan, rows, name, 2)
    assert (missing.kind, missing.reason) == ("missing", "no stack frame for this shot")
    assert sorted(scan.parent.parent.rglob("*")) == before


def test_a_recipe_reads_each_shot_s_own_frame_and_skips_the_missing_one(scan, rows):
    with prepare_source(recipe(), scan, rows) as source:
        assert sorted(source.references) == [1, 3, 4]
        for shot in (1, 3, 4):
            assert (source.load(shot) == shot * 10).all()


def test_a_sibling_that_is_a_stack_joins_on_its_source_camera_s_stamps(scan, rows):
    output = scan.parent.parent / "analysis" / scan.name / "Line"
    output.mkdir()
    for shot in (1, 2, 3):
        (output / f"Scan007_Line_{shot:03d}.txt").write_text("x\ty\n0\t1\n1\t2\n")
    line = AnalysisRecipe.model_validate(
        {
            "device": "Second",
            "input": {
                "kind": "line",
                "folder": "analysis:Line",
                "loading": {"data_type": "tsv"},
                "siblings": [NAME],
            },
        }
    )
    ((name, frames),) = prepare_source(line, scan, rows).siblings
    assert name == NAME
    assert {s: ref.shot_index for s, ref in frames.items()} == {1: 0, 3: 1, 4: 2}
    unstamped = rows.drop(columns=["Cam acq_timestamp"])
    assert prepare_source(line, scan, unstamped).siblings == ((NAME, {}),)
    # Stamps none of its frames carry: no shot of it maps, and the run goes on.
    other = rows.assign(**{"Cam acq_timestamp": rows["Cam acq_timestamp"] + 100})
    assert prepare_source(line, scan, other).siblings == ((NAME, {}),)


def test_without_the_source_camera_s_stamps_no_frame_is_chosen_by_position(scan, rows):
    rows = rows.rename(columns={"Cam acq_timestamp": "Other acq_timestamp"})
    for table in (rows, None):
        found = shot_images.load_row_array(scan, table, NAME, 1)
        assert found.kind == "missing" and "source camera" in found.reason
    with pytest.raises(OutputUnavailable, match="source camera"):
        prepare_source(recipe(), scan, rows)


def test_a_stack_that_names_no_source_joins_on_its_folder_s_device(scan, rows):
    """A stack written without the source's name: its folder's name decides, or nothing."""
    for path in (write_output(scan, (1, 3, 4), folder="Cam-recon"),
                 analysis_outputs.resolve_output(scan, NAME).stack):  # fmt: skip
        with h5py.File(path, "a") as f:
            del f.attrs[SOURCE_DEVICE_ATTRIBUTE]
    found = shot_images.load_row_array(scan, rows, "analysis:Cam-recon", 3)
    assert (found.array == 30).all()
    assert shot_images.load_row_array(scan, rows, NAME, 3).kind == "missing"


def test_a_stack_made_from_an_analysis_stack_keeps_the_camera_s_name(scan, rows):
    first = analysis_outputs.resolve_output(scan, NAME).stack
    second = AnalysisImageStack(first.parent.with_name("Second-recon"))
    image = Frame.from_array(np.full((4, 5), 99.0))
    second.add(Measurement({}, image), IMAGE, ShotRef(first, 1))  # shot 3's
    second.close()
    name = "analysis:Second-recon"
    assert (shot_images.load_row_array(scan, rows, name, 3).array == 99).all()
    assert shot_images.load_row_array(scan, rows, name, 2).kind == "missing"


def test_a_rerun_s_stack_is_read_anew_and_never_held_by_a_cache(scan, rows):
    class NoCache:
        def __getattr__(self, name):
            raise AssertionError(f"an analysis stack asked the pixel cache: {name}")

    ride = {"data_cache": NoCache(), "cache_key": ("run", NAME)}
    assert (shot_images.load_row_array(scan, rows, NAME, 3, **ride).array == 30).all()
    write_output(scan, (2, 3), scale=7)
    assert (shot_images.load_row_array(scan, rows, NAME, 3, **ride).array == 21).all()
    assert (shot_images.load_row_array(scan, rows, NAME, 2, **ride).array == 14).all()
    assert shot_images.load_row_array(scan, rows, NAME, 1, **ride).kind == "missing"


@pytest.mark.parametrize("name", [NAME, f"{NAME}/Diag-recon"])
def test_an_unreadable_stack_never_uncovers_older_images(scan, rows, name):
    """A stack beside per-shot images is the newer run's, whether or not it opens."""
    stack = analysis_outputs.resolve_output(scan, NAME).stack
    for shot in (1, 2, 3, 4):
        for stem in ("Diag-recon", "Other"):
            path = stack.with_name(f"Scan007_{stem}_{shot:03d}.png")
            write_png16(path, np.full((4, 5), shot, dtype=np.uint16))
    stack.write_bytes(b"damaged")
    for shot in (1, 2, 3, 4):
        assert shot_images.load_row_array(scan, rows, name, shot).kind == "missing"
    with pytest.raises(OutputUnavailable):
        prepare_source(recipe(name), scan, rows)
    # Another series of the folder still reads, by its own name.
    other = shot_images.load_row_array(scan, rows, f"{NAME}/Other", 2)
    assert (other.array == 2).all()
