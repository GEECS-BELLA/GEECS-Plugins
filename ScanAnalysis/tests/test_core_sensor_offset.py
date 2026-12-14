"""input.sensor_offset: a camera stack's frames placed at the crop offset it records."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from geecs_data_utils.io.scan_stack import (
    FRAMES_DATASET,
    LABVIEW_EPOCH_OFFSET,
    TIMESTAMPS_DATASET,
)
from geecs_schemas.analysis import AnalysisRecipe

from geecs_analysis.engine.compiled import analyze_compiled
from geecs_analysis.recipe import compile_document

from geecs_data_utils.io.images import write_png16
from geecs_data_utils.io.scan_stack import ShotRef

from scan_analysis.core_inputs import SensorOriginUnknown, prepare_recipe
from scan_analysis.core_preview import measure_frame, prepare_document
from scan_analysis.core_recipe import scan_recipe
from scan_analysis.core_scan import prepare_scan
from scan_analysis.core_source import prepare_source

SHOTS = 4
#: A full 40 x 30 sensor and the camera's crop of it: rows 10-29, every column.
FULL = (np.arange(SHOTS * 40 * 30) % 4093).astype(np.uint16).reshape(SHOTS, 40, 30)
MIN_Y, SIZE_Y = 10, 20


def stack(device: Path, frames: np.ndarray, offset: tuple[int, int] | None) -> Path:
    """A camera's capture stack; *offset* (x, y) as areaDetector records it."""
    device.mkdir(parents=True)
    path = device / f"{device.name}.h5"
    with h5py.File(path, "w") as handle:
        data = handle.create_dataset(
            FRAMES_DATASET, data=frames, chunks=(1, *frames.shape[1:])
        )
        if offset is not None:
            data.attrs["NDArrayDimOffset"] = np.array(offset, dtype=np.int32)
            data.attrs["NDArrayDimBinning"] = np.array([1, 1], dtype=np.int32)
            data.attrs["NDArrayDimReverse"] = np.array([0, 0], dtype=np.int32)
        handle.create_dataset(
            TIMESTAMPS_DATASET, data=[100.0 + n for n in range(len(frames))]
        )
    return path


ROWS = pd.DataFrame(
    {
        "Shotnumber": range(1, SHOTS + 1),
        "Camera:acq_timestamp": [
            100.0 + n + LABVIEW_EPOCH_OFFSET for n in range(SHOTS)
        ],
    }
)


def document(sensor_offset: bool, steps=()) -> AnalysisRecipe:
    return AnalysisRecipe.model_validate(
        {
            "device": "Camera",
            "input": {
                "kind": "camera",
                "format": "device_hdf5",
                "sensor_offset": sensor_offset,
            },
            "steps": list(steps),
            "measure": {"kind": "none"},
        }
    )


def frames_of(doc: AnalysisRecipe, device: Path) -> list:
    prepared = prepare_scan(doc, device.parent, ROWS)
    return [outcome.measurement.frame for outcome in prepared.run()]


#: The strip in sensor rows, inclusive: inside the crop.
STRIP = [{"step": "roi", "bounds": [[14, 25], [0, 29]], "units": "axis"}]


def test_a_cropped_stack_placed_at_its_offset_is_the_full_frame(tmp_path):
    full = stack(tmp_path / "full" / "Camera", FULL, None)
    cropped = stack(
        tmp_path / "crop" / "Camera", FULL[:, MIN_Y : MIN_Y + SIZE_Y], (0, MIN_Y)
    )
    expected = frames_of(document(False, STRIP), full.parent)
    placed = frames_of(document(True, STRIP), cropped.parent)
    assert len(placed) == len(expected) == SHOTS
    for got, want in zip(placed, expected, strict=True):
        np.testing.assert_array_equal(got.data, want.data)
        for a, b in zip(got.axes, want.axes, strict=True):
            np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(placed[0].axes[0].values, np.arange(14, 26))


def test_without_the_option_a_cropped_stack_stays_in_its_own_pixels(tmp_path):
    cropped = stack(tmp_path / "Camera", FULL[:, MIN_Y : MIN_Y + SIZE_Y], (0, MIN_Y))
    assert prepare_recipe(
        document(False), data_dir=cropped.parent
    ).recipe.frame_origin == (0, 0)
    frames = frames_of(document(False), cropped.parent)
    np.testing.assert_array_equal(frames[0].axes[0].values, np.arange(SIZE_Y))


def test_a_stack_recording_no_offset_is_read_as_without_the_option(tmp_path):
    plain = stack(tmp_path / "Camera", FULL, None)
    with_option = frames_of(document(True), plain.parent)
    without = frames_of(document(False), plain.parent)
    for got, want in zip(with_option, without, strict=True):
        np.testing.assert_array_equal(got.data, want.data)
        for a, b in zip(got.axes, want.axes, strict=True):
            np.testing.assert_array_equal(a.values, b.values)


def test_the_origin_is_read_from_the_selected_stack(tmp_path):
    cropped = stack(tmp_path / "Camera", FULL[:, MIN_Y:], (3, MIN_Y))
    # prepare_recipe leaves the origin to whoever resolves the frames.
    assert (
        prepare_recipe(document(True), data_dir=cropped.parent).recipe.frame_origin
        is None
    )
    prepared = prepare_scan(document(True), cropped.parent.parent, ROWS)
    assert prepared.prepared.recipe.frame_origin == (MIN_Y, 3)


def test_a_host_without_the_frames_source_refuses_rather_than_reads_own_pixels():
    # A preview that does not say where its frames came from.
    with pytest.raises(SensorOriginUnknown, match="source"):
        prepare_document(document(True))
    # A host that compiles and runs frames itself (live analysis, the
    # optimizer) never placed the recipe: the frame is refused.
    compiled = compile_document(document(True, STRIP))
    assert compiled.frame_origin is None
    with pytest.raises(ValueError, match="this host placed none"):
        analyze_compiled(FULL[0], compiled)


#: Per-shot files: 40-row frames, the legacy shot-number names.
PNG_ROWS = 40


def per_shot_files(device: Path) -> list[Path]:
    device.mkdir(parents=True, exist_ok=True)
    paths = []
    for shot in range(1, SHOTS + 1):
        path = device / f"Scan003_Camera_{shot:03d}.png"
        write_png16(path, FULL[shot - 1, :PNG_ROWS])
        paths.append(path)
    return paths


#: Scan rows whose stamps the stack (100 + n) never joins.
UNJOINED = ROWS.assign(
    **{"Camera:acq_timestamp": [200.0 + n + LABVIEW_EPOCH_OFFSET for n in range(SHOTS)]}
)


def test_a_fallback_to_files_beside_a_stack_is_refused(tmp_path):
    scan = tmp_path / "Scan003"
    device = scan / "Camera"
    stack(device, FULL[:, MIN_Y : MIN_Y + SIZE_Y], (0, MIN_Y))
    pngs = per_shot_files(device)
    # The stack joins no shot, so the source selects the per-shot files ...
    source = prepare_source(scan_recipe(document(True, STRIP)), scan, UNJOINED)
    assert sorted(source.references.values()) == pngs
    assert not any(isinstance(ref, ShotRef) for ref in source.references.values())
    # ... which the stack's offset does not describe: refused, not misplaced.
    with pytest.raises(SensorOriginUnknown, match="joined none of these shots"):
        prepare_scan(document(True, STRIP), scan, UNJOINED)
    # A preview of one of those files is refused the same way.
    with pytest.raises(SensorOriginUnknown, match="joined none of these shots"):
        prepare_document(document(True), scan_folder=scan, sources=[pngs[0]])


def test_a_scan_that_maps_no_frame_is_empty_not_refused(tmp_path):
    scan = tmp_path / "Scan003"
    stack(scan / "Camera", FULL[:, MIN_Y : MIN_Y + SIZE_Y], (0, MIN_Y))
    # The stack joins no shot and no per-shot file is there: no data, as for
    # any recipe, never a refusal about the frames' source.
    prepared = prepare_scan(document(True, STRIP), scan, UNJOINED)
    assert not prepared.groups
    assert prepared.prepared.recipe.frame_origin is None


def test_per_shot_files_without_a_stack_are_at_the_origin(tmp_path):
    scan = tmp_path / "Scan003"
    pngs = per_shot_files(scan / "Camera")
    source = prepare_source(scan_recipe(document(True, STRIP)), scan, UNJOINED)
    assert sorted(source.references.values()) == pngs
    prepared = prepare_scan(document(True, STRIP), scan, UNJOINED)
    assert prepared.prepared.recipe.frame_origin == (0, 0)
    frames = [outcome.measurement.frame for outcome in prepared.run()]
    assert len(frames) == SHOTS
    # The axis roi selects the files' own rows 14-25, nothing shifted.
    np.testing.assert_array_equal(frames[0].axes[0].values, np.arange(14, 26))
    np.testing.assert_array_equal(frames[0].data, FULL[0, 14:26])


def test_a_preview_is_placed_by_its_frames_source(tmp_path):
    cropped = stack(tmp_path / "Scan003" / "Camera", FULL[:, MIN_Y:], (0, MIN_Y))
    prepared = prepare_document(
        document(True, STRIP),
        scan_folder=cropped.parent.parent,
        sources=[ShotRef(cropped, 0)],
    )
    assert prepared.recipe.frame_origin == (MIN_Y, 0)
    frame = measure_frame(prepared, FULL[0, MIN_Y:]).frame
    np.testing.assert_array_equal(frame.axes[0].values, np.arange(14, 26))


def test_a_binned_stack_is_refused(tmp_path):
    cropped = stack(tmp_path / "Camera", FULL[:, MIN_Y:], (0, MIN_Y))
    with h5py.File(cropped, "r+") as handle:
        handle[FRAMES_DATASET].attrs["NDArrayDimBinning"] = np.array(
            [2, 2], dtype=np.int32
        )
    with pytest.raises(ValueError, match="binned"):
        prepare_scan(document(True), cropped.parent.parent, ROWS)
