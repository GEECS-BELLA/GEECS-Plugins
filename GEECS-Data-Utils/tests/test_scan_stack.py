"""Reader tests for capture frame stacks (io/scan_stack.py)."""

from __future__ import annotations

import pickle

import h5py
import numpy as np
import pytest

from geecs_data_utils.io.scan_stack import (
    LABVIEW_EPOCH_OFFSET,
    ShotRef,
    find_stack_file,
    FRAMES_DATASET,
    TIMESTAMPS_DATASET,
    is_stack_file,
    open_stack,
    read_frame,
    read_sensor_origin,
    read_shot,
    read_stack_timestamps,
)


def _write_stack(
    device_dir, n=3, frames_dataset=FRAMES_DATASET, timestamps=TIMESTAMPS_DATASET
):
    """Write a minimal contract-conformant stack, as the file plugin would."""
    device_dir.mkdir(parents=True, exist_ok=True)
    path = device_dir / f"{device_dir.name}.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.attrs["device"] = device_dir.name
        f.create_dataset(
            frames_dataset,
            data=np.stack([np.full((4, 5), i, dtype=np.uint16) for i in range(n)]),
            chunks=(1, 4, 5),
        )
        f.create_dataset(timestamps, data=np.arange(n) + 1000.0)
        f.create_dataset(
            "/entry/instrument/NDAttributes/recv_timestamp", data=np.arange(n) + 2000.0
        )
    return path


def test_device_prefixed_timestamps_are_the_current_layout(tmp_path) -> None:
    """``<device>-hdf-<var>-frame_acq_timestamp`` (GeecsPvaGateway >= 0.8) reads like the bare name did."""
    from geecs_data_utils.io.scan_stack import (
        read_shot_for_acq_timestamp,
        timestamps_dataset,
    )

    device_dir = tmp_path / "UC_Cam"
    current = "/entry/instrument/NDAttributes/uc_cam-hdf-image-frame_acq_timestamp"
    path = _write_stack(device_dir, timestamps=current)
    assert is_stack_file(path) and find_stack_file(device_dir) == path
    with h5py.File(path, "r") as f:
        assert timestamps_dataset(f) == current
    np.testing.assert_array_equal(read_stack_timestamps(path), [1000.0, 1001.0, 1002.0])
    index, frame = read_shot_for_acq_timestamp(path, 1001.0, labview_epoch=False)
    assert index == 1 and frame[0, 0] == 1
    # A stack with neither spelling is not a stack.
    with h5py.File(path, "a") as f:
        del f[current]
    assert not is_stack_file(path)


def test_find_and_validate_stack(tmp_path) -> None:
    """find_stack_file locates <device>/<device>.h5 and validates the layout."""
    device_dir = tmp_path / "UC_Cam"
    path = _write_stack(device_dir)
    assert find_stack_file(device_dir) == path
    assert is_stack_file(path)


def test_wrong_layout_is_not_a_stack(tmp_path) -> None:
    """Dispatch is on the layout's datasets, never the extension."""
    device_dir = tmp_path / "UC_Cam"
    _write_stack(device_dir, frames_dataset="/frames")
    assert find_stack_file(device_dir) is None


def test_absent_or_garbage_file_is_none(tmp_path) -> None:
    """Absent stack means 'not captured' — never an error."""
    device_dir = tmp_path / "UC_Cam"
    device_dir.mkdir()
    assert find_stack_file(device_dir) is None
    (device_dir / "UC_Cam.h5").write_bytes(b"not hdf5 at all")
    assert find_stack_file(device_dir) is None


def test_read_shot_and_timestamps(tmp_path) -> None:
    """read_shot returns the exact frame; timestamps convert epochs."""
    path = _write_stack(tmp_path / "UC_Cam")
    frame = read_shot(path, 2)
    assert frame.shape == (4, 5)
    assert (frame == 2).all()
    unix = read_stack_timestamps(path)
    lv = read_stack_timestamps(path, labview_epoch=True)
    assert list(unix) == [1000.0, 1001.0, 1002.0]
    assert list(lv - unix) == [LABVIEW_EPOCH_OFFSET] * 3

    with pytest.raises(IndexError):
        read_shot(path, 3)
    with pytest.raises(TypeError):
        read_shot(path)  # plain path with no index


def test_read_frame_against_an_open_handle_matches_read_shot(tmp_path) -> None:
    """One handle across many frames reads what one open per frame reads."""
    path = _write_stack(tmp_path / "UC_Cam")
    with open_stack(path) as f:
        frames = [read_frame(f, i) for i in range(3)]
        with pytest.raises(IndexError, match="outside stack"):
            read_frame(f, 3)
    for i, frame in enumerate(frames):
        np.testing.assert_array_equal(frame, read_shot(path, i))


def test_shotref_behaves_as_path_and_pickles(tmp_path) -> None:
    """ShotRef travels like a Path AND survives process-pool pickling."""
    path = _write_stack(tmp_path / "UC_Cam")
    ref = ShotRef(path, 1)
    assert ref.exists()
    assert ref.parent == path.parent
    assert ref.shot_index == 1
    assert (read_shot(ref) == 1).all()

    clone = pickle.loads(pickle.dumps(ref))
    assert isinstance(clone, ShotRef)
    assert clone.shot_index == 1
    assert str(clone) == str(path)
    assert (read_shot(clone) == 1).all()


def test_derived_shotref_refused_cleanly(tmp_path) -> None:
    """Paths derived from a ShotRef carry no index — clean TypeError."""
    path = _write_stack(tmp_path / "UC_Cam")
    ref = ShotRef(path, 1)
    derived = ref.parent / path.name  # ShotRef-typed on 3.11, no index
    with pytest.raises(TypeError):
        read_shot(derived)


class TestSharedJoinHelpers:
    """The one canonical-millisecond stack join (portal/ScanAnalysis parity)."""

    def test_index_map_is_keep_first_on_duplicate_keys(self):
        from geecs_data_utils.io.scan_stack import stack_frame_index_map

        # two frames canonicalising to the same integer millisecond:
        # the FIRST index wins — the deterministic contract every
        # consumer must share (a keep-last consumer would serve a
        # different frame for the same shot).
        stamps = np.array([1000.0001, 1000.0004, 1001.0])
        index_map = stack_frame_index_map(stamps)
        assert index_map[1000000] == 0
        assert index_map[1001000] == 2

    def test_frame_index_probe_is_exact_keys_never_a_window(self):
        from geecs_data_utils.io.scan_stack import (
            frame_index_for_timestamp,
            stack_frame_index_map,
        )

        index_map = stack_frame_index_map(np.array([1000.0, 1002.0]))
        assert frame_index_for_timestamp(index_map, 1000.0) == 0
        # A genuinely divergent boundary value: this row double keys to
        # 1000001 while the frame keyed 1000000 — only the ±1 candidate
        # probe joins them (a bare exact-key lookup must fail here).
        assert frame_index_for_timestamp(index_map, 1000.0006) == 0
        # …but ±1 ms is rounding canonicalisation, never a tolerance
        # window: 2.4 ms away must refuse.
        assert frame_index_for_timestamp(index_map, 1000.0024) is None

    def test_read_shot_for_acq_timestamp_single_open(self, tmp_path):
        from geecs_data_utils.io.scan_stack import read_shot_for_acq_timestamp

        path = _write_stack(tmp_path / "UC_Cam", n=3)
        # stored Unix 1001.0 → LabVIEW key; frames are filled with their index
        joined = read_shot_for_acq_timestamp(path, 1001.0 + LABVIEW_EPOCH_OFFSET)
        assert joined is not None
        index, frame = joined
        assert index == 1
        assert frame[0, 0] == 1
        assert read_shot_for_acq_timestamp(path, 999.0 + LABVIEW_EPOCH_OFFSET) is None


def test_stack_attributes_read_and_parse(tmp_path) -> None:
    """The per-frame scalars (GeecsPvaGateway >= 0.9) read beside the stamps."""
    from geecs_data_utils.io.scan_stack import (
        parse_attribute_name,
        read_stack_attributes,
    )

    device_dir = tmp_path / "UC_Cam"
    stamps = "/entry/instrument/NDAttributes/uc_cam-hdf-image-frame_acq_timestamp"
    path = _write_stack(device_dir, timestamps=stamps)
    with h5py.File(path, "a") as f:
        f.create_dataset(
            "/entry/instrument/NDAttributes/uc_cam-hdf-image-maxcounts",
            data=[4095.0, np.nan, 4000.0],
        )
        # A non-numeric member (another writer's STRING attribute) is skipped.
        f.create_dataset(
            "/entry/instrument/NDAttributes/label", data=np.array([b"a", b"b", b"c"])
        )
        f.attrs["scalar_attributes"] = ["uc_cam-hdf-image-maxcounts"]
        f.attrs["scalar_variables"] = ["MaxCounts"]
    from geecs_data_utils.io import stack_scalar_variables  # exported like its siblings

    assert stack_scalar_variables(path) == {"uc_cam-hdf-image-maxcounts": "MaxCounts"}
    attrs = read_stack_attributes(path)
    assert set(attrs) == {
        "uc_cam-hdf-image-frame_acq_timestamp",
        "recv_timestamp",
        "uc_cam-hdf-image-maxcounts",
    }
    np.testing.assert_array_equal(
        attrs["uc_cam-hdf-image-maxcounts"][[0, 2]], [4095.0, 4000.0]
    )
    assert np.isnan(attrs["uc_cam-hdf-image-maxcounts"][1])
    assert parse_attribute_name("uc_cam-hdf-image-maxcounts") == (
        "uc_cam",
        "image",
        "maxcounts",
    )
    assert parse_attribute_name("uc_cam-hdf-image-frame_acq_timestamp") == (
        "uc_cam",
        "image",
        "frame_acq_timestamp",
    )
    assert parse_attribute_name("recv_timestamp") is None
    assert parse_attribute_name("uc_cam-hdf-image") is None
    # A pre-0.9 stack: stamps only, no manifest.
    older = _write_stack(tmp_path / "UC_Old")
    assert stack_scalar_variables(older) == {}
    # Half a manifest is no manifest.
    with h5py.File(older, "a") as f:
        f.attrs["scalar_attributes"] = ["uc_old-hdf-image-x"]
    assert stack_scalar_variables(older) == {}
    assert set(read_stack_attributes(older)) == {"acq_timestamp", "recv_timestamp"}


def test_file_epoch_matches_utc_epoch_difference():
    from datetime import datetime, timezone

    assert (
        LABVIEW_EPOCH_OFFSET
        == (
            datetime(1970, 1, 1, tzinfo=timezone.utc)
            - datetime(1904, 1, 1, tzinfo=timezone.utc)
        ).total_seconds()
    )


class TestStockAreaDetectorStacks:
    """A native EPICS camera's stock NDFileHDF5 stack (the native EPICS devices design).

    No GEECS stamp: the per-frame wall clock is areaDetector's EPICS
    timestamp pair, and ``finalized`` sits on ``/entry`` (written on close by
    the IOC's layout).  The sec/nsec values are a real bench capture's
    (a Linux camera IOC host, ADCore 3.14, 2026-10-22).
    """

    SEC = np.array([1161484182, 1161484183, 1161484183], dtype=np.uint32)
    NSEC = np.array([872442764, 171490720, 447429895], dtype=np.uint32)

    def _write(self, device_dir, *, finalized=None, camera_clock_only=False):
        from geecs_data_utils.io.scan_stack import (
            ATTRIBUTES_GROUP,
            EPICS_TS_NSEC,
            EPICS_TS_SEC,
        )

        device_dir.mkdir(parents=True, exist_ok=True)
        path = device_dir / f"{device_dir.name}.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset(
                FRAMES_DATASET,
                data=np.stack([np.full((4, 5), i, dtype=np.uint8) for i in range(3)]),
                chunks=(1, 4, 5),
            )
            group = f.require_group(ATTRIBUTES_GROUP)
            # ADAravis' NDArrayTimeStamp: the camera's power-up clock.
            group.create_dataset("NDArrayTimeStamp", data=[9452.86, 9453.16, 9453.43])
            if not camera_clock_only:
                group.create_dataset(EPICS_TS_SEC, data=self.SEC)
                group.create_dataset(EPICS_TS_NSEC, data=self.NSEC)
            if finalized == "entry":
                f["entry"].attrs["finalized"] = 1
            elif finalized == "root":
                f.attrs["finalized"] = True
        return path

    def test_is_a_stack_and_reads_unix_stamps(self, tmp_path) -> None:
        from datetime import datetime, timezone

        from geecs_data_utils.io.scan_stack import EPICS_EPOCH_OFFSET

        device_dir = tmp_path / "ADTEST_CAM1"
        path = self._write(device_dir)
        assert is_stack_file(path) and find_stack_file(device_dir) == path
        unix = read_stack_timestamps(path)
        expected = self.SEC.astype(float) + EPICS_EPOCH_OFFSET + self.NSEC * 1e-9
        np.testing.assert_allclose(unix, expected, rtol=0, atol=1e-6)
        # The pair is the bench run's wall clock, not some other epoch.
        assert (
            datetime.fromtimestamp(unix[0], tz=timezone.utc)
            .isoformat()
            .startswith("2026-10-22T02:29:42")
        )
        np.testing.assert_allclose(
            read_stack_timestamps(path, labview_epoch=True) - unix,
            LABVIEW_EPOCH_OFFSET,
        )

    def test_a_row_stamp_from_the_same_conversion_joins_exactly(self, tmp_path) -> None:
        """The row side (an IOC's EpicsTSSec/Nsec PVs) and the stack side share one function."""
        from geecs_data_utils.io.scan_stack import (
            epics_timestamp_to_unix,
            frame_index_for_acq_timestamp,
            read_shot_for_acq_timestamp,
        )

        path = self._write(tmp_path / "ADTEST_CAM1")
        for index in range(3):
            # PV reads are plain ints, not the stack's uint32 arrays.
            row = float(
                epics_timestamp_to_unix(int(self.SEC[index]), int(self.NSEC[index]))
            )
            row += LABVIEW_EPOCH_OFFSET
            assert frame_index_for_acq_timestamp(path, row) == index
            joined, frame = read_shot_for_acq_timestamp(path, row)
            assert joined == index and frame[0, 0] == index

    def test_the_geecs_stamp_wins_when_both_exist(self, tmp_path) -> None:
        from geecs_data_utils.io.scan_stack import frame_stamps

        path = self._write(tmp_path / "ADTEST_CAM1")
        geecs = (
            "/entry/instrument/NDAttributes/adtest_cam1-hdf-image-frame_acq_timestamp"
        )
        with h5py.File(path, "a") as f:
            f.create_dataset(geecs, data=[1.0, 2.0, 3.0])
        with open_stack(path) as f:
            np.testing.assert_array_equal(frame_stamps(f), [1.0, 2.0, 3.0])

    def test_the_camera_clock_alone_is_never_a_stamp(self, tmp_path) -> None:
        """NDArrayTimeStamp is seconds since the camera powered up: no join key."""
        from geecs_data_utils.io.scan_stack import frame_stamps

        path = self._write(tmp_path / "ADTEST_CAM1", camera_clock_only=True)
        assert not is_stack_file(path)
        with open_stack(path) as f:
            assert frame_stamps(f) is None
        with pytest.raises(KeyError, match="EPICS timestamp pair"):
            read_stack_timestamps(path)

    @pytest.mark.parametrize(
        ("where", "expected"), [(None, False), ("root", True), ("entry", True)]
    )
    def test_stack_finalized_reads_the_root_or_entry(self, tmp_path, where, expected):
        from geecs_data_utils.io.scan_stack import stack_finalized

        path = self._write(tmp_path / "ADTEST_CAM1", finalized=where)
        with open_stack(path) as f:
            assert stack_finalized(f) is expected

    def test_a_zero_entry_flag_is_not_finalized(self, tmp_path) -> None:
        from geecs_data_utils.io.scan_stack import stack_finalized

        path = self._write(tmp_path / "ADTEST_CAM1")
        with h5py.File(path, "a") as f:
            f["entry"].attrs["finalized"] = 0
        with open_stack(path) as f:
            assert stack_finalized(f) is False


def _with_geometry(path, **attrs):
    """Set the frames dataset's areaDetector geometry attributes (x, y order)."""
    with h5py.File(path, "r+") as f:
        for name, value in attrs.items():
            f[FRAMES_DATASET].attrs[name] = np.asarray(value, dtype=np.int32)
    return path


def test_sensor_origin_is_the_recorded_offset_as_row_then_column(tmp_path) -> None:
    path = _with_geometry(
        _write_stack(tmp_path / "Cam"),
        NDArrayDimOffset=[7, 200],
        NDArrayDimBinning=[1, 1],
        NDArrayDimReverse=[0, 0],
    )
    assert read_sensor_origin(path) == (200, 7)


def test_a_stack_recording_no_offset_is_at_the_origin(tmp_path) -> None:
    assert read_sensor_origin(_write_stack(tmp_path / "Cam")) == (0, 0)


@pytest.mark.parametrize(
    "attrs, message",
    [
        ({"NDArrayDimOffset": [0, 200], "NDArrayDimBinning": [2, 2]}, "binned"),
        ({"NDArrayDimOffset": [0, 200], "NDArrayDimReverse": [0, 1]}, "reversed"),
        ({"NDArrayDimOffset": [5]}, "not 2-D"),
        ({"NDArrayDimOffset": [-1, 0]}, "negative"),
    ],
)
def test_a_stack_whose_pixels_are_not_the_sensors_is_refused(
    tmp_path, attrs, message
) -> None:
    path = _with_geometry(_write_stack(tmp_path / "Cam"), **attrs)
    with pytest.raises(ValueError, match=message):
        read_sensor_origin(path)
