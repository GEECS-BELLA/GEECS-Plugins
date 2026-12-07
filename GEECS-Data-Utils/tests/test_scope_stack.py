"""A native EPICS scope's capture stack (io/scope_stack.py, the scope kind of io/scan_stack.py).

The scope's IOC writes a scan as a camera does — one NDFileHDF5 stack,
one capture per frame, stamped by the EPICS pair — but its frames are
``(samples, channels)`` volts with the time axis in the scope contract's
attributes. These tests pin the four rules the reader adds: the stack
says it is a scope's (its attributes, never the device name), the time
axis is ``(i - PreTriggerSamples) * SampleInterval`` from either
attribute type the writers use, a disabled channel is never offered, and
a capture joins to its row by stamp as a camera frame does. The stacks
in ``tests/data/scope_stacks/`` are the writer's own; each is checked
against the same rules.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from geecs_data_utils.io import (
    Data1DConfig,
    Data1DType,
    ShotRef,
    read_1d_data,
    read_scope_capture,
    scope_capture,
    scope_channel_names,
    scope_time_axis,
    stack_content_kind,
)
from geecs_data_utils.io.scan_stack import (
    LABVIEW_EPOCH_OFFSET,
    find_stack_file,
    read_stack_attributes,
    read_stack_timestamps,
    stack_finalized,
)
from geecs_data_utils.io import shot_traces
from geecs_data_utils.shot_join import frame_columns_from_attributes
from geecs_data_utils.testing import write_scope_stack

WRITER_STACKS = sorted((Path(__file__).parent / "data" / "scope_stacks").glob("*.h5"))

DEVICE = "U_Scope"


def _volts(captures=3, samples=8, channels=2):
    """Capture k, channel c, sample i holds ``k + 10 c + i / 100`` volts."""
    k, i, c = np.meshgrid(
        np.arange(captures), np.arange(samples), np.arange(channels), indexing="ij"
    )
    return (k + 10.0 * c + i / 100.0).astype(np.float32)


def _trace_config(channel=0):
    return Data1DConfig(data_type=Data1DType.PVA_STACK, trace_index=channel)


# --------------------------------------------------------------------------
# What the stack says it is
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("on_dataset", "in_group"), [(True, True), (True, False), (False, True)]
)
def test_a_scope_stack_is_known_by_its_time_axis_attributes(
    tmp_path, on_dataset, in_group
):
    path = write_scope_stack(
        tmp_path / "s.h5",
        _volts(),
        axis_on_dataset=on_dataset,
        axis_in_group=in_group,
    )
    assert stack_content_kind(path) == "scope"


def test_without_the_attributes_the_same_frames_are_an_image(tmp_path):
    """The shape alone is a camera's: (N, 8, 2) could be pixels."""
    path = write_scope_stack(
        tmp_path / "s.h5", _volts(), axis_on_dataset=False, axis_in_group=False
    )
    assert stack_content_kind(path) == "image"


def test_one_attribute_of_the_pair_is_not_a_scope(tmp_path):
    path = write_scope_stack(
        tmp_path / "s.h5", _volts(), axis_on_dataset=False, axis_in_group=False
    )
    with h5py.File(path, "a") as f:
        f["/entry/data/data"].attrs["SampleInterval"] = 1e-9
    assert stack_content_kind(path) == "image"


def test_a_scope_stack_of_another_rank_is_refused(tmp_path):
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as f:
        frames = f.create_dataset("/entry/data/data", data=np.zeros((2, 3, 4, 2)))
        frames.attrs["SampleInterval"] = 1e-9
        frames.attrs["PreTriggerSamples"] = 0
    with pytest.raises(ValueError, match="scope stack of frame shape"):
        stack_content_kind(path)


def test_a_scope_stack_is_a_finalized_stack_with_epics_stamps(tmp_path):
    """find_stack_file and the stamps need no scope code: it is a native camera's layout."""
    device = tmp_path / DEVICE
    device.mkdir()
    stamps = [1.8e9 + 0.25, 1.8e9 + 1.5]
    path = write_scope_stack(device / f"{DEVICE}.h5", _volts(2), unix_stamps=stamps)
    assert find_stack_file(device) == path
    with h5py.File(path, "r") as f:
        assert stack_finalized(f)
    np.testing.assert_allclose(read_stack_timestamps(path), stamps, atol=1e-6)


# --------------------------------------------------------------------------
# One capture: the time axis and the channels
# --------------------------------------------------------------------------


@pytest.mark.parametrize("integer_attributes", [False, True])
def test_the_time_axis_is_rebuilt_from_either_attribute_type(
    tmp_path, integer_attributes
):
    """The simulator writes Float64, the PicoScope driver Int32: both read the same."""
    path = write_scope_stack(
        tmp_path / "s.h5",
        _volts(samples=10),
        sample_interval=4e-9,
        pre_trigger_samples=4,
        integer_attributes=integer_attributes,
    )
    capture = read_scope_capture(path, 1)
    assert capture.pre_trigger_samples == 4
    assert capture.sample_interval == pytest.approx(4e-9)
    np.testing.assert_allclose(capture.time, (np.arange(10) - 4) * 4e-9)
    assert capture.time[4] == 0.0
    assert capture.resolution_bits == 12


def test_volts_are_as_stored_per_channel(tmp_path):
    volts = _volts()
    path = write_scope_stack(tmp_path / "s.h5", volts)
    capture = read_scope_capture(ShotRef(path, 2))
    assert [c.name for c in capture.channels] == ["A", "B"]
    np.testing.assert_array_equal(capture.channel("B").volts, volts[2, :, 1])
    assert capture.channel("A").range_v == pytest.approx(0.1)
    assert capture.channel("A").offset_v == 0.0
    assert capture.stamp == pytest.approx(1.8e9 + 2)


def test_read_1d_data_gives_one_channel_against_time(tmp_path):
    volts = _volts(samples=6)
    path = write_scope_stack(
        tmp_path / "s.h5", volts, sample_interval=2e-9, pre_trigger_samples=2
    )
    result = read_1d_data(ShotRef(path, 1), _trace_config(1))
    np.testing.assert_allclose(result.data[:, 0], (np.arange(6) - 2) * 2e-9)
    np.testing.assert_allclose(result.data[:, 1], volts[1, :, 1])
    assert result.data.dtype == np.float64
    assert (result.x_units, result.y_units) == ("s", "V")
    assert (result.x_label, result.y_label) == ("Time", "Channel B")


def test_a_one_channel_writer_reads_as_channel_a(tmp_path):
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as f:
        frames = f.create_dataset("/entry/data/data", data=np.ones((2, 5), "f4"))
        frames.attrs["SampleInterval"] = 1e-9
        frames.attrs["PreTriggerSamples"] = np.int32(1)
    assert stack_content_kind(path) == "scope"
    assert scope_channel_names(path) == ("A",)
    result = read_1d_data(ShotRef(path, 0), _trace_config(0))
    np.testing.assert_allclose(result.data[:, 0], (np.arange(5) - 1) * 1e-9)


def test_the_capture_s_own_axis_rules_over_the_dataset_s(tmp_path):
    """The dataset carries the first capture's; each capture carries its own."""
    path = write_scope_stack(tmp_path / "s.h5", _volts(samples=4), sample_interval=1e-9)
    with h5py.File(path, "a") as f:
        f["/entry/instrument/NDAttributes/SampleInterval"][1] = 2e-9
    assert read_scope_capture(path, 0).sample_interval == pytest.approx(1e-9)
    assert read_scope_capture(path, 1).sample_interval == pytest.approx(2e-9)


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("SampleInterval", 0.0, "SampleInterval"),
        ("SampleInterval", np.nan, "SampleInterval"),
        ("PreTriggerSamples", 2.5, "whole number"),
        ("PreTriggerSamples", -1.0, "whole number"),
    ],
)
def test_an_unusable_time_axis_is_refused(tmp_path, name, value, match):
    path = write_scope_stack(tmp_path / "s.h5", _volts(), axis_in_group=False)
    with h5py.File(path, "a") as f:
        f["/entry/data/data"].attrs[name] = value
    with pytest.raises(ValueError, match=match):
        read_scope_capture(path, 0)


def test_a_capture_outside_the_stack_is_refused(tmp_path):
    path = write_scope_stack(tmp_path / "s.h5", _volts(2))
    with pytest.raises(IndexError):
        read_scope_capture(path, 2)
    with pytest.raises(IndexError):
        read_1d_data(ShotRef(path, 5), _trace_config())


def test_frames_read_sideways_are_refused(tmp_path):
    """(N, channels, samples) would read 2 'samples' of 8 'channels': two Enabled<CH> say not."""
    path = write_scope_stack(tmp_path / "s.h5", _volts(), enabled=[True, True])
    with h5py.File(path, "a") as f:
        frames = f["/entry/data/data"][()].transpose(0, 2, 1)
        attrs = dict(f["/entry/data/data"].attrs)
        del f["/entry/data/data"], f["/entry/instrument/detector/data"]
        new = f.create_dataset("/entry/data/data", data=frames)
        for key, value in attrs.items():
            new.attrs[key] = value
    with pytest.raises(ValueError, match="not \\(samples, channels\\)"):
        read_scope_capture(path, 0)


def test_a_non_scope_stack_is_not_read_as_one(tmp_path):
    path = write_scope_stack(
        tmp_path / "s.h5", _volts(), axis_on_dataset=False, axis_in_group=False
    )
    with pytest.raises(ValueError, match="image stack, not a scope"):
        read_scope_capture(path, 0)


# --------------------------------------------------------------------------
# Disabled channels are dropped
# --------------------------------------------------------------------------


def _with_b_off(volts):
    volts = volts.copy()
    volts[:, :, 1] = np.nan
    return volts


@pytest.mark.parametrize("integer_attributes", [False, True])
def test_a_channel_enabled_says_off_is_dropped(tmp_path, integer_attributes):
    path = write_scope_stack(
        tmp_path / "s.h5",
        _with_b_off(_volts()),
        enabled=[True, False],
        integer_attributes=integer_attributes,
    )
    assert scope_channel_names(path) == ("A",)
    assert [c.name for c in read_scope_capture(path, 0).channels] == ["A"]
    with pytest.raises(ValueError, match="channel B is not enabled"):
        read_1d_data(ShotRef(path, 0), _trace_config(1))


def test_the_declaration_rules_over_stray_values(tmp_path):
    """Enabled<CH> = 0 drops the channel whatever its column holds."""
    path = write_scope_stack(tmp_path / "s.h5", _volts(), enabled=[True, False])
    assert scope_channel_names(path) == ("A",)
    assert [c.name for c in read_scope_capture(path, 0).channels] == ["A"]


def test_without_enabled_a_nan_channel_is_dropped(tmp_path):
    path = write_scope_stack(tmp_path / "s.h5", _with_b_off(_volts()), enabled=None)
    assert scope_channel_names(path) == ("A",)
    assert [c.name for c in read_scope_capture(path, 1).channels] == ["A"]


def test_a_channel_declared_on_with_no_value_is_refused_alone(tmp_path):
    """Capture 1 says B is on but B holds nothing: B is refused, A still reads."""
    volts = _volts()
    volts[1, :, 1] = np.nan
    path = write_scope_stack(tmp_path / "s.h5", volts, enabled=[True, True])
    capture = read_scope_capture(path, 1)
    assert [c.name for c in capture.channels] == ["A"]
    assert capture.disagreeing == ("B",)
    with pytest.raises(ValueError, match="frame and its attributes disagree"):
        capture.channel("B")
    with pytest.raises(ValueError, match="frame and its attributes disagree"):
        read_1d_data(ShotRef(path, 1), _trace_config(1))
    np.testing.assert_allclose(
        read_1d_data(ShotRef(path, 1), _trace_config(0)).data[:, 1], volts[1, :, 0]
    )


def test_enabled_is_read_per_capture(tmp_path):
    """B switched on from capture 1: listed for the stack, offered per capture."""
    volts = _volts()
    volts[0, :, 1] = np.nan
    flags = np.array([[True, False], [True, True], [True, True]])
    path = write_scope_stack(tmp_path / "s.h5", volts, enabled=flags)
    assert scope_channel_names(path) == ("A", "B")
    assert [c.name for c in read_scope_capture(path, 0).channels] == ["A"]
    assert [c.name for c in read_scope_capture(path, 2).channels] == ["A", "B"]


def test_a_channel_past_the_frame_is_refused(tmp_path):
    path = write_scope_stack(tmp_path / "s.h5", _volts(channels=2))
    with pytest.raises(ValueError, match="no channel letter|not enabled"):
        read_1d_data(ShotRef(path, 0), _trace_config(2))


# --------------------------------------------------------------------------
# Joined to the rows like a camera's frames
# --------------------------------------------------------------------------


@pytest.fixture()
def scan_folder(tmp_path):
    """A scan of four rows; the scope missed row 2 and wrote one orphan capture."""
    folder = tmp_path / "Expt" / "Y2026" / "12-Dec" / "26_1204" / "scans" / "Scan007"
    (folder / DEVICE).mkdir(parents=True)
    # Captures: rows 1, 3, 4, then an orphan (a step's extra edge).
    stamps = [1.8e9 + 0.125, 1.8e9 + 2.125, 1.8e9 + 3.125, 1.8e9 + 3.625]
    write_scope_stack(
        folder / DEVICE / f"{DEVICE}.h5",
        _volts(captures=4),
        unix_stamps=stamps,
        sample_interval=1e-9,
        pre_trigger_samples=2,
    )
    (folder / "CAM-X").mkdir()
    return folder


def _rows():
    lv = np.array([0.125, np.nan, 2.125, 3.125]) + 1.8e9 + LABVIEW_EPOCH_OFFSET
    return pd.DataFrame({f"{DEVICE} acq_timestamp": lv, "Shotnumber": [1, 2, 3, 4]})


def test_a_scope_stack_is_a_trace_device_with_its_enabled_channels(scan_folder):
    probe = shot_traces.trace_device(scan_folder, DEVICE)
    assert (probe.kind, probe.content, probe.channels) == ("stack", "scope", ("A", "B"))


def test_a_row_reads_its_own_capture_by_stamp(scan_folder):
    rows = _rows()
    found = shot_traces.load_row_trace(scan_folder, rows, DEVICE, 3, channel=1)
    assert found.kind == "stack" and found.content == "scope"
    # Row 3 is capture 1 (row 2 was missed), channel B: 1 + 10 + i / 100.
    np.testing.assert_allclose(found.result.data[:, 1], 11 + np.arange(8) / 100)
    np.testing.assert_allclose(found.result.data[:, 0], (np.arange(8) - 2) * 1e-9)


def test_a_missed_row_has_no_trace_never_a_neighbour_s(scan_folder):
    found = shot_traces.load_row_trace(scan_folder, _rows(), DEVICE, 2, channel=0)
    assert found.result is None
    assert "missed" in found.reason


def test_the_channel_index_follows_the_enabled_letters(scan_folder):
    """With A off, the gallery's channel 0 is B — read from B's column."""
    path = scan_folder / DEVICE / f"{DEVICE}.h5"
    volts = _volts(captures=4)
    volts[:, :, 0] = np.nan
    write_scope_stack(
        path,
        volts,
        enabled=[False, True],
        unix_stamps=[1.8e9 + 0.125, 1.8e9 + 2.125, 1.8e9 + 3.125, 1.8e9 + 3.625],
    )
    probe = shot_traces.trace_device(scan_folder, DEVICE)
    assert probe.channels == ("B",)
    found = shot_traces.load_row_trace(scan_folder, _rows(), DEVICE, 1, 0, probe)
    np.testing.assert_allclose(found.result.data[:, 1], 10 + np.arange(8) / 100)
    missing = shot_traces.load_row_trace(scan_folder, _rows(), DEVICE, 1, 1, probe)
    assert missing.result is None and "no channel 1" in missing.reason


def test_a_bin_averages_one_channel_over_its_rows(scan_folder):
    found = shot_traces.average_trace_rows(scan_folder, _rows(), DEVICE, [1, 3], 0)
    # Captures 0 and 1 of channel A: k + i / 100, averaged.
    np.testing.assert_allclose(found.result.data[:, 1], 0.5 + np.arange(8) / 100)


def test_a_pooled_bin_reads_one_letter_across_scans(scan_folder, tmp_path):
    """Scan 1 has A, B on and scan 2 A, C: channel 1 of scan 1 is B, never scan 2's C."""
    other = tmp_path / "Expt" / "Y2026" / "12-Dec" / "26_1204" / "scans" / "Scan008"
    (other / DEVICE).mkdir(parents=True)
    volts = _volts(captures=4, channels=3)
    volts[:, :, 1] = np.nan
    write_scope_stack(
        other / DEVICE / f"{DEVICE}.h5",
        volts,
        enabled=[True, False, True],
        unix_stamps=[1.8e9 + 0.125, 1.8e9 + 2.125, 1.8e9 + 3.125, 1.8e9 + 3.625],
        sample_interval=1e-9,
        pre_trigger_samples=2,
    )
    assert shot_traces.trace_device(other, DEVICE).channels == ("A", "C")
    parts = [
        shot_traces.ScanRows(scan_folder, _rows(), (1,)),
        shot_traces.ScanRows(other, _rows(), (1,)),
    ]
    found = shot_traces.average_trace_scan_rows(parts, DEVICE, 1)
    # Only scan 1's capture 0, channel B: 10 + i / 100 (C would be 20 + ...).
    np.testing.assert_allclose(found.result.data[:, 1], 10 + np.arange(8) / 100)
    # Channel A is in both scans: the mean of the two captures 0 (both 0 + i / 100).
    both = shot_traces.average_trace_scan_rows(parts, DEVICE, 0)
    np.testing.assert_allclose(both.result.data[:, 1], np.arange(8) / 100)


def test_a_pooled_bin_finds_the_letter_when_a_later_scan_has_fewer_channels(
    scan_folder, tmp_path
):
    """Scan 1 has A, B on and scan 2 only B: channel 1 of scan 1 is B, read at index 0 in scan 2."""
    other = tmp_path / "Expt" / "Y2026" / "12-Dec" / "26_1204" / "scans" / "Scan009"
    (other / DEVICE).mkdir(parents=True)
    volts = _volts(captures=4)
    volts[:, :, 0] = np.nan
    write_scope_stack(
        other / DEVICE / f"{DEVICE}.h5",
        volts,
        enabled=[False, True],
        unix_stamps=[1.8e9 + 0.125, 1.8e9 + 2.125, 1.8e9 + 3.125, 1.8e9 + 3.625],
        sample_interval=1e-9,
        pre_trigger_samples=2,
    )
    assert shot_traces.trace_device(other, DEVICE).channels == ("B",)
    parts = [
        shot_traces.ScanRows(scan_folder, _rows(), (1,)),
        shot_traces.ScanRows(other, _rows(), (3,)),
    ]
    found = shot_traces.average_trace_scan_rows(parts, DEVICE, 1)
    # Scan 1's capture 0 of B (10 + i / 100) and scan 2's capture 1 of B (11 + i / 100).
    np.testing.assert_allclose(found.result.data[:, 1], 10.5 + np.arange(8) / 100)
    # Channel A is not enabled in scan 2: scan 1's capture alone.
    alone = shot_traces.average_trace_scan_rows(parts, DEVICE, 0)
    np.testing.assert_allclose(alone.result.data[:, 1], np.arange(8) / 100)


def test_the_shot_join_sees_the_stamp_and_no_scope_setting_column(scan_folder):
    """The scope's NDAttributes are the writer's, not row columns: only the stamp joins."""
    path = scan_folder / DEVICE / f"{DEVICE}.h5"
    columns = frame_columns_from_attributes(
        DEVICE,
        read_stack_attributes(path),
        labview_epoch_offset=LABVIEW_EPOCH_OFFSET,
    )
    assert list(columns.columns) == [f"{DEVICE}-acq_timestamp"]
    np.testing.assert_allclose(
        columns.stamps,
        np.array([0.125, 2.125, 3.125, 3.625]) + 1.8e9 + LABVIEW_EPOCH_OFFSET,
        atol=1e-6,
    )


# --------------------------------------------------------------------------
# The writer's own stacks
# --------------------------------------------------------------------------


def test_the_time_axis_helper():
    np.testing.assert_allclose(scope_time_axis(4, 2.0, 1), [-2.0, 0.0, 2.0, 4.0])


@pytest.mark.parametrize("path", WRITER_STACKS, ids=lambda p: p.name)
def test_a_writer_stack_conforms(path):
    """Every stack in tests/data/scope_stacks: a finalized scope stack, every capture readable."""
    with h5py.File(path, "r", locking=False) as f:
        assert stack_finalized(f)
        frames = f["/entry/data/data"]
        count, samples = frames.shape[:2]
    assert stack_content_kind(path) == "scope"
    names = scope_channel_names(path)
    assert names, "no enabled channel"
    stamps = read_stack_timestamps(path)
    assert len(stamps) == count and np.all(np.diff(stamps) > 0)
    for index in range(count):
        capture = read_scope_capture(path, index)
        assert tuple(c.name for c in capture.channels) == names
        assert capture.time.shape == (samples,)
        assert capture.time[capture.pre_trigger_samples] == 0.0
        assert capture.stamp == pytest.approx(stamps[index])
        for channel in capture.channels:
            assert np.isfinite(channel.volts).all()
            assert np.isfinite(channel.range_v)
    result = read_1d_data(ShotRef(path, count - 1), _trace_config(0))
    assert result.data.shape == (samples, 2)


def test_the_picoscope_stack_reads_as_measured():
    """The real scope (5242D, external trigger, no beam): Int32 integral attributes."""
    path = (
        Path(__file__).parent / "data" / "scope_stacks" / "picoscope5242d_2026-12-04.h5"
    )
    with h5py.File(path, "r", locking=False) as f:
        group = f["/entry/instrument/NDAttributes"]
        assert group["PreTriggerSamples"].dtype == np.int32
        assert group["EnabledA"].dtype == np.int32
        assert "EnabledC" not in group  # a two-channel model
    capture = read_scope_capture(path, 0)
    assert [c.name for c in capture.channels] == ["A", "B"]
    assert capture.sample_interval == pytest.approx(4e-9)
    assert capture.pre_trigger_samples == 1500
    assert capture.resolution_bits == 12
    assert capture.channel("B").range_v == pytest.approx(0.1)
    assert capture.channel("A").volts.shape == (3000,)


def test_the_simulator_stack_reads_as_measured():
    """The first writer stack: 5 captures, 3000 samples, A and B, 4 ns, 1500 pre-trigger."""
    path = Path(__file__).parent / "data" / "scope_stacks" / "sim_2026-12-03.h5"
    capture = read_scope_capture(path, 0)
    assert [c.name for c in capture.channels] == ["A", "B"]
    assert capture.sample_interval == pytest.approx(4e-9)
    assert capture.pre_trigger_samples == 1500
    assert capture.time[0] == pytest.approx(-1500 * 4e-9)
    assert capture.channel("A").volts.shape == (3000,)


# --------------------------------------------------------------------------
# One builder: a capture from its frame and attributes (a live stream's)
# --------------------------------------------------------------------------


def _stream_attributes(enabled=(1, 1)):
    """A capture's NDAttributes as a live client receives them from the stream."""
    attributes = {
        "SampleInterval": 4e-9,
        "PreTriggerSamples": 3.0,
        "ResolutionBits": 12.0,
    }
    for k, flag in enumerate(enabled):
        letter = chr(ord("A") + k)
        attributes |= {
            f"Enabled{letter}": float(flag),
            f"Range{letter}": 0.1,
            f"Offset{letter}": 0.0,
        }
    return attributes


def test_a_capture_from_the_stream_is_the_stacks(tmp_path):
    """The live builder and the stack reader give the same time axis and volts, bit for bit."""
    volts = _volts()
    path = write_scope_stack(
        tmp_path / "s.h5", volts, pre_trigger_samples=3, enabled=[True, True]
    )
    for index in range(volts.shape[0]):
        stored = read_scope_capture(path, index)
        live = scope_capture(volts[index], _stream_attributes(), index=index)
        assert np.array_equal(live.time, stored.time)
        for name in ("A", "B"):
            assert np.array_equal(live.trace(name).data, stored.trace(name).data)
        trace = read_1d_data(ShotRef(path, index), _trace_config(1)).data
        assert np.array_equal(live.trace("B").data, trace)


def test_a_stream_capture_is_refused_as_the_stacks_are():
    volts = _volts()[0]
    with pytest.raises(
        ValueError, match="stream: capture 9 has no usable SampleInterval"
    ):
        scope_capture(volts, {"PreTriggerSamples": 0.0}, index=9, source="stream")
    # Enabled letters that do not end at the last column, either way, as the stack's.
    for enabled in ((1, 1, 1), (1,)):
        with pytest.raises(ValueError, match="not \\(samples, channels\\)"):
            scope_capture(volts, _stream_attributes(enabled=enabled))
    off = scope_capture(volts, _stream_attributes(enabled=(1, 0)))
    assert [c.name for c in off.channels] == ["A"]
    with pytest.raises(KeyError, match="channel B is not enabled"):
        off.channel("B")
    # A text attribute (the model's name) reads as absent, not as a failure.
    named = scope_capture(volts, {**_stream_attributes(), "Model": "5242D"})
    assert [c.name for c in named.channels] == ["A", "B"]
