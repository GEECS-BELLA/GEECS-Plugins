"""Tests for the Tiled→legacy-scalar-file exporter (pure transform layer)."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pandas as pd
import pytest

from geecs_data_utils.tiled_export import build_legacy_scalar_dataframe


def _primary_df() -> pd.DataFrame:
    """A synthetic primary stream: data + companion + row-identity columns."""
    return pd.DataFrame(
        {
            "bin_number": [1, 1, 2, 2],
            "shot_index_in_bin": [1, 2, 1, 2],
            "scan_event_index": [1, 2, 3, 4],
            "wavemeter-wavelength_nm": [800.1, 800.2, 800.3, 800.4],
            "jet_x-position": [4.0, 4.0, 5.0, 5.0],
            # companion columns that must be dropped:
            "wavemeter-acq_timestamp": [1.0, 2.0, 3.0, 4.0],
            "wavemeter-shot_id": [1, 2, 3, 4],
            "wavemeter-valid": [True, True, True, True],
        }
    )


def _start_doc() -> dict:
    return {
        "scan_number": 12,
        "scan_folder": "/data/Undulator/.../scans/Scan012",
        "geecs_scalar_headers": {
            # ordered: jet_x first to assert header-map order is preserved
            "jet_x-position": "U_ESP_JetXYZ Position.Axis 1",
            "wavemeter-wavelength_nm": "UC_Wavemeter Wavelength (nm)",
        },
    }


def test_columns_and_order() -> None:
    df = build_legacy_scalar_dataframe(_start_doc(), _primary_df())
    assert list(df.columns) == [
        "Bin #",
        "scan",
        "U_ESP_JetXYZ Position.Axis 1",
        "UC_Wavemeter Wavelength (nm)",
        "Shotnumber",
    ]


def test_an_alias_map_keyed_by_header_still_names_the_column() -> None:
    """A run recorded before the map was keyed by event key re-exports the same."""
    start = {
        **_start_doc(),
        "geecs_column_aliases": {"U_ESP_JetXYZ Position.Axis 1": "Jet_X (mm)"},
    }
    df = build_legacy_scalar_dataframe(start, _primary_df())
    assert "U_ESP_JetXYZ Position.Axis 1 Alias:Jet_X (mm)" in df.columns


def test_an_aliased_header_is_written_as_master_control_writes_it() -> None:
    start = {
        **_start_doc(),
        "geecs_column_aliases": {"jet_x-position": "Jet_X (mm)"},
    }
    df = build_legacy_scalar_dataframe(start, _primary_df())
    assert list(df.columns)[2:4] == [
        "U_ESP_JetXYZ Position.Axis 1 Alias:Jet_X (mm)",
        "UC_Wavemeter Wavelength (nm)",
    ]
    # The readers find it by the plain name, as they find Master Control's.
    from geecs_data_utils.data.sfile import sfile_column

    assert sfile_column("U_ESP_JetXYZ Position.Axis 1", list(df.columns)) == (
        "U_ESP_JetXYZ Position.Axis 1 Alias:Jet_X (mm)"
    )


def test_companion_columns_dropped() -> None:
    df = build_legacy_scalar_dataframe(_start_doc(), _primary_df())
    for bad in ("wavemeter-acq_timestamp", "wavemeter-shot_id", "wavemeter-valid"):
        assert bad not in df.columns


def test_no_elapsed_time_column() -> None:
    df = build_legacy_scalar_dataframe(_start_doc(), _primary_df())
    assert "Elapsed Time" not in df.columns


def test_row_identity_values() -> None:
    df = build_legacy_scalar_dataframe(_start_doc(), _primary_df())
    assert list(df["Bin #"]) == [1, 1, 2, 2]
    assert list(df["scan"]) == [12, 12, 12, 12]
    assert list(df["Shotnumber"]) == [1, 2, 3, 4]


def test_tsv_roundtrip(tmp_path) -> None:
    df = build_legacy_scalar_dataframe(_start_doc(), _primary_df())
    buf = io.StringIO()
    df.to_csv(buf, sep="\t", index=False)
    reloaded = pd.read_csv(io.StringIO(buf.getvalue()), delimiter="\t")
    assert list(reloaded.columns) == list(df.columns)
    assert reloaded["UC_Wavemeter Wavelength (nm)"].iloc[0] == 800.1


def test_missing_bin_number_defaults_to_one() -> None:
    primary = _primary_df().drop(columns=["bin_number"])
    df = build_legacy_scalar_dataframe(_start_doc(), primary)
    assert list(df["Bin #"]) == [1, 1, 1, 1]


def test_export_uses_the_canonical_config_reader() -> None:
    """Issue #527: tiled_export delegates to tiled_catalog's one reader."""
    from geecs_data_utils import tiled_catalog, tiled_export

    assert tiled_export.read_tiled_config is tiled_catalog.read_tiled_config


def test_write_scalar_files_from_documents(tmp_path) -> None:
    """The worker's s-file callback path: start doc + primary DataFrame → both files."""
    from geecs_data_utils import write_scalar_files

    folder = tmp_path / "scans" / "Scan012"
    folder.mkdir(parents=True)
    start = {**_start_doc(), "scan_folder": str(folder)}
    result = write_scalar_files(start, _primary_df())
    assert result is not None
    scan_txt, sfile = result
    assert scan_txt == folder / "ScanDataScan012.txt"
    assert sfile == tmp_path / "analysis" / "s12.txt"
    reloaded = pd.read_csv(sfile, delimiter="\t")
    assert list(reloaded["Bin #"]) == [1, 1, 2, 2]
    assert list(reloaded.columns)[:2] == ["Bin #", "scan"]


def test_write_scalar_files_never_creates_the_scan_folder(tmp_path) -> None:
    from geecs_data_utils import write_scalar_files

    start = {**_start_doc(), "scan_folder": str(tmp_path / "scans" / "Scan099")}
    assert write_scalar_files(start, _primary_df()) is None
    assert not (tmp_path / "scans").exists()


def _settled_scan(tmp_path):
    folder = tmp_path / "26_0310" / "scans" / "Scan012"
    folder.mkdir(parents=True)
    (folder / "ScanInfoScan012.ini").write_text('[Scan Info]\nScanEndInfo = ""\n')
    return folder, {**_start_doc(), "scan_folder": str(folder)}


def _stall_the_s_file_write(monkeypatch, during):
    """Patch ``to_csv``: the table writes normally; the s-file write lands a partial file, then calls ``during`` and raises."""
    real = pd.DataFrame.to_csv

    def to_csv(self, path, *args, **kwargs):
        target = Path(path)
        if target.parent.name != "analysis":
            return real(self, path, *args, **kwargs)
        target.write_text("Bin #\tscan\n1\t")  # a partial row
        during()
        raise OSError("the share stalled")

    monkeypatch.setattr(pd.DataFrame, "to_csv", to_csv)


def test_a_s_file_still_being_written_does_not_exist_and_does_not_settle(
    tmp_path, monkeypatch
) -> None:
    """The settle rule reads the s-file's existence: mid-write it must not exist."""
    from geecs_data_utils import write_scalar_files
    from geecs_data_utils.data.sfile import (
        SETTLE_SECONDS,
        scan_is_settled,
        sfile_path_for_scan,
    )

    folder, start = _settled_scan(tmp_path)
    seen = {}

    def during():
        # the table and ScanInfo aged past the settle window
        later = time.time() + SETTLE_SECONDS + 1
        seen["exists"] = sfile_path_for_scan(folder).exists()
        seen["settled"] = scan_is_settled(folder, now=later)

    _stall_the_s_file_write(monkeypatch, during)
    with pytest.raises(OSError):
        write_scalar_files(start, _primary_df())
    assert seen == {"exists": False, "settled": False}


def test_a_failed_s_file_write_leaves_no_s_file_and_no_temp_file(
    tmp_path, monkeypatch
) -> None:
    from geecs_data_utils import write_scalar_files

    folder, start = _settled_scan(tmp_path)
    _stall_the_s_file_write(monkeypatch, lambda: None)
    with pytest.raises(OSError, match="stalled"):
        write_scalar_files(start, _primary_df())
    assert (folder / "ScanDataScan012.txt").is_file()  # the table is written in place
    assert sorted(os.listdir(tmp_path / "26_0310" / "analysis")) == []


def test_a_written_s_file_is_complete_and_leaves_no_temp_file(tmp_path) -> None:
    from geecs_data_utils import write_scalar_files

    folder, start = _settled_scan(tmp_path)
    result = write_scalar_files(start, _primary_df())
    assert result is not None
    scan_txt, sfile = result
    assert sorted(os.listdir(sfile.parent)) == ["s12.txt"]
    assert sfile.read_text() == scan_txt.read_text()
    assert len(pd.read_csv(sfile, delimiter="\t")) == 4


# ------------------------------------- rows + per-frame streams (phase 2c)
def _shots_df() -> pd.DataFrame:
    """A gated run's ``shots`` rows: the sampler's columns, four shots, two bins."""
    return pd.DataFrame(
        {
            "bin_number": [1, 1, 2, 2],
            "uc_a-acq_timestamp": [1001.0, 1002.0, 1004.0, 1005.0],
            "u_gauge-pressure": [1e-6, 1.1e-6, 1.2e-6, 1.3e-6],
            "jet_x-position": [4.0, 4.0, 5.0, 5.0],
        }
    )


def _gated_start() -> dict:
    return {
        "scan_number": 13,
        "acquisition": "gated",
        "shot_clock": "UC_A",
        "detectors": ["uc_a", "u_gauge"],
        "geecs_scalar_headers": {
            "jet_x-position": "U_ESP_JetXYZ Position.Axis 1",
            "u_gauge-pressure": "U_Gauge Pressure",
            "uc_a-acq_timestamp": "UC_A acq_timestamp",
            "uc_a-meancounts": "UC_A MeanCounts",
            "uc_b-acq_timestamp": "UC_B acq_timestamp",
            "uc_b-meancounts": "UC_B MeanCounts",
        },
    }


def _frames(name: str, stamps: list[float], counts: list[float]):
    import numpy as np

    from geecs_data_utils.shot_join import FrameColumns

    return FrameColumns(
        object_name=name,
        stamps=np.array(stamps),
        columns={
            f"{name}-acq_timestamp": np.array(stamps),
            f"{name}-meancounts": np.array(counts),
        },
        raw_names={f"{name}-meancounts": "MeanCounts"},
    )


def test_a_gated_run_joins_its_cameras_onto_the_shots_rows() -> None:
    """One row per shot: the stack's scalars and stamp join, the orphan frame does not."""
    import numpy as np

    from geecs_data_utils.tiled_export import build_legacy_scalar_dataframe

    # A: a frame per shot plus the in-flight edge after OFF (an orphan);
    # B: a second camera 80 ms later, and no frame for shot 3.
    a = _frames("uc_a", [1001.0, 1002.0, 1004.0, 1005.0, 1006.0], [1, 2, 3, 4, 9])
    b = _frames("uc_b", [1001.08, 1002.08, 1005.08], [11, 12, 14])
    df = build_legacy_scalar_dataframe(
        _gated_start(), _shots_df(), [a, b], drain_offsets={"uc_b": 0.08}
    )
    assert len(df) == 4
    assert list(df["Bin #"]) == [1, 1, 2, 2]
    assert list(df["Shotnumber"]) == [1, 2, 3, 4]
    assert list(df["UC_A MeanCounts"]) == [1, 2, 3, 4]  # the 9 stayed in the stack
    assert list(df["UC_A acq_timestamp"]) == [1001.0, 1002.0, 1004.0, 1005.0]
    assert list(df["UC_B MeanCounts"][:2]) == [11, 12]
    assert np.isnan(df["UC_B MeanCounts"].iloc[2])  # shot 3 has no B frame
    assert df["UC_B MeanCounts"].iloc[3] == 14
    assert list(df["U_Gauge Pressure"]) == [1e-6, 1.1e-6, 1.2e-6, 1.3e-6]
    assert list(df["U_ESP_JetXYZ Position.Axis 1"]) == [4.0, 4.0, 5.0, 5.0]


def test_the_event_row_wins_over_a_stack_column_of_the_same_name() -> None:
    """A strict run's essential camera is read per shot: its row is the authority."""
    from geecs_data_utils.tiled_export import build_legacy_scalar_dataframe

    rows = _shots_df().assign(**{"uc_a-meancounts": [7.0, 7.0, 7.0, 7.0]})
    a = _frames("uc_a", [1001.0, 1002.0, 1004.0, 1005.0], [1, 2, 3, 4])
    df = build_legacy_scalar_dataframe(_gated_start(), rows, [a])
    assert list(df["UC_A MeanCounts"]) == [7.0] * 4


def test_joining_without_a_stamp_column_leaves_the_rows_alone(caplog) -> None:
    import logging

    from geecs_data_utils.tiled_export import build_legacy_scalar_dataframe

    rows = _shots_df().drop(columns=["uc_a-acq_timestamp"])
    start = {**_gated_start(), "uid": "abc"}
    with caplog.at_level(logging.WARNING):
        df = build_legacy_scalar_dataframe(
            start, rows, [_frames("uc_a", [1001.0], [1.0])]
        )
    assert "no stamp column" in caplog.text
    assert "UC_A MeanCounts" not in df.columns
    assert len(df) == 4


def test_a_lossy_join_is_logged_with_the_window_it_used(caplog) -> None:
    import logging

    from geecs_data_utils.tiled_export import build_legacy_scalar_dataframe

    with caplog.at_level(logging.WARNING):
        build_legacy_scalar_dataframe(
            _gated_start(),
            _shots_df(),
            [_frames("uc_a", [1001.0, 1900.0], [1.0, 2.0])],
        )
    assert "1 orphan(s) left out of the s-file" in caplog.text


def test_an_empty_run_with_frames_writes_nothing(tmp_path) -> None:
    from geecs_data_utils import write_scalar_files

    folder = tmp_path / "scans" / "Scan013"
    folder.mkdir(parents=True)
    start = {**_gated_start(), "scan_folder": str(folder)}
    assert (
        write_scalar_files(start, pd.DataFrame(), [_frames("uc_a", [1001.0], [1.0])])
        is None
    )


# ------------------------------------------- the offline re-export from Tiled
class _FakePart:
    """One part of a composite stream node.

    *shape* stands in for the structure Tiled reports.  For an external
    array it comes from the stream datums, not from the file, so it can be
    shorter than what ``read()`` would hand back.
    """

    def __init__(self, value, family: str, shape: tuple | None = None) -> None:
        self.value = value
        self.family = family
        self.shape = shape if shape is not None else getattr(value, "shape", ())

    def read(self):
        """The part's data."""
        if self.family == "array" and getattr(self.value, "ndim", 1) > 1:
            raise AssertionError("a frame stack must never be downloaded")
        return self.value


class _FakeStream:
    """A Tiled composite stream node: named parts plus its descriptor metadata.

    Tiled puts the descriptor's ``configuration`` block at the top of the
    stream node's own metadata (verified against the lab catalog); *nested*
    models the other shape, a writer that keeps the descriptor list whole.
    """

    def __init__(
        self, parts: dict, configuration: dict | None = None, nested: bool = False
    ) -> None:
        self._parts = parts
        if configuration and nested:
            self.metadata = {"descriptors": [{"configuration": configuration}]}
        else:
            self.metadata = {"configuration": configuration or {}}

    def get_contents(self) -> dict:
        """Part name → its structure family and shape, as Tiled reports them."""
        return {
            name: {
                "attributes": {
                    "structure_family": part.family,
                    "structure": {"shape": list(part.shape or ())},
                }
            }
            for name, part in self._parts.items()
        }

    @property
    def base(self) -> dict:
        """The parts, by name."""
        return self._parts


class _FakeGatedRun:
    """A gated run as Tiled holds it: a datum-only ``primary`` and ``shots`` rows."""

    def __init__(self) -> None:
        import numpy as np

        self._streams = {
            "primary": _FakeStream(
                {
                    "uc_a": _FakePart(np.zeros((5, 2, 2)), "array"),
                    "uc_a-hdf-image-frame_acq_timestamp": _FakePart(
                        np.array([1.0, 2.0, 4.0, 5.0, 6.0]), "array"
                    ),
                    "uc_a-hdf-image-meancounts": _FakePart(
                        np.array([1.0, 2.0, 3.0, 4.0, 9.0]), "array"
                    ),
                },
                configuration={"uc_a": {"data": {"uc_a-drain_offset": 0.05}}},
            ),
            "shots": _FakeStream({"internal": _FakePart(_shots_df(), "table")}),
        }
        self.metadata = {"start": _gated_start()}

    def __iter__(self):
        """The stream names."""
        return iter(self._streams)

    def __getitem__(self, key):
        """One stream node."""
        return self._streams[key]


def test_a_nested_descriptor_block_gives_the_same_drain_offsets() -> None:
    """The other metadata shape: the whole descriptor list under ``descriptors``."""
    from geecs_data_utils.tiled_export import _descriptor_drain_offsets

    configuration = {"uc_a": {"data": {"uc_a-drain_offset": 0.05}}}
    flat = _FakeStream({}, configuration=configuration)
    nested = _FakeStream({}, configuration=configuration, nested=True)
    assert _descriptor_drain_offsets(flat) == {"uc_a": 0.05}
    assert _descriptor_drain_offsets(nested) == {"uc_a": 0.05}
    assert _descriptor_drain_offsets(_FakeStream({})) == {}


def test_read_run_rows_falls_through_to_the_shots_stream() -> None:
    from geecs_data_utils.tiled_export import read_run_rows

    rows, stream = read_run_rows(_FakeGatedRun())
    assert stream == "shots"
    assert list(rows["bin_number"]) == [1, 1, 2, 2]


def test_read_frame_columns_reads_the_attributes_and_not_the_stack() -> None:
    from geecs_data_utils.io.scan_stack import LABVIEW_EPOCH_OFFSET
    from geecs_data_utils.tiled_export import read_frame_columns

    run = _FakeGatedRun()
    (columns,) = read_frame_columns(run, "shots")
    assert columns.object_name == "uc_a"
    # the offsets come from the run, once, for both sides of the join
    from geecs_data_utils.tiled_export import read_drain_offsets

    assert read_drain_offsets(run) == {"uc_a": 0.05}
    assert list(columns.stamps)[:2] == [
        1.0 + LABVIEW_EPOCH_OFFSET,
        2.0 + LABVIEW_EPOCH_OFFSET,
    ]
    assert list(columns.columns["uc_a-meancounts"]) == [1.0, 2.0, 3.0, 4.0, 9.0]


def test_the_offline_re_export_of_a_gated_run_writes_one_row_per_shot(tmp_path) -> None:
    """A gated run read back from Tiled gives the s-file the worker wrote."""
    from geecs_data_utils.io.scan_stack import LABVIEW_EPOCH_OFFSET
    from geecs_data_utils.tiled_export import (
        read_frame_columns,
        read_run_rows,
        write_scalar_files,
    )

    folder = tmp_path / "scans" / "Scan013"
    folder.mkdir(parents=True)
    run = _FakeGatedRun()
    rows, stream = read_run_rows(run)
    frames = read_frame_columns(run, stream)
    # the rows' stamps are in the stacks' epoch in this fixture's shots table,
    # so shift them to LabVIEW like a real run's CA column already is
    rows = rows.assign(
        **{
            "uc_a-acq_timestamp": rows["uc_a-acq_timestamp"]
            - 1000.0
            + LABVIEW_EPOCH_OFFSET
        }
    )
    start = {**run.metadata["start"], "scan_folder": str(folder)}
    result = write_scalar_files(start, rows, frames)
    assert result is not None
    reloaded = pd.read_csv(result[1], delimiter="\t")
    assert len(reloaded) == 4
    assert list(reloaded["UC_A MeanCounts"]) == [1.0, 2.0, 3.0, 4.0]
    assert list(reloaded["Bin #"]) == [1, 1, 2, 2]


def test_a_drain_offset_reaches_both_sides_through_write_scalar_files(tmp_path) -> None:
    """Finding 1 of the #858 review: the clock's offset must be corrected too.

    The clock camera stamps 220 ms after the trigger and the second camera
    20 ms after it, and the rows sit 300 ms apart, so each window is 150 ms
    — tighter than that 200 ms difference.  Correct both sides and each row
    gets its own frame.  Correct only the frame side, which is what an
    offline re-export did before this, and the s-file is **shifted by one
    row**: every row carries the next shot's values and the last carries
    none.  Not missing data — wrong data.
    """
    import numpy as np

    from geecs_data_utils.tiled_export import build_legacy_scalar_dataframe

    rows = pd.DataFrame(
        {
            "bin_number": [1, 1, 1, 1],
            # the clock's raw stamps: trigger + 0.22
            "uc_a-acq_timestamp": [1001.22, 1001.52, 1001.82, 1002.12],
            "u_gauge-pressure": [1e-6, 1e-6, 1e-6, 1e-6],
        }
    )
    # the second camera's raw stamps for the same four shots: trigger + 0.02
    b = _frames("uc_b", [1001.02, 1001.32, 1001.62, 1001.92], [11, 12, 13, 14])
    offsets = {"uc_a": 0.22, "uc_b": 0.02}
    corrected = build_legacy_scalar_dataframe(
        _gated_start(), rows, [b], drain_offsets=offsets
    )
    assert list(corrected["UC_B MeanCounts"]) == [11, 12, 13, 14]
    # the clock side left at zero: every frame is 200 ms off its own row and
    # 100 ms off the NEXT one, so each row steals the following shot's values
    half_corrected = build_legacy_scalar_dataframe(
        _gated_start(), rows, [b], drain_offsets={"uc_b": 0.02}
    )
    shifted = half_corrected["UC_B MeanCounts"].to_numpy()
    assert list(shifted[:3]) == [12, 13, 14]
    assert np.isnan(shifted[3])


def test_a_gated_primary_with_an_empty_table_part_still_joins(caplog) -> None:
    """Finding 2 of the #858 review: the two stream tests must agree.

    ``read_run_rows`` falls through a stream whose table part is *empty*, so
    ``read_frame_columns`` must not skip that same stream for having one —
    it used to, and every camera column vanished with no warning at all.
    """
    import logging

    import numpy as np

    from geecs_data_utils.tiled_export import read_frame_columns, read_run_rows

    run = _FakeGatedRun()
    run._streams["primary"]._parts["internal"] = _FakePart(pd.DataFrame(), "table")
    with caplog.at_level(logging.WARNING):
        rows, stream = read_run_rows(run)
    assert stream == "shots" and len(rows) == 4
    (columns,) = read_frame_columns(run, stream)
    assert columns.object_name == "uc_a"
    assert list(columns.columns["uc_a-meancounts"]) == [1.0, 2.0, 3.0, 4.0, 9.0]
    del np


def test_a_column_no_header_names_is_reported_not_silently_dropped(caplog) -> None:
    """Finding 5 of the #858 review: the drift detector must not be DEBUG."""
    import logging

    from geecs_data_utils.tiled_export import build_legacy_scalar_dataframe

    drifted = _frames("uc_a", [1001.0, 1002.0, 1004.0, 1005.0], [1, 2, 3, 4])
    drifted.columns["uc_a-max_counts"] = drifted.columns["uc_a-meancounts"]
    drifted.raw_names["uc_a-max_counts"] = "Max Counts"
    with caplog.at_level(logging.WARNING):
        build_legacy_scalar_dataframe(_gated_start(), _shots_df(), [drifted])
    assert "no scalar header names" in caplog.text
    assert "uc_a-max_counts (GEECS 'Max Counts')" in caplog.text
    # the plugin's own receive stamp is not a drift signal
    assert "frame_recv_timestamp" not in caplog.text


def test_only_the_frames_the_datums_referenced_reach_the_offline_s_file() -> None:
    """Codex's open question on #858, made moot rather than answered.

    A non-essential camera keeps writing between its ``collect`` and its
    ``unstage``, so its stack can hold frames no stream datum covers.  Tiled
    builds the stack part's **shape** from the datums, so that shape is the
    referenced count whether or not the server clips a 1-D attribute dataset
    to it — and the offline path truncates to it, exactly as the worker
    truncates to the datums' width.  Here Tiled reports 3 frames while the
    attribute arrays hand back 5.
    """
    import numpy as np

    from geecs_data_utils.tiled_export import read_frame_columns

    stream = _FakeStream(
        {
            # the datums referenced three frames; the file holds five
            "uc_b": _FakePart(np.zeros((5, 2, 2)), "array", shape=(3, 2, 2)),
            "uc_b-hdf-image-frame_acq_timestamp": _FakePart(
                np.array([1.0, 2.0, 3.0, 4.0, 5.0]), "array"
            ),
            "uc_b-hdf-image-meancounts": _FakePart(
                np.array([11.0, 12.0, 13.0, 99.0, 99.0]), "array"
            ),
        },
        configuration={},
    )

    class _Run:
        metadata: dict = {}

        def __iter__(self):
            return iter(["uc_b_stream"])

        def __getitem__(self, key):
            assert key == "uc_b_stream"
            return stream

    (columns,) = read_frame_columns(_Run(), "shots")
    assert len(columns) == 3
    assert list(columns.columns["uc_b-meancounts"]) == [11.0, 12.0, 13.0]
    assert 99.0 not in set(columns.columns["uc_b-meancounts"])


def test_a_stack_part_without_a_reported_shape_is_not_truncated() -> None:
    """No shape to trust, no truncation — better a full join than a silent cut."""
    import numpy as np

    from geecs_data_utils.tiled_export import read_frame_columns

    stream = _FakeStream(
        {
            "uc_b": _FakePart(np.zeros((5, 2, 2)), "array", shape=()),
            "uc_b-hdf-image-frame_acq_timestamp": _FakePart(
                np.array([1.0, 2.0, 3.0]), "array"
            ),
        },
        configuration={},
    )

    class _Run:
        metadata: dict = {}

        def __iter__(self):
            return iter(["uc_b_stream"])

        def __getitem__(self, key):
            return stream

    (columns,) = read_frame_columns(_Run(), "shots")
    assert len(columns) == 3


# ------------------------------- a non-essential device without a plugin
def _slow_start() -> dict:
    return {
        "scan_number": 14,
        "acquisition": "strict",
        "detectors": ["uc_a"],
        "non_essential": ["u_slow"],
        "geecs_scalar_headers": {
            "uc_a-acq_timestamp": "UC_A acq_timestamp",
            "u_slow-acq_timestamp": "U_Slow acq_timestamp",
            "u_slow-current": "U_Slow Current",
        },
    }


def _strict_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "bin_number": [1, 1, 1, 1, 1, 1],
            "uc_a-acq_timestamp": [1001.0, 1002.0, 1003.0, 1004.0, 1005.0, 1006.0],
        }
    )


def test_a_non_essential_event_stream_joins_by_stamp_with_nan_rows() -> None:
    """Every third shot has the slow device's reading, on ITS row; the rest NaN."""
    import numpy as np

    from geecs_data_utils.shot_join import frame_columns_from_events

    events = [
        {"u_slow-acq_timestamp": 1003.02, "u_slow-current": 3.0},
        {"u_slow-acq_timestamp": 1006.02, "u_slow-current": 6.0},
    ]
    frames = [frame_columns_from_events("u_slow", events)]
    df = build_legacy_scalar_dataframe(_slow_start(), _strict_rows(), frames)
    assert len(df) == 6
    current = df["U_Slow Current"].to_numpy()
    assert np.isnan(current[[0, 1, 3, 4]]).all()
    assert list(current[[2, 5]]) == [3.0, 6.0]
    stamps = df["U_Slow acq_timestamp"].to_numpy()
    assert list(stamps[[2, 5]]) == [1003.02, 1006.02]


def test_a_non_essential_that_published_nothing_reads_nan_on_every_row() -> None:
    import numpy as np

    from geecs_data_utils.shot_join import frame_columns_from_events

    frames = [
        frame_columns_from_events(
            "u_slow", [], keys=["u_slow-acq_timestamp", "u_slow-current"]
        )
    ]
    df = build_legacy_scalar_dataframe(_slow_start(), _strict_rows(), frames)
    assert len(df) == 6 and np.isnan(df["U_Slow Current"].to_numpy()).all()


class _FakeSlowRun:
    """A strict run with a non-essential device without a plugin, as Tiled holds it."""

    def __init__(self, events: list[dict], data_keys: dict | None = None) -> None:
        stream = _FakeStream(
            {"internal": _FakePart(pd.DataFrame(events), "table")} if events else {},
            configuration={"u_slow": {"data": {"u_slow-drain_offset": 0.02}}},
        )
        if data_keys is not None:
            stream.metadata["data_keys"] = data_keys
        self._streams = {
            "primary": _FakeStream({"internal": _FakePart(_strict_rows(), "table")}),
            "u_slow_stream": stream,
            # telemetry: a table with stamp columns that must never be joined
            "baseline": _FakeStream(
                {
                    "internal": _FakePart(
                        pd.DataFrame({"u_slow-acq_timestamp": [1.0, 2.0]}), "table"
                    )
                }
            ),
        }
        self.metadata = {"start": _slow_start()}

    def __iter__(self):
        """The stream names."""
        return iter(self._streams)

    def __getitem__(self, key):
        """One stream node."""
        return self._streams[key]


def test_the_offline_re_export_joins_a_non_essential_event_stream(tmp_path) -> None:
    """Read back out of Tiled: the same columns the live s-file has, baseline ignored."""
    import numpy as np

    from geecs_data_utils.tiled_export import (
        read_drain_offsets,
        read_frame_columns,
        read_run_rows,
        write_scalar_files,
    )

    run = _FakeSlowRun(
        [
            {
                "u_slow-acq_timestamp": 1003.02,
                "u_slow-current": 3.0,
                "u_slow-nonscalar_save_path": "/x",
            },
            {
                "u_slow-acq_timestamp": 1006.02,
                "u_slow-current": 6.0,
                "u_slow-nonscalar_save_path": "/x",
            },
        ]
    )
    rows, stream = read_run_rows(run)
    assert stream == "primary"
    (columns,) = read_frame_columns(run, stream)
    assert columns.object_name == "u_slow"
    assert "u_slow-nonscalar_save_path" not in columns.columns
    assert read_drain_offsets(run) == {"u_slow": 0.02}
    folder = tmp_path / "scans" / "Scan014"
    folder.mkdir(parents=True)
    start = {**run.metadata["start"], "scan_folder": str(folder)}
    result = write_scalar_files(
        start, rows, [columns], drain_offsets=read_drain_offsets(run)
    )
    reloaded = pd.read_csv(result[1], delimiter="\t")
    current = reloaded["U_Slow Current"].to_numpy()
    assert list(current[[2, 5]]) == [3.0, 6.0] and np.isnan(current[[0, 1, 3, 4]]).all()


def test_the_offline_re_export_of_an_empty_event_stream_reads_its_keys() -> None:
    """No events: the stream's ``data_keys`` metadata still gives the NaN columns."""
    from geecs_data_utils.tiled_export import read_frame_columns

    run = _FakeSlowRun(
        [],
        data_keys={
            "u_slow-acq_timestamp": {"dtype": "number"},
            "u_slow-current": {"dtype": "number"},
            "u_slow-nonscalar_save_path": {"dtype": "string"},
        },
    )
    (columns,) = read_frame_columns(run, "primary")
    assert len(columns) == 0
    assert set(columns.columns) == {"u_slow-acq_timestamp", "u_slow-current"}
    assert read_frame_columns(_FakeSlowRun([]), "primary") == []


def test_a_plugin_non_essential_stream_is_not_mistaken_for_an_event_stream(
    caplog,
) -> None:
    """Review finding 2: a datum stream's numeric keys are not an event stream's.

    A plugin camera listed non-essential has numeric ``data_keys`` of its own
    (the per-frame attributes) but no ``<name>-acq_timestamp``: it is read
    from its attribute arrays, with no "not joined" warning on the way.
    """
    import logging

    import numpy as np

    from geecs_data_utils.tiled_export import read_frame_columns

    stream = _FakeStream(
        {
            "uc_b": _FakePart(np.zeros((3, 2, 2)), "array"),
            "uc_b-hdf-image-frame_acq_timestamp": _FakePart(
                np.array([1.0, 2.0, 3.0]), "array"
            ),
            "uc_b-hdf-image-meancounts": _FakePart(np.array([4.0, 5.0, 6.0]), "array"),
        }
    )
    stream.metadata["data_keys"] = {
        "uc_b": {"dtype": "number"},
        "uc_b-hdf-image-frame_acq_timestamp": {"dtype": "number"},
        "uc_b-hdf-image-meancounts": {"dtype": "number"},
    }

    class _Run:
        metadata = {"start": {**_slow_start(), "non_essential": ["uc_b"]}}

        def __iter__(self):
            return iter(["primary", "uc_b_stream"])

        def __getitem__(self, key):
            if key == "primary":
                return _FakeStream({"internal": _FakePart(_strict_rows(), "table")})
            return stream

    with caplog.at_level(logging.WARNING):
        (columns,) = read_frame_columns(_Run(), "primary")
    assert columns.object_name == "uc_b" and len(columns) == 3
    assert "not joined" not in caplog.text


def test_a_wide_frame_is_built_in_one_allocation() -> None:
    """~300 background columns (GEECS-Plugins#1016) must not fragment the frame.

    Column-by-column inserts into an existing frame trip pandas'
    ``PerformanceWarning`` ("DataFrame is highly fragmented") past ~100
    columns — once per scan, in the worker's journal.  The builder collects
    the columns first and allocates once.
    """
    import warnings

    n = 300
    rows = pd.DataFrame({f"dev{i}-x": [float(i)] * 4 for i in range(n)})
    rows["bin_number"] = [1, 1, 2, 2]
    start = {
        "scan_number": 7,
        "geecs_scalar_headers": {f"dev{i}-x": f"Dev{i} X" for i in range(n)},
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        df = build_legacy_scalar_dataframe(start, rows)
    assert list(df.columns)[:3] == ["Bin #", "scan", "Dev0 X"]
    assert list(df.columns)[-2:] == ["Dev299 X", "Shotnumber"]
    assert df["Dev42 X"].tolist() == [42.0] * 4 and df["Shotnumber"].tolist() == [
        1,
        2,
        3,
        4,
    ]


# ------------------------------------------- shot-table layout (the readers)
def test_per_shot_event_streams_reads_both_layouts() -> None:
    """``per_shot_streams`` (stream names) and ``non_essential`` (device names) both count."""
    from geecs_data_utils.shot_table import per_shot_event_streams

    assert per_shot_event_streams(
        {"non_essential": ["u_a"], "per_shot_streams": ["u_b_stream", "u_a_stream"]}
    ) == {"u_a_stream": "u_a", "u_b_stream": "u_b"}
    assert per_shot_event_streams({}) == {}
    # a device whose own name ends in the suffix: only one suffix is the stream's
    assert per_shot_event_streams({"per_shot_streams": ["x_stream_stream"]}) == {
        "x_stream_stream": "x_stream"
    }
    assert per_shot_event_streams({"non_essential": ["x_stream"]}) == {
        "x_stream_stream": "x_stream"
    }


def test_the_offline_re_export_reads_a_shot_table_run() -> None:
    """A device named only in ``per_shot_streams`` joins on the Unix witness clock."""
    import numpy as np

    from geecs_data_utils.io.scan_stack import LABVIEW_EPOCH_OFFSET
    from geecs_data_utils.tiled_export import read_device_records, read_run_rows

    rows = pd.DataFrame(
        {
            "shot_index": [1, 2, 3],
            "bin_number": [1, 1, 1],
            "witness_count": [7, 8, 9],
            "witness_stamp": [100.0, 101.0, 102.0],  # Unix, CA record time
        }
    )
    events = pd.DataFrame(
        {
            "u_slow-acq_timestamp": [
                100.002 + LABVIEW_EPOCH_OFFSET,
                102.0 + LABVIEW_EPOCH_OFFSET,
            ],
            "u_slow-current": [1.0, 3.0],
        }
    )
    start = {
        **_slow_start(),
        "non_essential": [],
        "layout": "shot-table/1",
        "per_shot_streams": ["u_slow_stream"],
        "shot_clock_column": "witness_stamp",
    }

    class _Run:
        metadata = {"start": start}
        _streams = {
            "primary": _FakeStream({"internal": _FakePart(rows, "table")}),
            "u_slow_stream": _FakeStream({"internal": _FakePart(events, "table")}),
        }

        def __iter__(self):
            return iter(self._streams)

        def __getitem__(self, key):
            return self._streams[key]

    table, stream = read_run_rows(_Run())
    (source,) = read_device_records(_Run(), stream)
    assert (source.stream, source.device) == ("u_slow_stream", "u_slow")
    df = build_legacy_scalar_dataframe(start, table, [source])
    current = df["U_Slow Current"].to_numpy()
    assert current[0] == 1.0 and np.isnan(current[1]) and current[2] == 3.0


def test_a_clock_drain_offset_moves_the_rows_before_the_join() -> None:
    """Old layout: the clock device's own drain offset shifts the rows' stamps.

    Rows at 1001, 1002, … with a 0.3 s clock offset sit at 1000.7, 1001.7;
    the frame at 1001.45 is row 2's (0.25 s), not row 1's (0.45 s raw).
    """
    import numpy as np

    from geecs_data_utils.shot_join import FrameColumns

    frames = [
        FrameColumns(
            "u_slow",
            np.array([1001.45]),
            {
                "u_slow-acq_timestamp": np.array([1001.45]),
                "u_slow-current": np.array([5.0]),
            },
        )
    ]
    df = build_legacy_scalar_dataframe(
        _slow_start(), _strict_rows(), frames, drain_offsets={"uc_a": 0.3}
    )
    current = df["U_Slow Current"].to_numpy()
    assert current[1] == 5.0 and np.isnan(np.delete(current, 1)).all()


def _shot_table_run(start: dict, events: pd.DataFrame, rows: pd.DataFrame):
    class _Run:
        metadata = {"start": start}
        _streams = {
            "primary": _FakeStream({"internal": _FakePart(rows, "table")}),
            "u_slow_stream": _FakeStream({"internal": _FakePart(events, "table")}),
        }

        def __iter__(self):
            return iter(self._streams)

        def __getitem__(self, key):
            return self._streams[key]

    return _Run()


def test_a_shot_table_run_without_a_clock_column_falls_back_to_fire_stamp(
    caplog,
) -> None:
    """No ``shot_clock_column``: timed on ``fire_stamp`` with a warning, not dropped."""
    import logging

    from geecs_data_utils.io.scan_stack import LABVIEW_EPOCH_OFFSET as LV
    from geecs_data_utils.tiled_export import read_device_records

    rows = pd.DataFrame({"bin_number": [1, 1], "fire_stamp": [100.0, 101.0]})
    events = pd.DataFrame(
        {"u_slow-acq_timestamp": [100.4 + LV, 101.4 + LV], "u_slow-current": [1.0, 2.0]}
    )
    start = {
        **_slow_start(),
        "layout": "shot-table/1",
        "per_shot_streams": ["u_slow_stream"],
    }
    (source,) = read_device_records(_shot_table_run(start, events, rows), "primary")
    with caplog.at_level(logging.WARNING):
        df = build_legacy_scalar_dataframe(start, rows, [source])
    assert list(df["U_Slow Current"]) == [1.0, 2.0]
    assert "timed on fire_stamp" in caplog.text


def test_read_device_records_reads_stream_meta_and_stamps_only() -> None:
    """``stream_meta`` sets the class; *stamps_only* keeps the stamp and the counter."""
    from geecs_data_utils.tiled_export import read_device_records

    rows = pd.DataFrame({"bin_number": [1], "witness_stamp": [100.0]})
    events = pd.DataFrame(
        {
            "u_slow-acq_timestamp": [1.0],
            "u_slow-current": [3.0],
            "u_slow-uniqueid": [41.0],  # event columns are lowercase
        }
    )
    start = {
        **_slow_start(),
        "layout": "shot-table/1",
        "per_shot_streams": ["u_slow_stream"],
        "stream_meta": {
            "u_slow_stream": {"sync_class": "asynchronous", "stale_after": 4}
        },
    }
    run = _shot_table_run(start, events, rows)
    (full,) = read_device_records(run, "primary")
    assert (full.sync_class, full.stale_after) == ("asynchronous", 4.0)
    assert list(full.counter) == [41.0] and "u_slow-current" in full.records.columns
    (lean,) = read_device_records(run, "primary", stamps_only=True)
    assert set(lean.records.columns) == {"u_slow-acq_timestamp", "u_slow-uniqueid"}
    assert list(lean.counter) == [41.0]


def test_device_records_reads_the_w5_attribute_by_its_hdf5_name() -> None:
    """``WitnessCount`` (the witness attribute) and ``NDArrayUniqueId`` from a stack's datasets."""
    import numpy as np

    from geecs_data_utils.shot_join import FrameColumns
    from geecs_data_utils.shot_table import device_records

    records = FrameColumns("uc_cam", np.array([1.0, 2.0]))
    source = device_records(
        "uc_cam_stream",
        records,
        {},
        {"WitnessCount": np.array([7, 8], dtype=np.int32), "NDArrayUniqueId": [3, 4]},
    )
    assert list(source.witness_count) == [7.0, 8.0] and list(source.counter) == [
        3.0,
        4.0,
    ]


def test_a_stampless_device_does_not_cost_the_stamped_one_its_counter() -> None:
    """One stamped device and one without a stamp: the bare counter is the first's."""
    import numpy as np

    from geecs_data_utils.tiled_export import read_device_records

    stream = _FakeStream(
        {
            "uc_b-hdf-image-frame_acq_timestamp": _FakePart(
                np.array([1.0, 2.0]), "array"
            ),
            "uc_x-hdf-image-meancounts": _FakePart(np.array([4.0, 5.0]), "array"),
            "NDArrayUniqueId": _FakePart(np.array([8.0, 9.0]), "array"),
        }
    )

    class _Run:
        metadata = {"start": _slow_start()}

        def __iter__(self):
            return iter(["primary", "uc_b_stream"])

        def __getitem__(self, key):
            if key == "primary":
                return _FakeStream({"internal": _FakePart(_strict_rows(), "table")})
            return stream

    (source,) = read_device_records(_Run(), "primary")
    assert source.device == "uc_b" and list(source.counter) == [8.0, 9.0]


def test_an_event_stream_takes_its_bare_counter_and_w5_parts() -> None:
    """A native camera's stream: its stamps a table, its NDAttribute parts bare arrays.

    The counter and ``WitnessCount`` reach the shot table from Tiled as they
    do from the stack file live, so the portal audits as the s-file does.
    """
    import numpy as np

    from geecs_data_utils.tiled_export import read_device_records

    rows = pd.DataFrame({"bin_number": [1, 1], "witness_stamp": [100.0, 101.0]})
    events = pd.DataFrame({"uc_nat-acq_timestamp": [1.0, 2.0]})
    stream = _FakeStream(
        {
            "internal": _FakePart(events, "table"),
            "uc_nat": _FakePart(np.zeros((2, 4, 4)), "array"),
            "NDArrayUniqueId": _FakePart(np.array([11.0, 12.0]), "array"),
            "WitnessCount": _FakePart(np.array([5.0, 6.0]), "array"),
        }
    )
    start = {"layout": "shot-table/1", "per_shot_streams": ["uc_nat_stream"]}

    class _Run:
        metadata = {"start": start}

        def __iter__(self):
            return iter(["primary", "uc_nat_stream"])

        def __getitem__(self, key):
            if key == "primary":
                return _FakeStream({"internal": _FakePart(rows, "table")})
            return stream

    for lean in (False, True):
        (source,) = read_device_records(_Run(), "primary", stamps_only=lean)
        assert source.device == "uc_nat"
        assert list(source.counter) == [11.0, 12.0]
        assert list(source.witness_count) == [5.0, 6.0]


def test_a_native_datum_stream_joins_on_its_epics_pair_parts_offline() -> None:
    """A native camera's datum-only stream: bare NDAttribute parts, the EPICS pair the stamp.

    The offline s-file gets the camera's stamp column under its strict-row
    name, NaN on the row it has no frame for, and the counter for the audit.
    """
    import numpy as np

    from geecs_data_utils.io.scan_stack import EPICS_EPOCH_OFFSET, LABVIEW_EPOCH_OFFSET
    from geecs_data_utils.tiled_export import (
        build_legacy_scalar_dataframe,
        read_device_records,
    )

    unix = np.array([1_793_940_000.0, 1_793_940_002.0])  # row 2 has no frame
    rows = pd.DataFrame(
        {
            "bin_number": [1, 1, 1],
            "witness_count": [1, 2, 3],
            "witness_stamp": [1_793_940_000.0, 1_793_940_001.0, 1_793_940_002.0],
        }
    )
    stream = _FakeStream(
        {
            "uc_nat": _FakePart(np.zeros((2, 4, 4)), "array"),
            "NDArrayEpicsTSSec": _FakePart(unix - EPICS_EPOCH_OFFSET, "array"),
            "NDArrayEpicsTSnSec": _FakePart(np.zeros(2), "array"),
            "NDArrayUniqueId": _FakePart(np.array([11.0, 12.0]), "array"),
        }
    )
    start = {
        "layout": "shot-table/1",
        "per_shot_streams": ["uc_nat_stream"],
        "required": ["uc_nat"],
        "shot_clock_column": "witness_stamp",
        "geecs_scalar_headers": {"uc_nat-acq_timestamp": "UC_Nat acq_timestamp"},
    }

    class _Run:
        metadata = {"start": start}

        def __iter__(self):
            return iter(["primary", "uc_nat_stream"])

        def __getitem__(self, key):
            if key == "primary":
                return _FakeStream({"internal": _FakePart(rows, "table")})
            return stream

    for lean in (False, True):
        (source,) = read_device_records(_Run(), "primary", stamps_only=lean)
        assert source.device == "uc_nat" and list(source.counter) == [11.0, 12.0]
    (source,) = read_device_records(_Run(), "primary")
    frame = build_legacy_scalar_dataframe(start, rows, [source])
    stamps = frame["UC_Nat acq_timestamp"].to_numpy()
    assert np.allclose(stamps[[0, 2]], unix + LABVIEW_EPOCH_OFFSET)
    assert np.isnan(stamps[1])


def test_an_unknown_sync_class_warns_once_and_reads_synchronous(caplog) -> None:
    """A ``stream_meta`` class the reader does not know: synchronous, said once."""
    import logging

    import numpy as np

    from geecs_data_utils.shot_join import FrameColumns
    from geecs_data_utils.shot_table import SYNCHRONOUS, device_records

    start = {"stream_meta": {"odd_stream": {"sync_class": "sometimes"}}}
    records = FrameColumns("odd", np.array([1.0]))
    with caplog.at_level(logging.WARNING):
        classes = {
            device_records("odd_stream", records, start).sync_class for _ in "ab"
        }
    assert classes == {SYNCHRONOUS}
    assert caplog.text.count("unknown sync_class 'sometimes'") == 1


def test_a_stale_sample_is_blanked_in_the_s_file() -> None:
    """One free-running sample 0.1 s before the first tick, stale from row 2 on.

    The join keeps it on every row with its age and ``stale:cam``; the
    s-file, which carries neither, blanks it on the stale rows.
    """
    import numpy as np

    from geecs_data_utils.io.scan_stack import LABVIEW_EPOCH_OFFSET as LV
    from geecs_data_utils.shot_join import FrameColumns
    from geecs_data_utils.shot_table import ASYNCHRONOUS, DeviceRecords, shot_table

    ticks = 1000.0 + np.arange(5.0)
    rows = pd.DataFrame(
        {
            "bin_number": [1] * 5,
            "witness_count": np.arange(1.0, 6.0),
            "witness_stamp": ticks,
            "witness_epoch": ["e"] * 5,
            "complete": [True] * 5,
        }
    )
    start = {
        "layout": "shot-table/1",
        "clock": "soft-tick",
        "shot_clock_column": "witness_stamp",
        "shot_period": 1.0,
        "per_shot_streams": ["cam_stream"],
        "required": [],
        "geecs_scalar_headers": {"cam-meancounts": "Cam MeanCounts"},
    }
    stamp = np.array([ticks[0] - 0.1 + LV])
    cam = DeviceRecords(
        "cam_stream",
        FrameColumns(
            "cam", stamp, {"cam-acq_timestamp": stamp, "cam-meancounts": [42.0]}
        ),
        sync_class=ASYNCHRONOUS,
        stale_after=1.0,
    )
    table = shot_table(start, rows, [cam])
    assert [("stale:cam" in f) for f in table.flags] == [False] + [True] * 4
    assert list(table.rows["cam-meancounts"]) == [42.0] * 5  # the evidence stays
    values = build_legacy_scalar_dataframe(start, rows, [cam])["Cam MeanCounts"]
    assert values.iloc[0] == 42.0 and values.iloc[1:].isna().all()
