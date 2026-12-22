"""The scan folder's standard files, by path construction only (``data/sfile.py``)."""

from pathlib import Path

import pytest

from geecs_data_utils.data.sfile import (
    sfile_row_count,
    sfile_rows_for_scan,
    scan_data_txt_path_for,
    stream_table_parquet_path_for,
)


def test_the_stream_table_is_the_sfiles_sibling_named_by_stream(tmp_path: Path):
    scan = tmp_path / "scans" / "Scan007"
    assert scan_data_txt_path_for(scan) == scan / "ScanDataScan007.txt"
    assert (
        stream_table_parquet_path_for(scan, "primary")
        == scan / "ScanDataScan007-primary.parquet"
    )
    assert (
        stream_table_parquet_path_for(scan, "shots").name
        == "ScanDataScan007-shots.parquet"
    )
    assert not scan.exists()  # nothing touched on disk


@pytest.mark.parametrize("bad", ["", "a/b", "a\\b", ".hidden"])
def test_a_stream_name_is_a_plain_name(tmp_path: Path, bad: str):
    with pytest.raises(ValueError):
        stream_table_parquet_path_for(tmp_path / "scans" / "Scan007", bad)


class TestRowCount:
    def test_counts_data_rows_not_the_header_or_blank_lines(self, tmp_path: Path):
        path = tmp_path / "s1.txt"
        path.write_text("Shotnumber\tX\n1\t2\n2\t3\n\n3\t4")  # no final newline
        assert sfile_row_count(path) == 3

    def test_a_header_alone_is_zero(self, tmp_path: Path):
        path = tmp_path / "s1.txt"
        path.write_text("Shotnumber\n")
        assert sfile_row_count(path) == 0

    def test_a_scan_without_an_sfile_is_none(self, tmp_path: Path):
        scan = tmp_path / "26_0911" / "scans" / "Scan001"
        scan.mkdir(parents=True)
        assert sfile_rows_for_scan(scan) is None
        (scan / "ScanDataScan001.txt").write_text("Shotnumber\n1\n2\n")
        assert sfile_rows_for_scan(scan) == 2
