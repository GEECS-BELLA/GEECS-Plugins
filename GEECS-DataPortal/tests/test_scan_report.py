"""A scan's report over HTTP: the folder's, whatever the catalog says."""

from __future__ import annotations

import pandas as pd
import pytest

from geecs_portal.routes import browse
from test_app import DownCatalog, _client

URL = "/api/scan/2026-12-08/11/report"


@pytest.fixture()
def scans(tmp_path, monkeypatch):
    """A day's scans folder with Scan011 alone; what the route asked it for."""
    folder = tmp_path / "scans" / "Scan011"
    folder.mkdir(parents=True)
    (folder / "ScanInfoScan011.ini").write_text(
        '[Scan Info]\nScan No = 11\nScanEndInfo = "fail: TimeoutError: uc_a"\n'
    )
    asked = []

    def daily(experiment, day):
        asked.append((experiment, str(day)))
        return tmp_path / "scans"

    monkeypatch.setattr(browse, "daily_scan_folder", daily)
    return asked


def test_the_report_is_read_from_the_folder_with_the_catalog_down(scans, tmp_path):
    client = _client(DownCatalog(), default_experiment="Undulator")
    answer = client.get(URL)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body["report"]["outcome"], body["report"]["reason"]) == ("failed", "TimeoutError: uc_a")  # fmt: skip
    assert body["text"].startswith("Scan011  failed")
    assert scans == [("Undulator", "2026-12-08")]
    assert answer.headers["cache-control"] == "no-cache"
    client.get(URL, params={"experiment": "Test Stand 2"})
    assert scans[-1][0] == "Test Stand 2"


def test_what_is_not_there_is_a_404_and_is_not_made(scans, tmp_path):
    client = _client(default_experiment="Undulator")
    assert client.get("/api/scan/2026-12-08/12/report").status_code == 404
    assert client.get("/api/scan/yesterday/11/report").status_code == 404
    assert client.get(f"/api/scan/2026-12-08/{'9' * 300}/report").status_code == 422
    assert [p.name for p in (tmp_path / "scans").iterdir()] == ["Scan011"]


@pytest.mark.parametrize("name", ["../..", "a/b", "..", "/etc"])
def test_an_experiment_is_a_name_and_no_path(scans, name):
    client = _client(default_experiment="Undulator")
    assert client.get(URL, params={"experiment": name}).status_code == 404
    assert scans == []


def test_no_data_folder_is_said(monkeypatch):
    monkeypatch.setattr(browse, "daily_scan_folder", lambda *a, **k: None)
    assert _client(default_experiment="Undulator").get(URL).status_code == 503


def test_the_log_is_served_as_it_is(scans, tmp_path):
    client = _client(DownCatalog(), default_experiment="Undulator")
    url = "/api/scan/2026-12-08/11/log"
    assert "no scan.log" in client.get(url).json()["detail"]
    log = tmp_path / "scans" / "Scan011" / "scan.log"
    log.write_text("2026-12-08 15:00:00.000 INFO x — y\n", encoding="utf-8")
    answer = client.get(url)
    assert answer.text == log.read_text(encoding="utf-8")
    assert answer.headers["content-type"].startswith("text/plain")
    assert client.get("/api/scan/2026-12-08/12/log").status_code == 404


def test_the_shots_are_told_in_parts(scans, tmp_path):
    client = _client(DownCatalog(), default_experiment="Undulator")
    url = "/api/scan/2026-12-08/11/shots"
    assert "written when a scan ends" in client.get(url).json()["detail"]
    rows = [{"shot_index": n, "fire_stamp": 1.79e9 + n, "complete": n != 3, "slowest_s": float("nan") if n == 2 else 3e-9, "uc_a-x": n / 2} for n in range(1, 6)]  # fmt: skip
    table = tmp_path / "scans" / "Scan011" / "ScanDataScan011-primary.parquet"
    pd.DataFrame(rows).to_parquet(table)
    body = client.get(url, params={"start": 2, "count": 2}).json()
    assert ([r["shot_index"] for r in body["rows"]], body["of"]) == ([2, 3], 5)
    assert body["rows"][0]["slowest_s"] is None and "uc_a-x" not in body["rows"][0]
    odd = client.get(url, params={"incomplete": True}).json()
    assert [(r["shot_index"], r["slowest_s"]) for r in odd["rows"]] == [(3, 3e-9)]
    assert client.get(url, params={"count": 501}).status_code == 422
