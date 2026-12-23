"""Analysis runs: one analyzer on one scan, over a fake analyzer.

No share, no hardware, no ScanAnalysis needed for the endpoint ladder
(the factory seam is injected); the one test that builds the REAL
factory skips without the ``analysis`` extra.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geecs_data_utils.data.sfile import scan_data_txt_path_for
from geecs_data_utils.scan_info import analysis_folder_for
from geecs_data_utils.testing import write_closed
from geecs_portal import analysis_runs
from geecs_portal.app import create_app
from test_app import FakeCatalog, _detail

logger = logging.getLogger("fake.analyzer")


# ---------------------------------------------------------------- fixtures


@pytest.fixture()
def scan_folder(tmp_path) -> Path:
    """A settled Scan002 folder with a ``cam`` device dir (data files irrelevant here)."""
    # Dated the day AFTER test_app.TEST_DAY (the start doc's time) on
    # purpose: the run's tag must come from the folder, never the doc.
    folder = (
        tmp_path / "Undulator" / "Y2026" / "07-Jul" / "26_0713" / "scans" / "Scan002"
    )
    (folder / "cam").mkdir(parents=True)
    (folder / "cam" / "Scan002_cam_001.png").write_bytes(b"not-a-real-png")
    write_closed(folder)
    return folder


@pytest.fixture()
def configs_tree(tmp_path) -> Path:
    """Two loadable diagnostics (one per device) + one legacy flat YAML."""
    yaml = pytest.importorskip("yaml")
    tree = tmp_path / "proc_configs"
    analyzers = tree / "analyzers" / "HTU"
    analyzers.mkdir(parents=True)

    def diag(name: str, device: str) -> None:
        (analyzers / f"{name}.yaml").write_text(
            yaml.safe_dump(
                {
                    "schema_version": 3,
                    "device": device,
                    "output_name": name,
                    "input": {"kind": "camera"},
                    "scan": {"priority": 100},
                }
            )
        )

    diag("UC_Crop", "cam")
    diag("UC_Other", "elsewhere")
    # The one destructive job (the .himg compaction), its own document
    # kind; on the same device as UC_Crop.
    (analyzers / "UC_Compact.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "kind": "himg_compact",
                "device": "cam",
                "output_name": "UC_Compact",
            }
        )
    )
    (analyzers / "UC_Legacy.yaml").write_text(
        yaml.safe_dump({"name": "UC_Legacy", "bit_depth": 16})
    )
    # Groups: one valid (a disabled member, and a priority override that
    # puts UC_Compact first), one with a ref no diagnostic answers to,
    # one that is not a group document at all.
    groups = tree / "groups" / "HTU"
    groups.mkdir(parents=True)
    (groups / "all.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "HTU_all",
                "description": "everything after a scan",
                "analyzers": [
                    "UC_Crop",
                    {"ref": "UC_Other", "enabled": False},
                    {"ref": "UC_Compact", "priority": 1},
                ],
            }
        )
    )
    (groups / "dangling.yaml").write_text(
        yaml.safe_dump({"name": "dangling", "analyzers": ["UC_Missing"]})
    )
    (groups / "broken.yaml").write_text(yaml.safe_dump({"nonsense": 1}))
    return tree


def _counts(**given: int) -> dict:
    """A ScanAnalysis ``RunOutcome`` as counts: a clean six-unit run, then *given*."""
    counts = dict.fromkeys(
        (
            "units_failed",
            "shots_load_failed",
            "sibling_outputs_absent",
            "nan_values",
            "product_write_failures",
            "scalar_write_failures",
            "fold_errors",
        ),
        0,
    )
    return {"units_attempted": 6, "units_succeeded": 6, **counts, **given}


#: Fake behaviours that set an outcome, by name.
OUTCOMES = {
    "clean": _counts(),
    "partial": _counts(units_succeeded=4, units_failed=2),
    "all_failed": _counts(units_succeeded=0, units_failed=6),
    "unmapped": _counts(units_attempted=0, units_succeeded=0),
    "counted_then_raised": _counts(fold_errors=1),
}


class FakeAnalyzer:
    """The two-call contract, scripted per test."""

    instances: list = []

    def __init__(self, behaviour: str, analysis_folder: Path):
        self.behaviour = behaviour
        self.analysis_folder = analysis_folder
        self.cleaned = False
        self.release = threading.Event()
        self.started = threading.Event()
        self.progress = None  # the ScanAnalyzer hook the runner fills in
        FakeAnalyzer.instances.append(self)

    def run_analysis(self, scan_tag):
        self.scan_tag = scan_tag
        self.started.set()
        logger.info("fake analyzer running on scan %s", scan_tag.number)
        if self.behaviour == "progress":
            # Report like the .himg kinds do, then hold the run open.
            self.progress(2, 21, "verifying")
            self.release.wait(timeout=10)
            self.progress(21, 21, "deleting")
            return ["U_HasoLift: 21 .himg files verified and deleted"]
        if self.behaviour == "block":
            self.release.wait(timeout=10)
        if self.behaviour == "fail":
            logger.warning("about to fail")
            raise RuntimeError("boom")
        if self.behaviour in OUTCOMES:
            # A counting analyzer (``ScanAnalyzer.outcome``), raising or not.
            from scan_analysis.base import RunOutcome

            self.outcome = RunOutcome(**OUTCOMES[self.behaviour])
            if self.behaviour == "counted_then_raised":
                raise ValueError("Averaged results must have matching units")
            return []
        if self.behaviour == "none":
            return None
        if self.behaviour == "no_data":

            class DataUnavailableWarning(Exception):
                pass

            raise DataUnavailableWarning("device folder empty")
        out = self.analysis_folder / "UC_Crop" / "Array2DScanAnalyzer"
        out.mkdir(parents=True, exist_ok=True)
        figure = out / "summary.png"
        figure.write_bytes(b"\x89PNG fake")
        return [figure, "a label, not a path"]

    def cleanup(self):
        self.cleaned = True


def _factory(behaviour: str):
    def factory(analyzer_id: str, config_dir: Path, *, allow_destructive: bool = False):
        assert analyzer_id in ("UC_Crop", "UC_Compact")
        analyzer = FakeAnalyzer(behaviour, factory.analysis_folder)
        analyzer.allow_destructive = allow_destructive  # what the host passed
        return analyzer

    return factory


def _client(scan_folder, configs_tree, behaviour="ok", **kwargs) -> TestClient:
    catalog = FakeCatalog()
    detail = _detail(2)
    detail.start_doc["scan_folder"] = str(scan_folder)
    catalog.details["uid-002"] = detail
    factory = _factory(behaviour)
    factory.analysis_folder = analysis_folder_for(scan_folder)
    kwargs.setdefault("analysis_factory", factory)
    return TestClient(create_app(catalog, processing_config_dir=configs_tree, **kwargs))


def _wait(client: TestClient, analyzer="UC_Crop", timeout=10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get("/api/run/uid-002/analysis").json()
        job = next(a["job"] for a in body["analyzers"] if a["id"] == analyzer)
        if job is not None and job["state"] not in analysis_runs.ACTIVE:
            return job
        time.sleep(0.02)
    raise AssertionError("job never finished")


@pytest.fixture(autouse=True)
def _reset_instances():
    FakeAnalyzer.instances = []
    yield
    for inst in FakeAnalyzer.instances:
        inst.release.set()


# ------------------------------------------------------------ pure helpers


class TestHelpers:
    def test_analysis_folder_is_the_scans_sibling(self, scan_folder):
        assert analysis_folder_for(scan_folder) == (
            scan_folder.parents[1] / "analysis" / "Scan002"
        )

    def test_contained_artifact_refuses_escapes(self, tmp_path):
        root = tmp_path / "analysis" / "Scan002"
        (root / "UC_Crop").mkdir(parents=True)
        inside = root / "UC_Crop" / "fig.png"
        inside.write_bytes(b"x")
        outside = tmp_path / "analysis" / "s2.txt"
        outside.write_text("secret")
        assert analysis_runs.contained_artifact(root, "UC_Crop/fig.png") == inside
        assert analysis_runs.contained_artifact(root, "../s2.txt") is None
        assert analysis_runs.contained_artifact(root, str(outside)) is None
        assert analysis_runs.contained_artifact(root, "") is None
        assert analysis_runs.contained_artifact(root, "UC_Crop") is None  # a dir
        assert analysis_runs.contained_artifact(root, "UC_Crop/missing.png") is None
        link = root / "UC_Crop" / "link.txt"
        os.symlink(outside, link)
        assert analysis_runs.contained_artifact(root, "UC_Crop/link.txt") is None

    def test_relativize_only_under_root(self, tmp_path):
        root = tmp_path / "analysis" / "Scan002"
        (root / "x").mkdir(parents=True)
        assert analysis_runs._relativize(root / "x" / "f.png", root) == "x/f.png"
        assert analysis_runs._relativize(tmp_path / "elsewhere.png", root) == str(
            tmp_path / "elsewhere.png"
        )
        assert analysis_runs._relativize("just a label", root) == "just a label"
        assert analysis_runs._relativize(root / "x" / "f.png", None) == str(
            root / "x" / "f.png"
        )

    def test_list_artifacts_is_scoped_sorted_and_capped(self, tmp_path):
        root = tmp_path / "analysis" / "Scan002"
        out = root / "UC_Crop" / "Array2DScanAnalyzer"
        out.mkdir(parents=True)
        for name in ("b.png", "a.png", "c.h5"):
            (out / name).write_bytes(b"x")
        (root / "UC_Other").mkdir()
        (root / "UC_Other" / "other.png").write_bytes(b"x")
        assert analysis_runs.list_artifacts(root, "UC_Crop") == [
            "UC_Crop/Array2DScanAnalyzer/a.png",
            "UC_Crop/Array2DScanAnalyzer/b.png",
            "UC_Crop/Array2DScanAnalyzer/c.h5",
        ]
        assert analysis_runs.list_artifacts(root, "UC_Crop", limit=2) == [
            "UC_Crop/Array2DScanAnalyzer/a.png",
            "UC_Crop/Array2DScanAnalyzer/b.png",
        ]
        assert (
            len(analysis_runs.list_artifacts(root, "UC_Crop")) == 3
        )  # uncapped default
        assert analysis_runs.list_artifacts(root, "UC_Missing") == []


class TestRunner:
    def test_one_active_job_per_scan(self):
        runner = analysis_runs.AnalysisRunner()
        gate = threading.Event()
        try:
            job = runner.start("u", "A", lambda _report: gate.wait(5) and [])
            with pytest.raises(analysis_runs.RunInProgress) as excinfo:
                runner.start("u", "B", lambda _report: [])
            assert excinfo.value.job is job
            # A different scan is not gated by this one.
            other = runner.start("v", "A", lambda _report: [])
            assert other.state in analysis_runs.ACTIVE
        finally:
            gate.set()
            runner.shutdown()

    def test_log_capture_is_the_window_minus_portal_traffic(self):
        """Everything the run emits — sub-threads included — minus the app's own."""
        runner = analysis_runs.AnalysisRunner()
        seen = threading.Event()

        def run(_report):
            logging.getLogger("worker").warning("from the worker")
            helper = threading.Thread(
                target=lambda: logging.getLogger("scan_analysis.pool").warning(
                    "from an analyzer sub-thread"
                )
            )
            helper.start()
            helper.join()
            seen.set()
            time.sleep(0.05)
            return []

        try:
            job = runner.start("u", "A", run)
            assert seen.wait(5)
            # Portal / server traffic during the window is not the run's:
            # by logger name, and by thread name for the libraries a
            # concurrent browser exercises (the ephemeral Images path).
            logging.getLogger("uvicorn.access").warning("GET /health")
            logging.getLogger("geecs_portal.app").warning("request-side noise")
            browser = threading.Thread(
                name="AnyIO worker thread",
                target=lambda: logging.getLogger("geecs_portal.processing").warning(
                    "a concurrent browser's processing"
                ),
            )
            browser.start()
            browser.join()
            deadline = time.monotonic() + 5
            while job.state in analysis_runs.ACTIVE and time.monotonic() < deadline:
                time.sleep(0.01)
            assert job.state == analysis_runs.DONE
            assert job.log == [
                "WARNING worker: from the worker",
                "WARNING scan_analysis.pool: from an analyzer sub-thread",
            ]
            assert job.finished is not None  # assigned before the state flips
        finally:
            runner.shutdown()

    @pytest.mark.parametrize("outcome", ["done", "failed"])
    def test_memory_is_released_after_every_run_and_before_the_next(
        self, monkeypatch, outcome
    ):
        """Every run, failed ones too, frees its memory once its record is final.

        The record flips first, so the page sees the run done when its work
        is; the release still happens on the worker thread before any next
        job starts.
        """
        runner = analysis_runs.AnalysisRunner()
        states: list[str] = []
        monkeypatch.setattr(
            analysis_runs,
            "release_memory",
            lambda: states.append(runner.job("u", "A").state),
        )

        def run(_report):
            if outcome == "failed":
                raise RuntimeError("analyzer blew up")
            return []

        try:
            job = runner.start("u", "A", run)
            deadline = time.monotonic() + 5
            while job.state in analysis_runs.ACTIVE and time.monotonic() < deadline:
                time.sleep(0.01)
            assert job.state == (
                analysis_runs.DONE if outcome == "done" else analysis_runs.FAILED
            )
            final = analysis_runs.DONE if outcome == "done" else analysis_runs.FAILED
            deadline = time.monotonic() + 5
            while not states and time.monotonic() < deadline:
                time.sleep(0.01)
            assert states == [final]  # released once, the record already final
        finally:
            runner.shutdown()

    def test_a_failing_release_never_costs_the_record(self, monkeypatch):
        runner = analysis_runs.AnalysisRunner()

        def broken():
            raise OSError("no allocator here")

        monkeypatch.setattr(analysis_runs, "release_memory", broken)
        try:
            job = runner.start("u", "A", lambda _report: ["out.png"])
            deadline = time.monotonic() + 5
            while job.state in analysis_runs.ACTIVE and time.monotonic() < deadline:
                time.sleep(0.01)
            assert job.state == analysis_runs.DONE
            assert job.artifacts == ["out.png"]
        finally:
            runner.shutdown()

    def test_release_memory_is_safe_on_any_platform(self):
        assert isinstance(analysis_runs.release_memory(), bool)

    def test_shutdown_refuses_new_jobs(self):
        runner = analysis_runs.AnalysisRunner()
        runner.shutdown()
        with pytest.raises(RuntimeError):
            runner.start("u", "A", lambda _report: [])

    def test_base_exception_is_recorded_not_stuck(self):
        runner = analysis_runs.AnalysisRunner()

        def run(_report):
            raise SystemExit(3)

        try:
            job = runner.start("u", "A", run)
            deadline = time.monotonic() + 5
            while job.state in analysis_runs.ACTIVE and time.monotonic() < deadline:
                time.sleep(0.01)
            assert job.state == analysis_runs.FAILED
            assert job.error == "SystemExit: 3"
            # The scan is not left permanently 409.
            assert runner.running_for("u") is None
        finally:
            runner.shutdown()


# ---------------------------------------------------------- the endpoints


class TestFeatureGates:
    def test_shutdown_turns_posts_into_503(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree, behaviour="ok")
        with client:  # runs the lifespan: startup … shutdown
            assert (
                client.post(
                    "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
                ).status_code
                == 202
            )
            _wait(client)
        response = client.post(
            "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
        )
        assert response.status_code == 503
        assert "shutting down" in response.json()["detail"]

    def test_off_without_configs_tree(self, scan_folder):
        catalog = FakeCatalog()
        client = TestClient(create_app(catalog))
        assert client.get("/api/run/uid-002/analysis").status_code == 404
        response = client.post("/api/run/uid-002/analysis", params={"analyzer": "x"})
        assert response.status_code == 404
        assert "processing-configs" in response.json()["detail"]

    def test_real_factory_needs_the_extra(self, scan_folder, configs_tree, monkeypatch):
        pytest.importorskip("scan_analysis")
        monkeypatch.setitem(__import__("sys").modules, "scan_analysis", None)
        client = _client(scan_folder, configs_tree, analysis_factory=None)
        response = client.get("/api/run/uid-002/analysis")
        assert response.status_code == 404
        assert "analysis" in response.json()["detail"]

    def test_folder_unresolvable(self, configs_tree):
        pytest.importorskip("scan_analysis")
        catalog = FakeCatalog()  # uid-002 has no scan_folder; daily path is stubbed
        client = TestClient(
            create_app(
                catalog,
                processing_config_dir=configs_tree,
                analysis_factory=_factory("ok"),
            )
        )
        response = client.post(
            "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
        )
        assert response.status_code == 404
        assert "not resolvable" in response.json()["detail"]
        assert FakeAnalyzer.instances == []  # nothing built, nothing run


class TestListing:
    def test_applicability_and_empty_records(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        body = client.get("/api/run/uid-002/analysis").json()
        by_id = {a["id"]: a for a in body["analyzers"]}
        # the legacy flat YAML is dropped
        assert set(by_id) == {"UC_Crop", "UC_Other", "UC_Compact"}
        assert by_id["UC_Crop"]["applicable"] is True
        assert by_id["UC_Crop"]["device"] == "cam"
        assert by_id["UC_Other"]["applicable"] is False
        # The tab learns which rows delete data from the listing, never
        # from the id: the compaction is flagged, the others are not.
        assert by_id["UC_Compact"]["destructive"] is True
        assert by_id["UC_Crop"]["destructive"] is False
        assert by_id["UC_Other"]["destructive"] is False
        assert all(a["job"] is None and a["files"] == [] for a in body["analyzers"])
        assert body["running"] is None

    def test_a_scalar_job_applies_to_every_scan(self, scan_folder, configs_tree):
        """It reads the s-file, not a device folder: never collapsed as inapplicable."""
        pytest.importorskip("scan_analysis")
        yaml = pytest.importorskip("yaml")
        (configs_tree / "analyzers" / "HTU" / "Derived.yaml").write_text(
            yaml.safe_dump(
                {
                    "kind": "scalar_columns",
                    "columns": [{"name": "k", "expr": "2 * a", "inputs": {"a": "A"}}],
                }
            )
        )
        client = _client(scan_folder, configs_tree)
        derived = next(
            a
            for a in client.get("/api/run/uid-002/analysis").json()["analyzers"]
            if a["id"] == "Derived"
        )
        assert derived["applicable"] is True
        assert derived["destructive"] is False
        catalog = client.get("/api/analysis/catalog").json()["analyzers"]
        assert next(a for a in catalog if a["id"] == "Derived")["kind"] == "scalar"

    def test_a_recipe_over_an_analysis_output_applies_where_it_exists(
        self, scan_folder, configs_tree
    ):
        """Its data folder is analysis/ScanNNN/<folder>/, not a device folder."""
        pytest.importorskip("scan_analysis")
        yaml = pytest.importorskip("yaml")
        for stem, folder in (
            ("Lineout", "analysis:py-spec"),
            ("Elsewhere", "analysis:py-none"),
        ):
            (configs_tree / "analyzers" / "HTU" / f"{stem}.yaml").write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 3,
                        "device": stem,
                        "input": {
                            "kind": "line",
                            "folder": folder,
                            "loading": {"data_type": "tsv"},
                        },
                    }
                )
            )
        (analysis_folder_for(scan_folder) / "py-spec").mkdir(parents=True)
        client = _client(scan_folder, configs_tree)
        by_id = {
            a["id"]: a
            for a in client.get("/api/run/uid-002/analysis").json()["analyzers"]
        }
        assert by_id["Lineout"]["device"] == "analysis:py-spec"
        assert by_id["Lineout"]["applicable"] is True
        assert by_id["Elsewhere"]["applicable"] is False

    def test_files_on_disk_survive_without_a_record(self, scan_folder, configs_tree):
        """A page loaded after a portal restart still lists earlier outputs."""
        pytest.importorskip("scan_analysis")
        analysis = analysis_folder_for(scan_folder)
        (analysis / "UC_Crop" / "Array2DScanAnalyzer").mkdir(parents=True)
        (analysis / "UC_Crop" / "Array2DScanAnalyzer" / "old.png").write_bytes(b"x")
        client = _client(scan_folder, configs_tree)
        body = client.get("/api/run/uid-002/analysis").json()
        crop = next(a for a in body["analyzers"] if a["id"] == "UC_Crop")
        assert crop["job"] is None
        assert crop["files"] == ["UC_Crop/Array2DScanAnalyzer/old.png"]
        assert crop["artifacts"] == [
            {
                "path": "UC_Crop/Array2DScanAnalyzer/old.png",
                "servable": True,
                "inline": True,
                "kind": "other",
                "bin": None,
            }
        ]

    def test_described_artifacts_policy(self, tmp_path):
        root = tmp_path / "analysis" / "Scan002"
        (root / "UC_Crop").mkdir(parents=True)
        (root / "UC_Crop" / "fig.svg").write_text("<svg/>")
        (root / "UC_Crop" / "fig.png").write_bytes(b"x")
        describe = analysis_runs.describe_artifact
        assert describe(root, "UC_Crop/fig.png") == {
            "path": "UC_Crop/fig.png",
            "servable": True,
            "inline": True,
            "kind": "other",
            "bin": None,
        }
        assert describe(root, "UC_Crop/fig.svg")["inline"] is False  # download only
        assert describe(root, "UC_Crop/fig.svg")["servable"] is True
        assert describe(root, "../s2.txt") == {
            "path": "../s2.txt",
            "servable": False,
            "inline": False,
            "kind": "other",
            "bin": None,
        }
        assert describe(root, "a label.")["servable"] is False

    def test_artifact_kinds_follow_scan_analysis_naming(self, tmp_path):
        """Classification is ScanAnalysis's own contract (parse_output_filename)."""
        pytest.importorskip("scan_analysis")
        classify = analysis_runs.classify_artifact
        # Real renderer names (RenderContext.get_filename + the summary names).
        assert classify("UC_X/Array2DScanAnalyzer/UC_X_16_processed_visual.png") == (
            "bin",
            16,
        )
        assert classify("UC_X/Array2DScanAnalyzer/UC_X_16_processed.h5") == ("bin", 16)
        assert classify(
            "UC_X/Array2DScanAnalyzer/UC_X_average_processed_visual.png"
        ) == ("summary", None)
        assert classify("UC_X/Array2DScanAnalyzer/UC_X_averaged_image_grid.png") == (
            "summary",
            None,
        )
        assert classify("UC_L/Array1DScanAnalyzer/UC_L_summary_waterfall.png") == (
            "summary",
            None,
        )
        assert classify("UC_X/Array2DScanAnalyzer/noscan.gif") == ("summary", None)
        assert classify("UC_X/UC_X_dynamic_background.npy") == ("other", None)
        assert classify("a label, not a path") == ("other", None)
        # Ordering for the tab: summaries, others, then bins by NUMBER (not
        # lexically); the cap applies to bins only, never to summaries.
        root = tmp_path / "analysis" / "Scan002"
        (root / "UC_X").mkdir(parents=True)
        names = [
            "UC_X_10_processed_visual.png",
            "UC_X_2_processed_visual.png",
            "UC_X_averaged_image_grid.png",
            "UC_X_2_processed.h5",
            "UC_X_dynamic_background.npy",
        ]
        for name in names:
            (root / "UC_X" / name).write_bytes(b"x")
        described = analysis_runs.describe_artifacts(root, [f"UC_X/{n}" for n in names])
        assert [(d["kind"], d["bin"], d["inline"]) for d in described] == [
            ("summary", None, True),
            ("other", None, False),
            ("bin", 2, True),  # the visual first within a bin …
            ("bin", 2, False),  # … then its data file
            ("bin", 10, True),
        ]
        # The cap keeps DISTINCT bins whole (never splits a bin's files).
        capped = analysis_runs.describe_artifacts(
            root, [f"UC_X/{n}" for n in names], max_bins=1
        )
        assert [(d["kind"], d["bin"]) for d in capped] == [
            ("summary", None),
            ("other", None),
            ("bin", 2),
            ("bin", 2),
        ]
        # Listing-known files skip the stat and are servable by construction.
        assert all(
            d["servable"]
            for d in analysis_runs.describe_artifacts(
                root,
                [f"UC_X/{n}" for n in names],
                known_files={f"UC_X/{n}" for n in names},
            )
        )


class TestRun:
    def test_done_artifacts_and_serving(self, scan_folder, configs_tree, caplog):
        pytest.importorskip("scan_analysis")
        # Capture respects the process's logging levels (no global level
        # mutation): the analyzer's INFO line is seen only when its
        # logger admits INFO — the portal runs at INFO by default.
        caplog.set_level(logging.INFO, logger="fake.analyzer")
        client = _client(scan_folder, configs_tree)
        before = sorted(p.relative_to(scan_folder) for p in scan_folder.rglob("*"))
        response = client.post(
            "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
        )
        assert response.status_code == 202
        assert response.json()["state"] in analysis_runs.ACTIVE
        job = _wait(client)
        assert job["state"] == "done"
        assert job["error"] is None
        assert job["artifacts"] == [
            "UC_Crop/Array2DScanAnalyzer/summary.png",
            "a label, not a path",
        ]
        assert "fake analyzer running on scan 2" in " ".join(job["log"])
        (analyzer,) = FakeAnalyzer.instances
        assert analyzer.cleaned is True
        tag = analyzer.scan_tag
        assert (tag.number, tag.experiment) == (2, "Undulator")
        # The tag comes from the RESOLVED FOLDER (26_0713), not from the
        # start doc's time (TEST_DAY = 07-12) — the midnight-claim / TZ hazard.
        assert (tag.year, tag.month, tag.day) == (2026, 7, 13)
        # The scan folder itself is untouched by the portal side.
        after = sorted(p.relative_to(scan_folder) for p in scan_folder.rglob("*"))
        assert after == before
        # Listing now shows the file on disk too; the artifact endpoint serves it.
        body = client.get("/api/run/uid-002/analysis").json()
        crop = next(a for a in body["analyzers"] if a["id"] == "UC_Crop")
        assert crop["files"] == ["UC_Crop/Array2DScanAnalyzer/summary.png"]
        # The tab renders the DESCRIBED artifacts: policy decided server-side.
        # (files on disk + the job's non-file labels, classified server-side)
        assert crop["artifacts"] == [
            {
                "path": "UC_Crop/Array2DScanAnalyzer/summary.png",
                "servable": True,
                "inline": True,
                "kind": "other",
                "bin": None,
            },
            {
                "path": "a label, not a path",
                "servable": False,
                "inline": False,
                "kind": "other",
                "bin": None,
            },
        ]
        served = client.get(
            "/run/uid-002/artifact",
            params={"path": "UC_Crop/Array2DScanAnalyzer/summary.png"},
        )
        assert served.status_code == 200
        assert served.content == b"\x89PNG fake"
        assert served.headers["cache-control"] == "no-cache"
        assert served.headers["content-type"].startswith("image/png")

    def test_failure_is_a_record_not_a_500(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree, behaviour="fail")
        assert (
            client.post(
                "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
            ).status_code
            == 202
        )
        job = _wait(client)
        assert job["state"] == "failed"
        assert job["error"] == "RuntimeError: boom"
        assert "WARNING fake.analyzer: about to fail" in job["log"]
        (analyzer,) = FakeAnalyzer.instances
        assert analyzer.cleaned is True  # cleanup runs on failure too

    @pytest.mark.parametrize("behaviour", ["none", "no_data"])
    def test_skips_are_no_data(self, scan_folder, configs_tree, behaviour):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree, behaviour=behaviour)
        client.post("/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"})
        job = _wait(client)
        assert job["state"] == "no_data"
        assert job["artifacts"] == []
        assert job["error"]

    def test_second_post_409_while_running(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree, behaviour="block")
        first = client.post("/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"})
        assert first.status_code == 202
        (analyzer,) = FakeAnalyzer.instances
        assert analyzer.started.wait(5)
        again = client.post("/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"})
        assert again.status_code == 409
        assert again.json()["job"]["state"] == "running"
        assert client.get("/api/run/uid-002/analysis").json()["running"] == "UC_Crop"
        analyzer.release.set()
        assert _wait(client)["state"] == "done"
        # Re-run after completion is allowed (overwrites by name).
        assert (
            client.post(
                "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
            ).status_code
            == 202
        )
        FakeAnalyzer.instances[-1].release.set()
        assert _wait(client)["state"] == "done"

    def test_an_unsettled_scan_is_listed_so_and_still_runs(
        self, scan_folder, configs_tree
    ):
        pytest.importorskip("scan_analysis")
        # the scanner's table just rewritten: not settled for the worker
        scan_data_txt_path_for(scan_folder).write_text("Shotnumber\n1\n2\n")
        client = _client(scan_folder, configs_tree)
        assert client.get("/api/run/uid-002/analysis").json()["settled"] is False
        started = client.post(
            "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
        )
        assert started.status_code == 202
        assert _wait(client)["state"] == "done"

    def test_a_settled_scan_lists_settled(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        assert client.get("/api/run/uid-002/analysis").json()["settled"] is True

    @pytest.mark.parametrize("analyzer", ["UC_Nope", "UC_Legacy"])
    def test_unknown_or_unloadable_diagnostic_404(
        self, scan_folder, configs_tree, analyzer
    ):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        response = client.post(
            "/api/run/uid-002/analysis", params={"analyzer": analyzer}
        )
        assert response.status_code == 404
        assert FakeAnalyzer.instances == []


class TestArtifactEndpoint:
    def test_gated_with_the_feature(self, scan_folder):
        analysis = analysis_folder_for(scan_folder)
        (analysis / "UC_Crop").mkdir(parents=True)
        (analysis / "UC_Crop" / "fig.png").write_bytes(b"x")
        catalog = FakeCatalog()
        detail = _detail(2)
        detail.start_doc["scan_folder"] = str(scan_folder)
        catalog.details["uid-002"] = detail
        client = TestClient(create_app(catalog))  # feature off
        response = client.get(
            "/run/uid-002/artifact", params={"path": "UC_Crop/fig.png"}
        )
        assert response.status_code == 404

    def test_only_raster_images_render_inline(self, scan_folder, configs_tree):
        """A planted HTML/SVG on the share must never execute in the portal's origin."""
        pytest.importorskip("scan_analysis")
        analysis = analysis_folder_for(scan_folder)
        (analysis / "UC_Crop").mkdir(parents=True)
        (analysis / "UC_Crop" / "fig.png").write_bytes(b"\x89PNG")
        (analysis / "UC_Crop" / "evil.html").write_text("<script>alert(1)</script>")
        (analysis / "UC_Crop" / "plot.svg").write_text("<svg onload='alert(1)'/>")
        (analysis / "UC_Crop" / "data.h5").write_bytes(b"\x89HDF")
        client = _client(scan_folder, configs_tree)
        png = client.get("/run/uid-002/artifact", params={"path": "UC_Crop/fig.png"})
        assert png.status_code == 200
        assert png.headers["content-disposition"].startswith("inline")
        assert png.headers["x-content-type-options"] == "nosniff"
        for name in ("evil.html", "plot.svg", "data.h5"):
            response = client.get(
                "/run/uid-002/artifact", params={"path": f"UC_Crop/{name}"}
            )
            assert response.status_code == 200, name
            assert response.headers["content-disposition"].startswith("attachment"), (
                name
            )
            assert response.headers["x-content-type-options"] == "nosniff"

    def test_containment(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        analysis = analysis_folder_for(scan_folder)
        analysis.mkdir(parents=True)
        sfile = analysis.parent / "s2.txt"
        sfile.write_text("Shotnumber\n1\n")
        client = _client(scan_folder, configs_tree)
        for path in ("../s2.txt", str(sfile), "", "..", "UC_Crop/../../s2.txt"):
            response = client.get("/run/uid-002/artifact", params={"path": path})
            assert response.status_code == 404, path


class TestRealFactory:
    def test_builds_a_scan_analyzer_from_the_tree(self, configs_tree):
        """The default factory = load_diagnostic + create_scan_analyzer."""
        pytest.importorskip("scan_analysis")
        pytest.importorskip("scan_analysis")
        from scan_analysis.core_analyzer import CoreScanAnalyzer

        analyzer = analysis_runs.scan_analysis_factory("UC_Crop", configs_tree)
        assert callable(analyzer.run_analysis) and callable(analyzer.cleanup)
        assert analyzer.id == "UC_Crop"
        # A recipe takes the core route; its device travels in the
        # analyzer's own copy of the document.
        assert isinstance(analyzer, CoreScanAnalyzer)
        assert analyzer.document.device == "cam"


class TestAnalysisTab:
    """The scan page offers the Analysis tab only when runs are possible."""

    def test_tab_present_and_sticky_when_enabled(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        page = client.get("/run/uid-002", params={"tab": "analysis"})
        assert page.status_code == 200
        assert 'data-pane="analysis"' in page.text
        assert 'id="pane-analysis"' in page.text
        assert "const ANALYSIS_ENABLED = true;" in page.text
        # The URL-carried tab survives into the page state (a link IS the view).
        assert 'tab: p.get("tab") || "analysis"' in page.text
        # The destructive-kind confirmation: a real <dialog> that asks for
        # this scan's number, which the page knows.
        assert '<dialog id="confirmdlg"' in page.text
        assert "const SCAN_NUMBER = 2;" in page.text
        assert 'id="confirmnum"' in page.text

    def test_tab_absent_when_feature_off(self, scan_folder):
        catalog = FakeCatalog()
        detail = _detail(2)
        detail.start_doc["scan_folder"] = str(scan_folder)
        catalog.details["uid-002"] = detail
        client = TestClient(create_app(catalog))
        page = client.get("/run/uid-002", params={"tab": "analysis"})
        assert page.status_code == 200
        assert 'data-pane="analysis"' not in page.text
        assert "const ANALYSIS_ENABLED = false;" in page.text
        # The server default is the Overview; the URL value still wins in
        # readState, so the JS fallback (setTab: no pane → overview) is
        # what keeps a carried tab=analysis from lighting nothing.
        assert 'tab: p.get("tab") || "overview"' in page.text
        assert (
            'if (!document.getElementById("pane-" + tab)) tab = "overview";'
            in page.text
        )

    def test_tab_absent_when_folder_unresolvable(self, configs_tree):
        pytest.importorskip("scan_analysis")
        client = TestClient(
            create_app(
                FakeCatalog(),
                processing_config_dir=configs_tree,
                analysis_factory=_factory("ok"),
            )
        )
        page = client.get("/run/uid-002", params={"tab": "analysis"})
        assert page.status_code == 200
        assert 'data-pane="analysis"' not in page.text

    def test_tab_absent_when_extra_missing(
        self, scan_folder, configs_tree, monkeypatch
    ):
        pytest.importorskip("scan_analysis")
        monkeypatch.setitem(__import__("sys").modules, "scan_analysis", None)
        client = _client(scan_folder, configs_tree, analysis_factory=None)
        page = client.get("/run/uid-002")
        assert page.status_code == 200
        assert 'data-pane="analysis"' not in page.text


class TestDestructiveGate:
    """A kind that deletes data runs only with this scan's number typed back."""

    @pytest.mark.parametrize("params", [{}, {"confirm": "3"}, {"confirm": " "}])
    def test_without_the_scan_number_nothing_runs(
        self, scan_folder, configs_tree, params
    ):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        response = client.post(
            "/api/run/uid-002/analysis", params={"analyzer": "UC_Compact", **params}
        )
        assert response.status_code == 400
        assert "deletes data" in response.json()["detail"]
        assert FakeAnalyzer.instances == []  # nothing was even built
        body = client.get("/api/run/uid-002/analysis").json()
        assert (
            next(a for a in body["analyzers"] if a["id"] == "UC_Compact")["job"] is None
        )

    def test_with_the_scan_number_it_runs(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        response = client.post(
            "/api/run/uid-002/analysis",
            params={"analyzer": "UC_Compact", "confirm": "2"},
        )
        assert response.status_code == 202
        assert _wait(client, analyzer="UC_Compact")["state"] == "done"
        # The opt-in reached the factory only for the destructive kind.
        (analyzer,) = FakeAnalyzer.instances
        assert analyzer.allow_destructive is True

    def test_the_opt_in_never_reaches_a_non_destructive_build(
        self, scan_folder, configs_tree
    ):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        client.post(
            "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop", "confirm": "2"}
        )
        assert _wait(client)["state"] == "done"
        (analyzer,) = FakeAnalyzer.instances
        assert analyzer.allow_destructive is False

    def test_the_listing_carries_the_number_the_gate_accepts(
        self, scan_folder, configs_tree
    ):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        body = client.get("/api/run/uid-002/analysis").json()
        assert body["scan_number"] == 2  # from the resolved folder, like the tag

    def test_the_real_factory_refuses_a_destructive_kind_without_the_opt_in(
        self, configs_tree
    ):
        pytest.importorskip("scan_analysis")
        from scan_analysis.config.diagnostic_factory import DestructiveKindRefused

        with pytest.raises(DestructiveKindRefused):
            analysis_runs.scan_analysis_factory("UC_Compact", configs_tree)
        built = analysis_runs.scan_analysis_factory(
            "UC_Compact", configs_tree, allow_destructive=True
        )
        assert type(built).__name__ == "HimgCompactAnalyzer"

    def test_a_non_destructive_kind_needs_no_confirmation(
        self, scan_folder, configs_tree
    ):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        response = client.post(
            "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
        )
        assert response.status_code == 202
        assert _wait(client)["state"] == "done"


class TestProgress:
    """What an analyzer reports mid-run reaches the record the tab polls."""

    def test_frames_done_of_total_show_while_running(self, scan_folder, configs_tree):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree, behaviour="progress")
        assert (
            client.post(
                "/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"}
            ).status_code
            == 202
        )
        (analyzer,) = FakeAnalyzer.instances
        assert analyzer.started.wait(5)
        deadline = time.monotonic() + 5
        job = None
        while time.monotonic() < deadline:
            body = client.get("/api/run/uid-002/analysis").json()
            job = next(a["job"] for a in body["analyzers"] if a["id"] == "UC_Crop")
            if job and job["progress"]:
                break
            time.sleep(0.02)
        assert job["state"] == "running"
        assert job["progress"] == {"done": 2, "total": 21, "phase": "verifying"}
        analyzer.release.set()
        job = _wait(client)
        assert job["state"] == "done"
        assert job["progress"] == {"done": 21, "total": 21, "phase": "deleting"}
        assert job["artifacts"] == ["U_HasoLift: 21 .himg files verified and deleted"]

    def test_an_analyzer_that_never_reports_has_no_progress(
        self, scan_folder, configs_tree
    ):
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree)
        client.post("/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"})
        assert _wait(client)["progress"] is None

    def test_run_scan_analyzer_hands_the_sink_only_to_analyzers_with_the_hook(
        self, tmp_path
    ):
        class Bare:
            def run_analysis(self, scan_tag):
                return []

            def cleanup(self):
                pass

        seen = []
        sink = seen.append
        bare = Bare()
        assert (
            analysis_runs.run_scan_analyzer(
                lambda *_, **__: bare, "X", Path("."), None, progress=sink
            )
            == []
        )
        assert not hasattr(bare, "progress")
        hooked = FakeAnalyzer("ok", tmp_path)
        analysis_runs.run_scan_analyzer(
            lambda *_, **__: hooked,
            "X",
            Path("."),
            type("Tag", (), {"number": 1})(),
            progress=sink,
        )
        assert hooked.progress is sink


# ------------------------------------------------------------- the catalog


class TestCatalog:
    """``GET /api/analysis/catalog``: the tree's analyzers and groups, scan-free."""

    def test_lists_the_loadable_analyzers_with_their_kind(
        self, scan_folder, configs_tree
    ) -> None:
        response = _client(scan_folder, configs_tree).get("/api/analysis/catalog")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"
        by_id = {a["id"]: a for a in response.json()["analyzers"]}
        # UC_Legacy is not a loadable document and is dropped, as the run listing drops it.
        assert set(by_id) == {"UC_Crop", "UC_Other", "UC_Compact"}
        assert by_id["UC_Crop"] == {
            "id": "UC_Crop",
            "device": "cam",
            "output_dir": "UC_Crop",
            "destructive": False,
            "kind": "recipe",  # a version-2 fixture loads as a recipe since #1039
        }
        assert by_id["UC_Compact"]["destructive"] is True
        assert by_id["UC_Compact"]["kind"] == "job"

    def test_lists_groups_with_their_resolved_members_in_run_order(
        self, scan_folder, configs_tree
    ) -> None:
        groups = (
            _client(scan_folder, configs_tree)
            .get("/api/analysis/catalog")
            .json()["groups"]
        )
        # broken.yaml is not a group document and dangling.yaml names a
        # diagnostic that does not exist: both would fail a run, both dropped.
        assert [g["id"] for g in groups] == ["HTU/all"]
        assert groups[0] == {
            "id": "HTU/all",
            "name": "HTU_all",
            "description": "everything after a scan",
            # priority 1 runs before UC_Crop's default; the disabled ref is out
            "members": ["UC_Compact", "UC_Crop"],
        }

    def test_malformed_yaml_drops_one_group_not_the_route(
        self, scan_folder, configs_tree
    ) -> None:
        """A hand edit's unbalanced bracket: in a group file, and in a member's."""
        (configs_tree / "groups" / "HTU" / "syntax.yaml").write_text(
            "name: [unclosed\nanalyzers:\n  - UC_Crop\n"
        )
        (configs_tree / "groups" / "HTU" / "member.yaml").write_text(
            "name: member\nanalyzers:\n  - UC_Torn\n"
        )
        (configs_tree / "analyzers" / "HTU" / "UC_Torn.yaml").write_text(
            "name: UC_Torn\nscan: {priority: [\n"
        )
        response = _client(scan_folder, configs_tree).get("/api/analysis/catalog")
        assert response.status_code == 200
        assert [g["id"] for g in response.json()["groups"]] == ["HTU/all"]
        assert "UC_Torn" not in {a["id"] for a in response.json()["analyzers"]}

    def test_a_duplicate_stem_degrades_to_an_empty_catalog(
        self, scan_folder, configs_tree
    ) -> None:
        """An unlistable tree is no diagnostics, never a 500 (the listing's own rule)."""
        other = configs_tree / "analyzers" / "PW"
        other.mkdir()
        (other / "UC_Crop.yaml").write_text(
            (configs_tree / "analyzers" / "HTU" / "UC_Crop.yaml").read_text()
        )
        response = _client(scan_folder, configs_tree).get("/api/analysis/catalog")
        assert response.status_code == 200
        assert response.json() == {"analyzers": [], "groups": []}

    def test_a_tree_without_groups_lists_none(self, scan_folder, configs_tree) -> None:
        shutil.rmtree(configs_tree / "groups")
        body = _client(scan_folder, configs_tree).get("/api/analysis/catalog").json()
        assert body["groups"] == []
        assert len(body["analyzers"]) == 3

    def test_feature_off_is_404(self) -> None:
        client = TestClient(create_app(FakeCatalog()))
        assert client.get("/api/analysis/catalog").status_code == 404


def test_a_long_text_label_is_not_a_file(tmp_path):
    """A scalar job's label naming many columns outruns the file system's
    name limit; the listing calls it no file rather than failing."""
    label = "wrote 8 column(s) to s69.txt: " + ", ".join(
        f"'column {i}' (2 of 2 shots)" for i in range(30)
    )
    assert len(label) > 255
    assert analysis_runs.contained_artifact(tmp_path, label) is None
    described = analysis_runs.describe_artifact(tmp_path, label, servable=None)
    assert described["servable"] is False


# ------------------------------------------------------- the run's outcome


@pytest.mark.parametrize(
    ("report", "judged"),
    [
        pytest.param(None, ("done", False, None), id="an analyzer that does not count"),
        pytest.param(
            {"counts": {}, "state": "done", "degraded": True, "message": None},
            ("done", True, None),
            id="degraded",
        ),
        pytest.param(
            {"counts": {}, "state": "failed", "degraded": False, "message": "m"},
            ("failed", False, "m"),
            id="failed",
        ),
        pytest.param(
            {"counts": {}, "state": "no_data", "degraded": False, "message": "m"},
            ("no_data", False, "m"),
            id="no_data",
        ),
        pytest.param(
            {"counts": {}, "state": "something new", "degraded": False},
            ("done", False, None),
            id="an unknown word",
        ),
    ],
)
def test_the_portal_reads_the_analyzers_verdict(report, judged):
    """The rule is ScanAnalysis' (``RunOutcome.verdict``); the portal reads it."""
    assert analysis_runs.judge_outcome(report) == judged


class TestOutcome:
    """The job record carries the analyzer's counts and the degraded flag."""

    def _run(self, scan_folder, configs_tree, behaviour) -> dict:
        pytest.importorskip("scan_analysis")
        client = _client(scan_folder, configs_tree, behaviour=behaviour)
        client.post("/api/run/uid-002/analysis", params={"analyzer": "UC_Crop"})
        return _wait(client)

    def test_a_partial_run_is_done_and_degraded(self, scan_folder, configs_tree):
        job = self._run(scan_folder, configs_tree, "partial")
        assert (job["state"], job["degraded"], job["error"]) == ("done", True, None)
        assert job["outcome"] == OUTCOMES["partial"]

    def test_a_clean_run_is_done_and_not_degraded(self, scan_folder, configs_tree):
        job = self._run(scan_folder, configs_tree, "clean")
        assert (job["state"], job["degraded"]) == ("done", False)
        assert job["outcome"] == OUTCOMES["clean"]

    def test_no_unit_succeeding_is_failed(self, scan_folder, configs_tree):
        job = self._run(scan_folder, configs_tree, "all_failed")
        assert (job["state"], job["degraded"]) == ("failed", False)
        assert "every unit failed" in job["error"]

    def test_no_unit_mapped_is_no_data(self, scan_folder, configs_tree):
        job = self._run(scan_folder, configs_tree, "unmapped")
        assert job["state"] == "no_data"

    def test_a_raise_stays_failed_and_keeps_its_counts(self, scan_folder, configs_tree):
        job = self._run(scan_folder, configs_tree, "counted_then_raised")
        assert (job["state"], job["degraded"]) == ("failed", False)
        assert job["outcome"]["fold_errors"] == 1

    def test_an_analyzer_without_an_outcome_records_none(
        self, scan_folder, configs_tree
    ):
        job = self._run(scan_folder, configs_tree, "ok")
        assert (job["state"], job["degraded"], job["outcome"]) == ("done", False, None)

    def test_the_real_run_outcome_model_is_recorded_as_counts(self):
        base = pytest.importorskip("scan_analysis.base")

        class Counting:
            progress = None
            outcome = None

            def run_analysis(self, scan_tag):
                self.outcome = base.RunOutcome(units_attempted=3, units_succeeded=3)
                return []

            def cleanup(self):
                pass

        seen = []
        analysis_runs.run_scan_analyzer(
            lambda *_, **__: Counting(), "X", Path("."), None, outcome=seen.append
        )
        assert seen == [base.RunOutcome(units_attempted=3, units_succeeded=3).report()]


class TestRealOutcome:
    """ScanAnalysis' own analyzer through the portal's run body and state table."""

    def _scan(self, tmp_path, *, small=False):
        np = pytest.importorskip("numpy")
        pd = pytest.importorskip("pandas")
        from geecs_data_utils import ScanPaths, ScanTag

        tag = ScanTag(year=2026, month=1, day=4, number=1, experiment="Test")
        folder = ScanPaths.get_scan_folder_path(tag=tag, base_directory=tmp_path)
        device = folder / "Camera"
        device.mkdir(parents=True)  # fixture acquisition
        (folder / "ScanInfoScan001.ini").write_text(
            '[Scan Info]\nScan No = "1"\nScan Parameter = "noscan"\n'
        )
        shots = 2 if small else 6
        yy, xx = np.mgrid[:16, :16]
        for shot in range(1, shots + 1):
            image = 100 * np.exp(-((xx - 4 - shot) ** 2 + (yy - 8) ** 2) / 4) + 2
            np.save(device / f"Scan001_Camera_{shot:03d}.npy", image)
        analysis = folder.parent.parent / "analysis"
        analysis.mkdir()
        pd.DataFrame({"Shotnumber": range(1, shots + 1), "Bin #": 1}).to_csv(
            analysis / "s1.txt", sep="\t", index=False
        )
        return tag, folder

    def _judge(self, tmp_path, monkeypatch, tag) -> tuple:
        from functools import partial

        from geecs_data_utils import ScanPaths
        from geecs_schemas.analysis import AnalysisRecipe

        import scan_analysis.base as base
        from scan_analysis.core_analyzer import CoreScanAnalyzer

        monkeypatch.setattr(
            base, "ScanPaths", partial(ScanPaths, base_directory=tmp_path)
        )
        doc = AnalysisRecipe.model_validate(
            {
                "device": "Camera",
                "output_name": "Diag",
                "input": {"kind": "camera", "file_tail": ".npy"},
                "measure": {"kind": "beam"},
                "figure": {"fig": {"dpi": 20}},
                "summaries": [{"kind": "average"}],
            }
        )
        seen: list[dict] = []
        analysis_runs.run_scan_analyzer(
            lambda *_, **__: CoreScanAnalyzer(doc, id="Diag", priority=1),
            "Diag",
            Path("."),
            tag,
            outcome=seen.append,
        )
        (report,) = seen
        return analysis_runs.judge_outcome(report)[:2], report["counts"]

    def test_a_partial_load_failure_is_degraded(self, tmp_path, monkeypatch):
        pytest.importorskip("scan_analysis")
        tag, folder = self._scan(tmp_path)
        (folder / "Camera" / "Scan001_Camera_003.npy").write_bytes(b"not an array")
        judged, counts = self._judge(tmp_path, monkeypatch, tag)
        assert judged == ("done", True)
        assert counts["shots_load_failed"] == 1

    def test_a_small_scan_stays_healthy(self, tmp_path, monkeypatch):
        """Two shots draw no summary figure (the gate): done, not degraded."""
        pytest.importorskip("scan_analysis")
        tag, _ = self._scan(tmp_path, small=True)
        judged, counts = self._judge(tmp_path, monkeypatch, tag)
        assert judged == ("done", False)
        assert counts["units_succeeded"] == 2
