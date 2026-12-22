"""A scan type's standard plots: the types, the job, and one note per scan in the logbook.

The analyses are fakes (the factory seam, as in ``test_analysis_runs``);
the logbook is its own app in process, reached through the portal's
``logbook_client``, so the conversation (the day listing, create, upload,
read, patch) is checked against the real routes. That half skips without
the optional ``contract`` group; ``geecs_portal`` never imports the logbook.
"""

from __future__ import annotations

import base64
import dataclasses
import importlib.util
import time
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from geecs_data_utils.scan_info import analysis_folder_for
from geecs_data_utils.testing import write_closed
from geecs_portal import analysis_runs, render, type_plots
from geecs_portal.app import create_app
from test_app import FakeCatalog, _detail

URL = "http://logbook.test"
UID = "uid-002"
DAY = "2026-07-13"  # the folder's day (26_0713), not the start document's
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


# ---------------------------------------------------------------- fixtures


@pytest.fixture()
def scan_folder(tmp_path) -> Path:
    folder = tmp_path / "Undulator" / "Y2026" / "07-Jul" / "26_0713" / "scans" / "Scan002"  # fmt: skip
    (folder / "cam").mkdir(parents=True)
    write_closed(folder)
    return folder


@pytest.fixture()
def configs(tmp_path) -> tuple[Path, Path]:
    """(the analyzers tree, the experiment's scan_types folder)."""
    tree = tmp_path / "proc_configs"
    analyzers = tree / "analyzers" / "HTU"
    analyzers.mkdir(parents=True)
    for name in ("UC_Crop", "UC_Spec"):
        (analyzers / f"{name}.yaml").write_text(
            yaml.safe_dump(
                {
                    "schema_version": 3,
                    "device": "cam",
                    "output_name": name,
                    "input": {"kind": "camera"},
                }
            )
        )
    (analyzers / "UC_Compact.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "kind": "himg_compact",
                "device": "cam",
                "output_name": "UC_Compact",
            }  # fmt: skip
        )
    )
    types = type_plots.scan_types_folder(tmp_path / "configs", "Undulator")
    types.mkdir(parents=True)
    (types / "energy.yaml").write_text(
        yaml.safe_dump({"label": "Energy scan", "recipes": ["UC_Crop", "UC_Spec"]})
    )
    (types / "mixed.yaml").write_text(
        yaml.safe_dump({"recipes": ["UC_Crop", "UC_Missing", "UC_Compact"]})
    )
    (types / "empty.yaml").write_text(yaml.safe_dump({"recipes": ["UC_Missing"]}))
    (types / "plotted.yaml").write_text(
        yaml.safe_dump(
            {
                "label": "Plotted",
                "recipes": ["UC_Crop"],
                "plot_sets": [
                    {"set": "charge"},
                    {"set": "strip", "page": "images"},
                    {"set": "broken"},
                ],
            }
        )
    )
    return tree, types


class Analyses:
    """The factory seam: each run writes its summaries and one per-bin figure."""

    def __init__(self, analysis_folder: Path):
        self.analysis_folder = analysis_folder
        self.runs: list[str] = []

    def __call__(self, analyzer_id, config_dir, *, allow_destructive=False):
        analyses = self

        class Analyzer:
            def run_analysis(self, scan_tag):
                analyses.runs.append(analyzer_id)
                out = analyses.analysis_folder / analyzer_id / "core"
                out.mkdir(parents=True, exist_ok=True)
                (out / "cam_summary_waterfall.png").write_bytes(_PNG)
                (out / "cam_averaged_image_grid.png").write_bytes(_PNG)
                (out / "cam_001_processed_visual.png").write_bytes(_PNG)
                return [out / "cam_summary_waterfall.png"]

            def cleanup(self):
                pass

        return Analyzer()


@pytest.fixture()
def logbook(tmp_path: Path) -> TestClient:
    if importlib.util.find_spec("geecs_logbook") is None:
        pytest.skip("the contract group is not installed: poetry install --with dev,contract")  # fmt: skip
    from geecs_logbook.app import create_app as create_logbook

    app = create_logbook(
        "Undulator", base_directory=tmp_path, notes_db=tmp_path / "notes.sqlite"
    )
    return TestClient(app, base_url=URL)


class Pages:
    """The renderer seam: answers each page as the browser would, records the URLs."""

    def __init__(self):
        self.urls: list[str] = []

    def __call__(self, url: str) -> render.Rendered:
        self.urls.append(url)
        if "broken" in url:
            raise render.RenderFailed("the set's 2-D map names no value or axes")
        images = "/plot/images" in url
        return render.Rendered(
            png=_PNG,
            caption="Scan002 strip" if images else "charge vs jet",
            set_name="shared/strip" if images else "shared/charge",
            settings={"x": "jet", "y": "charge"},
            source_url=url,
            fits=[]
            if images
            else [
                {
                    "title": "Y Linear fit",
                    "formula": "c0 + c1·x",
                    "terms": [["c1", "2.0 ± 0.1"]],
                    "r2": 0.99,
                    "points": 12,
                }
            ],
        )


def _portal(scan_folder, configs, logbook=None, *, types=True, pages=None, also=None):
    pytest.importorskip("scan_analysis")  # the summary classification is ScanAnalysis'
    tree, types_dir = configs
    catalog = FakeCatalog()
    detail = _detail(2)
    detail.start_doc["scan_folder"] = str(scan_folder)
    catalog.details[UID] = detail
    for uid, folder in (also or {}).items():  # more runs: uid → its scan folder
        other = _detail(2)
        other.start_doc["scan_folder"] = str(folder)
        catalog.details[uid] = dataclasses.replace(
            other, summary=dataclasses.replace(other.summary, uid=uid)
        )
    analyses = Analyses(analysis_folder_for(scan_folder))
    app = create_app(
        catalog,
        default_experiment="Undulator",
        processing_config_dir=tree,
        analysis_factory=analyses,
        logbook_url=URL,
        logbook_client=logbook,
        scan_types_dir=types_dir if types else None,
        plotter=FastAPI() if pages is not None else None,
        renderer=pages,
        render_base="http://portal.test",
    )
    return TestClient(app), analyses


def _post(portal: TestClient, scan_type="energy", **extra):
    body = {"scan_type": scan_type, "author": "Ada"} | extra
    return portal.post(f"/api/run/{UID}/type-plots", json=body)


def _wait(portal: TestClient, scan_type="energy", timeout=10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = portal.get(f"/api/run/{UID}/type-plots").json()["jobs"].get(scan_type)
        if job is not None and job["state"] not in analysis_runs.ACTIVE:
            return job
        time.sleep(0.02)
    raise AssertionError("job never finished")


def _posts(logbook: TestClient) -> list[dict]:
    listed = logbook.get(f"/api/day/{DAY}/entries").json()
    return [e for e in listed if type_plots.is_posted(e)]


# ------------------------------------------------------------ pure helpers


class TestTypes:
    def test_the_folder_is_the_experiments(self, tmp_path):
        assert type_plots.scan_types_folder(tmp_path, "Bella") == (
            tmp_path / "scanner_configs/experiments/Bella/scan_types"
        )

    def test_a_broken_file_or_a_stem_no_tag_carries_is_left_out(self, tmp_path):
        (tmp_path / "energy.yaml").write_text("label: Energy scan\nrecipes: [a]\n")
        (tmp_path / "Bad.Name.yaml").write_text("recipes: [a]\n")
        (tmp_path / "broken.yaml").write_text("recipes: [a, a]\n")
        (tmp_path / "blank.yaml").write_text("")
        (tmp_path / "notes.txt").write_text("not a type")
        (tmp_path / "other.yml").write_text(
            "recipes: [a]\n"
        )  # the configurator writes .yaml only
        loaded = type_plots.load_scan_types(tmp_path)
        assert list(loaded) == ["blank", "energy"]
        assert loaded["energy"].title("energy") == "Energy scan"

    def test_no_folder_is_no_types(self, tmp_path):
        assert type_plots.load_scan_types(None) == {}
        assert type_plots.load_scan_types(tmp_path / "missing") == {}

    def test_the_body_puts_the_images_last_as_one_run(self):
        body = type_plots.note_body(
            title="Energy *scan*",
            stem="energy",
            operator="Ada",
            links=[
                ("UC_Crop · a.png", "attachments/e/a.png"),
                ("UC_Spec · b.png", "attachments/e/b.png"),
            ],  # fmt: skip
            notes=["UC_Missing: not loadable"],
            kept_id="abc123",
        )
        paragraphs = body.strip().split("\n\n")
        assert paragraphs[0].startswith("**Energy \\*scan\\***")
        assert "#" not in paragraphs[0]  # the type is a person's tag, never the post's
        assert "[earlier plots](entry/abc123)" in paragraphs[1]
        assert paragraphs[2] == "Not posted:\n- UC_Missing: not loadable"
        assert paragraphs[3:] == [
            "![UC_Crop · a.png](attachments/e/a.png)",
            "![UC_Spec · b.png](attachments/e/b.png)",
        ]

    def test_only_summary_rasters_are_figures(self, tmp_path):
        pytest.importorskip("scan_analysis")
        out = tmp_path / "UC_Crop" / "core"
        out.mkdir(parents=True)
        for name in ("cam_summary_waterfall.png", "cam_summary_waterfall.json", "cam_001_processed_visual.png", "cam_averaged_image_grid.png"):  # fmt: skip
            (out / name).write_bytes(_PNG)
        assert sorted(type_plots.summary_images(tmp_path, "UC_Crop")) == [
            "UC_Crop/core/cam_averaged_image_grid.png",
            "UC_Crop/core/cam_summary_waterfall.png",
        ]


# ------------------------------------------------------------------ ladder


class TestLadder:
    def test_no_types_configured_is_404(self, scan_folder, configs):
        portal, _ = _portal(scan_folder, configs, types=False)
        assert portal.get(f"/api/run/{UID}/type-plots").status_code == 404
        assert _post(portal).status_code == 404

    def test_the_listing_offers_the_types(self, scan_folder, configs):
        portal, _ = _portal(scan_folder, configs)
        listed = portal.get(f"/api/run/{UID}/type-plots").json()
        assert [t["id"] for t in listed["types"]] == [
            "empty",
            "energy",
            "mixed",
            "plotted",
        ]
        energy = next(t for t in listed["types"] if t["id"] == "energy")
        assert energy["title"] == "Energy scan"
        assert energy["recipes"] == ["UC_Crop", "UC_Spec"]
        assert listed["jobs"] == {} and listed["sendable"] is True

    def test_an_unknown_type_is_404(self, scan_folder, configs):
        portal, _ = _portal(scan_folder, configs)
        assert _post(portal, scan_type="nope").status_code == 404

    def test_a_blank_author_is_refused(self, scan_folder, configs):
        portal, _ = _portal(scan_folder, configs)
        assert _post(portal, author="  ").status_code == 422

    def test_a_scan_still_recording_is_409(self, scan_folder, configs):
        for closing in scan_folder.glob("ScanData*"):
            closing.unlink()
        portal, analyses = _portal(scan_folder, configs)
        refused = _post(portal)
        assert refused.status_code == 409 and "recording" in refused.json()["detail"]
        assert analyses.runs == []


class TestByScan:
    """The logbook's verbs: the same job, named by the folder's day and number."""

    def test_the_types_are_listed_scan_free(self, scan_folder, configs):
        portal, _ = _portal(scan_folder, configs)
        listed = portal.get("/api/scan-types").json()["types"]
        assert [t["id"] for t in listed] == ["empty", "energy", "mixed", "plotted"]
        assert listed[1] == {"id": "energy", "title": "Energy scan", "description": ""}

    def test_no_types_configured_is_404(self, scan_folder, configs):
        portal, _ = _portal(scan_folder, configs, types=False)
        assert portal.get("/api/scan-types").status_code == 404

    def test_a_post_by_day_and_number_is_the_uid_routes_job(
        self, scan_folder, configs, logbook
    ):
        portal, analyses = _portal(scan_folder, configs, logbook)
        body = {"scan_type": "energy", "author": "Ada"}
        started = portal.post(f"/api/scan/{DAY}/2/type-plots", json=body)
        assert started.status_code == 202, started.text
        job = _wait(portal)
        assert job["state"] == "done", job
        jobs = portal.get(f"/api/scan/{DAY}/2/type-plots").json()["jobs"]
        assert jobs["energy"]["artifacts"] == job["artifacts"]
        assert len(_posts(logbook)) == 1

    def test_a_neighbours_run_of_the_same_number_neither_posts_nor_blocks(
        self, scan_folder, configs, tmp_path
    ):
        # the day before's Scan002, claimed before midnight, listed under today
        before = tmp_path / "Undulator" / "Y2026" / "07-Jul" / "26_0712" / "scans" / "Scan002"  # fmt: skip
        (before / "cam").mkdir(parents=True)
        write_closed(before)
        portal, _ = _portal(scan_folder, configs, also={"uid-before": before})
        body = {"scan_type": "energy", "author": "Ada"}
        assert portal.post(f"/api/scan/{DAY}/2/type-plots", json=body).status_code == 202  # fmt: skip
        _wait(portal)
        res = portal.get("/api/scan/2026-07-12/2/type-plots")
        assert res.status_code == 200, res.text
        jobs = res.json()["jobs"]
        assert jobs == {}  # the day before's scan resolved to its own run

    @pytest.mark.parametrize(
        ("day", "number", "status"),
        [
            (DAY, 7, 404),  # no run of that number
            ("2026-07-12", 2, 404),  # the run's folder is another day's
            ("13 July", 2, 422),
        ],
    )
    def test_a_scan_that_does_not_resolve_to_its_own_folder_is_refused(
        self, scan_folder, configs, day, number, status
    ):
        portal, analyses = _portal(scan_folder, configs)
        body = {"scan_type": "energy", "author": "Ada"}
        assert portal.post(f"/api/scan/{day}/{number}/type-plots", json=body).status_code == status  # fmt: skip
        assert portal.get(f"/api/scan/{day}/{number}/type-plots").status_code == status  # fmt: skip
        assert analyses.runs == []

    def test_the_types_name_their_experiment(self, scan_folder, configs):
        portal, _ = _portal(scan_folder, configs)
        assert portal.get("/api/scan-types").json()["experiment"] == "Undulator"

    def test_a_request_naming_another_experiment_is_refused(
        self, scan_folder, configs, logbook
    ):
        portal, analyses = _portal(scan_folder, configs, logbook)
        path = f"/api/scan/{DAY}/2/type-plots"
        body = {"scan_type": "energy", "author": "Ada", "experiment": "PulsedWire"}
        for res in (
            portal.post(path, json=body),
            portal.get(path, params={"experiment": "PulsedWire"}),
        ):
            assert res.status_code == 409, res.text
            assert res.json()["experiment"] == "Undulator"
            assert "'Undulator'" in res.json()["detail"]
            assert "'PulsedWire'" in res.json()["detail"]
        assert portal.get(path).json()["jobs"] == {}  # nothing queued
        assert analyses.runs == [] and _posts(logbook) == []

    @pytest.mark.parametrize("named", [{}, {"experiment": "Undulator"}])
    def test_its_own_experiment_or_none_is_served(
        self, scan_folder, configs, logbook, named
    ):
        portal, _ = _portal(scan_folder, configs, logbook)
        path = f"/api/scan/{DAY}/2/type-plots"
        body = {"scan_type": "energy", "author": "Ada"} | named
        assert portal.post(path, json=body).status_code == 202
        assert _wait(portal)["state"] == "done"
        assert "energy" in portal.get(path, params=named).json()["jobs"]


class TestFromTheLogbook:
    """The logbook's picker against this portal, both apps in process.

    The logbook dials the portal through its ``portal_call`` (here this
    portal's own TestClient), and the portal posts back into the logbook
    through its ``logbook_client``: the whole round of slice 3, real routes
    on both sides.
    """

    def test_another_experiments_logbook_is_offered_and_posted_nothing(
        self, scan_folder, configs, tmp_path, logbook
    ):
        if importlib.util.find_spec("geecs_logbook") is None:
            pytest.skip("the contract group is not installed: poetry install --with dev,contract")  # fmt: skip
        from geecs_logbook.app import create_app as create_logbook

        portal, analyses = _portal(scan_folder, configs, logbook)

        def call(method, path, body):
            res = portal.request(method, path, json=body)
            return res.status_code, res.json()

        other = create_logbook(
            "PulsedWire",
            base_directory=tmp_path,
            notes_db=tmp_path / "other.sqlite",
            portal_call=call,
        )
        poster = other.state.type_poster
        poster._read_types()
        assert poster.types() == {}
        post = poster.request(DAY, 2, "energy", "Ada")
        assert post.state == "failed"
        assert "'Undulator'" in post.detail and "'PulsedWire'" in post.detail
        # and the portal's own lock, were the logbook's check passed
        poster._matched = True
        poster._ask(DAY, 2, post)
        assert post.state == "failed" and "'PulsedWire'" in post.detail
        assert analyses.runs == [] and _posts(logbook) == []

    def test_choosing_a_type_in_the_logbook_posts_its_plots(
        self, scan_folder, configs, tmp_path
    ):
        if importlib.util.find_spec("geecs_logbook") is None:
            pytest.skip("the contract group is not installed: poetry install --with dev,contract")  # fmt: skip
        from geecs_logbook.app import create_app as create_logbook

        held: dict = {}

        def call(method, path, body):
            if "portal" not in held:
                return 0, {"detail": "not up yet"}
            res = held["portal"].request(method, path, json=body)
            return res.status_code, res.json()

        logbook = TestClient(
            create_logbook(
                "Undulator",
                base_directory=tmp_path,
                notes_db=tmp_path / "notes.sqlite",
                portal_call=call,
            ),
            base_url=URL,
        )
        portal, analyses = _portal(scan_folder, configs, logbook)
        held["portal"] = portal
        poster = logbook.app.state.type_poster
        poster._read_types()
        assert poster.types()["energy"] == "Energy scan"

        chosen = logbook.post(
            f"/api/day/{DAY}/scans/2/type",
            json={"scan_type": "energy", "author": "Ada"},
        )
        assert chosen.status_code == 201, chosen.text
        assert chosen.json()["post"]["state"] == "posting"
        job = _wait(portal)
        assert job["state"] == "done", job
        poster.tick()
        assert poster.posts_for(DAY)[2].state == "posted"
        (draft,) = _posts(logbook)
        listed = logbook.get(f"/api/day/{DAY}/entries").json()
        notes = [e for e in listed if e["author"] == "Ada" and not type_plots.is_posted(e)]  # fmt: skip
        assert [n["tags"] for n in notes] == [["type-energy"]]
        assert draft["author"] == "Ada"  # the plots are signed by the one who chose
        head = logbook.get(f"/day/{DAY}").text
        assert f'{draft["entry_id"]}">plots</a>' in head
        assert analyses.runs == ["UC_Crop", "UC_Spec"]


# ------------------------------------------------- against the logbook app


class TestDraft:
    def test_a_post_runs_what_is_missing_and_makes_one_note(
        self, scan_folder, configs, logbook
    ):
        portal, analyses = _portal(scan_folder, configs, logbook)
        # UC_Crop's summaries are already on disk: it is not run again.
        Analyses(analyses.analysis_folder)("UC_Crop", None).run_analysis(None)
        assert _post(portal).status_code == 202
        job = _wait(portal)
        assert job["state"] == "done" and not job["degraded"], job
        assert analyses.runs == ["UC_Spec"]
        (draft,) = _posts(logbook)
        assert job["artifacts"][0] == f"entry/{draft['entry_id']}"
        assert (draft["scan"], draft["kind"], draft["status"]) == (2, "note", "kept")  # fmt: skip
        assert draft["author"] == "Ada" and draft["edited_by"] in (
            None,
            type_plots.EDITOR,
        )
        assert draft["payload"]["analyzer"] == type_plots.MARKER
        assert draft["tags"] == []
        body = draft["body_md"]
        assert body.startswith("**Energy scan**") and "Ada" in body
        assert body.count("![") == 4  # two summaries per recipe, no per-bin figure
        assert "processed_visual" not in body
        assert body.index("UC_Crop") < body.index("UC_Spec")

    def test_a_second_post_rewrites_the_same_note(self, scan_folder, configs, logbook):
        portal, analyses = _portal(scan_folder, configs, logbook)
        _post(portal)
        first = _wait(portal)
        assert _post(portal, redo=True).status_code == 202
        second = _wait(portal)
        assert second["state"] == "done"
        assert second["artifacts"][0] == first["artifacts"][0]
        (draft,) = _posts(logbook)
        assert draft["body_md"].count("![") == 4
        assert analyses.runs == ["UC_Crop", "UC_Spec", "UC_Crop", "UC_Spec"]

    def test_a_rewrite_is_the_posters_never_the_operators(
        self, scan_folder, configs, logbook
    ):
        portal, _ = _portal(scan_folder, configs, logbook)
        _post(portal)
        _wait(portal)
        _post(portal, redo=True)
        _wait(portal)
        (note,) = _posts(logbook)
        assert note["author"] == "Ada" and note["edited_by"] == type_plots.EDITOR

    def test_the_operators_own_edit_makes_it_theirs(
        self, scan_folder, configs, logbook
    ):
        portal, _ = _portal(scan_folder, configs, logbook)
        _post(portal)
        mine_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        current = logbook.get(f"/api/entries/{mine_id}").json()
        edited = current["body_md"] + "\nFocus moved after shot 40.\n"
        logbook.patch(
            f"/api/entries/{mine_id}",
            json={
                "body_md": edited,
                "editor": "Ada",
                "expected_version": current["version"],
            },  # fmt: skip
        ).raise_for_status()
        _post(portal)
        fresh_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        assert fresh_id != mine_id
        assert logbook.get(f"/api/entries/{mine_id}").json()["body_md"] == edited
        fresh = logbook.get(f"/api/entries/{fresh_id}").json()
        assert f"[earlier plots](entry/{mine_id})" in fresh["body_md"]
        assert fresh["status"] == "kept" and fresh["kind"] == "note"

    def test_an_agents_request_posts_a_draft(self, scan_folder, configs, logbook):
        portal, _ = _portal(scan_folder, configs, logbook)
        agent = "agent, admin supervision (Ada)"
        assert _post(portal, author=agent).status_code == 202
        _wait(portal)
        (post,) = _posts(logbook)
        assert (post["author"], post["kind"], post["status"]) == (agent, "agent_draft", "draft")  # fmt: skip

    def test_an_agent_never_fills_a_persons_note_nor_a_person_an_agents_draft(
        self, scan_folder, configs, logbook
    ):
        portal, _ = _portal(scan_folder, configs, logbook)
        agent = "agent, admin supervision (Ada)"
        _post(portal)
        person_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        _post(portal, author=agent)
        agent_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        assert agent_id != person_id
        assert logbook.get(f"/api/entries/{person_id}").json()["kind"] == "note"
        _post(portal)
        again = _wait(portal)["artifacts"][0].removeprefix("entry/")
        assert again == person_id
        assert logbook.get(f"/api/entries/{agent_id}").json()["kind"] == "agent_draft"

    @pytest.mark.parametrize("again", ["agent, admin supervision (Ada)", "Ada"])
    def test_an_agents_draft_a_person_kept_is_theirs(
        self, scan_folder, configs, logbook, again
    ):
        portal, _ = _portal(scan_folder, configs, logbook)
        agent = "agent, admin supervision (Ada)"
        _post(portal, author=agent)
        draft_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        logbook.post(f"/api/entries/{draft_id}/status", json={"status": "kept"}).raise_for_status()  # fmt: skip
        before = logbook.get(f"/api/entries/{draft_id}").json()
        _post(portal, author=again)
        fresh_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        assert fresh_id != draft_id
        assert (
            logbook.get(f"/api/entries/{draft_id}").json()["version"]
            == before["version"]
        )

    def test_the_posts_text_claims_no_tag(self):
        body = type_plots.note_body(
            title="Energy #conclusion",
            stem="energy",
            operator="Ada",
            links=[("UC_Crop · a.png", "attachments/e/a.png")],
            notes=["UC_Set: waiting for locator '#plot'", "UC_X: #type-focus"],
            kept_id=None,
        )
        assert "#" not in body.replace("&#35;", "")
        assert "&#35;conclusion" in body and "&#35;plot" in body

    def test_an_earlier_agent_draft_is_left_alone(self, scan_folder, configs, logbook):
        old = logbook.post(
            "/api/entries",
            json={
                "day": DAY,
                "scan": 2,
                "author": "type-plots",
                "kind": "agent_draft",
                "status": "draft",
                "body_md": "**Energy scan** — this scan type's standard plots (`energy`).\n",
            },  # fmt: skip
        ).json()
        portal, _ = _portal(scan_folder, configs, logbook)
        _post(portal)
        fresh_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        assert fresh_id != old["entry_id"]
        again = logbook.get(f"/api/entries/{old['entry_id']}").json()
        assert again["body_md"] == old["body_md"] and again["version"] == old["version"]

    def test_a_note_a_person_edited_is_theirs(self, scan_folder, configs, logbook):
        portal, _ = _portal(scan_folder, configs, logbook)
        _post(portal)
        draft_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        current = logbook.get(f"/api/entries/{draft_id}").json()
        edited = current["body_md"] + "\nThe second panel is saturated.\n"
        logbook.patch(
            f"/api/entries/{draft_id}",
            json={
                "body_md": edited,
                "editor": "Bo",
                "expected_version": current["version"],
            },  # fmt: skip
        )
        _post(portal)
        fresh_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        assert fresh_id != draft_id
        assert logbook.get(f"/api/entries/{draft_id}").json()["body_md"] == edited
        assert len(_posts(logbook)) == 2

    def test_what_cannot_be_posted_is_listed_and_the_rest_goes(
        self, scan_folder, configs, logbook
    ):
        portal, analyses = _portal(scan_folder, configs, logbook)
        _post(portal, scan_type="mixed")
        job = _wait(portal, "mixed")
        assert job["state"] == "done" and job["degraded"], job
        assert "UC_Missing" in job["error"] and "UC_Compact" in job["error"]
        assert analyses.runs == ["UC_Crop"]  # the destructive kind is never run
        (draft,) = _posts(logbook)
        assert "Not posted:" in draft["body_md"]

    def test_nothing_to_post_writes_nothing(self, scan_folder, configs, logbook):
        portal, _ = _portal(scan_folder, configs, logbook)
        _post(portal, scan_type="empty")
        job = _wait(portal, "empty")
        assert job["state"] == "no_data" and "UC_Missing" in job["error"], job
        assert _posts(logbook) == []


class Racing(TestClient):
    """The logbook, with a person acting just before the poster's next PATCH lands."""

    before_patch = None

    def patch(self, url, **kwargs):
        act, self.before_patch = self.before_patch, None
        if (
            act is not None
            and (kwargs.get("json") or {}).get("editor") == type_plots.EDITOR
        ):
            act(url.rsplit("/", 1)[-1])
        return super().patch(url, **kwargs)


@pytest.fixture()
def racing(logbook: TestClient) -> Racing:
    return Racing(logbook.app, base_url=URL)


def _person_edits(logbook: TestClient):
    def act(entry_id: str) -> None:
        current = logbook.get(f"/api/entries/{entry_id}").json()
        logbook.patch(
            f"/api/entries/{entry_id}",
            json={
                "body_md": "Mine now.\n",
                "editor": "Bo",
                "expected_version": current["version"],
            },  # fmt: skip
        ).raise_for_status()

    return act


def _operator_edits(logbook: TestClient):
    def act(entry_id: str) -> None:
        current = logbook.get(f"/api/entries/{entry_id}").json()
        logbook.patch(
            f"/api/entries/{entry_id}",
            json={
                "body_md": current["body_md"] + "Mine too.\n",
                "editor": "Ada",
                "expected_version": current["version"],
            },  # fmt: skip
        ).raise_for_status()

    return act


class TestRace:
    """A person's save between the poster's read and its write wins: the post moves to a new note."""

    @pytest.mark.parametrize("person", [_person_edits, _operator_edits])
    def test_a_save_landing_before_the_rewrite_is_never_overwritten(
        self, scan_folder, configs, racing, person
    ):
        portal, _ = _portal(scan_folder, configs, racing)
        _post(portal)
        draft_id = _wait(portal)["artifacts"][0].removeprefix("entry/")
        racing.before_patch = person(racing)
        _post(portal)
        job = _wait(portal)
        assert job["state"] == "done", job
        fresh_id = job["artifacts"][0].removeprefix("entry/")
        assert fresh_id != draft_id
        theirs = racing.get(f"/api/entries/{draft_id}").json()
        if person is _person_edits:
            assert theirs["body_md"] == "Mine now.\n" and theirs["edited_by"] == "Bo"
        else:
            assert theirs["edited_by"] == "Ada" and "Mine too." in theirs["body_md"]
        fresh = racing.get(f"/api/entries/{fresh_id}").json()
        assert fresh["status"] == "kept" and fresh["body_md"].count("![") == 4


class TestPlotSets:
    def test_each_set_is_drawn_on_this_scan_and_frozen_beside_its_picture(
        self, scan_folder, configs, logbook
    ):
        pages = Pages()
        portal, _ = _portal(scan_folder, configs, logbook, pages=pages)
        listed = portal.get(f"/api/run/{UID}/type-plots").json()["types"]
        (plotted,) = [t for t in listed if t["id"] == "plotted"]
        assert plotted["plot_sets"][1] == {"set": "strip", "page": "images"}
        assert _post(portal, "plotted").status_code == 202
        job = _wait(portal, "plotted")
        assert job["state"] == "done" and job["degraded"], job
        assert pages.urls == [
            f"http://portal.test/plot/?day={DAY}&scan=2&set=shared%2Fcharge",
            f"http://portal.test/plot/images?day={DAY}&scan=2&set=shared%2Fstrip",
            f"http://portal.test/plot/?day={DAY}&scan=2&set=shared%2Fbroken",
        ]
        (draft,) = _posts(logbook)
        body = draft["body_md"]
        # recipe figures first, then the sets in the type's order
        assert body.count("![") == 4
        images = [line for line in body.splitlines() if line.startswith("![")]
        assert [i.split(" · ")[0] for i in images] == ["![UC_Crop", "![UC_Crop", "![charge vs jet", "![Scan002 strip"]  # fmt: skip
        # the broken set is a note; the others still go
        assert "shared/broken (plot): the set's 2-D map names no value or axes" in body
        # each picture's set frozen beside it, linked above the images, and the fit as text
        settings_line = next(
            line
            for line in body.splitlines()
            if line.startswith("Plot settings as sent:")
        )
        assert settings_line.count("](attachments/") == 2
        assert "c1 = 2.0 ± 0.1" in body and "r² = 0.9900" in body
        assert body.index("Plot settings as sent:") < body.index("![")
        frozen_link = settings_line.split("](", 2)[1].split(")")[0]
        frozen = logbook.get(f"/{frozen_link}").json()
        assert frozen["kind"] == "plot_settings" and frozen["scan"] == 2
        assert frozen["set"] == "shared/charge" and frozen["settings"]["y"] == "charge"

    def test_without_a_renderer_the_sets_are_listed_not_posted(
        self, scan_folder, configs, logbook
    ):
        portal, _ = _portal(scan_folder, configs, logbook)
        _post(portal, "plotted")
        job = _wait(portal, "plotted")
        assert job["state"] == "done" and job["degraded"], job
        (draft,) = _posts(logbook)
        assert draft["body_md"].count("![") == 2  # the recipe's figures alone
        assert (
            "shared/strip (images): the plot pages are not mounted" in draft["body_md"]
        )


class TestRender:
    def test_the_portal_dials_itself_without_its_root_path(self):
        from geecs_portal.__main__ import render_url

        assert render_url("0.0.0.0", 8200) == "http://127.0.0.1:8200"
        assert render_url("10.0.0.5", 8200) == "http://10.0.0.5:8200"

    @pytest.mark.parametrize(
        ("url", "bare"),
        [
            ("http://h:1/portal/plot/?a=1", "http://h:1/plot/?a=1"),
            ("http://h:1/portal", "http://h:1/"),
            ("http://h:1/portalx/plot/", None),
            ("http://h:1/plot/", None),
        ],
    )
    def test_the_prefix_comes_off_a_path_that_carries_it(self, url, bare):
        assert render._without_prefix(url, "/portal/") == bare
        assert render._without_prefix(url, "") is None

    def test_a_playwright_error_reads_as_the_pages_words(self):
        assert render._reason(Exception("Page.evaluate: Error: the set could not be read\ncall log")) == "the set could not be read"  # fmt: skip
        missing = render._reason(Exception("BrowserType.launch: Executable doesn't exist at /home/x/.cache/ms-playwright/c"))  # fmt: skip
        assert "playwright install chromium" in missing and "/home" not in missing

    def test_the_page_url_names_the_shared_set_and_the_scan(self):
        assert (
            render.page_url(
                "http://h:8200/",
                page="images",
                set_stem="mag",
                day="2026-07-13",
                scan=4,
            )
            == "http://h:8200/plot/images?day=2026-07-13&scan=4&set=shared%2Fmag"
        )

    def test_a_page_answer_without_a_png_is_refused(self):
        with pytest.raises(render.RenderFailed):
            render._rendered({"image": "data:image/jpeg;base64,AA==", "settings": {}})
        with pytest.raises(render.RenderFailed):
            render._rendered({"image": "data:image/png;base64,AA==", "settings": None})

    def test_the_answer_is_decoded(self):
        image = "data:image/png;base64," + base64.b64encode(_PNG).decode()
        shown = render._rendered(
            {
                "image": image,
                "caption": "c",
                "set": "shared/a",
                "settings": {"x": 1},
                "fits": [{"title": "t"}, "junk"],
            }  # fmt: skip
        )
        assert shown.png == _PNG and shown.set_name == "shared/a"
        assert shown.fits == [{"title": "t"}]

    @pytest.mark.parametrize(("method", "passes"), [("GET", True), ("HEAD", True), ("POST", False), ("PUT", False)])  # fmt: skip
    def test_only_reads_leave_the_page(self, method, passes):
        calls = []

        class Route:
            class request:
                url = "http://portal.test/plot/api/settings/x"

            def continue_(self):
                calls.append("continue")

            def abort(self):
                calls.append("abort")

        Route.request.method = method
        render._get_only(Route())
        assert calls == ["continue" if passes else "abort"]

    def test_a_fit_the_send_would_refuse_is_left_out_with_a_note(self):
        from geecs_portal.routes.type_plots import _sent_fits

        notes: list[str] = []
        sent = _sent_fits(
            [{"title": "Y fit", "terms": [["c", "1 ± 0"]], "points": 3}, {"title": ""}],
            "shared/a (plot)",
            notes,
        )
        assert [f.title for f in sent] == ["Y fit"] and sent[0].terms == (
            ("c", "1 ± 0"),
        )
        assert notes == ["shared/a (plot): a fit's numbers could not be read, left out"]
