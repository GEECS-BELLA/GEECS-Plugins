"""What each column means: the configs repo's descriptions and the recipes, on the plot pages."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from geecs_analysis.recipe import blank_recipe
from geecs_schemas import COLUMN_DESCRIPTIONS_FILENAME

from geecs_portal.plotter import meanings as meanings_module
from geecs_portal.plotter.app import create_app
from geecs_portal.plotter.meanings import ColumnMeanings

from .conftest import ALIASED, EXPERIMENT

#: The blank camera recipe's default measure writes this scalar (``beam``).
SCALAR = "x_rms"


@pytest.fixture(autouse=True)
def _no_recheck_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(meanings_module, "RECHECK_S", 0.0)


def write_descriptions(configs_root: Path, columns: dict) -> Path:
    folder = configs_root / "scanner_configs" / "experiments" / EXPERIMENT
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / COLUMN_DESCRIPTIONS_FILENAME
    path.write_text(yaml.safe_dump({"schema_version": 1, "columns": columns}))
    return path


def write_analyzer(configs_root: Path, stem: str, document: dict) -> None:
    folder = configs_root / "scan_analysis_configs" / "analyzers" / "TST"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.yaml").write_text(yaml.safe_dump(document))


@pytest.fixture
def described(configs_root: Path) -> Path:
    """A file, a camera recipe and a scalar job."""
    write_descriptions(
        configs_root,
        {
            "U_ICT charge": {"description": "Charge on the ICT, pC."},
            "Gas (psi)": {"description": "Jet backing pressure.", "status": "outdated"},
            "cam_" + SCALAR: {"description": "Overridden here."},
        },
    )
    write_analyzer(
        configs_root, "cam", blank_recipe("camera", name="cam", device="UC_Cam")
    )
    write_analyzer(
        configs_root, "other", blank_recipe("camera", name="other", device="UC_Cam")
    )
    write_analyzer(
        configs_root,
        "flags",
        {
            "kind": "scalar_columns",
            "output_name": "flags",
            "columns": [
                {"name": "Charge x2", "expr": "2*q", "inputs": {"q": "U_ICT charge"}},
                {
                    "name": "Jet",
                    "inputs": {"p": "U_Jet Position"},
                    "cases": [{"when": "p > 1.5", "label": "far"}],
                    "otherwise": "near",
                },
                {
                    "name": "Noted",
                    "expr": "q",
                    "inputs": {"q": "U_ICT charge"},
                    "description": "Said in the job.",
                },
            ],
        },
    )
    return configs_root


def test_a_column_is_found_by_device_name_then_alias(described: Path) -> None:
    meanings = ColumnMeanings(described, EXPERIMENT)
    assert meanings.lookup("U_ICT charge").text == "Charge on the ICT, pC."
    by_alias = meanings.lookup(ALIASED)
    assert (by_alias.text, by_alias.status) == ("Jet backing pressure.", "outdated")
    assert meanings.lookup("U_Nothing") is None


def test_the_device_name_wins_over_the_alias(described: Path) -> None:
    write_descriptions(
        described,
        {
            "U_Gas Pressure": {"description": "By name."},
            "Gas (psi)": {"description": "By alias."},
        },
    )
    assert ColumnMeanings(described, EXPERIMENT).lookup(ALIASED).text == "By name."


def test_a_recipe_column_takes_its_measure_s_words_unless_the_file_has_it(
    described: Path,
) -> None:
    meanings = ColumnMeanings(described, EXPERIMENT)
    from_recipe = meanings.lookup("other_" + SCALAR)
    assert from_recipe.source == "recipe TST/other" and from_recipe.text
    assert meanings.lookup("cam_" + SCALAR).text == "Overridden here."


def test_a_scalar_job_column_says_its_description_formula_or_labels(
    described: Path,
) -> None:
    meanings = ColumnMeanings(described, EXPERIMENT)
    assert meanings.lookup("Noted").text == "Said in the job."
    assert "2*q" in meanings.lookup("Charge x2").text
    assert meanings.lookup("Jet").text == "A condition over other columns: far / near."


def test_an_edit_is_read_again(described: Path) -> None:
    meanings = ColumnMeanings(described, EXPERIMENT)
    assert meanings.lookup("U_ICT charge").text == "Charge on the ICT, pC."
    write_descriptions(described, {"U_ICT charge": {"description": "Edited, longer."}})
    assert meanings.lookup("U_ICT charge").text == "Edited, longer."


def test_a_broken_file_or_recipe_describes_nothing_and_raises_nothing(
    configs_root: Path,
) -> None:
    folder = configs_root / "scanner_configs" / "experiments" / EXPERIMENT
    folder.mkdir(parents=True)
    (folder / COLUMN_DESCRIPTIONS_FILENAME).write_text("columns: [not, a, mapping]\n")
    write_analyzer(configs_root, "bad", {"schema_version": 3, "nonsense": True})
    meanings = ColumnMeanings(configs_root, EXPERIMENT)
    assert meanings.lookup("U_ICT charge") is None


def test_no_configs_root_describes_nothing() -> None:
    meanings = ColumnMeanings(None, EXPERIMENT)
    assert meanings.lookup("U_ICT charge") is None
    assert meanings.rows(None) == []


def test_the_plot_page_shows_the_picked_column_s_meaning(
    client: TestClient, described: Path
) -> None:
    page = client.get("/?day=2026-10-02&scan=1&set=default").text
    assert 'title="Charge on the ICT, pC."' in page
    assert 'title="Jet backing pressure. (outdated)" class="col-outdated"' in page
    assert "What every column means" in page


def test_the_columns_page_lists_every_column_of_the_scan(
    client: TestClient, described: Path
) -> None:
    page = client.get("/columns?day=2026-10-02&scan=1&set=default")
    assert page.status_code == 200
    text = page.text
    assert "Charge on the ICT, pC." in text
    assert "Gas (psi)" in text  # the alias column
    assert "no description yet" in text  # the scan variable has none
    assert "column descriptions" in text


def test_the_columns_page_without_a_scan_lists_the_file(
    client: TestClient, described: Path
) -> None:
    text = client.get("/columns").text
    assert "Jet backing pressure." in text and "Overridden here." in text


def test_the_columns_page_names_a_missing_scan(client: TestClient) -> None:
    page = client.get("/columns?day=2026-10-02&scan=9")
    assert page.status_code == 200 and "no Scan009" in page.text


def test_the_pages_work_without_a_configs_root(share: Path, settings_dir: Path) -> None:
    bare = TestClient(
        create_app(EXPERIMENT, base_directory=share, settings_dir=settings_dir)
    )
    assert bare.get("/?day=2026-10-02&scan=1&set=default").status_code == 200
    assert "without a configs root" in bare.get("/columns").text


def test_without_an_experiment_the_recipes_still_describe(described: Path) -> None:
    meanings = ColumnMeanings(described, "")
    assert meanings.lookup("other_" + SCALAR) is not None
    assert meanings.lookup("U_ICT charge") is None
    assert "only the analysis recipes" in meanings.unread


def test_an_unreadable_tree_keeps_what_was_read(
    described: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings = ColumnMeanings(described, EXPERIMENT)
    assert meanings.lookup("Noted") is not None
    write_analyzer(described, "newer", {"kind": "scalar_columns", "columns": []})

    def broken(self):
        raise OSError("share gone")

    monkeypatch.setattr(ColumnMeanings, "_read_recipes", broken)
    assert meanings.lookup("Noted").text == "Said in the job."
