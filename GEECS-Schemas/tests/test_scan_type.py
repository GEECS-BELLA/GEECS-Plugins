"""ScanType: where it is kept, what it refuses, and the tag its stem gives."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from geecs_schemas import KIND_STORAGE, SCHEMA_REGISTRY, ScanType, scan_type_tag
from geecs_schemas.references import references


def test_the_kind_is_an_operator_file_in_the_experiment_folder() -> None:
    assert SCHEMA_REGISTRY["scan_type"] is ScanType
    assert ScanType.tier == "operator"
    assert (
        KIND_STORAGE["scan_type"].path_pattern()
        == "scanner_configs/experiments/<experiment>/scan_types/<name>.yaml"
    )


def test_the_empty_document_is_valid() -> None:
    """A type with no recipes is a label alone: a blank to fill in."""
    assert ScanType.model_validate({}).recipes == []


def test_a_round_trip_keeps_the_order() -> None:
    raw = {"label": "Energy scan", "recipes": ["py-magspec", "HTU/ict-charge"]}
    loaded = ScanType.model_validate(raw)
    assert ScanType.model_validate(loaded.model_dump()) == loaded
    assert loaded.recipes == ["py-magspec", "HTU/ict-charge"]


@pytest.mark.parametrize(
    "raw",
    [
        {"recipes": ["a", "a"]},
        {"recipes": [" "]},
        {"label": "x" * 81},
        {"plots": ["a"]},  # an unknown field is refused, as everywhere here
        {"plot_sets": [{"set": "shared/charge"}]},  # a stem, never the page's name
        {"plot_sets": [{"set": "Charge Vs Param"}]},
        {"plot_sets": [{"set": "charge", "page": "map"}]},
        {"plot_sets": [{"set": "charge"}, {"set": "charge", "page": "plot"}]},
    ],
)
def test_refusals(raw: dict) -> None:
    with pytest.raises(ValidationError):
        ScanType.model_validate(raw)


def test_the_title_is_the_label_else_the_stem() -> None:
    assert ScanType(label="Energy scan").title("energy") == "Energy scan"
    assert ScanType().title("energy") == "energy"


def test_the_tag_is_derived_from_the_stem() -> None:
    assert scan_type_tag("energy-scan") == "type-energy-scan"
    # the longest stem whose tag the logbook still reads as one (32 characters)
    assert len(scan_type_tag("a" * 27)) == 32


@pytest.mark.parametrize(
    "stem", ["", "Energy", "1energy", "energy-", "a" * 28, "en ergy", "en.ergy"]
)
def test_a_stem_the_tag_cannot_carry_is_refused(stem: str) -> None:
    with pytest.raises(ValueError):
        scan_type_tag(stem)


def test_a_type_names_its_recipes() -> None:
    """The configurator's delete check sees a recipe a type posts."""
    doc = ScanType(recipes=["py-magspec", "ict-charge"])
    assert references(doc) == [
        ("analysis_recipe", "py-magspec"),
        ("analysis_recipe", "ict-charge"),
    ]


def test_plot_sets_keep_their_order_and_default_to_the_plot_page() -> None:
    loaded = ScanType.model_validate(
        {
            "plot_sets": [
                {"set": "charge-vs-param"},
                {"set": "magspec", "page": "images"},
            ]
        }
    )
    assert [(p.set, p.page) for p in loaded.plot_sets] == [
        ("charge-vs-param", "plot"),
        ("magspec", "images"),
    ]
    # one set on both pages is two pictures
    ScanType.model_validate(
        {"plot_sets": [{"set": "m"}, {"set": "m", "page": "images"}]}
    )


def test_a_type_names_its_plot_sets() -> None:
    """A shared set a type draws is not deleted under it."""
    doc = ScanType(
        recipes=["py-magspec"],
        plot_sets=[{"set": "charge"}, {"set": "charge", "page": "images"}],
    )
    assert references(doc) == [
        ("analysis_recipe", "py-magspec"),
        ("plot_settings", "charge"),
    ]


class TestPostedPlots:
    def test_an_agent_posts_a_draft_and_a_person_does_not(self):
        from geecs_schemas.scan_type import posts_as_agent

        assert posts_as_agent("agent, admin supervision (Ada)")
        assert posts_as_agent("  Agent X")
        assert not posts_as_agent("Ada")
        assert not posts_as_agent("geecs-scanner 0.9.0")
