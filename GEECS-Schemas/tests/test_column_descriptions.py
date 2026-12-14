"""ColumnDescriptions: keys, statuses and the alias rule."""

import pytest
from pydantic import ValidationError

from geecs_schemas import ColumnDescriptions


def test_a_device_name_and_an_alias_are_both_keys():
    doc = ColumnDescriptions.model_validate(
        {
            "schema_version": 1,
            "columns": {
                "FW-1BL-BTL Transmission.Channel0.Pos1": {"description": "Filter 1."},
                "1BL-M1 FW 2 Trans": {"description": "Filter 2.", "status": "outdated"},
            },
        }
    )
    assert doc.columns["1BL-M1 FW 2 Trans"].status == "outdated"
    assert doc.columns["FW-1BL-BTL Transmission.Channel0.Pos1"].status == "current"


@pytest.mark.parametrize("name", ["Dev Var Alias:thing", " padded", "", "trailing "])
def test_a_suffixed_or_padded_key_is_refused(name):
    with pytest.raises(ValidationError):
        ColumnDescriptions.model_validate(
            {"schema_version": 1, "columns": {name: {"description": "x"}}}
        )


def test_an_empty_description_or_unknown_status_is_refused():
    for entry in ({"description": ""}, {"description": "x", "status": "old"}):
        with pytest.raises(ValidationError):
            ColumnDescriptions.model_validate(
                {"schema_version": 1, "columns": {"A b": entry}}
            )


def test_a_recipe_names_its_columns_by_the_one_rule():
    from geecs_schemas.analysis import sfile_scalar_column

    assert sfile_scalar_column("ebeam-aperture", "fit_r2") == "ebeam-aperture_fit_r2"
    assert sfile_scalar_column("", "x_rms", " [px]") == "x_rms [px]"
