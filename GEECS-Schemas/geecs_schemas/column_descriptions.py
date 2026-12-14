"""ColumnDescriptions — what each of an experiment's data columns means, in words.

One file per experiment, ``<experiment>/column_descriptions.yaml`` in the
configs repository: the s-file column's name → a sentence a person can read
("Energy of 1BL in the target chamber, calculated from …"), and whether the
column is still worth reading. The Data Portal shows these beside its
column pickers and lists them on one page.

A key names a column one of two ways: its device name as the s-file
writes it without Master Control's alias suffix (``"Device Variable"``,
``geecs_data_utils.data.sfile.plain_column``), or the alias alone (what
follows ``" Alias:"``), the name the lab knows many variables by. A reader
looks a column up by its device name first, then by its alias. A key never
carries the suffix itself.

The columns an analysis recipe writes are not listed here: each measure
carries its own scalars' meanings (``scalar_docs`` in GEECS-Analysis), and a
reader pairs them with the recipe's column prefix. An entry here for such a
column overrides the measure's wording for this experiment.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field, field_validator

from geecs_schemas._base import SchemaModel, Tier, VersionedSchemaModel

#: An experiment's column descriptions, at the top of its configs folder.
COLUMN_DESCRIPTIONS_FILENAME = "column_descriptions.yaml"

#: Whether a column is still worth reading.
ColumnStatus = Literal["current", "outdated", "unused"]


class ColumnDescription(SchemaModel):
    """One column's meaning."""

    description: str = Field(
        min_length=1,
        description=(
            "What the column means, for a person reading a plot: what is "
            "measured or computed, from what, and its units when the name "
            "does not carry them."
        ),
    )
    status: ColumnStatus = Field(
        "current",
        description=(
            "'current' (the default); 'outdated' when the column is still "
            "written but its value is no longer right (say why in the "
            "description); 'unused' when nothing meaningful is written to it."
        ),
    )


class ColumnDescriptions(VersionedSchemaModel):
    """An experiment's data columns, each with what it means."""

    tier: ClassVar[Tier] = "operator"

    columns: dict[str, ColumnDescription] = Field(
        default_factory=dict,
        description=(
            "The column's device name ('Device Variable', without Master "
            "Control's ' Alias:…' suffix) or its alias alone → its meaning."
        ),
    )

    @field_validator("columns")
    @classmethod
    def _bare_names(
        cls, columns: dict[str, ColumnDescription]
    ) -> dict[str, ColumnDescription]:
        """Refuse a key that carries the alias suffix or surrounding spaces."""
        for name in columns:
            if not name.strip() or name != name.strip():
                raise ValueError(
                    f"column name {name!r} is empty or has surrounding spaces"
                )
            if " Alias:" in name:
                raise ValueError(
                    f"column name {name!r}: name the device variable or the "
                    "alias, not both"
                )
        return columns
