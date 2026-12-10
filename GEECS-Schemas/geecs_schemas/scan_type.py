"""ScanType — what kind of scan this was, and the plots that kind posts to its logbook entry.

``<experiment>/scan_types/<name>.yaml`` in the configs repository. An
operator names a scan's type; the Data Portal then runs the type's
recipes on that scan (those whose outputs are not there yet) and posts
their summary figures into one agent draft on the scan's logbook card.

The file's stem is the type's identity: the logbook tag that names it is
``#type-<stem>`` (:func:`scan_type_tag`), derived and never stored, so the
tag and the file cannot disagree. The stem therefore keeps to the
logbook's tag alphabet and length (:data:`SCAN_TYPE_STEM`).
"""

from __future__ import annotations

import re
from typing import ClassVar, Literal, Optional

from pydantic import Field, field_validator

from geecs_schemas._base import Tier, VersionedSchemaModel

#: The types' folder in the experiment's configs folder.
SCAN_TYPES_FOLDER = "scan_types"

#: The tag prefix a type's logbook tag carries.
SCAN_TYPE_TAG_PREFIX = "type-"

#: A type's file stem: lower-case letters, digits, ``-`` and ``_``, starting
#: with a letter and ending with a letter or digit, at most 27 characters,
#: so ``type-<stem>`` is a logbook tag (a letter, then at most 31 more).
SCAN_TYPE_STEM = re.compile(r"^[a-z](?:[a-z0-9_-]{0,25}[a-z0-9])?$")


def scan_type_tag(stem: str) -> str:
    """The logbook tag (without ``#``) that names the type kept in ``<stem>.yaml``.

    Raises
    ------
    ValueError
        When *stem* is not a type's stem (:data:`SCAN_TYPE_STEM`).
    """
    if not SCAN_TYPE_STEM.match(stem):
        raise ValueError(
            f"{stem!r} is not a scan type's name: lower-case letters, digits, "
            "'-' and '_', starting with a letter, at most 27 characters"
        )
    return SCAN_TYPE_TAG_PREFIX + stem


class ScanType(VersionedSchemaModel):
    """A kind of scan, and the analysis figures it posts to the scan's logbook entry."""

    tier: ClassVar[Tier] = "operator"

    schema_version: Literal[1] = Field(1, description="Format version. Leave at 1.")
    label: str = Field(
        "",
        max_length=80,
        description="What operators pick, e.g. 'Energy scan'; empty: the file's name.",
    )
    description: Optional[str] = Field(
        None, max_length=2000, description="When a scan is of this type."
    )
    recipes: list[str] = Field(
        [],
        description=(
            "The analyses whose summary figures are posted, by their id in the "
            "analyzers tree, in the order the figures appear."
        ),
    )

    @field_validator("recipes")
    @classmethod
    def _each_recipe_once(cls, recipes: list[str]) -> list[str]:
        if any(not r.strip() for r in recipes):
            raise ValueError("a recipe id is empty")
        if len(set(recipes)) != len(recipes):
            raise ValueError("a recipe is named twice")
        return recipes

    def title(self, stem: str) -> str:
        """What a page shows for the type kept in ``<stem>.yaml``: its label, else the stem."""
        return self.label.strip() or stem


__all__ = [
    "SCAN_TYPES_FOLDER",
    "SCAN_TYPE_STEM",
    "SCAN_TYPE_TAG_PREFIX",
    "ScanType",
    "scan_type_tag",
]
