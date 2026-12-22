"""ScanType — what kind of scan this was, and the plots that kind posts to its logbook entry.

``<experiment>/scan_types/<name>.yaml`` in the configs repository. An
operator names a scan's type; the Data Portal then runs the type's
recipes on that scan (those whose outputs are not there yet), draws the
type's plot sets (the Plot and Images pages' shared settings sets) on it,
and posts every figure into one agent draft on the scan's logbook card.

The file's stem is the type's identity: the logbook tag that names it is
``#type-<stem>`` (:func:`scan_type_tag`), derived and never stored, so the
tag and the file cannot disagree. The stem therefore keeps to the
logbook's tag alphabet and length (:data:`SCAN_TYPE_STEM`).
"""

from __future__ import annotations

import re
from typing import ClassVar, Literal, Optional

from pydantic import Field, field_validator

from geecs_schemas._base import SchemaModel, Tier, VersionedSchemaModel
from geecs_schemas.plot_settings import PLOT_SETTINGS_STEM

#: The types' folder in the experiment's configs folder.
SCAN_TYPES_FOLDER = "scan_types"

#: The tag prefix a type's logbook tag carries.
SCAN_TYPE_TAG_PREFIX = "type-"

#: A type's file stem: lower-case letters, digits, ``-`` and ``_``, starting
#: with a letter and ending with a letter or digit, at most 27 characters,
#: so ``type-<stem>`` is a logbook tag (a letter, then at most 31 more).
SCAN_TYPE_STEM = re.compile(r"^[a-z](?:[a-z0-9_-]{0,25}[a-z0-9])?$")


#: The ``analyzer`` of the payload on the Data Portal's post of a type's
#: plots into the logbook: how the portal and the logbook find that post
#: again, whoever signed it.
POSTED_PLOTS_ANALYZER = "scan_type_plots"

#: The editor name the portal fills and rewrites that post under, never a
#: person's: a post whose ``edited_by`` is none or this one is the portal's
#: to rewrite, and the logbook does not show it as an edit. Also the author
#: of the agent drafts the portal posted before 2026-12-21.
POSTED_PLOTS_EDITOR = "type-plots"


def posts_as_agent(author: str) -> bool:
    """Whether a post signed *author* must go in as an agent's draft.

    The rule is GEECS-MCP's identity prefix: an agent's name starts with
    ``agent`` (``agent, admin supervision (<operator>)``), so a person whose
    name starts so is taken for one. An agent's entries are born drafts for
    a person to keep, so its type plots are too.
    """
    return author.strip().lower().startswith("agent")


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


class PlotSetRef(SchemaModel):
    """A shared settings set of the Data Portal's Plot pages, drawn on the scan."""

    set: str = Field(
        description=(
            "The shared set's file stem in plot_settings/ (the portal shows it "
            "as 'shared/<stem>'); drawn with its own settings, on this scan."
        ),
    )
    page: Literal["plot", "images"] = Field(
        "plot",
        description=(
            "Which page draws it: 'plot' (the XY plot or the 2-D map, as the "
            "set's own view says) or 'images' (the image strip's grid)."
        ),
    )

    @field_validator("set")
    @classmethod
    def _a_shared_stem(cls, value: str) -> str:
        if not PLOT_SETTINGS_STEM.fullmatch(value):
            raise ValueError(
                f"{value!r} is not a shared set's file stem: lower-case letters, "
                "digits, '.', '_' and '-', starting with a letter or digit"
            )
        return value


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

    plot_sets: list[PlotSetRef] = Field(
        [],
        description=(
            "Plot and Images page pictures, each a shared settings set drawn on "
            "the scan as the page draws it; posted after the recipes' figures."
        ),
    )

    @field_validator("plot_sets")
    @classmethod
    def _each_plot_once(cls, plot_sets: list[PlotSetRef]) -> list[PlotSetRef]:
        pairs = [(p.set, p.page) for p in plot_sets]
        if len(set(pairs)) != len(pairs):
            raise ValueError("a plot set is named twice on the same page")
        return plot_sets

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
    "POSTED_PLOTS_ANALYZER",
    "POSTED_PLOTS_EDITOR",
    "SCAN_TYPES_FOLDER",
    "SCAN_TYPE_STEM",
    "SCAN_TYPE_TAG_PREFIX",
    "PlotSetRef",
    "ScanType",
    "posts_as_agent",
    "scan_type_tag",
]
