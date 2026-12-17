"""An instance: which stream, which recipe, and what the IOC serves from it.

One YAML file per instance (the facility repo keeps them, one per analysis
folder). The recipe is the analysis-configs document a scan's analysis
runs, read whole and compiled by GEECS-Analysis; the instance adds only
what a live host needs and a recipe has no place for: the PV prefix, the
stream, the loop sample's layout and the conditions reported as flags.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from geecs_data_utils.analysis_configs import read_yaml_mapping
from pydantic import BaseModel, ConfigDict, Field, field_validator

#: Values the host computes from the raw frame itself, beside the recipe's
#: scalars: a sample element or a no-beam rule may name them.
HOST_VALUES = ("raw_max", "saturated_pixels")


class NoBeamRule(BaseModel):
    """Flag ``NoBeam`` when a value is below a level (or not finite)."""

    model_config = ConfigDict(extra="forbid")

    value: str = Field(..., description="A recipe scalar or a host value.")
    below: float


class SampleLayout(BaseModel):
    """The loop sample's values after its fixed head (``UniqueId``, ``Flags``).

    Append-only: a client reads by index, so a new element goes at the
    end and an element is never removed or reordered while a loop reads it.
    """

    model_config = ConfigDict(extra="forbid")

    elements: tuple[str, ...] = Field(..., min_length=1)

    @field_validator("elements")
    @classmethod
    def _unique(cls, elements: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(elements)) != len(elements):
            raise ValueError("sample elements repeat a name")
        return elements


class InstanceConfig(BaseModel):
    """One live analysis instance."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = Field(
        ..., description="The instance file's version: 1 until live settings change it."
    )
    prefix: str = Field(
        ..., description="The analysis's own prefix, `<experiment>:<analysis>:`."
    )
    stream: str = Field(
        ..., description="The device's raw NTNDArray PV (the driver's PVA plugin)."
    )
    recipe: Path = Field(..., description="The recipe document; relative to this file.")
    sample: SampleLayout
    saturation: float | None = Field(
        None,
        description="Raw counts at or above which a pixel is saturated; unset, never flagged.",
    )
    no_beam: NoBeamRule | None = None
    live_steps: bool = Field(
        False,
        description=(
            "Whether the recipe's steps may be changed while the analysis runs "
            "(a put to `Steps`). False: every such put is refused."
        ),
    )
    live_measure: tuple[str, ...] = Field(
        (),
        description=(
            "The measure's numbers that may be changed while the analysis runs, by "
            "the recipe's own names: each is served as `Measure:<name>`. None of "
            "them may change which values or curves the analysis serves."
        ),
    )
    live_steps_timeout_s: float = Field(
        10.0,
        gt=0,
        description=(
            "With steps or a measure's number put live, the longest one frame's "
            "analysis may take before the analysis goes back to the file's recipe."
        ),
    )
    prec: int = Field(3, ge=0, le=12, description="PREC of the scalar records.")

    @field_validator("prefix")
    @classmethod
    def _prefix(cls, prefix: str) -> str:
        if not prefix.endswith(":") or prefix.count(":") < 2:
            raise ValueError("prefix is `<experiment>:<analysis>:`, ending with ':'")
        return prefix


@dataclass(frozen=True)
class RecipeFile:
    """A recipe as read: its parsed document and the identity of its bytes."""

    path: Path
    document: dict
    sha256: str

    @property
    def identity(self) -> str:
        """``<file name>@<first 12 hex of sha256>``: what a result came from."""
        return f"{self.path.name}@{self.sha256[:12]}"


def load_config(path: Path) -> InstanceConfig:
    """Read and validate an instance file; a relative recipe path is the file's sibling."""
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    config = InstanceConfig.model_validate(data)
    if not config.recipe.is_absolute():
        config = config.model_copy(update={"recipe": path.parent / config.recipe})
    return config


def read_recipe(path: Path) -> RecipeFile:
    """Read a recipe document with the configs' one YAML reader, and hash its bytes.

    The hash is the served identity, so it must name the bytes parsed: a
    file that changes between the hash and the parse is refused.
    """
    path = Path(path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    document = read_yaml_mapping(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != before:
        raise ValueError(f"{path}: changed while being read")
    return RecipeFile(path, document, before)
