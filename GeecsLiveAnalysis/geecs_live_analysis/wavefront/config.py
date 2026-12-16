"""A live wavefront instance: which stream, which sensor, where WaveKit is."""

from __future__ import annotations

import base64
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

import yaml
from geecs_data_utils.io.himg import parse_himg_header
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Grid(BaseModel):
    """The sensor's microlenses: the standard grid, and how LIFT divides it."""

    model_config = ConfigDict(extra="forbid")

    columns: int = Field(..., gt=0)
    rows: int = Field(..., gt=0)
    pitch_mm: float = Field(..., gt=0, description="From one microlens to the next.")
    lift_factor: int = Field(
        1, ge=1, description="LIFT's points per microlens, each way; 1: no LIFT."
    )

    @property
    def width_mm(self) -> float:
        """Across the columns."""
        return self.columns * self.pitch_mm

    @property
    def height_mm(self) -> float:
        """Down the rows."""
        return self.rows * self.pitch_mm


class WaveKitPaths(BaseModel):
    """The SDK's tree, and how its Windows Python is started."""

    model_config = ConfigDict(extra="forbid")

    root: Path = Field(
        ..., description="The folder of the SDK, its Python and configs."
    )
    sdk: str = "wavekit_43"
    python: str = "python-3.8.10-embed-amd64/python.exe"
    configs: str = "configs"
    launcher: tuple[str, ...] = ("wine",)
    threads: int = Field(2, ge=1, description="MKL threads of each WaveKit process.")
    timeout_s: float = Field(60.0, gt=0, description="The longest one frame may take.")


class WavefrontConfig(BaseModel):
    """One instance file."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    prefix: str = Field(..., description="`<experiment>:<analysis>:`.")
    stream: str = Field(..., description="The sensor's raw NTNDArray PV.")
    header_from: Path = Field(
        ...,
        description=(
            "The sensor's IOC's HDF5 layout, whose `himg` group holds the sensor's "
            "header: the one its saved files carry. Relative to this file."
        ),
    )
    sensor_config: str = Field(
        ..., description="Its WaveKit configuration's file name."
    )
    wavelength_nm: float = Field(800.0, gt=0)
    start_subpupil: tuple[int, int] = (87, 64)
    grid: Grid
    wavekit: WaveKitPaths
    state_dir: Path = Field(
        Path("/state"),
        description="Where the settings, background and reference are kept.",
    )
    full_scale: int = Field(255, gt=0, description="A saturated pixel's counts.")
    bright_percent: float = Field(
        2.0, gt=0, description="Pixels at full scale from which a frame is too bright."
    )
    dark_counts: int = Field(
        20, ge=0, description="A frame whose brightest pixel is below this is dark."
    )

    @field_validator("prefix")
    @classmethod
    def _prefix(cls, prefix: str) -> str:
        if not prefix.endswith(":") or prefix.count(":") < 2:
            raise ValueError("prefix is `<experiment>:<analysis>:`, ending with ':'")
        return prefix


def load_wavefront_config(path: Path) -> WavefrontConfig:
    """Read and validate an instance file; ``header_from`` is resolved beside it."""
    path = Path(path)
    config = WavefrontConfig.model_validate(yaml.safe_load(path.read_text()))
    return config.model_copy(
        update={"header_from": (path.parent / config.header_from).resolve()}
    )


def sensor_header(layout: Path) -> bytes:
    """The ``.himg`` header in a HASO IOC's HDF5 layout, checked whole."""
    group = ET.parse(layout).getroot().find(".//group[@name='himg']")
    values = {} if group is None else {a.get("name"): a.get("value") for a in group}
    text = values.get("header_base64")
    if not text:
        raise ValueError(f"{layout}: no himg group with a header_base64")
    header = base64.b64decode(text, validate=True)
    if parse_himg_header(header).header_length != len(header):
        raise ValueError(f"{layout}: the header is cut short")
    return header
