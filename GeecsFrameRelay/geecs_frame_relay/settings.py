"""The relay's settings file: the host's link and the per-camera delivery profile.

A plain YAML file the relay reads at start (a configurator kind comes
later, #1592 piece 2). Rules 4-7 of #1592 are enforced here where a value
alone can break them: a display cap above the acquisition rate, a form that
is not one of the contract's, a critical camera that allows a binned form.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from geecs_frame_relay.contract import BIN_MODES, FORMS, MAX_RATE_HZ

#: The stream cap per camera when the settings name none (rule 4).
DEFAULT_STREAM_CAP = 3
#: The display-rate cap when the settings name none (rule 5).
DEFAULT_DISPLAY_HZ = 2.0


class Camera(BaseModel):
    """One camera's delivery profile and the facts rule 7 needs about it."""

    model_config = ConfigDict(extra="forbid")

    pv: str = Field(description="The camera's raw NTNDArray, its PVA:OUTPUT.")
    pva_server: str = Field(
        description="The camera IOC's PVA server on this host, host:port."
    )
    width: int = Field(gt=0, description="The largest frame width, pixels.")
    height: int = Field(gt=0, description="The largest frame height, pixels.")
    bytes_per_pixel: int = Field(default=2, ge=1, le=2)
    full_scale: int = Field(gt=0, le=65535)
    acquisition_hz: float = Field(
        gt=0, description="The worst-case acquisition rate (a scan's)."
    )
    max_display_hz: float | None = Field(
        default=None,
        gt=0,
        description="Default: 2 Hz, or the acquisition rate when slower (rule 5).",
    )
    stream_cap: int = Field(default=DEFAULT_STREAM_CAP, ge=1)
    forms: list[str] = Field(default_factory=lambda: ["overview"])
    min_bin: int = Field(default=2, ge=1)
    bin_mode: str = "peak"
    critical: bool = Field(
        default=False, description="A critical diagnostic is never binned."
    )
    compression_ratio: float = Field(
        default=1.0,
        gt=0,
        le=1.0,
        description="Encoded / raw bytes, 1.0 until measured (rule 7).",
    )
    mjpeg_mbps: float = Field(
        default=0.0, ge=0, description="The camera's MJPEG streams, Mbit/s."
    )

    @model_validator(mode="after")
    def _rules(self) -> Camera:
        if self.max_display_hz is None:
            self.max_display_hz = min(DEFAULT_DISPLAY_HZ, self.acquisition_hz)
        if self.max_display_hz > MAX_RATE_HZ:
            raise ValueError(
                f"max_display_hz {self.max_display_hz} is above the "
                f"{MAX_RATE_HZ:g} Hz ceiling for any viewer (rule 5)"
            )
        if self.max_display_hz > self.acquisition_hz:
            raise ValueError(
                f"max_display_hz {self.max_display_hz} is above acquisition_hz "
                f"{self.acquisition_hz} (rule 5)"
            )
        bad = [f for f in self.forms if f not in FORMS]
        if bad or not self.forms:
            raise ValueError(f"forms must be some of {FORMS}, got {self.forms}")
        if self.bin_mode not in BIN_MODES:
            raise ValueError(f"bin_mode must be one of {BIN_MODES}")
        if self.critical and "overview" in self.forms:
            raise ValueError("a critical camera is never binned: no overview")
        return self

    @property
    def raw_bits(self) -> int:
        """One full raw frame, bits."""
        return self.width * self.height * self.bytes_per_pixel * 8

    def largest_form_bits(self) -> int:
        """The largest frame one stream can receive, bits on the wire (uint16)."""
        if "full" in self.forms or "region" in self.forms:
            return self.width * self.height * 16
        w = -(-self.width // self.min_bin)
        h = -(-self.height // self.min_bin)
        return w * h * 16


class Relay(BaseModel):
    """The host-level settings."""

    model_config = ConfigDict(extra="forbid")

    bind: str = "0.0.0.0"
    port: int = Field(default=8890, gt=0, lt=65536)
    origins: list[str] = Field(
        default_factory=list,
        description="Browser origins allowed besides the relay's own page.",
    )
    lab_nic: str = Field(description="The host's lab-network interface.")
    link_mbps: float = Field(
        gt=0, description="The lab link's negotiated speed, recorded (ethtool)."
    )
    margin: float = Field(default=0.2, ge=0, lt=1)
    host_stream_cap: int | None = Field(default=None, ge=1)
    release_after_s: float = Field(default=5.0, gt=0)
    encoder_slots: int = Field(default=2, ge=1)
    max_transfers: int = Field(
        default=8, ge=1, description="Frame bodies being written at once, host-wide."
    )
    write_deadline_s: float = Field(
        default=2.0, gt=0, description="A body not written by then is aborted."
    )


class Settings(BaseModel):
    """The whole file."""

    model_config = ConfigDict(extra="forbid")

    relay: Relay
    cameras: dict[str, Camera]

    @model_validator(mode="after")
    def _one_pv_each(self) -> Settings:
        pvs = [c.pv for c in self.cameras.values()]
        if len(set(pvs)) != len(pvs):
            raise ValueError("two cameras name one PV")
        return self


def load(path: Path) -> Settings:
    """Read and validate a settings file."""
    return Settings.model_validate(yaml.safe_load(path.read_text()))
