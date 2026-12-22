"""The relay's settings file: the host's link, its scan writers, each served camera.

A plain YAML file the relay reads at start (a configurator kind comes
later, #1592 piece 2). Rules 2 and 4-7 of #1592 are enforced here where a
value alone can break them: a source that is not a local raw
``PVA:OUTPUT``, a display cap above the acquisition rate, a form that is
not one of the contract's, a critical camera that allows a binned form, a
served camera with no scan writer.

The scan facts (the PV, its server, the largest scan geometry, the storage
bytes per pixel, the acquisition rate, the MJPEG load) are the writer's, and
only the writer's: a served camera names its writer and reads them from it.

A writer with ``saved: false`` is a source nothing saves (a wavefront
sensor's spot field): it is served like a camera, rule 7 reserves no scan
traffic for it, and it never holds the relay.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from geecs_frame_relay.contract import BIN_MODES, FORMS, MAX_RATE_HZ

#: An origin as a browser sends it in ``Origin``.
_ORIGIN = re.compile(
    r"^https?://[a-z0-9._-]+(:[0-9]{1,5})?$|^https?://\[[0-9a-f:.]+\](:[0-9]{1,5})?$"
)

#: The stream cap per camera when the settings name none (rule 4).
DEFAULT_STREAM_CAP = 3
#: The display-rate cap when the settings name none (rule 5).
DEFAULT_DISPLAY_HZ = 2.0
#: A camera's raw NTNDArray ends so; a chain plugin's output does not (rule 2).
RAW_SUFFIX = ":PVA:OUTPUT"


def server_host(server: str) -> str:
    """The host of a ``host:port`` PVA server address (IPv6 in brackets)."""
    host, sep, port = server.rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"pva_server {server!r} is not host:port")
    return host.strip("[]")


def is_loopback(host: str) -> bool:
    """Whether ``host`` is ``localhost`` or a loopback address literal."""
    if host == "localhost":
        return True
    return ipaddress.ip_address(host).is_loopback


def is_this_hosts(host: str) -> bool:
    """Whether ``host`` is an address of this machine (it can be bound here)."""
    if is_loopback(host):
        return True
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM) as s:
        try:
            s.bind((host, 0))
        except OSError:
            return False
    return True


class Writer(BaseModel):
    """One source on the host: a camera a scan saves, served or not (rule 7).

    With ``saved: false`` it is a source nothing saves: its frames reach
    viewers only, so rule 7 reserves no scan traffic for it and the guard
    never holds the relay for it. Its geometry still bounds what its camera
    serves, and its ``acquisition_hz`` still caps its display rate (rule 5).
    """

    model_config = ConfigDict(extra="forbid")

    pv: str = Field(description="The camera's raw NTNDArray, its PVA:OUTPUT.")
    pva_server: str = Field(
        description="The camera IOC's PVA server on this host, host:port."
    )
    max_width: int = Field(gt=0, description="The largest scan frame width, pixels.")
    max_height: int = Field(gt=0, description="The largest scan frame height, pixels.")
    bytes_per_pixel: Literal[1, 2, 4] = Field(
        default=2, description="Storage bytes per element (uint8, uint16, 32-bit)."
    )
    channels: Literal[1, 3] = Field(
        default=1, description="Colour channels: 1 (mono) or 3 (RGB)."
    )
    acquisition_hz: float = Field(
        gt=0, description="The worst-case acquisition rate (a scan's)."
    )
    saved: bool = Field(
        default=True,
        description="Whether a scan saves its frames. False: a source nothing "
        "saves; no scan reservation, never a hold (its rate is then only "
        "rule 5's cap on its display).",
    )
    mjpeg_mbps_per_client: float = Field(
        default=0.0, ge=0, description="One MJPEG client's load, Mbit/s (measured)."
    )
    mjpeg_clients: int = Field(
        default=0,
        ge=0,
        description="The MJPEG clients allowed for: an allowance, not a cap "
        "(the IOC does not enforce it).",
    )

    @model_validator(mode="after")
    def _rule_2(self) -> Writer:
        if not self.pv.endswith(RAW_SUFFIX):
            raise ValueError(
                f"pv {self.pv!r} is not a camera's raw {RAW_SUFFIX.lstrip(':')} "
                "(rule 2)"
            )
        host = server_host(self.pva_server)
        try:
            address = None if host == "localhost" else ipaddress.ip_address(host)
        except ValueError:
            raise ValueError(
                f"pva_server {self.pva_server!r}: the host must be loopback or an "
                "address of this host, as a literal (rule 2)"
            ) from None
        if address is not None and (
            address.is_multicast or address.is_unspecified or address.is_reserved
        ):
            raise ValueError(
                f"pva_server {self.pva_server!r} is not one host's address (rule 2)"
            )
        return self

    @property
    def max_bytes(self) -> int:
        """The largest scan frame, bytes: the reservation's ``uncompressedSize``."""
        return self.max_width * self.max_height * self.channels * self.bytes_per_pixel

    def within(self, sizes: list[int], nbytes: int) -> bool:
        """Whether a frame of ``sizes`` and ``nbytes`` is inside the reservation.

        A 2-dimension frame is width, height. A 3-dimension frame is colour:
        its colour dimension (first, middle or last: areaDetector's RGB1, RGB2,
        RGB3) must equal ``channels``, the other two being width and height.
        """
        if nbytes > self.max_bytes:
            return False
        if len(sizes) == 2:
            shapes = [(sizes[0], sizes[1])]
        elif len(sizes) == 3:
            a, b, c = sizes
            shapes = [
                wh
                for colour, wh in ((a, (b, c)), (b, (a, c)), (c, (a, b)))
                if colour == self.channels
            ]
        else:
            return False
        return any(w <= self.max_width and h <= self.max_height for w, h in shapes)

    @property
    def frame_bits(self) -> int:
        """The largest scan frame, bits."""
        return self.max_bytes * 8

    @property
    def mjpeg_mbps(self) -> float:
        """The camera's MJPEG allowance: per client × clients, Mbit/s."""
        return self.mjpeg_mbps_per_client * self.mjpeg_clients


class Camera(BaseModel):
    """One served camera's delivery profile; its scan facts are its writer's."""

    model_config = ConfigDict(extra="forbid")

    writer: str | None = Field(
        default=None,
        description="The writer's name; default: the one matching `pv`, else "
        "the writer of the camera's own name.",
    )
    pv: str | None = Field(
        default=None, description="Names the writer by its PV instead of its name."
    )
    full_scale: int = Field(gt=0, le=65535)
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

    _source: Writer | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _rules(self) -> Camera:
        if self.max_display_hz is not None and self.max_display_hz > MAX_RATE_HZ:
            raise ValueError(
                f"max_display_hz {self.max_display_hz} is above the "
                f"{MAX_RATE_HZ:g} Hz ceiling for any viewer (rule 5)"
            )
        bad = [f for f in self.forms if f not in FORMS]
        if bad or not self.forms:
            raise ValueError(f"forms must be some of {FORMS}, got {self.forms}")
        if self.bin_mode not in BIN_MODES:
            raise ValueError(f"bin_mode must be one of {BIN_MODES}")
        if self.critical and "overview" in self.forms:
            raise ValueError("a critical camera is never binned: no overview")
        return self

    def bind(self, name: str, writer: Writer) -> None:
        """Take the scan facts from ``writer``; rule 5 against its rate."""
        if writer.channels != 1 or writer.bytes_per_pixel > 2:
            raise ValueError(
                f"writer {name} is {writer.channels}-channel at "
                f"{writer.bytes_per_pixel} bytes: a served camera is mono uint8 "
                "or uint16"
            )
        self.writer, self.pv, self._source = name, writer.pv, writer
        if self.max_display_hz is None:
            self.max_display_hz = min(DEFAULT_DISPLAY_HZ, writer.acquisition_hz)
        if self.max_display_hz > writer.acquisition_hz:
            raise ValueError(
                f"max_display_hz {self.max_display_hz} is above its writer's "
                f"acquisition_hz {writer.acquisition_hz} (rule 5)"
            )

    @property
    def source(self) -> Writer:
        """The camera's scan writer (set when the settings are validated)."""
        if self._source is None:
            raise RuntimeError("a camera's writer is bound by its Settings")
        return self._source

    # The served geometry is the writer's reservation, never more (rule 7).
    @property
    def width(self) -> int:
        """The largest frame width served: the writer's ``max_width``."""
        return self.source.max_width

    @property
    def height(self) -> int:
        """The largest frame height served: the writer's ``max_height``."""
        return self.source.max_height

    @property
    def bytes_per_pixel(self) -> int:
        """The writer's storage bytes per pixel: a wider source is refused."""
        return self.source.bytes_per_pixel

    @property
    def acquisition_hz(self) -> float:
        """The writer's acquisition rate."""
        return self.source.acquisition_hz

    def largest_form_bits(self) -> int:
        """The largest frame one stream can receive, bits on the wire (uint16)."""
        if "full" in self.forms or "region" in self.forms:
            return self.width * self.height * 16
        w = -(-self.width // self.min_bin)
        h = -(-self.height // self.min_bin)
        return w * h * 16


class OtherReader(BaseModel):
    """A reader of the host's cameras outside the relay, by its allowance (rule 7)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    mbps: float = Field(ge=0, description="Its worst-case load, Mbit/s.")
    note: str = ""


class Relay(BaseModel):
    """The host-level settings."""

    model_config = ConfigDict(extra="forbid")

    bind: str = "0.0.0.0"
    port: int = Field(default=8890, gt=0, lt=65536)
    origins: list[str] = Field(
        default_factory=list,
        description="Browser origins allowed besides the relay's own page, "
        "each exactly as a browser sends it: scheme://host[:port].",
    )
    tls_cert: Path | None = Field(
        default=None,
        description="PEM certificate chain (leaf first); with tls_key, serve HTTPS.",
    )
    tls_key: Path | None = Field(
        default=None, description="PEM private key of tls_cert."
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
    guard_period_s: float = Field(
        default=10.0,
        gt=0,
        description="How often the writers' geometry is checked (the hold).",
    )
    other_readers: list[OtherReader] = Field(default_factory=list)

    @model_validator(mode="after")
    def _names(self) -> Relay:
        names = [r.name for r in self.other_readers]
        if len(set(names)) != len(names):
            raise ValueError("two other_readers share one name")
        if (self.tls_cert is None) != (self.tls_key is None):
            raise ValueError("tls_cert and tls_key go together, or neither")
        for origin in self.origins:
            if not _ORIGIN.match(origin):
                raise ValueError(
                    f"origin {origin!r} is not scheme://host[:port], lowercase "
                    "(no path or trailing slash, as a browser sends Origin: it matches exactly)"
                )
        return self


class Settings(BaseModel):
    """The whole file."""

    model_config = ConfigDict(extra="forbid")

    relay: Relay
    writers: dict[str, Writer] = Field(min_length=1)
    cameras: dict[str, Camera]

    @model_validator(mode="after")
    def _bind(self) -> Settings:
        pvs = [w.pv for w in self.writers.values()]
        if len(set(pvs)) != len(pvs):
            raise ValueError("two writers name one PV")
        by_pv = {w.pv: n for n, w in self.writers.items()}
        served: dict[str, str] = {}
        for name, cam in self.cameras.items():
            wanted = cam.writer
            if cam.pv is not None:
                if cam.pv not in by_pv:
                    raise ValueError(f"camera {name}: no writer has pv {cam.pv}")
                if wanted is not None and wanted != by_pv[cam.pv]:
                    raise ValueError(
                        f"camera {name}: writer {wanted} and pv {cam.pv} disagree"
                    )
                wanted = by_pv[cam.pv]
            wanted = wanted or name
            if wanted not in self.writers:
                raise ValueError(
                    f"camera {name}: no writer {wanted}; every served camera "
                    "is one of the host's writers (rule 7)"
                )
            if wanted in served:
                raise ValueError(
                    f"cameras {served[wanted]} and {name} serve one writer {wanted}"
                )
            served[wanted] = name
            cam.bind(wanted, self.writers[wanted])
        return self


def load(path: Path) -> Settings:
    """Read and validate a settings file."""
    return Settings.model_validate(yaml.safe_load(path.read_text()))
