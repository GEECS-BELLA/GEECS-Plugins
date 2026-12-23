"""Settings, from the environment: ``GEECS_CONTROL_ROOM_*``, the shared site keys beneath.

Non-secret values are ``site.env`` keys; the read key is a secret and comes
from the unit's secrets file (``/etc/geecs/control-room/secrets.env``). No
facility value has a default here: the experiment and configs root fall back
to the shared ``GEECS_EXPERIMENT`` and ``GEECS_CONFIGS_ROOT``, and nothing
falls back to a name.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_args
from urllib.parse import urlencode

from geecs_schemas import HomeLink
from pydantic import HttpUrl, TypeAdapter, ValidationError

_P = "GEECS_CONTROL_ROOM_"
#: The launcher's link words (GEECS-Schemas ``HomeLink``), each read from ``<P><WORD>_URL``.
_LINKS: tuple[str, ...] = get_args(HomeLink)


class SettingsError(ValueError):
    """A required setting is missing or malformed."""


@dataclass(frozen=True)
class Settings:
    """What the process needs: where Canopy is, which experiment, which configs."""

    experiment: str
    configs_root: Path
    canopy_url: str
    read_key: str
    #: Canopy as the browser reaches it (the front door's ``/canopy``); default ``canopy_url``.
    canopy_browser_url: str = ""
    bind: str = "127.0.0.1"
    port: int = 8700
    #: The scanner as this process reaches it (the home's run state); empty: not configured.
    scanner_url: str = ""
    #: The launcher's links as the browser reaches them, by ``HomeLink`` word; empty: not configured.
    links: Mapping[str, str] = field(default_factory=dict)

    frame_relays: Mapping[str, str] = field(default_factory=dict)
    #: The facility's home file (``home_site``); none: the home shows this experiment alone.
    home_file: Path | None = None

    @property
    def experiment_dir(self) -> Path:
        """The experiment's folder in the configs repository.

        The layout is ``geecs_core.configs_repo.EXPERIMENTS_SUBDIR``'s, copied:
        this package depends on GEECS-Schemas and the theme only.
        """
        return self.configs_root / "scanner_configs" / "experiments" / self.experiment

    def editor_url(self, kind: str = "", doc_id: str = "") -> str:
        """The configurator's page for one of this experiment's documents (its home with no kind); "" when not configured.

        A link and nothing more (``GEECS_CONTROL_ROOM_CONFIG_EDITOR_URL``, the
        configurator's home as the browser reaches it): the configurator draws,
        saves and commits; this process never reads its API (the camera panels
        page's browser does: it saves through the configurator's embed.js).
        """
        base = self.links.get("config_editor", "").rstrip("/")
        if not base:
            return ""
        query = {"experiment": self.experiment} | ({"kind": kind, "id": doc_id} if kind else {})  # fmt: skip
        return f"{base}/?{urlencode(query)}"

    @property
    def editor_api(self) -> str:
        """The configurator's URL as the browser reaches it, for its embedded editor; "" when not configured."""
        return self.links.get("config_editor", "").rstrip("/")

    @property
    def browser_url(self) -> str:
        """Canopy's base URL for the page, without a trailing slash."""
        return (self.canopy_browser_url or self.canopy_url).rstrip("/")

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        """Read the settings; refuse a missing experiment, configs root, Canopy URL or key."""

        def need(key: str, shared: str | None = None) -> str:
            value = env.get(_P + key) or (shared and env.get(shared)) or ""
            if not value.strip():
                also = f" (or {shared})" if shared else ""
                raise SettingsError(f"{_P}{key}{also} is not set")
            return value.strip()

        port = env.get(_P + "PORT", "8700")
        if not port.isdigit():
            raise SettingsError(f"{_P}PORT is not a port: {port!r}")
        links = {w: v for w in _LINKS if (v := env.get(f"{_P}{w.upper()}_URL", "").strip())}  # fmt: skip
        if browser := env.get(_P + "SCANNER_BROWSER_URL", "").strip():
            links["scanner"] = browser  # the scanner as the browser reaches it
        frame_relays = {}
        if relay_file := env.get(_P + "FRAME_RELAYS", "").strip():
            try:
                urls = TypeAdapter(dict[str, HttpUrl]).validate_json(
                    Path(relay_file).read_bytes()
                )
            except (OSError, ValidationError) as exc:
                raise SettingsError(
                    f"Could not read GEECS_CONTROL_ROOM_FRAME_RELAYS file {relay_file!r} as a camera-to-HTTP-URL map"
                ) from exc
            frame_relays = {name: str(url) for name, url in urls.items()}
        if wall := env.get(_P + "CAMERA_WALL"):
            logging.getLogger(__name__).warning(
                "%sCAMERA_WALL is no longer read: the camera wall became Camera panels "
                "(/camera-panels, saved per experiment in the configs repository); "
                "save the cameras of %s as a panel, then unset it",
                _P,
                wall,
            )
        return cls(
            experiment=need("EXPERIMENT", "GEECS_EXPERIMENT"),
            configs_root=Path(need("CONFIGS_ROOT", "GEECS_CONFIGS_ROOT")),
            canopy_url=need("CANOPY_URL").rstrip("/"),
            read_key=need("READ_KEY"),
            canopy_browser_url=env.get(_P + "CANOPY_BROWSER_URL", "").strip(),
            bind=env.get(_P + "BIND", "").strip() or "127.0.0.1",
            port=int(port),
            scanner_url=env.get(_P + "SCANNER_URL", "").strip().rstrip("/"),
            links=links,
            frame_relays=frame_relays,
            home_file=Path(home)
            if (home := env.get(_P + "HOME_FILE", "").strip())
            else None,  # fmt: skip
        )
