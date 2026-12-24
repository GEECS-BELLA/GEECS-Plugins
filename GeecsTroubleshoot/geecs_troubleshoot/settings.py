"""Settings, from the environment: ``GEECS_TROUBLESHOOT_*`` and the shared site keys beneath.

A facility needs none of its own keys to start: with nothing but
``GEECS_EXPERIMENT`` the logbook, the scanner and the Data Portal are the ones
on this machine, at their fleet ports, and the Control Room is this machine's where
``GEECS_CONTROL_ROOM_PORT`` says there is one. A check whose source is not set
is left out.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

_P = "GEECS_TROUBLESHOOT_"
#: The main experiment's services on a standard services box (docs/platform/fleet_map.md).
_LOGBOOK, _SCANNER, _PORTAL = "http://127.0.0.1:8400", "http://127.0.0.1:8300", "http://127.0.0.1:8200"  # fmt: skip


class SettingsError(ValueError):
    """A required setting is missing or malformed."""


def chat_port(env: Mapping[str, str] = os.environ) -> int:
    """The port of the Claude service, which both it and the page read; 0 where the facility has none."""
    port = env.get(_P + "CHAT_PORT", "").strip()
    if port and not port.isdigit():
        raise SettingsError(f"{_P}CHAT_PORT is not a port: {port!r}")
    return int(port or 0)


def _url(key: str, value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise SettingsError(f"{_P}{key}: not an http(s) address: {value!r}")
    return value.rstrip("/")


def _control_room_beside(env: Mapping[str, str]) -> str:
    """Return this machine's Control Room, by its own site keys; empty where it runs none."""
    port = env.get("GEECS_CONTROL_ROOM_PORT", "").strip()
    host = env.get("GEECS_CONTROL_ROOM_BIND", "").strip()
    if not port:
        return ""
    return f"http://{'127.0.0.1' if host in ('', '0.0.0.0') else host}:{port}"


@dataclass(frozen=True)
class Experiment:
    """One experiment: its GEECS name, and where this process and the browser find its services."""

    name: str
    logbook_url: str
    logbook_browser_url: str = ""
    scanner_url: str = ""

    @property
    def id(self) -> str:
        """The id its Control Room gives it: ``Test Stand 2`` is ``test-stand-2``."""
        return re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")


def _named(env: Mapping[str, str], key: str) -> dict[str, str]:
    """Read a ``Name=URL,Name=URL`` key, as the configurator's lists."""
    out = {}
    for part in filter(None, (p.strip() for p in env.get(_P + key, "").split(","))):
        name, eq, url = part.partition("=")
        if not eq or not name.strip():
            raise SettingsError(f"{_P}{key}: expected Name=URL, got {part!r}")
        out[name.strip()] = _url(key, url.strip())
    return out


def _experiments(env: Mapping[str, str]) -> tuple[Experiment, ...]:
    """The experiments named, else the site's own with this machine's logbook and scanner."""
    logbooks, scanners = _named(env, "LOGBOOKS"), _named(env, "SCANNERS")
    if not logbooks:
        if not (main := env.get("GEECS_EXPERIMENT", "").strip()):
            raise SettingsError(f"neither {_P}LOGBOOKS nor GEECS_EXPERIMENT is set")
        logbooks = {main: _LOGBOOK}
        scanners = scanners or {main: _SCANNER}
    browser = _named(env, "LOGBOOK_BROWSER_URLS")
    for key, given in (("LOGBOOK_BROWSER_URLS", browser), ("SCANNERS", scanners)):
        if extra := sorted(set(given) - set(logbooks)):
            raise SettingsError(f"{_P}{key}: no logbook for {', '.join(extra)}")
    return tuple(
        Experiment(n, url, browser.get(n, ""), scanners.get(n, ""))
        for n, url in logbooks.items()
    )


@dataclass(frozen=True)
class Settings:
    """What the process needs. The first experiment takes the cases of shared IOCs and services."""

    experiments: tuple[Experiment, ...]
    state_dir: Path
    #: This machine's Control Room, and the id of the one experiment whose devices it serves itself.
    control_room_url: str = ""
    own_id: str = ""
    #: The Data Portal, which lists the scans and reads their folders; and as the browser reaches it.
    portal_url: str = ""
    portal_browser_url: str = ""
    configs_root: Path | None = None
    ioc_status_file: Path | None = None
    ioc_log_dir: Path | None = None
    #: Where the facility's restart helper listens; ``None``: no case offers a restart.
    restart_socket: Path | None = None
    #: This service as the browser reaches it, for the link in a post; empty: no link.
    browser_url: str = ""
    #: Shared services with a health route the front page does not list, by title.
    health_urls: Mapping[str, str] = field(default_factory=dict)
    #: The Claude service on this machine (``chat.py``); empty: the case page has no such part.
    chat_url: str = ""
    bind: str = "127.0.0.1"
    port: int = 8950

    def experiment(self, id: str) -> Experiment | None:
        """The experiment with this id."""
        return next((e for e in self.experiments if e.id == id), None)

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        """Read the settings; no experiment, or no state folder, is refused."""

        def get(key: str) -> str:
            return env.get(_P + key, "").strip()

        # the unit's StateDirectory=, which systemd names in the environment
        if not (state := get("STATE_DIR") or env.get("STATE_DIRECTORY", "").strip()):
            raise SettingsError(f"{_P}STATE_DIR is not set")
        port = get("PORT") or "8950"
        if not port.isdigit():
            raise SettingsError(f"{_P}PORT is not a port: {port!r}")
        room = get("CONTROL_ROOM_URL") or _control_room_beside(env)
        configs, status = env.get("GEECS_CONFIGS_ROOT", "").strip(), get("IOC_STATUS_FILE")  # fmt: skip
        experiments = _experiments(env)
        main = env.get("GEECS_EXPERIMENT", "").strip() or experiments[0].name
        return cls(
            experiments=experiments,
            own_id=Experiment(main, "").id,
            state_dir=Path(state),
            control_room_url=_url("CONTROL_ROOM_URL", room) if room else "",
            portal_url=_url("PORTAL_URL", get("PORTAL_URL") or _PORTAL),
            # the link the Control Room's own page has
            portal_browser_url=env.get("GEECS_CONTROL_ROOM_PORTAL_URL", "")
            .strip()
            .rstrip("/"),
            configs_root=Path(configs) if configs else None,
            ioc_status_file=Path(status) if status else None,
            ioc_log_dir=Path(logs) if (logs := get("IOC_LOG_DIR")) else None,
            restart_socket=Path(s) if (s := get("RESTART_SOCKET")) else None,
            browser_url=_url("BROWSER_URL", b) if (b := get("BROWSER_URL")) else "",
            health_urls=_named(env, "HEALTH_URLS"),
            chat_url=f"http://127.0.0.1:{chat}" if (chat := chat_port(env)) else "",
            bind=get("BIND") or "127.0.0.1",
            port=int(port),
        )
