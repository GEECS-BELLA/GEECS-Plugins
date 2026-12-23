"""``geecs-home``: serve the facility's front page, settings from the environment.

``GEECS_HOME_FILE`` names the site file (required); ``GEECS_HOME_BIND`` and
``GEECS_HOME_PORT`` say where to listen.
"""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn

from geecs_home.app import create_app
from geecs_home.site import Site, SiteError


def main() -> None:
    """Read the site file and serve; a bad setting stops the start with its reason."""
    named = os.environ.get("GEECS_HOME_FILE", "").strip()
    port = os.environ.get("GEECS_HOME_PORT", "").strip() or "8850"
    if not named:
        raise SystemExit("geecs-home: GEECS_HOME_FILE is not set")
    if not port.isdigit():
        raise SystemExit(f"geecs-home: GEECS_HOME_PORT is not a port: {port!r}")
    try:
        site = Site.from_path(Path(named))
    except SiteError as exc:
        raise SystemExit(f"geecs-home: {exc}") from exc
    bind = os.environ.get("GEECS_HOME_BIND", "").strip() or "127.0.0.1"
    uvicorn.run(create_app(site), host=bind, port=int(port))


if __name__ == "__main__":
    main()
