"""``geecs-troubleshoot``: serve; ``geecs-troubleshoot check``: say what is connected, and stop."""

from __future__ import annotations

import argparse
import logging
import sys

import uvicorn

from geecs_troubleshoot import doctor
from geecs_troubleshoot.app import create_app
from geecs_troubleshoot.settings import Settings, SettingsError


def main(argv: list[str] | None = None) -> None:
    """Read the settings (``GEECS_TROUBLESHOOT_*``), then serve or check."""
    parser = argparse.ArgumentParser(prog="geecs-troubleshoot", description=__doc__)
    parser.add_argument("command", nargs="?", choices=("serve", "check"), default="serve")  # fmt: skip
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
    except SettingsError as exc:
        parser.error(str(exc))
    if args.command == "check":
        sys.exit(doctor.main(settings))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")  # fmt: skip
    logging.getLogger("httpx").setLevel(logging.WARNING)  # a line per read otherwise
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    uvicorn.run(create_app(settings), host=settings.bind, port=settings.port)


if __name__ == "__main__":
    main()
