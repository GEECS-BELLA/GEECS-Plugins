"""``geecs-troubleshoot``: serve; ``check``: say what is connected; ``investigate``: a Claude session on one case; ``chat``: the service that runs one for a case's page."""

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
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="run the service (the default)")
    commands.add_parser("check", help="say what is connected, and stop")
    looking = commands.add_parser("investigate", help="a Claude session on one case, on your own machine and key")  # fmt: skip
    looking.add_argument("case", help="the address of the case's page")
    looking.add_argument("--model", default="claude-opus-5-6")
    commands.add_parser("chat", help="run the Claude service of the case pages, as an account of its own")  # fmt: skip
    args = parser.parse_args(argv)
    if args.command == "investigate":  # on a person's machine: no service settings
        from geecs_troubleshoot import investigate  # never loaded by the service

        try:
            sys.exit(investigate.run(args.case, args.model, investigate.Setup.from_env()))  # fmt: skip
        except investigate.InvestigateError as exc:
            sys.exit(str(exc))
    if args.command == "chat":
        from geecs_troubleshoot import (
            chat,
        )  # its own process: never loaded by the page's

        sys.exit(chat.main())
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
