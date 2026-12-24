"""``geecs-troubleshoot``: serve; ``check``: say what is connected; ``ask``: a model's reading of one case; ``score``: how the models have done."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

from geecs_troubleshoot import ask, doctor, trial
from geecs_troubleshoot.app import create_app
from geecs_troubleshoot.settings import Settings, SettingsError


def main(argv: list[str] | None = None) -> None:
    """Read the settings (``GEECS_TROUBLESHOOT_*``), then serve or check."""
    parser = argparse.ArgumentParser(prog="geecs-troubleshoot", description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="run the service (the default)")
    commands.add_parser("check", help="say what is connected, and stop")
    asking = commands.add_parser("ask", help="a model's reading of one case, on your own key")  # fmt: skip
    asking.add_argument("case", help="the address of the case's page")
    asking.add_argument("--model", action="append", help=f"once or more; default {next(iter(ask.PRICES))}; known: {', '.join(ask.PRICES)}")  # fmt: skip
    asking.add_argument("--notes", action="append", type=Path, default=[], help="a text file about the device, given with the case")  # fmt: skip
    commands.add_parser("score", help="how the models' answers were judged")
    args = parser.parse_args(argv)
    if args.command in ("ask", "score"):  # on a person's machine: no service settings
        answers = trial.Answers(trial.path())
        try:
            if args.command == "score":
                print(trial.score(answers))
            else:
                trial.run(args.case, args.model or [next(iter(ask.PRICES))], args.notes, answers, ask.Access.from_env())  # fmt: skip
        except (ask.AskError, OSError) as exc:
            sys.exit(str(exc))
        except (KeyboardInterrupt, EOFError):
            sys.exit("\nStopped. An answer that came is kept: the same command judges it, unpaid.")  # fmt: skip
        return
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
