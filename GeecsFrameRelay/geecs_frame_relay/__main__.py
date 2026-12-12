"""``geecs-frame-relay``: serve a host's cameras, or check its settings (rule 7)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pydantic import ValidationError

from geecs_frame_relay.budget import budget
from geecs_frame_relay.settings import load

log = logging.getLogger("geecs_frame_relay")


def _check(args: argparse.Namespace) -> int:
    settings = load(args.settings)
    report = budget(settings, args.link_mbps)
    print(report.render())
    return 0 if report.fits else 1


def _serve(args: argparse.Namespace) -> int:
    from aiohttp import web

    from geecs_frame_relay.relay import make_app, read_link_mbps

    settings = load(args.settings)
    recorded = settings.relay.link_mbps
    real = read_link_mbps(settings.relay.lab_nic, args.sysfs)
    if real is None:
        log.warning(
            "%s: link speed unknown; using the recorded %.0f Mbit/s",
            settings.relay.lab_nic,
            recorded,
        )
    link = recorded if real is None else min(recorded, real)
    report = budget(settings, link)
    print(report.render(), flush=True)
    if not report.fits:
        log.error(
            "rule 7: the settings do not fit %s's link; refusing to start",
            settings.relay.lab_nic,
        )
        return 2
    web.run_app(
        make_app(settings),
        host=settings.relay.bind,
        port=settings.relay.port,
        access_log=None,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(prog="geecs-frame-relay", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="rule 7: do the settings fit the link?")
    check.add_argument("settings", type=Path)
    check.add_argument(
        "--link-mbps",
        type=float,
        default=None,
        help="check against this speed instead of the recorded one",
    )
    check.set_defaults(run=_check)
    serve = sub.add_parser("serve", help="serve the cameras (checks rule 7 first)")
    serve.add_argument("settings", type=Path)
    serve.add_argument(
        "--sysfs", type=Path, default=Path("/sys/class/net"), help=argparse.SUPPRESS
    )
    serve.set_defaults(run=_serve)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValidationError, OSError) as exc:
        print(f"geecs-frame-relay: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
