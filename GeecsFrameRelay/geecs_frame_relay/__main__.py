"""``geecs-frame-relay``: serve a host's cameras, or check its settings (rule 7)."""

from __future__ import annotations

import argparse
import logging
import ssl
import sys
from pathlib import Path

from pydantic import ValidationError

from geecs_frame_relay.budget import budget
from geecs_frame_relay.settings import is_this_hosts, load, server_host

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
    foreign = [
        f"{name} ({w.pva_server})"
        for name, w in settings.writers.items()
        if not is_this_hosts(server_host(w.pva_server))
    ]
    if foreign:
        log.error(
            "rule 2: not this host's PVA servers: %s; refusing to start",
            ", ".join(foreign),
        )
        return 2
    recorded = settings.relay.link_mbps
    real = read_link_mbps(settings.relay.lab_nic, args.sysfs)
    if real is None and not args.dev_assume_link:
        log.error(
            "%s: link speed unknown; rule 7 cannot be checked, refusing to start "
            "(--dev-assume-link uses the recorded %.0f Mbit/s, off a camera host)",
            settings.relay.lab_nic,
            recorded,
        )
        return 2
    if real is None:
        log.warning(
            "%s: link speed unknown; --dev-assume-link: using the recorded %.0f Mbit/s",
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
    tls = tls_context(settings.relay.tls_cert, settings.relay.tls_key)
    log.info(
        "serving %s on %s:%d",
        "HTTPS" if tls else "plain HTTP (development: no tls_cert)",
        settings.relay.bind,
        settings.relay.port,
    )
    web.run_app(
        make_app(settings, link_mbps=link),
        host=settings.relay.bind,
        port=settings.relay.port,
        access_log=None,
        ssl_context=tls,
    )
    return 0


def tls_context(cert: Path | None, key: Path | None) -> ssl.SSLContext | None:
    """The server's TLS context (TLS 1.2 or later), or None for plain HTTP.

    An unreadable or mismatched pair raises (``OSError`` or ``ssl.SSLError``),
    so ``serve`` refuses to start rather than fall back to plain HTTP.
    """
    if cert is None or key is None:
        return None
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)
    return context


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
    serve.add_argument(
        "--dev-assume-link",
        action="store_true",
        help="development only: when the lab NIC's speed cannot be read, "
        "check rule 7 against the recorded link_mbps instead of refusing",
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
