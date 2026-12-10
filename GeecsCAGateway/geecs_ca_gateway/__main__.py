"""Run the gateway for a GEECS experiment as a Channel Access server.

    python -m geecs_ca_gateway --experiment Undulator

Builds the config live from the GEECS database (the ``get='yes'`` monitoring
subset by default), connects to the devices, and serves their PVs over CA until
interrupted.  Devices that are unreachable at startup are not fatal — the
per-device supervisor reconnects and their PVs report ``INVALID`` until live.

Network scoping (which subnet the CA server beacons on) is controlled by the
standard EPICS env vars, e.g. ``EPICS_CAS_INTF_ADDR_LIST`` /
``EPICS_CAS_BEACON_ADDR_LIST`` — set them in the deployment environment.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from .config import GatewayConfig
from .derived import default_derived_channels_path, load_derived_channels
from .gateway import _PLAIN_SET_REPLY_CEILING_S, _SET_REPLY_CEILING_S, GeecsCaGateway
from .watchdog import SHUTDOWN_GRACE_S

logger = logging.getLogger("geecs_ca_gateway")


class _QuietMissingVariables(logging.Filter):
    """Drop the transport's 'missing variable(s)' notices.

    For a best-effort monitoring gateway, subscribed-but-not-currently-streaming
    variables (analysis off, idle scopes, non-triggered devices lacking
    ``acq_timestamp``) are normal, not warnings — the corresponding PVs simply
    stay ``INVALID`` until data flows. Pass ``--show-missing`` to keep them.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "missing variable(s)" not in record.getMessage()


def _positive_seconds(text: str) -> float:
    """Argparse type for ``--set-timeout``: a strictly positive number of seconds."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not value > 0:
        raise argparse.ArgumentTypeError(
            f"must be > 0 seconds (a ceiling of {text} fails every put after its ACK)"
        )
    return value


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="geecs-ca-gateway",
        description="Serve a GEECS experiment's devices as EPICS Channel Access PVs.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="GEECS experiment name (also the PV namespace prefix), e.g. Undulator.",
    )
    parser.add_argument(
        "--all-variables",
        action="store_true",
        help="Expose every device variable, not just the get='yes' monitoring set.",
    )
    parser.add_argument(
        "--no-settable",
        action="store_true",
        help=(
            "Do not add settable (control) variables to the subscribed set. "
            "By default the control surface (e.g. camera save/localsavingpath) "
            "is exposed even when not in the get='yes' monitoring subset."
        ),
    )
    parser.add_argument(
        "--include-disabled",
        action="store_true",
        help="Include devices not enabled in the experiment.",
    )
    parser.add_argument(
        "--derived-channels",
        type=Path,
        help=(
            "YAML/JSON derived-channel overlay validated by geecs-schemas. "
            "Defaults to the configs-repo convention "
            "scanner_configs/experiments/<experiment>/gateway/"
            "derived_channels.yaml when that file exists."
        ),
    )
    parser.add_argument(
        "--show-missing",
        action="store_true",
        help="Log the transport's 'missing variable(s)' notices (quiet by default).",
    )
    parser.add_argument(
        "--set-timeout",
        type=_positive_seconds,
        default=_SET_REPLY_CEILING_S,
        metavar="SECONDS",
        help=(
            "Ceiling on waiting for a device's reply to a :SP put (default "
            f"{_SET_REPLY_CEILING_S:g} s). GEECS sets block until the device "
            "reports convergence, so this must outlast the slowest legitimate "
            "move and every CA client's own put wait; a dead device fails at "
            "the ACK stage regardless. Applies to a variable with a positive "
            "DB tolerance (a set that converges)."
        ),
    )
    parser.add_argument(
        "--plain-set-timeout",
        type=_positive_seconds,
        default=_PLAIN_SET_REPLY_CEILING_S,
        metavar="SECONDS",
        help=(
            "The same ceiling for every other :SP put — one the device applies "
            f"and answers at once (default {_PLAIN_SET_REPLY_CEILING_S:g} s). Short, "
            "so a lost reply holds the device's sets for two minutes, not the "
            "long ceiling; keep it above every client's wait for such a set "
            "(GeecsBluesky's CaMotor waits 90 s for a catalog-only motor)."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (default INFO).",
    )
    return parser.parse_args(argv)


def _db_endpoint_resolver(device_name: str) -> tuple[str, int]:
    """Re-query a device's ``(ip, port)`` from the GEECS DB.

    Passed to the gateway as its ``endpoint_resolver`` (issue #611: a device
    app that re-registers on a new endpoint heals without a gateway restart).
    Called off the event loop by the supervisor, which treats a raise as
    "keep the last known endpoint" — no guarding needed here.
    """
    from geecs_core.db.geecs_db import GeecsDb

    return GeecsDb.find_device(device_name)


async def _run(
    experiment: str,
    *,
    subscribed_only: bool,
    enabled_only: bool,
    include_settable: bool,
    derived_channels_path: Path | None = None,
    set_timeout_s: float = _SET_REPLY_CEILING_S,
    plain_set_timeout_s: float = _PLAIN_SET_REPLY_CEILING_S,
) -> int | None:
    config = GatewayConfig.from_geecs_experiment(
        experiment,
        subscribed_only=subscribed_only,
        enabled_only=enabled_only,
        include_settable=include_settable,
    )
    if derived_channels_path is not None:
        path = derived_channels_path
    else:
        path = default_derived_channels_path(experiment)
    if path is not None:
        config.derived_channels = load_derived_channels(path)
        logger.info(
            "loaded %d derived channel(s) from %s",
            len(config.derived_channels),
            path,
        )
    gateway = GeecsCaGateway(
        config,
        set_timeout_s=set_timeout_s,
        plain_set_timeout_s=plain_set_timeout_s,
        endpoint_resolver=_db_endpoint_resolver,
        hard_exit_grace_s=SHUTDOWN_GRACE_S,
    )
    logger.info(
        "serving %d PV(s) across %d device(s) for experiment %r",
        len(gateway.pvdb),
        len(config.devices),
        experiment,
    )
    # connect -> subscribe -> serve; the exit status, or None for a plain stop
    return await gateway.run()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not args.show_missing:
        logging.getLogger("geecs_core.transport.tcp_subscriber").addFilter(
            _QuietMissingVariables()
        )
    try:
        exit_code = asyncio.run(
            _run(
                args.experiment,
                subscribed_only=not args.all_variables,
                enabled_only=not args.include_disabled,
                include_settable=not args.no_settable,
                derived_channels_path=args.derived_channels,
                set_timeout_s=args.set_timeout,
                plain_set_timeout_s=args.plain_set_timeout,
            )
        )
    except KeyboardInterrupt:
        logger.info("shutting down")
        return
    if exit_code is not None:
        logger.info("exiting with code %d for service restart", exit_code)
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
