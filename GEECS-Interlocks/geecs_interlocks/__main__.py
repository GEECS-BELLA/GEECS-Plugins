"""``geecs-interlocks``: run the interlock server, or listen to one.

::

    geecs-interlocks serve --config main           # the experiment's interlocks/main.yaml, real devices
    geecs-interlocks serve --fake-devices --interlocks examples/demo_interlocks.yaml
    geecs-interlocks listen 127.0.0.1:5001         # print what Master Control receives

``--fake-devices`` starts fake GEECS devices on localhost, reads them through
geecs_core (the same path the lab uses) and sends the external signals' UDP
packets itself: no lab network needed.

``serve`` runs headless until SIGTERM or Ctrl-C (a systemd unit's stop). The
log goes to stderr, which journald keeps under a unit. Under a ``Type=notify``
unit it says ``READY=1`` once serving and feeds the watchdog from the
evaluation loop (:mod:`geecs_interlocks.notify`), and it refuses
``--arm-at-start`` there: a restart must never arm.
"""

from __future__ import annotations

import argparse
import logging
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import ValidationError

from geecs_interlocks.config import (
    Settings,
    configuration_names,
    interlocks_path,
    load_interlocks,
)
from geecs_interlocks.engine import Engine, SourceFactory, geecs_sources
from geecs_interlocks.monitor import NothingToArm
from geecs_interlocks.notify import Notifier
from geecs_interlocks.wire import parse_status, read_frame

if TYPE_CHECKING:
    from geecs_interlocks.demo import FakeDevices

logger = logging.getLogger("geecs_interlocks")

#: The log line, on stderr (journald under a unit).
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
#: Seconds between two reconnect attempts of ``listen``.
LISTEN_RETRY_S = 2.0
#: Seconds the web client gets to bind before the server goes on without it.
WEB_START_S = 5.0
#: How long ``--arm-at-start`` waits for the settings to arrive.
ARM_WAIT_S = 30.0
#: Exit status of a refused start (the unit's RestartPreventExitStatus): a
#: missing or invalid configuration, or ``--arm-at-start`` under systemd.
EXIT_REFUSED = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geecs-interlocks", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--log-level", default="INFO")
    # Also accepted after the subcommand (a unit's extra args come last); the
    # suppressed default keeps a value given before it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--log-level", default=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser(
        "serve", parents=[common], help="run the interlock server"
    )
    where = serve.add_mutually_exclusive_group()
    where.add_argument(
        "--config",
        help="run the named configuration <experiment>/interlocks/<CONFIG>.yaml",
    )
    where.add_argument(
        "--interlocks", type=Path, help="read this interlocks file instead"
    )
    serve.add_argument(
        "--experiment", help="the experiment (default: config.ini [Experiment] expt)"
    )
    serve.add_argument(
        "--fake-devices", action="store_true", help="fake GEECS devices on localhost"
    )
    serve.add_argument("--status-host", help="Master Control stream's bind address")
    serve.add_argument("--status-port", type=int, help="Master Control stream's port")
    serve.add_argument(
        "--gate-port",
        help=(
            "serve the shot gate (the scan worker's ShotGate protocol) on this "
            "port, on the stream's host; blank: no gate (never config.ini's); "
            "absent: config.ini's gate_port, else none"
        ),
    )
    serve.add_argument(
        "--external-host", help="where external (UDP) signals are received"
    )
    serve.add_argument("--web-host", help="the web client's bind address")
    serve.add_argument("--web-port", type=int, help="the web client's port")
    serve.add_argument(
        "--no-web", action="store_true", help="do not serve the web client"
    )
    serve.add_argument(
        "--arm-at-start",
        action="store_true",
        help=(
            "arm the config_change interlocks with the first settings that arrive: "
            "by hand only, never in an automatic restart (it would arm a changed setting)"
        ),
    )

    listen = commands.add_parser(
        "listen", parents=[common], help="print the frames a server sends"
    )
    listen.add_argument("address", help="HOST:PORT of a running server")
    listen.add_argument(
        "--every", action="store_true", help="print every frame, not only state changes"
    )
    return parser


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_config_ini()
    overrides = {
        key: value
        for key in (
            "status_host",
            "status_port",
            "external_host",
            "web_host",
            "web_port",
        )
        # A blank value (an empty site.env key) is no value: never "every interface".
        if (value := getattr(args, key)) not in (None, "")
    }
    # An explicitly blank --gate-port is no gate, never config.ini's: a unit
    # whose key is unset must not bind another experiment's gate.
    if args.gate_port is not None:
        overrides["gate_port"] = args.gate_port or None
    # Validated, not copied: --gate-port arrives as text.
    return Settings.model_validate({**settings.model_dump(), **overrides})


def _path(args: argparse.Namespace, settings: Settings) -> Path | None:
    if args.interlocks is not None:
        return args.interlocks
    experiment = args.experiment or settings.experiment
    if experiment is None:
        raise SystemExit(
            "no experiment: pass --experiment or --interlocks, or set "
            "config.ini [Experiment] expt"
        )
    if not args.config:
        names = configuration_names(experiment)
        raise SystemExit(
            "which configuration? pass --config NAME (saved: "
            f"{', '.join(names) or 'none'}) or --interlocks FILE"
        )
    return interlocks_path(experiment, args.config)


def _sources(
    args: argparse.Namespace, path: Path | None
) -> tuple[SourceFactory, FakeDevices | None]:
    """The source factory, and the fake devices to stop at exit (if any)."""
    if not args.fake_devices:
        return geecs_sources(), None
    from geecs_interlocks.demo import DemoScript, FakeDevices

    # The fake devices are made once, from the file as it is at start.
    interlocks, _ = load_interlocks(path)
    fakes = FakeDevices(DemoScript.from_interlocks(interlocks))
    return geecs_sources(fakes.start()), fakes


class WebClient:
    """The web client's server on a thread of its own (uvicorn), and where it listens."""

    def __init__(
        self, engine: Engine, settings: Settings, experiment: str | None
    ) -> None:
        import uvicorn

        from geecs_interlocks.web import create_app

        config = uvicorn.Config(
            create_app(engine, experiment=experiment),
            host=settings.web_host,
            port=settings.web_port,
            log_level="warning",
            log_config=None,  # uvicorn's own config would replace the server's log handlers
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._server.run, name="interlock-web", daemon=True
        )
        host = (
            "127.0.0.1" if settings.web_host in ("0.0.0.0", "") else settings.web_host
        )
        self.url = f"http://{host}:{settings.web_port}/"

    def start(self) -> bool:
        """Start serving; ``False`` (and a warning) if it did not come up in time."""
        self._thread.start()
        deadline = time.monotonic() + WEB_START_S
        while not self._server.started and self._thread.is_alive():
            if time.monotonic() > deadline:
                break
            time.sleep(0.05)
        if not self._server.started:
            logger.warning(
                "the web client did not start (is port %s taken?); serving Master "
                "Control without it",
                self.url.rsplit(":", 1)[-1].strip("/"),
            )
            return False
        logger.info("web client on %s", self.url)
        return True

    def stop(self) -> None:
        """Stop serving."""
        self._server.should_exit = True
        self._thread.join(5)


def _wait_for_stop() -> None:
    """Block until SIGTERM (a unit's stop) or SIGINT (Ctrl-C)."""
    done = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: done.set())
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    while not done.wait(0.5):
        pass


def _open(
    args: argparse.Namespace, notifier: Notifier
) -> tuple[Engine, FakeDevices | None, Settings] | str:
    """The engine, its fake devices and the settings, or why the start is refused.

    A malformed setting or a missing or invalid configuration is refused
    (exit 2): a restart cannot fix it, so the unit stops in a plain failed
    state.
    """
    try:
        settings = _settings(args)
    except ValidationError as exc:  # a malformed port
        return f"bad setting: {exc}"
    try:
        path = _path(args, settings)
    except SystemExit as exc:  # no experiment or no configuration named
        return str(exc)
    if path is None or not path.is_file():
        return f"no interlocks file at {path}"
    try:
        make_source, fakes = _sources(args, path)
        engine = Engine(path, make_source, settings, on_tick=notifier.watchdog)
    except (ValidationError, yaml.YAMLError) as exc:
        return f"{path} does not validate: {exc}"
    return engine, fakes, settings


def serve(args: argparse.Namespace) -> int:
    """Run the server until SIGTERM or Ctrl-C."""
    notifier = Notifier()
    if args.arm_at_start and notifier.active:
        # A unit restarts the server on its own; arming then would record a
        # setting someone had just changed.
        logger.error("--arm-at-start is refused under systemd: arm from the web page")
        return EXIT_REFUSED
    opened = _open(args, notifier)
    if isinstance(opened, str):
        logger.error("not starting: %s", opened)
        return EXIT_REFUSED
    engine, fakes, settings = opened
    engine.start()
    sender = None
    if args.fake_devices:
        from geecs_interlocks.demo import FakeSender

        sender = FakeSender(engine.signals.ports())
        sender.start()
    if args.arm_at_start:
        logger.warning(
            "--arm-at-start: the settings checks hold whatever values arrive first; "
            "use it only when those settings are known to be right"
        )
        threading.Thread(target=_arm_when_ready, args=(engine,), daemon=True).start()
    host, port = engine.stream.address
    logger.info(
        "serving %s; Master Control stream on %s:%d",
        engine.snapshot().source,
        host,
        port,
    )
    if engine.gate is not None:
        logger.info("shot gate on %s:%d", *engine.gate.address)
    experiment = None if args.interlocks else (args.experiment or settings.experiment)
    web = None if args.no_web else WebClient(engine, settings, experiment)
    if web is not None and not web.start():
        web = None
    notifier.ready()
    try:
        _wait_for_stop()
    finally:
        notifier.stopping()
        if web is not None:
            web.stop()
        if sender is not None:
            sender.stop()
        engine.stop()
        if fakes is not None:
            fakes.stop()
        notifier.close()
    return 0


def _arm_when_ready(engine: Engine) -> None:
    """Arm the config_change interlocks as soon as every setting has a value."""
    deadline = time.monotonic() + ARM_WAIT_S
    while True:
        try:
            logger.info("armed at start: %s", ", ".join(engine.arm()))
            return
        except NothingToArm:
            return  # nothing in the file holds settings
        except ValueError:  # a setting has no value yet: try again
            if time.monotonic() > deadline:
                logger.exception("could not arm at start")
                return
        time.sleep(0.5)


def listen(args: argparse.Namespace) -> int:
    """Print the frames a server sends until Ctrl-C (reconnecting as needed)."""
    host, _, port = args.address.rpartition(":")
    last = None
    try:
        while True:
            try:
                with socket.create_connection(
                    (host or "127.0.0.1", int(port)), timeout=5
                ) as sock:
                    print(f"-- connected to {host}:{port}", flush=True)
                    while True:
                        message = read_frame(sock)
                        parsed = parse_status(message)
                        key = (
                            parsed.verdict,
                            tuple((p.state, p.name) for p in parsed.parts),
                        )
                        if args.every or key != last:
                            print(f"{time.strftime('%H:%M:%S')}  {message}", flush=True)
                            last = key
            except (OSError, ConnectionError) as exc:
                print(f"-- {exc}; retrying in {LISTEN_RETRY_S:g} s", flush=True)
                last = None
                time.sleep(LISTEN_RETRY_S)
    except KeyboardInterrupt:
        return 0


def main(argv: list[str] | None = None) -> int:
    """The ``geecs-interlocks`` command."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format=LOG_FORMAT)
    return serve(args) if args.command == "serve" else listen(args)


if __name__ == "__main__":
    sys.exit(main())
