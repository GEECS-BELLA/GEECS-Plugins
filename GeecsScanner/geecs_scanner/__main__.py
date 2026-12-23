"""``geecs-scanner`` — serve the web scanner.

Real mode builds the manager client from ``~/.config/geecs_python_api/config.ini``
(``[qserver]``) and the configs resolver from the scanner-configs root, and
starts the two stream consumers.  ``--demo`` serves the same API over an
in-memory manager that runs scans by itself — nothing is configured,
nothing is contacted, and the page behaves as it will against the worker.
"""

from __future__ import annotations

import argparse
import logging

import uvicorn

from geecs_scanner import __version__


def build_service(
    *,
    experiment: str,
    identity: str,
    demo: bool,
    demo_period: float,
    portal_url: str = "",
    configurator_url: str = "",
    configurator_browser_url: str = "",
    interlocks_url: str = "",
    logbook_url: str = "",
    control_room_browser_url: str = "",
):
    """Assemble the service for real or demo mode."""
    from geecs_scanner.service import StreamCache, ScannerService

    streams = StreamCache()
    if demo:
        from geecs_scanner.service.demo import (
            DemoInterlocks,
            DemoGateway,
            DemoQueueClient,
            DemoReadback,
            DemoResolver,
            DemoLoggedVariables,
            DemoPresets,
            DemoSettables,
            demo_device_list,
            demo_preflight,
        )
        from geecs_scanner.service.scan_log_list import MemoryListStore, ScanLogList

        client = DemoQueueClient(streams, period=demo_period, user=identity)
        resolver = DemoResolver()
        return ScannerService(
            client,
            resolver,
            experiment=experiment or "Demo",
            identity=identity,
            streams=streams,
            preflight=demo_preflight,
            version=__version__,
            portal_url=portal_url,
            configurator_browser_url=configurator_browser_url,
            control_room_browser_url=control_room_browser_url,
            settables=DemoSettables(),
            readback=DemoReadback(client),
            scan_log_list=ScanLogList(
                MemoryListStore(["U_Hexapod:ypos", "U_S1H:current"])
            ),
            logged_variables=DemoLoggedVariables(),
            presets=DemoPresets(resolver),
            interlocks=DemoInterlocks(),
            gateway=DemoGateway(),
            device_list=demo_device_list(),
        )
    from geecs_bluesky.config_resolver import ConfigsRepoResolver
    from geecs_bluesky.environment_stamp import stamp_path
    from geecs_bluesky.qs_client import make_queue_client

    from geecs_scanner.service.interlocks import HttpInterlockServer
    from geecs_scanner.service.preset_saver import ConfiguratorPresets
    from geecs_scanner.service.scan_types import LogbookScanTypes
    from geecs_scanner.service.scan_log_list import (
        FILE_NAME,
        FileListStore,
        ScanLogList,
        default_state_dir,
    )

    client = make_queue_client(experiment, user=identity)
    streams.ensure_started(client.doc_addr, client.info_addr)
    return ScannerService(
        client,
        ConfigsRepoResolver(experiment),
        experiment=experiment,
        identity=identity,
        streams=streams,
        version=__version__,
        portal_url=portal_url,
        configurator_browser_url=configurator_browser_url,
        control_room_browser_url=control_room_browser_url,
        scan_log_list=ScanLogList(FileListStore(default_state_dir() / FILE_NAME)),
        presets=ConfiguratorPresets(configurator_url, experiment)
        if configurator_url
        else None,
        interlocks=HttpInterlockServer(interlocks_url, experiment=experiment)
        if interlocks_url
        else None,
        environment_stamp_path=stamp_path(),
        scan_types=LogbookScanTypes(
            logbook_url, experiment=experiment, identity=identity
        )
        if logbook_url
        else None,
    )


def main() -> None:
    """Parse arguments, build the app, serve."""
    parser = argparse.ArgumentParser(description="GEECS web scanner")
    parser.add_argument("--host", default="0.0.0.0", help="bind address")
    parser.add_argument("--port", type=int, default=8300, help="HTTP port")
    parser.add_argument(
        "--experiment",
        default="",
        help="the experiment this scanner serves (a site value: GEECS_EXPERIMENT in site.env)",
    )
    parser.add_argument(
        "--identity",
        default=f"geecs-scanner {__version__}",
        help="what the manager records as the submitting user on every queue item",
    )
    parser.add_argument(
        "--root-path",
        default="",
        help="URL prefix behind a reverse proxy (e.g. /scan); X-Forwarded-Prefix overrides per request",
    )
    parser.add_argument(
        "--portal-url",
        default="",
        help="the Data Portal's base URL for the run-page links (a site value; "
        "behind the front door it is the /portal prefix); empty hides them",
    )
    parser.add_argument(
        "--configurator-url",
        default="",
        help="the configurator as this process reaches it (a site value, e.g. "
        "http://127.0.0.1:8800): Save as preset commits through it; empty = "
        "presets are not saved from this scanner",
    )
    parser.add_argument(
        "--configurator-browser-url",
        default="",
        help="the configurator as the browser reaches it (a site value): the preset "
        "panel's Edit preset opens its embedded editor (the configurator lists this "
        "scanner's origin in GEECS_CONFIGURATOR_CORS_ORIGINS); empty hides it",
    )
    parser.add_argument(
        "--interlocks-url",
        default="",
        help="the GEECS-Interlocks server as this process reaches it (a site value, "
        "e.g. http://127.0.0.1:8600): the form's interlocks choice shows and "
        "switches its configuration; empty hides the choice",
    )
    parser.add_argument(
        "--logbook-url",
        default="",
        help="the logbook as this process reaches it (a site value, e.g. "
        "http://127.0.0.1:8400): the form's scan types come from it, and a typed "
        "scan's plots are posted through it when the scan ends; empty hides the choice",
    )
    parser.add_argument(
        "--control-room-browser-url",
        default="",
        help="the Control Room as the browser reaches it (a site value): the rail's "
        "Setups link opens its setups page, where a setup is applied; empty hides it",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="serve over an in-memory manager that runs scans by itself; contacts nothing",
    )
    parser.add_argument(
        "--demo-period", type=float, default=1.0, help="seconds per shot in demo mode"
    )
    parser.add_argument("--log-level", default="INFO", help="Python logging level")
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not args.demo and not args.experiment:
        parser.error("--experiment is required (or pass --demo)")

    from geecs_scanner.web import create_app

    service = build_service(
        experiment=args.experiment,
        identity=args.identity,
        demo=args.demo,
        demo_period=args.demo_period,
        portal_url=args.portal_url,
        configurator_url=args.configurator_url,
        configurator_browser_url=args.configurator_browser_url,
        interlocks_url=args.interlocks_url,
        logbook_url=args.logbook_url,
        control_room_browser_url=args.control_room_browser_url,
    )
    if not args.demo:
        service.warm_device_list()
    app = create_app(service, root_path=args.root_path)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level.lower())


if __name__ == "__main__":
    main()
