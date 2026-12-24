"""Entry point: ``python -m geecs_mcp`` runs the server.

Transports:

- ``stdio`` (default) — the per-machine mode: osprey's ``profile.yml``
  ``command:`` launches this process per session.
- ``http`` — the central-deployment mode (one server on the qserver
  box, every osprey machine's profile points ``url:`` at it; see
  ``deploy/DEPLOYMENT.md``).  Interim posture matches the manager: no
  transport auth, lab-network-internal (#660 covers the fleet-wide
  answer).
"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger("geecs_mcp.main")


def main() -> None:
    """Parse transport options and run the server."""
    parser = argparse.ArgumentParser(description="GEECS MCP server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="stdio (per-session process, default) or http (central service)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="http bind host")
    parser.add_argument("--port", type=int, default=8100, help="http bind port")
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="the read tools and the look tools (IOC hosts over ssh included), no write or halt; stdio alone",
    )
    args = parser.parse_args()
    if args.read_only and args.transport != "stdio":
        # http has no authentication: whoever reaches it would read the hosts
        parser.error("--read-only is served over stdio alone")
    logging.basicConfig(level=logging.INFO)
    from geecs_mcp.server import create_read_only_server, create_server

    server = create_read_only_server() if args.read_only else create_server()
    if args.transport == "http":
        server.run(transport="http", host=args.host, port=args.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
