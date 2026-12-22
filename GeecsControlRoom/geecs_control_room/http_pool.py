"""The Control Room's HTTP clients' transport: httpx's own, its pool unable to keep an orphaned connection.

httpcore 1.0.9 orphans a newly created connection when the request it was
handed gives up in that moment, for any reason (its pool wait timing out, its
task cancelled): never connected, never idle, owned by no request, never
removed. Each orphan holds a slot and no socket; at the pool's limit every
request fails ``PoolTimeout`` until a restart (#1571; encode/httpcore#1093,
open). A shorter pool timeout does not prevent it. Every client the Control
Room builds (the module's, Vole's, the camera frames', the scanner's) reads
through :func:`reclaiming_transport`.
"""

from __future__ import annotations

from typing import Any

import httpcore
import httpx


class ReclaimingPool(httpcore.AsyncConnectionPool):
    """httpcore's pool with one more cleanup rule: a connection that is not idle and that no request owns is closed.

    The rule is upstream's own fix (encode/httpcore#1094), applied in the same
    pass and under the same lock as the pool's other cleanup, its connections
    closed by the same caller. Delete this module once an httpcore release
    carries it (``tests/test_http_pool.py`` fails then).
    """

    def _assign_requests_to_connections(self) -> list[httpcore.AsyncConnectionInterface]:  # fmt: skip
        owned = {id(r.connection) for r in self._requests if r.connection is not None}
        orphans = [c for c in self._connections if not c.is_closed() and not c.is_idle() and id(c) not in owned]  # fmt: skip
        for connection in orphans:
            self._connections.remove(connection)
        return orphans + super()._assign_requests_to_connections()


def reclaiming_transport(**kwargs: Any) -> httpx.AsyncHTTPTransport:
    """Httpx's transport (``kwargs`` as ``AsyncHTTPTransport`` takes them), its pool a :class:`ReclaimingPool`.

    A client given a transport takes no proxy from the environment: every
    client here talks to a lab host directly.
    """
    transport = httpx.AsyncHTTPTransport(**kwargs)
    transport._pool.__class__ = ReclaimingPool  # the same state; one more rule
    return transport
