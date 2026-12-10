"""The GEECS device module's routes on Canopy (``/geecs/v1``), over HTTP.

A thin client: the module's answers pass through as it gave them, its
``{"code", "detail"}`` envelope included, so the page shows the module's
own words. A put is sent once and never retried: a timeout is not a
refusal, and only the module's journal knows whether it went out.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpcore
import httpx

#: A put: long enough for a settling move (the module waits up to 30 s for its callback).
#: A read: milliseconds from memory, longer on the module's reload tick (a slow configs
#: share); two reads in sequence (the home's lists) must still finish inside the page's
#: own timeout (1.5 x its 2 s poll), so a slow device reaches the page as ``unread``,
#: not as a page that gave up. A reload over 1.4 s reads unknown for that poll.
PUT_TIMEOUT_S, READ_TIMEOUT_S = 45.0, 1.4
#: A run's start: the module pre-checks every step (a describe per set) before it answers.
RUN_TIMEOUT_S = 10.0


#: The device route's ``source`` of a GEECS DB device (the CA gateway's): its family is its DB device type, never a family file.
GATEWAY = "gateway"


class _ReclaimingPool(httpcore.AsyncConnectionPool):
    """httpcore's pool with one more cleanup rule: a connection that is not idle and that no request owns is closed.

    httpcore 1.0.9 orphans a newly created connection when the request it was
    handed gives up in the same moment (its pool wait timing out): never
    connected, never idle, never reclaimed, it holds a slot and no socket.
    Under a busy screen the orphans reached the pool's limit and every read
    failed ``PoolTimeout`` until a restart (#1571; encode/httpcore#1093). The
    rule is upstream's own fix (encode/httpcore#1094), applied in the same pass
    and under the same lock as the pool's other cleanup; delete this class once
    an httpcore release carries it (``test_module_client`` fails then).
    """

    def _assign_requests_to_connections(self) -> list[httpcore.AsyncConnectionInterface]:  # fmt: skip
        owned = {id(r.connection) for r in self._requests if r.connection is not None}
        orphans = [c for c in self._connections if not c.is_closed() and not c.is_idle() and id(c) not in owned]  # fmt: skip
        for connection in orphans:
            self._connections.remove(connection)
        return orphans + super()._assign_requests_to_connections()


def _transport() -> httpx.AsyncHTTPTransport:
    """Httpx's transport with every setting it chose, its pool given the orphan rule (``_ReclaimingPool``)."""
    transport = httpx.AsyncHTTPTransport()
    transport._pool.__class__ = _ReclaimingPool  # the same state; one more rule
    return transport


class ModuleUnavailable(Exception):
    """The module could not be reached, or answered with something that is not JSON."""


class ModuleClient:
    """Reads and puts through ``/geecs/v1`` with the display's read key."""

    def __init__(
        self,
        canopy_url: str,
        read_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=canopy_url.rstrip("/") + "/geecs/v1",
            headers={"X-API-Key": read_key},
            timeout=READ_TIMEOUT_S,
            transport=transport or _transport(),
        )

    async def _send(self, method: str, path: str, **kw: Any) -> tuple[int, Any]:
        try:
            r = await self._http.request(method, path, **kw)
            return r.status_code, r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ModuleUnavailable(f"{method} {path}: {exc!r}") from exc

    async def get(self, path: str, timeout: float | None = None, **params: Any) -> tuple[int, Any]:  # fmt: skip
        """``GET /geecs/v1<path>``: the module's status and body (``timeout``: the read's own, else ``READ_TIMEOUT_S``)."""
        kw = {"timeout": timeout} if timeout else {}
        return await self._send("GET", path, params=params or None, **kw)

    async def devices(self) -> tuple[int, Any]:
        """The roster: ``{experiment, devices: [{name, family, source, prefix, axes, state}]}``."""
        return await self.get("/devices")

    async def device(self, name: str, timeout: float | None = None) -> tuple[int, Any]:  # fmt: skip
        """One device: its state, heartbeat and every role with its verdict (``timeout``: the read's own)."""
        return await self.get(f"/devices/{quote(name, safe='')}", timeout=timeout)

    async def journal(self, entries: int = 50) -> tuple[int, Any]:
        """The newest journal rows, oldest first."""
        return await self.get("/journal", entries=entries)

    async def put(self, name: str, body: dict[str, Any]) -> tuple[int, Any]:
        """One write, sent once: ``{role, axis?, value, operator, confirm?}``."""
        path = f"/devices/{quote(name, safe='')}/put"
        return await self._send("POST", path, json=body, timeout=PUT_TIMEOUT_S)

    async def post(self, path: str, body: dict[str, Any], timeout: float = RUN_TIMEOUT_S) -> tuple[int, Any]:  # fmt: skip
        """``POST /geecs/v1<path>``, sent once: an action run's start or stop."""
        return await self._send("POST", path, json=body, timeout=timeout)

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self._http.aclose()
