"""The module client's pool: an orphaned connection is reclaimed (#1571; encode/httpcore#1093).

A request handed a newly created connection that gives up before using it (its
pool wait timing out in the same moment) leaves that connection in the pool:
never connected, never idle, owned by no request. httpcore 1.0.9 never removes
it; enough of them and every read fails ``PoolTimeout``. The tests hold the
request at that moment and cancel it, as upstream's own regression does.
"""

from __future__ import annotations

import anyio
import httpcore
import pytest
from httpcore._async import connection_pool

from geecs_control_room.module_client import ModuleClient, _ReclaimingPool


class _Connecting(httpcore.AsyncConnectionInterface):
    """A connection created for a request and never used: not idle, not closed, not available."""

    def __init__(self) -> None:
        self.closed = False

    async def handle_async_request(self, request: httpcore.Request) -> httpcore.Response:  # fmt: skip
        raise AssertionError("a request that gave up must not reach its connection")

    async def aclose(self) -> None:
        self.closed = True

    def can_handle_request(self, origin: httpcore.Origin) -> bool:
        return True

    def is_available(self) -> bool:
        return False

    def has_expired(self) -> bool:
        return False

    def is_idle(self) -> bool:
        return False

    def is_closed(self) -> bool:
        return False

    def info(self) -> str:
        return "CONNECTING"


async def _give_up_after_assignment(pool_class: type[httpcore.AsyncConnectionPool], monkeypatch: pytest.MonkeyPatch) -> tuple[list, _Connecting, bool]:  # fmt: skip
    """One request, handed a new connection, that gives up before using it: the pool's connections after, that connection, and whether it was closed then (before the pool's own close)."""
    assigned = anyio.Event()

    class Held(connection_pool.AsyncPoolRequest):
        async def wait_for_connection(self, timeout: float | None = None) -> httpcore.AsyncConnectionInterface:  # fmt: skip
            await super().wait_for_connection(timeout)
            assigned.set()
            await anyio.sleep_forever()
            raise AssertionError("the request must give up here")

    monkeypatch.setattr(connection_pool, "AsyncPoolRequest", Held)
    connection = _Connecting()

    class Pool(pool_class):
        def create_connection(self, origin: httpcore.Origin) -> httpcore.AsyncConnectionInterface:  # fmt: skip
            return connection

    async with Pool(max_connections=1) as pool:

        async def request() -> None:
            with pytest.raises(TimeoutError):
                with anyio.fail_after(0.05):
                    await pool.request("GET", "http://module.test/geecs/v1/devices")

        async with anyio.create_task_group() as group:
            group.start_soon(request)
            await assigned.wait()
        left, closed = list(pool.connections), connection.closed
    return left, connection, closed


async def test_an_orphaned_connection_is_reclaimed_and_closed(monkeypatch):
    left, _, closed = await _give_up_after_assignment(_ReclaimingPool, monkeypatch)
    assert left == []
    assert closed


async def test_httpcore_still_orphans_it_so_the_rule_is_still_needed(monkeypatch):
    """A tripwire: when this fails, an httpcore release fixed #1093; delete ``_ReclaimingPool`` and this file."""
    left, connection, closed = await _give_up_after_assignment(httpcore.AsyncConnectionPool, monkeypatch)  # fmt: skip
    assert left == [connection] and not closed, (
        "httpcore now reclaims orphaned connections (encode/httpcore#1093 fixed): "
        "delete _ReclaimingPool from module_client.py and this test file"
    )


async def test_the_client_reads_through_the_reclaiming_pool():
    """An httpx that builds its pool another way fails here, not silently in the lab."""
    client = ModuleClient("http://module.test", "k")
    try:
        assert type(client._http._transport._pool) is _ReclaimingPool
    finally:
        await client.aclose()
