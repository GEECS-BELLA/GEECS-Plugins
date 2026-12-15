"""Read-only CA access for plots, traces and analysis samples.

PV names come from the module device route, cached for ROUTE_TTL_S.
"""

from __future__ import annotations

import asyncio
import math
import time
import zlib
from collections.abc import Awaitable, Callable
from typing import Any, Generic, Optional, Protocol, TypeVar

import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from geecs_control_room.module_client import GATEWAY, ModuleClient, ModuleUnavailable

#: The module's device route is reused this long (the roster's own cadence).
ROUTE_TTL_S = 10.0
#: The plots' arrays are read at most this often per device.
ARRAYS_EVERY_S = 0.5
CA_TIMEOUT_S = 3.0

T = TypeVar("T")


class Unavailable(Exception):
    """The route cannot serve: ``status`` (404 the module names no such thing, 503 a source is silent) and why."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


class Ca(Protocol):
    """The CA reads this module makes."""

    async def text(self, pv: str) -> str:
        """``pv`` read as a char string (for example, an analysis layout)."""
        ...

    async def arrays(self, pvs: list[str]) -> list[list[float]]:
        """Each of ``pvs`` read as numbers, in order."""
        ...

    async def scalar(self, pv: str) -> float:
        """``pv`` read as one number (a counter, the full scale)."""
        ...

    async def floats(self, pvs: list[str], count: Optional[int] = None) -> list[np.ndarray]:  # fmt: skip
        """Each of ``pvs`` as float32 (``DBR_FLOAT``), in order (its first ``count`` values only, when given): a trace and its axis."""
        ...

    async def stamped(self, pv: str) -> tuple[list[float], Optional[float]]:
        """``pv`` read as numbers with the record's own time (Unix seconds): a live analysis's sample."""
        ...


class AiocaCa:
    """:class:`Ca` over aioca, imported on first use (libca reads ``EPICS_CA_*`` then)."""

    async def text(self, pv: str) -> str:
        """``pv`` as a char string."""
        import aioca

        return str(await aioca.caget(pv, datatype=aioca.DBR_CHAR_STR, timeout=CA_TIMEOUT_S))  # fmt: skip

    async def arrays(self, pvs: list[str]) -> list[list[float]]:
        """Each of ``pvs`` as numbers."""
        import aioca

        values = await aioca.caget(pvs, timeout=CA_TIMEOUT_S)
        return [[float(x) for x in v] for v in values]

    async def scalar(self, pv: str) -> float:
        """``pv`` as one number."""
        import aioca

        return float(await aioca.caget(pv, timeout=CA_TIMEOUT_S))

    async def floats(self, pvs: list[str], count: Optional[int] = None) -> list[np.ndarray]:  # fmt: skip
        """Each of ``pvs`` asked as ``DBR_FLOAT`` (count 0: the IOC's current length)."""
        import aioca

        values = await aioca.caget(pvs, datatype=np.float32, count=count or 0, timeout=CA_TIMEOUT_S)  # fmt: skip
        return [np.asarray(v, dtype=np.float32) for v in values]

    async def stamped(self, pv: str) -> tuple[list[float], Optional[float]]:
        """``pv`` as numbers (count 0: the IOC's current length) and its record's timestamp (``FORMAT_TIME``)."""
        import aioca

        value = await aioca.caget(pv, format=aioca.FORMAT_TIME, timeout=CA_TIMEOUT_S)
        return [float(x) for x in np.atleast_1d(value)], float(value.timestamp)


class Shared(Generic[T]):
    """One value read for everyone: reused within ``every`` of the read's start, one read in flight.

    The read runs as a task of its own that every caller awaits through a
    shield, so a viewer going away never cancels the read the others wait
    for. A failure is not kept: the next caller reads again.
    """

    def __init__(self, read: Callable[[], Awaitable[T]], every: float, clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        self._read, self._every, self._clock = read, every, clock
        self._value: Optional[T] = None
        self._at = -math.inf
        self._task: Optional[asyncio.Task[T]] = None

    async def get(self) -> T:
        """The held value while young enough, else the one read in flight."""
        if self._value is not None and self._clock() - self._at < self._every:
            return self._value
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run(self._clock()))  # fmt: skip
            self._task.add_done_callback(lambda t: None if t.cancelled() else t.exception())  # fmt: skip
        return await asyncio.shield(self._task)

    async def _run(self, asked: float) -> T:
        try:
            value = await self._read()
            self._value, self._at = value, asked
            return value
        finally:
            self._task = None


def gzip_frame(frame: np.ndarray) -> bytes:
    """Gzip framing at level 1 (``wbits=31``): what a browser's ``Content-Encoding: gzip`` decodes."""
    z = zlib.compressobj(1, zlib.DEFLATED, 31)
    return z.compress(frame) + z.flush()


def _finite(values: list[float]) -> list[Optional[float]]:
    """The values with NaN and ±inf as ``None``: the browser's ``JSON.parse`` rejects them."""
    return [v if math.isfinite(v) else None for v in values]


class Images:
    """Every camera's plot arrays, each shared by its viewers; the module's PV names, cached."""

    def __init__(self, ca: Ca, clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        self._ca, self._clock = ca, clock
        self._routes: dict[str, Shared[dict[str, dict[str, Any]]]] = {}
        self._good: dict[str, dict[str, dict[str, Any]]] = {}
        self._family: dict[str, Optional[str]] = {}
        self._arrays: dict[tuple[str, tuple[str, ...]], Shared[dict[str, Any]]] = {}

    async def roles(self, module: ModuleClient, name: str) -> dict[str, dict[str, Any]]:  # fmt: skip
        """The device's roles by name as the module's device route gave them (at most ``ROUTE_TTL_S`` old).

        One read in flight per device, shared by every waiter (a slow module
        holds up only its own device's first viewers, never another camera).
        While the module is silent or failing, the last good answer is served
        and held for another ``ROUTE_TTL_S``: PV names do not change between
        reads, and a frame from a healthy IOC need not wait on the module. Any
        other 4xx (off the roster, the key refused) forgets it.
        """
        source = self._routes.get(name)
        if source is None:
            source = self._routes[name] = Shared(lambda: self._read_roles(module, name), ROUTE_TTL_S, self._clock)  # fmt: skip
        return await source.get()

    async def _read_roles(self, module: ModuleClient, name: str) -> dict[str, dict[str, Any]]:  # fmt: skip
        good = self._good.get(name)
        try:
            status, body = await module.device(name)
        except ModuleUnavailable as exc:
            if good is not None:
                return good
            raise Unavailable(503, f"the module did not answer: {exc}") from exc
        if status == 404:
            self._good.pop(name, None)
            raise Unavailable(404, f"{name} is not on the module's roster")
        if status != 200 or not isinstance(body, dict):
            if status >= 500 and good is not None:  # the module failing: as silent
                return good
            if (
                status < 500
            ):  # a refusal (the key revoked): forgotten, as the page's denied pane
                self._good.pop(name, None)
            raise Unavailable(503, f"the module answered {status} for {name}")
        roles = {r["role"]: r for r in body.get("roles") or [] if r.get("pv") and not r.get("axis")}  # fmt: skip
        # the source decides first: a DB device's family is its DB device type, never looked up as a family file
        family = None if body.get("source") == GATEWAY else body.get("family")
        self._good[name], self._family[name] = roles, family
        return roles

    @property
    def ca(self) -> Ca:
        """The CA transport, shared with the trace route."""
        return self._ca

    def family(self, name: str) -> Optional[str]:
        """The device's family template as the module's device route last named it (after :meth:`roles`); ``None`` for a DB device."""
        return self._family.get(name)

    async def arrays(self, module: ModuleClient, name: str) -> dict[str, Any]:
        """Every ``read: on_request`` role of type ``array`` by role name, and the PVs read.

        An on-request scalar (a raw frame's geometry and counter, read with the
        frame) is not an array of the page's; the raw frame itself is ``read:
        never`` and read by the browser from the camera relay.
        """
        pvs = {r: e["pv"] for r, e in (await self.roles(module, name)).items() if e.get("read") == "on_request" and e.get("type") == "array"}  # fmt: skip
        if not pvs:
            raise Unavailable(404, f"the module names no on-request array for {name}")
        key = (name, tuple(sorted(pvs.items())))
        source = self._arrays.get(key)
        if source is None:
            source = self._arrays[key] = Shared(lambda: self._read_arrays(pvs), ARRAYS_EVERY_S, self._clock)  # fmt: skip
        return await source.get()

    async def _read_arrays(self, pvs: dict[str, str]) -> dict[str, Any]:
        try:
            values = await self._ca.arrays(list(pvs.values()))
        except Exception as exc:  # any CA failure: said, never a 500
            raise Unavailable(503, f"the arrays could not be read: {exc}") from exc
        return {"arrays": {r: _finite(v) for r, v in zip(pvs, values)}, "pvs": pvs}


def etag_matches(if_none_match: Optional[str], etag: str) -> bool:
    """Whether ``If-None-Match`` names ``etag`` (weak comparison, a list, or ``*``), RFC 9110 § 13.1.2."""
    if not if_none_match:
        return False
    tags = {t.strip().removeprefix("W/") for t in if_none_match.split(",")}
    return "*" in tags or etag in tags


def router(images: Images) -> APIRouter:
    """The camera plot arrays, read only."""
    r = APIRouter()

    def refused(exc: Unavailable) -> JSONResponse:
        return JSONResponse({"code": "unavailable", "detail": exc.detail}, status_code=exc.status)  # fmt: skip

    @r.get("/api/devices/{name}/frame-relay")
    async def frame_relay(request: Request, name: str) -> JSONResponse:
        """Resolve a camera by its registered relay name for an embedded viewer."""
        url = request.app.state.settings.frame_relays.get(name)
        if not url:
            return JSONResponse(
                {"detail": "No frame relay configured"}, status_code=404
            )
        return JSONResponse({"url": url})

    @r.get("/api/devices/{name}/arrays")
    async def arrays(request: Request, name: str) -> Any:
        try:
            return await images.arrays(request.app.state.module, name)
        except Unavailable as exc:
            return refused(exc)

    return r
