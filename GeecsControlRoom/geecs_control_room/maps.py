"""One map of a live wavefront, read over Channel Access by this server: read only, at the PVs the module names.

``GET /api/devices/{name}/map?of=<role>`` serves the HASO page
(``device_haso.html``): one array of values over the sensor, of the live
wavefront or of LIFT (``GeecsLiveAnalysis/WAVEFRONT_CONTRACT.md``). A LIFT
map is 680 × 504 values and a page shows one at a time, so a map is asked
alone, sent as bytes, and sent again only when it changed; the family marks
the maps ``read: never`` and ``/arrays``, which reads every on-request array
as JSON, has none of them.

- **200**: float32 little-endian, gzip framed, row 0 first, NaN where a
  point has no value; headers ``X-Map-Columns``, ``X-Map-Rows``,
  ``X-Map-Shot`` = the id of the frame the map is of, ``X-Map-Revision`` =
  the revision of the settings it was computed with, and ``ETag``.
- **304** on an ``If-None-Match`` naming the held ``ETag``.
- **404** when ``of`` is no map of the family's or the module names none of
  its roles; **503** with words when the IOC is silent or the map does not
  fill its grid.

A map is known by its frame's id, its settings' revision and the time its
analysis took: the IOC posts the three after the maps, and LIFT asked twice
about one frame, under new settings, leaves the first as it was. Reads: one in
flight per device and map, held ``MAP_HOLD_S`` and shared by every viewer.
Those three scalars first; unmoved, the held map is served. Else the map and
its grid, then the three again; moved meanwhile, the map is read once more and
carries the second three. A map read in the moment between its post and its
id's is served under the id before it, until the next read puts that right.
No write ever leaves this module.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from geecs_control_room.images import (
    Images,
    Shared,
    Unavailable,
    etag_matches,
    gzip_frame,
)
from geecs_control_room.module_client import ModuleClient

#: A map is held and shared this long (at most 2 Hz per map, however many viewers poll).
MAP_HOLD_S = 0.5
#: The family's map roles (GEECS-Schemas' ``live_wavefront``), without and with LIFT's prefix.
MAP_ROLES = ("phase_map", "raw_phase_map", "intensity_map", "slopes_x_map", "slopes_y_map")  # fmt: skip
LIFT = "lift_"


@dataclass(frozen=True)
class MapPvs:
    """The PVs one map is read at: the array, its grid, its frame's id, its settings' revision and the time its analysis took."""

    values: str
    columns: str
    rows: str
    shot: str
    revision: str
    took: str


@dataclass(frozen=True)
class WavefrontMap:
    """One map as served: the gzip body, its grid, its frame's id, its settings' revision and its tag."""

    body: bytes
    columns: int
    rows: int
    shot: int
    revision: int
    tag: str


def map_pvs(roles: dict[str, dict[str, Any]], of: str, name: str) -> MapPvs:
    """The map's PVs, from the module's device route.

    Raises
    ------
    Unavailable
        404 when *of* is no map role, or the module names none of the roles it is read with.
    """
    group = LIFT if of.startswith(LIFT) else ""
    if of.removeprefix(LIFT) not in MAP_ROLES:
        raise Unavailable(404, f"{of!r} is no wavefront map: they are {', '.join(MAP_ROLES)}, each also {LIFT}…")  # fmt: skip
    wanted = [of, *(group + r for r in ("map_x", "map_y", "unique_id", "revision", "analysis_time"))]  # fmt: skip
    missing = [r for r in wanted if r not in roles]
    if missing:
        raise Unavailable(404, f"the module names no {', '.join(missing)} role{'s' * (len(missing) > 1)} for {name}")  # fmt: skip
    return MapPvs(*(roles[r]["pv"] for r in wanted))


class Maps:
    """Every live wavefront's maps, shared by their viewers; PV names from the module, through :class:`Images`' cache."""

    def __init__(self, images: Images, clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        self._images, self._ca, self._clock = images, images.ca, clock
        self._sources: dict[MapPvs, Shared[WavefrontMap]] = {}
        self._held: dict[MapPvs, WavefrontMap] = {}

    async def map(self, module: ModuleClient, name: str, of: str) -> WavefrontMap:
        """The newest map of role *of*, shared by every viewer within ``MAP_HOLD_S``."""
        pvs = map_pvs(await self._images.roles(module, name), of, name)
        source = self._sources.get(pvs)
        if source is None:
            source = self._sources[pvs] = Shared(lambda: self._read(pvs), MAP_HOLD_S, self._clock)  # fmt: skip
        return await source.get()

    async def _identity(self, pvs: MapPvs) -> tuple[int, int, str]:
        """The frame's id, its settings' revision, and the tag that names this map of it."""
        try:
            shot, revision, took = await asyncio.gather(*(self._ca.scalar(pv) for pv in (pvs.shot, pvs.revision, pvs.took)))  # fmt: skip
            return int(shot), int(revision), f"{int(shot)}-{int(revision)}-{took:.3f}"
        except Exception as exc:  # any CA failure: said, never a 500
            raise Unavailable(503, f"the map's frame could not be read: {exc}") from exc  # fmt: skip

    async def _values(self, pvs: MapPvs) -> tuple[np.ndarray, int, int]:
        try:
            (values,), columns, rows = await asyncio.gather(self._ca.floats([pvs.values]), self._ca.scalar(pvs.columns), self._ca.scalar(pvs.rows))  # fmt: skip
            return np.ravel(values), int(columns), int(rows)
        except Exception as exc:  # any CA failure: said, never a 500
            raise Unavailable(503, f"the map could not be read: {exc}") from exc  # fmt: skip

    async def _read(self, pvs: MapPvs) -> WavefrontMap:
        known = await self._identity(pvs)
        held = self._held.get(pvs)
        if held is not None and held.tag == known[2]:
            return held  # the same map: three scalar reads, no array
        values, columns, rows = await self._values(pvs)
        after = await self._identity(pvs)
        # a frame landed mid-read: read once more, and named by the second three
        if after != known:
            known = after
            values, columns, rows = await self._values(pvs)
        if columns < 1 or rows < 1 or values.size != columns * rows:
            raise Unavailable(503, f"shape disagrees: {values.size} values for {columns} × {rows} points")  # fmt: skip
        body = await asyncio.to_thread(gzip_frame, values.astype("<f4", copy=False))
        read = self._held[pvs] = WavefrontMap(body, columns, rows, *known)
        return read


def router(maps: Maps) -> APIRouter:
    """One map, read only."""
    r = APIRouter()

    @r.get("/api/devices/{name}/map")
    async def wavefront_map(request: Request, name: str, of: Optional[str] = None) -> Response:  # fmt: skip
        try:
            m = await maps.map(request.app.state.module, name, of or MAP_ROLES[0])
        except Unavailable as exc:
            return JSONResponse({"code": "unavailable", "detail": exc.detail}, status_code=exc.status)  # fmt: skip
        etag = f'"{m.tag}"'
        headers = {"Cache-Control": "no-store", "ETag": etag}
        if etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
        headers |= {"Content-Encoding": "gzip", "X-Map-Columns": str(m.columns), "X-Map-Rows": str(m.rows), "X-Map-Shot": str(m.shot), "X-Map-Revision": str(m.revision)}  # fmt: skip
        return Response(m.body, media_type="application/octet-stream", headers=headers)  # fmt: skip

    return r
