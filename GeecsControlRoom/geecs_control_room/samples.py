"""A live analysis's sample, read over Channel Access by this server: read only, at the PVs the module names.

``GET /api/devices/{name}/sample`` serves the live-analysis page
(``device_live_analysis.html``): one frame's values as the GeecsLiveAnalysis
IOC posts them (``GeecsLiveAnalysis/PV_CONTRACT.md``, "The sample"), **named
by the IOC itself**. The family (GEECS-Schemas' ``live_analysis``) names the
records every instance serves and never an instance's outputs, so the names
are read here from ``SampleLayout_RBV`` beside ``Sample_RBV``, never from the
registry. Hare does not carry the waveform.

- **200** JSON: ``names`` (the layout, comma-split; element 0 the frame's
  id, element 1 its flags), ``values`` (the sample, NaN and ±inf as
  ``null``; the layout is append-only, so either may be the longer and the
  page names an element by its index), ``stamp`` (the sample record's own
  time in Unix seconds: the frame's, never the moment it was read;
  ``null`` when the IOC gave none, or the EPICS epoch of a record never
  processed with a time: the IOC's sample before its first frame),
  ``stream`` (``Stream_RBV``) and
  ``source`` (the device that stream comes from, ``{name, kind}``, ``kind``
  ``None`` for a device no page draws; ``null`` when the module's roster names
  none: the device whose roster ``prefix`` begins the stream PV, the longest
  such, never the analysis itself).
- **404** when the module names no ``sample``, ``sample_layout`` or
  ``stream`` role; **503** with words when the sample or its names cannot
  be read.

Reads: the sample (with its stamp), the layout and the stream in one
batch, held ``SAMPLE_HOLD_S`` and shared by every viewer. The roster is read
at most every ``ROUTE_TTL_S``, shared; the module silent or an older module
whose roster carries no ``prefix``, there is no source and never an error.
No write ever leaves this module.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from geecs_control_room.device_pages import roster_kind, roster_of
from geecs_control_room.images import (
    ROUTE_TTL_S,
    Images,
    Shared,
    Unavailable,
    _finite,
)
from geecs_control_room.module_client import ModuleClient

#: A sample is held and shared this long (at most 2 Hz per analysis, however many viewers poll).
SAMPLE_HOLD_S = 0.5
#: The CA time of a record never processed with a time of its own (TIME 0, the EPICS epoch, in Unix seconds):
#: the IOC's sample before its first frame (``PINI``, ``TSE=-2``) carries it, and it is no frame's stamp.
EPICS_EPOCH_S = 631152000.0
#: The roles the route reads: the family's names for the IOC's sample, its names and its stream.
SAMPLE_ROLES = ("sample", "sample_layout", "stream")


def names_of(layout: str) -> list[str]:
    """The sample layout's element names, in order: ``SampleLayout_RBV`` comma-split, each trimmed."""
    return [n.strip() for n in layout.split(",")] if layout.strip() else []


def source_of(stream: str, roster: list[dict[str, Any]], own: str) -> Optional[dict[str, Any]]:  # fmt: skip
    """The roster device the stream PV comes from: the one whose ``prefix`` begins it, the longest; never ``own``.

    A prefix ends in ``:``, so one device's prefix is never a mere
    beginning of another's name. ``kind`` is the page's kind word
    (``settables`` for a DB device), ``None`` for a family no page draws.
    """
    best: Optional[dict[str, Any]] = None
    for d in roster:
        prefix = d.get("prefix")
        if not prefix or d.get("name") == own or not stream.startswith(prefix):
            continue
        if best is None or len(prefix) > len(best["prefix"]):
            best = d
    if best is None:
        return None
    return {"name": best["name"], "kind": roster_kind(best)}


@dataclass(frozen=True)
class Sample:
    """One sample as served (JSON-safe)."""

    names: list[str]
    values: list[Optional[float]]
    stamp: Optional[float]
    stream: str


class Samples:
    """Every live analysis's sample, shared by its viewers; PV names from the module, through :class:`Images`' cache."""

    def __init__(self, images: Images, clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        self._images, self._ca, self._clock = images, images.ca, clock
        self._sources: dict[tuple[str, tuple[str, ...]], Shared[Sample]] = {}
        self._roster: Optional[Shared[list[dict[str, Any]]]] = None

    async def sample(self, module: ModuleClient, name: str) -> dict[str, Any]:
        """The latest sample of ``name`` and the device its stream comes from."""
        roles = await self._images.roles(module, name)
        missing = [r for r in SAMPLE_ROLES if r not in roles]
        if missing:
            raise Unavailable(404, f"the module names no {', '.join(missing)} role{'s' * (len(missing) > 1)} for {name}")  # fmt: skip
        pvs = tuple(roles[r]["pv"] for r in SAMPLE_ROLES)
        key = (name, pvs)
        source = self._sources.get(key)
        if source is None:
            source = self._sources[key] = Shared(lambda: self._read(pvs), SAMPLE_HOLD_S, self._clock)  # fmt: skip
        got = await source.get()
        found = source_of(got.stream, await self._roster_of(module), name) if got.stream else None  # fmt: skip
        return {"names": got.names, "values": got.values, "stamp": got.stamp, "stream": got.stream, "source": found}  # fmt: skip

    async def _read(self, pvs: tuple[str, ...]) -> Sample:
        sample_pv, layout_pv, stream_pv = pvs
        try:
            (values, stamp), layout, stream = await asyncio.gather(self._ca.stamped(sample_pv), self._ca.text(layout_pv), self._ca.text(stream_pv))  # fmt: skip
        except Exception as exc:  # any CA failure: said, never a 500
            raise Unavailable(503, f"the sample ({sample_pv}) or its names could not be read: {exc}") from exc  # fmt: skip
        stamp = stamp if stamp is not None and math.isfinite(stamp) and stamp > EPICS_EPOCH_S else None  # fmt: skip
        return Sample(names_of(layout), _finite(values), stamp, stream.strip())

    async def _roster_of(self, module: ModuleClient) -> list[dict[str, Any]]:
        if self._roster is None:
            self._roster = Shared(lambda: self._read_roster(module), ROUTE_TTL_S, self._clock)  # fmt: skip
        return await self._roster.get()

    async def _read_roster(self, module: ModuleClient) -> list[dict[str, Any]]:
        roster, _ = await roster_of(module)
        return roster or []  # the module silent: no source, never an error


def router(samples: Samples) -> APIRouter:
    """The sample, read only."""
    r = APIRouter()

    @r.get("/api/devices/{name}/sample")
    async def sample(request: Request, name: str) -> Any:
        try:
            body = await samples.sample(request.app.state.module, name)
        except Unavailable as exc:
            return JSONResponse({"code": "unavailable", "detail": exc.detail}, status_code=exc.status)  # fmt: skip
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    return r
