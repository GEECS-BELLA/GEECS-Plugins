"""One live readback over the CA gateway — what the device reports, not the setpoint.

The gateway serves ``[expt:]device:variable`` as the readback and ``:SP``
as the request (GeecsCAGateway ``PV_CONTRACT.md``).  The movable panel
shows the readback: the setpoint echo the Qt console displayed as "set" is
deliberately not what this reads.  Names come from
:func:`geecs_core.pv_naming.pv_name`; the read is one ``aioca.caget`` on
the web app's own event loop — the service's one ``async`` path, and it
must stay free of blocking calls (no DB, no lock) because ``/api/events``
shares that loop.  A native IOC's axis (the registry's, not the
gateway's) reads at its own verbatim PV — a supply's ``<prefix>current``,
a motor axis's ``<prefix>m1.RBV`` — looked up in the native settables'
map (:mod:`.native_settables`).  aioca keeps a channel cache per loop, so this loop's
channels are separate from the preflight's daemon-thread loop; both work.
``EPICS_CA_ADDR_LIST`` is exported by ``geecs_bluesky`` at import, which
the real backend imports at startup.
"""

from __future__ import annotations

import time
from typing import Optional, Protocol

from geecs_scanner.service.errors import ScannerError
from geecs_scanner.service.models import ReadbackOut

#: One CA round trip; the gateway answers a served PV well inside this.
CA_TIMEOUT_S = 1.5


class NativeReadbackPvs(Protocol):
    """Which ``device:variable`` is a native IOC's axis, and its readback PV (``None``: not one)."""

    async def readback_pv(self, device: str, variable: str) -> Optional[str]:
        """The verbatim PV (a motor axis's ``.RBV``), or ``None``."""


class ReadbackSource(Protocol):
    """Where a readback comes from: the gateway in production, the fake manager in demo."""

    async def read(
        self, device: str, variable: str, *, units: str = "", word: bool = False
    ) -> ReadbackOut:
        """The current value of ``device:variable`` and how old it is; *word* reads it as text."""


def parse_device_variable(name: str) -> tuple[str, str]:
    """Split a canonical ``Device:Variable`` (the schema's rule); refuse anything else."""
    from geecs_schemas import split_device_variable

    try:
        return split_device_variable(name.strip())
    except ValueError as exc:
        raise ScannerError(
            "invalid_request", f"{name!r} is not a Device:Variable name"
        ) from exc


class CaReadback:
    """The gateway's readback PV, read once per call."""

    def __init__(
        self,
        experiment: str,
        *,
        timeout: float = CA_TIMEOUT_S,
        native: Optional[NativeReadbackPvs] = None,
    ) -> None:
        self._experiment = experiment
        self._timeout = timeout
        self._native = native

    def pv(self, device: str, variable: str) -> str:
        """The readback PV name the gateway serves for ``device:variable``."""
        from geecs_core.pv_naming import pv_name

        return pv_name(self._experiment, device, variable)

    async def read(
        self, device: str, variable: str, *, units: str = "", word: bool = False
    ) -> ReadbackOut:
        """One ``caget`` of the readback PV; ``ok`` is false when the gateway does not answer.

        With *word*, the reading is the PV as a string (an enum's state
        name) in ``text``, ``value`` unset: a setup that writes a word is
        compared with one.
        """
        from aioca import FORMAT_TIME, caget

        native = (
            await self._native.readback_pv(device, variable) if self._native else None
        )
        pv = native or self.pv(device, variable)
        out = ReadbackOut(variable=f"{device}:{variable}", pv=pv, units=units, ok=False)
        extra = {}
        if word:
            from aioca import DBR_STRING

            extra["datatype"] = DBR_STRING
        result = await caget(
            pv, format=FORMAT_TIME, timeout=self._timeout, throw=False, **extra
        )
        if not getattr(result, "ok", False):
            source = "its IOC" if native else "the gateway"
            out.detail = f"{pv}: no answer from {source} within {self._timeout:g} s"
            return out
        if word:
            out.text, out.ok = str(result), True
            return out
        try:
            out.value = float(result)
        except (TypeError, ValueError):
            out.detail, out.not_numeric = f"{pv}: not a number ({result!r})", True
            return out
        # The CA metadata stamp: the gateway's last update of the channel (a
        # channel it has never updated carries its creation time, so the age
        # reads as gateway uptime — liveness is the device's CONNECTED PV,
        # not this stamp).
        stamp = float(getattr(result, "timestamp", 0.0) or 0.0)
        out.timestamp = stamp or None
        out.age_s = max(0.0, time.time() - stamp) if stamp else None
        out.ok = True
        return out
