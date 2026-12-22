"""The CA gateway's restart, asked for over its own command PV.

The gateway builds what it serves from the GEECS DB once, at startup, so a
device or variable added there has no PVs until it restarts. Its
``[experiment:]cagateway:restart`` PV is that restart (GeecsCAGateway
``PV_CONTRACT.md``): the process exits and systemd relaunches it. Only the
environment reopen asks for it, between the close and the open, when no
plan can run. This is the scanner's only PV write.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import CancelledError
from typing import Any, Optional, Protocol

from geecs_scanner.service.ca_thread import CA_THREAD

logger = logging.getLogger(__name__)

#: The index of the restart PV's ``Restart`` state (``Idle`` is 0).
RESTART = 1
#: How long the relaunched gateway may take to answer (seconds): systemd waits
#: 10 s before the relaunch, then the gateway reads the DB and CA clients search again.
RETURN_TIMEOUT_S = 90.0
#: One CA round trip, and the pause between two reads while waiting.
READ_TIMEOUT_S = 1.5
POLL_S = 1.0
#: Slack when a fresh uptime is compared with the time since the put.
UPTIME_SLACK_S = 5.0


class Gateway(Protocol):
    """What the reopen asks of the gateway; the demo has its double."""

    def restart(self) -> tuple[bool, str]:
        """Restart it and wait for it to serve again: ``(True, what)``, or ``(False, why)``. Never raises."""


def is_new_process(
    uptime: Optional[float], before: float, elapsed: float, missed: bool
) -> bool:
    """Whether an uptime reading comes from the relaunched gateway, not the one on its way out.

    Lower than before the put; or, for a gateway that had only just
    started, no older than the put once a read has gone unanswered.
    """
    if uptime is None:
        return False
    return uptime < before or (missed and uptime <= elapsed + UPTIME_SLACK_S)


class CaGateway:
    """The experiment's gateway, over CA."""

    def __init__(self, experiment: str) -> None:
        self._experiment = experiment

    def restart(self) -> tuple[bool, str]:
        """Put ``Restart``, then read the gateway's uptime until the new process answers."""
        try:
            said: tuple[bool, str] | BaseException = CA_THREAD.run(
                self._outcome(), RETURN_TIMEOUT_S + 15.0
            )
        except (TimeoutError, CancelledError, RuntimeError) as exc:  # the CA loop
            said = exc
        if isinstance(said, BaseException):
            logger.warning("CA gateway restart failed: %r", said)
            return False, f"the CA gateway restart failed: {said!r}"
        return said

    async def _outcome(self) -> tuple[bool, str] | BaseException:
        """The restart's answer, or whatever it raised: the caller must go on to open the environment."""
        (said,) = await asyncio.gather(self._restart(), return_exceptions=True)
        return said

    async def _uptime(self, pv: str) -> Optional[float]:
        from aioca import caget

        result: Any = await caget(pv, timeout=READ_TIMEOUT_S, throw=False)
        return float(result) if getattr(result, "ok", False) else None

    async def _restart(self) -> tuple[bool, str]:
        from aioca import caput
        from geecs_core.pv_naming import gateway_status_pv

        uptime_pv = gateway_status_pv(self._experiment, "uptime")
        before = await self._uptime(uptime_pv)
        if before is None:
            return False, "the CA gateway does not answer, so it was not restarted"
        start = time.monotonic()
        # No put callback is waited for: the gateway may be gone before it answers.
        put: Any = await caput(
            gateway_status_pv(self._experiment, "restart"),
            RESTART,
            timeout=READ_TIMEOUT_S,
            throw=False,
        )
        if not getattr(put, "ok", False):
            return False, f"the CA gateway did not take the restart: {put}"
        missed = False
        while (elapsed := time.monotonic() - start) < RETURN_TIMEOUT_S:
            uptime = await self._uptime(uptime_pv)
            if is_new_process(uptime, before, elapsed, missed):
                return True, f"the CA gateway restarted ({elapsed:.0f} s)"
            missed = missed or uptime is None
            await asyncio.sleep(POLL_S)
        return False, (
            "the CA gateway was told to restart and has not answered since "
            f"({RETURN_TIMEOUT_S:.0f} s)"
        )
