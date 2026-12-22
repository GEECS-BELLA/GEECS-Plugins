"""Which interlock configuration the GEECS-Interlocks server runs: listed, and switched on the operator's pick.

The interlock server (GEECS-Interlocks, a site value: ``--interlocks-url``)
runs one of the experiment's named configurations at a time. The scanner
asks it over HTTP with the standard library's client: ``GET /api/configs``
lists what is saved and what runs, and ``POST /api/reload`` with the
operator switches it. Nothing of the server is imported (a peer service).

A switch is not persistent on the server: a restart of the interlock
server returns it to the configuration its own unit names. Whether shots
are gated is the trigger profile's ``shot_gate`` and is not decided here.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from geecs_scanner.service.errors import ScannerError

#: ``(method, url, body) -> (status, body)``: one HTTP exchange.
Send = Callable[[str, str, Optional[bytes]], tuple[int, bytes]]

#: One round trip's bound (seconds): the server answers from memory or reloads one file.
TIMEOUT_S = 5.0


@dataclass(frozen=True)
class InterlockConfigs:
    """What the server runs now (``None``: nothing loaded) and the saved configurations' names, sorted."""

    running: Optional[str]
    saved: list[str] = field(default_factory=list)


class InterlockServer(Protocol):
    """The interlock server's configuration API (HTTP; an in-memory double in the demo)."""

    #: False when no server is configured: the page hides the choice.
    enabled: bool

    def configs(self) -> InterlockConfigs:
        """The running and saved configurations; ``peer_unreachable`` when the server does not answer, ``policy_refusal`` when it serves another experiment."""
        ...

    def switch(self, name: str, *, operator: str) -> str:
        """Run configuration *name* from now on; the server's message, or a :class:`ScannerError` when refused."""
        ...


class NoInterlockServer:
    """No interlock server configured: nothing is listed and nothing is switched."""

    enabled = False

    def configs(self) -> InterlockConfigs:
        """Refuse: there is no server to ask."""
        raise ScannerError("invalid_request", _NOT_CONFIGURED)

    def switch(self, name: str, *, operator: str) -> str:
        """Refuse: there is no server to switch."""
        raise ScannerError("invalid_request", _NOT_CONFIGURED)


_NOT_CONFIGURED = (
    "no interlock server is configured for this scanner: start it with "
    "--interlocks-url (the site's GEECS_SCANNER_EXTRA_ARGS)"
)


class HttpInterlockServer:
    """The interlock server's HTTP API, for a server of this scanner's experiment.

    A server that names another experiment is neither listed nor switched;
    one that names none (an older server, or one started on a bare file)
    cannot be told apart and is used as it is.

    Parameters
    ----------
    base_url : str
        The server as this process reaches it (``http://127.0.0.1:8600``).
    experiment : str
        This scanner's experiment; a server naming another is refused.
    timeout : float, optional
        Seconds per request.
    send : callable, optional
        The transport; the standard library's by default, a double in tests.
    """

    enabled = True

    def __init__(self, base_url: str, *, experiment: str, timeout: float = TIMEOUT_S, send: Optional[Send] = None):  # fmt: skip
        self.base_url = base_url.rstrip("/")
        self.experiment = experiment
        self.timeout = timeout
        self._send: Send = send or self._urllib

    def _urllib(self, method: str, url: str, data: Optional[bytes]) -> tuple[int, bytes]:  # fmt: skip
        request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})  # fmt: skip
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def _call(self, method: str, path: str, body: Optional[dict[str, Any]] = None) -> tuple[int, Any]:  # fmt: skip
        """One request; ``(status, json)``. A server that does not answer is ``peer_unreachable``."""
        url = f"{self.base_url}/api/{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        try:
            status, raw = self._send(method, url, data)
        except (urllib.error.URLError, OSError) as exc:
            raise ScannerError("peer_unreachable", f"the interlock server did not answer ({url}): {exc}") from exc  # fmt: skip
        try:
            return status, json.loads(raw or b"null")
        except ValueError:
            return status, raw.decode("utf-8", errors="replace")[:200]

    def configs(self) -> InterlockConfigs:
        """``GET /api/configs``: ``{"experiment": name | null, "running": name | null, "saved": [names]}``."""
        status, payload = self._call("GET", "configs")
        if status != 200 or not isinstance(payload, dict):
            raise ScannerError("peer_unreachable", f"the interlock server's configuration list answered {status}: {_message(payload)}")  # fmt: skip
        served = payload.get("experiment")
        if served and served != self.experiment:
            raise ScannerError(
                "policy_refusal",
                f"the interlock server at {self.base_url} serves experiment {served!r}, "
                f"not {self.experiment!r}: set this scanner's --interlocks-url "
                "to its own experiment's interlock server, or leave it out",
            )
        running = payload.get("running")
        saved = payload.get("saved") or []
        return InterlockConfigs(
            running=str(running) if running else None,
            saved=sorted(str(s) for s in saved if s),
        )

    def switch(self, name: str, *, operator: str) -> str:
        """``POST /api/reload`` with the operator: 200 switched, 409 refused (the old interlocks kept).

        The server is asked whose it is first, on every switch: another
        experiment's is never sent the reload.
        """
        self.configs()
        status, payload = self._call("POST", "reload", {"operator": operator, "config": name})  # fmt: skip
        message = _message(payload)
        if status == 200 and isinstance(payload, dict) and payload.get("ok"):
            return message or f"the interlock server now runs {name!r}"
        if status == 409:
            raise ScannerError("policy_refusal", f"the interlock server refused to switch to {name!r} and keeps its current interlocks: {message}")  # fmt: skip
        if status in (400, 415, 422):
            raise ScannerError("invalid_request", f"the interlock server refused the switch to {name!r}: {message}")  # fmt: skip
        raise ScannerError("peer_unreachable", f"the interlock server did not switch to {name!r} ({status}): {message}")  # fmt: skip


def _message(payload: Any) -> str:  # Any: a JSON answer of any shape
    """The server's ``message`` (its own shape) or ``detail`` (FastAPI's), else the payload."""
    if isinstance(payload, dict):
        return str(payload.get("message") or payload.get("detail") or "")
    return "" if payload is None else str(payload)
