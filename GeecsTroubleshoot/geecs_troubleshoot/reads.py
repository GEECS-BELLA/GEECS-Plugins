"""Every read of another service. Read only by construction: the client refuses any method but GET.

The Control Room, the scanner and Canopy take writes with no password on the
same hosts, so "this service only reads" is held here and not in each check:
``GetOnly`` is the transport under the one client the checks are given.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import time
from typing import Any, Optional
from urllib.parse import quote

import httpx
import yaml
from geecs_schemas import PANEL_DEVICES_FILENAME, PanelDevices, load_families

from geecs_troubleshoot.settings import Experiment, Settings

# Any: each value is another service's JSON answer.
Answer = dict[str, Any]

#: The front page's state takes the Control Room a read per device when its own copy is old.
STATE_TIMEOUT_S, READ_TIMEOUT_S = 20.0, 6.0
#: Seconds one front page answer is shared by the lists and the checks of a case.
STATE_TTL_S = 5.0


class Unread(Exception):
    """A source gave no usable answer; the text says which and why."""


class NotHere(Unread):
    """The facility has not set the source: its checks are left out, not failed."""


class GetOnly(httpx.AsyncBaseTransport):
    """The transport that sends GET and refuses the rest."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Send a GET; anything else is a bug here, never a request there."""
        if request.method != "GET":
            raise PermissionError(f"read only: {request.method} {request.url} refused")
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        """Close the inner transport."""
        await self._inner.aclose()


class Reads:
    """The sources the checks read, each answer or ``Unread``."""

    def __init__(self, settings: Settings, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:  # fmt: skip
        self.settings = settings
        self._client = httpx.AsyncClient(transport=GetOnly(transport or httpx.AsyncHTTPTransport()))  # fmt: skip
        self._state: Optional[tuple[float, Answer]] = None
        self._lock = asyncio.Lock()

    async def aclose(self) -> None:
        """Close the client."""
        await self._client.aclose()

    async def json(self, what: str, url: str, timeout: float = READ_TIMEOUT_S) -> Answer:  # fmt: skip
        """One GET's JSON object; ``what`` names the source in the reason."""
        try:
            response = await self._client.get(url, timeout=timeout)
        except httpx.HTTPError as exc:
            raise Unread(f"{what} did not answer ({type(exc).__name__})") from exc
        if response.status_code != 200:
            raise Unread(f"{what} answered {response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise Unread(f"{what}'s answer could not be read") from exc
        if not isinstance(body, dict):
            raise Unread(f"{what}'s answer could not be read")
        return body

    async def front_page(self) -> Answer:
        """The Control Room's front page as data: devices, dormant ones, shared services."""
        if not self.settings.control_room_url:
            raise NotHere("no Control Room is set here")
        async with self._lock:
            if self._state and time.monotonic() - self._state[0] < STATE_TTL_S:
                return self._state[1]
            url = f"{self.settings.control_room_url}/api/state"
            body = await self.json("The Control Room", url, STATE_TIMEOUT_S)
            self._state = (time.monotonic(), body)
            return body

    async def devices(self, exp: Experiment) -> list[Answer]:
        """The experiment's devices: name, state word, kind (``settables``: a LabVIEW device, ``camera``: a native camera), family, cause.

        The Control Room's where it lists the experiment's, else the scanner's
        device list, which knows only whether each is connected.
        """
        try:
            page = await self.front_page()
        except NotHere:
            page = {}
        found = next((e.get("devices") or {} for e in page.get("experiments") or [] if e.get("id") == exp.id), {})  # fmt: skip
        if found.get("state") == "ok" and not found.get("silent"):
            return found["rows"]
        if found.get("state", "none") != "none":
            raise Unread(found.get("silent") or found.get("detail") or "the Control Room lists no devices")  # fmt: skip
        body = await self.scanner(exp, "device-list")
        installed = load_families()

        def row(d: Answer) -> Answer:
            word = {True: "live", False: "unreachable"}.get(d.get("connected"), "unknown")  # fmt: skip
            family = installed.get(d.get("family") or "")
            kind = "settables" if d.get("source") == "gateway" else ""
            if family and family.kind == "aravis_camera":
                kind = "camera"
            return {"name": d["name"], "word": word, "kind": kind, "family": d.get("family") or ""}  # fmt: skip

        return [row(d) for d in body.get("devices") or []]

    async def device(self, exp: Experiment, name: str) -> Answer:
        """A device's state, heartbeat and roles, as Canopy's device module judges them; the connection alone without a Control Room."""
        if not self.settings.control_room_url:
            row = next((r for r in await self.devices(exp) if r["name"] == name), None)
            if row is None:
                raise Unread("the scanner's device list does not have it")
            source = "gateway" if row["kind"] == "settables" else "native"
            return {"state": row["word"], "source": source, "connection_only": True}
        url = f"{self.settings.control_room_url}/api/devices/{quote(name, safe='')}"
        return await self.json("The device's page", url)

    async def scanner(self, exp: Experiment, route: str) -> Answer:
        """One of the scanner's read routes: ``status``, ``queue``, ``progress`` or ``device-list``."""
        if not exp.scanner_url:
            raise NotHere(f"no scanner address is set for {exp.name}")
        return await self.json(f"The scanner ({route})", f"{exp.scanner_url}/api/{route}")  # fmt: skip

    async def iocs(self) -> Answer:
        """The IOC status file: when it was ``checked``, and every host's services."""
        path = self.settings.ioc_status_file
        if path is None:
            raise NotHere("no IOC status file is set here")
        try:
            body = json.loads(await asyncio.to_thread(path.read_text, "utf-8"))
            if dt.datetime.fromisoformat(body["checked"]).tzinfo is None:
                raise ValueError("a time without its zone")
            [(h["host"], h["ok"], [(s["name"], s["state"]) for s in h["services"]]) for h in body["hosts"]]  # fmt: skip
        except OSError as exc:
            raise Unread("the IOC status file is not there") from exc
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise Unread("the IOC status file could not be read") from exc
        return body

    async def ioc_names(self, exp: Experiment) -> dict[str, Optional[str]]:
        """Each native device's IOC (its compose service's name; ``None``: not named), from the experiment's ``panel_devices.yaml``."""
        root = self.settings.configs_root
        if root is None:
            raise NotHere("no configs folder is set here")
        path = root / "scanner_configs" / "experiments" / exp.name / PANEL_DEVICES_FILENAME  # fmt: skip
        try:
            found = await asyncio.to_thread(PanelDevices.from_path, path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise Unread(f"{exp.name}'s device registry could not be read") from exc
        return {name: d.ioc for name, d in found.devices.items()}
