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
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TypeVar
from urllib.parse import quote

import httpx
import yaml
from geecs_schemas import PANEL_DEVICES_FILENAME, PanelDevices, load_families

from geecs_troubleshoot.settings import Experiment, Settings

# Any: each value is another service's JSON answer.
Answer = dict[str, Any]
T = TypeVar("T")

READ_TIMEOUT_S = 6.0
#: Seconds one answer is shared by the lists and the checks, a failure too: a hung service is waited for once.
TTL_S = 5.0
#: A Control Room nobody had open says "reading" at first: how often it is asked, and how far apart.
READING_TRIES, READING_S = 4, 1.5


class Unread(Exception):
    """A source gave no usable answer; the text says which and why."""


class NotHere(Unread):
    """The facility has not set the source: its checks are left out, not failed."""


@dataclass(frozen=True)
class Device:
    """One row of an experiment's list: the word, and which of the three it means."""

    name: str
    word: str
    family: str = ""
    #: ``settables``: a LabVIEW device; ``camera``: a native camera.
    kind: str = ""
    #: A fault, in the Control Room's judgement.
    bad: bool = False
    #: Its state or its alarms are not known.
    unsure: bool = False
    #: Why it is off on purpose; ``None``: it is not.
    dormant: Optional[str] = None
    cause: str = ""


@dataclass(frozen=True)
class Roster:
    """An experiment's devices; ``problem`` says why the list may miss some."""

    rows: list[Device]
    problem: str = ""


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
        self._shared: dict[str, tuple[asyncio.Task[Any], list[float]]] = {}

    async def aclose(self) -> None:
        """Close the client."""
        await self._client.aclose()

    async def _once(self, key: str, read: Callable[[], Awaitable[T]]) -> T:
        """Share one read among everyone who asks while it runs and for ``TTL_S`` after, whatever it gave.

        One caller giving up does not cancel it for the rest, and a hung mount
        holds one thread and not one per case.
        """
        task, ended = self._shared.get(key, (None, []))
        if task is None or (ended and time.monotonic() - ended[0] > TTL_S):
            ended = []
            task = asyncio.ensure_future(read())

            def done(t: asyncio.Task[Any]) -> None:
                ended.append(time.monotonic())
                _ = t.cancelled() or t.exception()  # seen, though nobody may be waiting

            task.add_done_callback(done)
            self._shared[key] = (task, ended)
        return await asyncio.shield(task)

    async def get(self, what: str, url: str) -> httpx.Response:
        """One GET answered 200; ``what`` names the source in the reason."""
        try:
            response = await self._client.get(url, timeout=READ_TIMEOUT_S)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise Unread(f"{what} did not answer ({type(exc).__name__})") from exc
        if response.status_code != 200:
            raise Unread(f"{what} answered {response.status_code}")
        return response

    async def json(self, what: str, url: str) -> Answer:
        """One GET's JSON object."""
        response = await self.get(what, url)
        try:
            body = response.json()
        except ValueError as exc:
            raise Unread(f"{what}'s answer could not be read") from exc
        if not isinstance(body, dict):
            raise Unread(f"{what}'s answer could not be read")
        return body

    async def front_page(self) -> Answer:
        """The Control Room's front page as data: devices, shared services, hosts."""
        if not self.settings.control_room_url:
            raise NotHere("no Control Room is set here")
        url = f"{self.settings.control_room_url}/api/state"
        ours = {e.id for e in self.settings.experiments}

        async def read() -> Answer:
            for left in reversed(range(READING_TRIES)):
                body = await self.json("The Control Room", url)
                reading = any(e.get("id") in ours and (e.get("devices") or {}).get("state") == "reading" for e in body.get("experiments") or [])  # fmt: skip
                if not reading or not left:
                    break
                await asyncio.sleep(READING_S)
            return body

        return await self._once("front page", read)

    async def _listed(self, exp: Experiment) -> Optional[Answer]:
        """The experiment's devices on the front page; ``None`` when no Control Room lists them."""
        try:
            page = await self.front_page()
        except NotHere:
            return None
        for e in page.get("experiments") or []:
            if e.get("id") == exp.id:
                found = e.get("devices") or {}
                return None if found.get("state", "none") == "none" else found
        return None

    async def roster(self, exp: Experiment) -> Roster:
        """The experiment's devices: the Control Room's list and its judgement of each, else the scanner's, which knows only whether each is connected."""
        listed = await self._listed(exp)
        if listed is None:
            return await self._scanner_roster(exp)
        if listed["state"] != "ok" or listed.get("silent"):
            raise Unread(listed.get("silent") or listed.get("detail") or "the Control Room lists no devices")  # fmt: skip
        bad, unsure = {r["name"] for r in listed["attention"]}, set(listed["unsure"])
        rows = [
            Device(r["name"], r["word"], r.get("family") or "", r.get("kind") or "", r["name"] in bad, r["name"] in unsure, (r.get("cause") or "") if r["word"] == "dormant" else None, r.get("cause") or "")
            for r in listed["rows"]
        ]  # fmt: skip
        return Roster(rows, listed.get("problem") or "")

    async def _scanner_roster(self, exp: Experiment) -> Roster:
        body = await self._once(f"devices {exp.id}", lambda: self.scanner(exp, "device-list"))  # fmt: skip
        installed = load_families()

        def row(d: Answer) -> Device:
            up = d.get("connected")
            word = {True: "live", False: "unreachable"}.get(up, "unknown")
            family = installed.get(d.get("family") or "")
            kind = "settables" if d.get("source") == "gateway" else ""
            if family and family.kind == "aravis_camera":
                kind = "camera"
            return Device(d["name"], word, d.get("family") or "", kind, up is False, up is None)  # fmt: skip

        # a device left out because its files disagree is in ``detail`` alone, the list "complete"
        problem = body.get("detail") or ""
        if body.get("complete") is False:
            problem = problem or "a part of the device list was not read"
        return Roster([row(d) for d in body.get("devices") or []], problem)

    async def device(self, exp: Experiment, name: str) -> Answer:
        """A device's state, heartbeat and roles, as Canopy's device module judges them; its ``row`` alone where our Control Room does not serve it."""
        # another experiment may have a device of the same name: our Control Room must not answer for it
        if exp.id != self.settings.own_id or await self._listed(exp) is None:
            row = next((r for r in (await self.roster(exp)).rows if r.name == name), None)  # fmt: skip
            if row is None:
                raise Unread("the device list does not have it")
            return {"row": row, "roles": []}
        url = f"{self.settings.control_room_url}/api/devices/{quote(name, safe='')}"
        return await self._once(f"device {name}", lambda: self.json("The device's page", url))  # fmt: skip

    async def writes(self, exp: Experiment, name: str) -> list[Answer]:
        """The device's newest writes from the web pages, oldest first: Canopy's journal, through our Control Room, which holds the key (it could write; this service must not have it)."""
        if exp.id != self.settings.own_id or await self._listed(exp) is None:
            raise NotHere("no Control Room here serves this experiment's devices")
        url = f"{self.settings.control_room_url}/api/devices/{quote(name, safe='')}/writes"  # fmt: skip
        return (await self.json("The record of writes", url))["writes"]

    async def scanner(self, exp: Experiment, route: str) -> Answer:
        """One of the scanner's read routes: ``status``, ``queue``, ``progress`` or ``device-list``."""
        if not exp.scanner_url:
            raise NotHere(f"no scanner address is set for {exp.name}")
        return await self.json(f"The scanner ({route})", f"{exp.scanner_url}/api/{route}")  # fmt: skip

    async def scans(self, exp: Experiment, day: dt.date) -> list[Answer]:
        """The day's scans that have a number, newest first, the running one too."""
        url = f"{self.settings.portal_url}/api/day/{day}?experiment={quote(exp.name)}"
        rows = (await self.json("The Data Portal", url)).get("runs") or []
        return [r for r in rows if r.get("scan_number")]

    async def scan_report(self, exp: Experiment, day: dt.date, number: int) -> Answer:
        """What the scan's folder recorded: ``report``, and the same as ``text``."""
        url = f"{self.settings.portal_url}/api/scan/{day}/{number}/report?experiment={quote(exp.name)}"
        return await self._once(url, lambda: self.json("The Data Portal", url))

    async def iocs(self) -> Answer:
        """Which IOC runs on which host, and when that was ``checked``: the front page's, else the status file itself."""
        lost: Unread = NotHere("no IOC status is set here")
        try:
            systems = (await self.front_page()).get("systems") or {}
            if systems.get("state") == "ok":
                return systems
            if systems.get("state", "none") != "none":
                lost = Unread(systems.get("detail") or "the IOC status was not read")
        except Unread as exc:
            lost = lost if isinstance(exc, NotHere) else exc
        if (path := self.settings.ioc_status_file) is None:
            raise lost
        return await self._once("iocs", lambda: asyncio.to_thread(_ioc_file, path))

    async def ioc_logs(self) -> dict[str, Answer]:
        """Each host's condensed IOC logs: when they were ``read``, and the ``services`` (README, "The IOC logs")."""
        if (folder := self.settings.ioc_log_dir) is None:
            raise NotHere("no folder of IOC logs is set here")
        return await self._once("logs", lambda: asyncio.to_thread(_log_files, folder))

    async def ioc_names(self, exp: Experiment) -> dict[str, Optional[str]]:
        """Each native device's IOC (its compose service's name; ``None``: not named), from the experiment's ``panel_devices.yaml``; no such file is no native device."""
        root = self.settings.configs_root
        if root is None:
            raise NotHere("no configs folder is set here")

        def read() -> dict[str, Optional[str]]:
            folder = root / "scanner_configs" / "experiments" / exp.name
            try:
                if not (folder / PANEL_DEVICES_FILENAME).exists() and folder.is_dir():
                    return {}
                found = PanelDevices.from_path(folder / PANEL_DEVICES_FILENAME)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                raise Unread(f"{exp.name}'s device registry could not be read") from exc
            return {name: d.ioc for name, d in found.devices.items()}

        return await self._once(f"registry {exp.id}", lambda: asyncio.to_thread(read))


def _log_files(folder: Path) -> dict[str, Answer]:
    found, lost = {}, 0
    for path in sorted(folder.glob("*.json")):
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
            if dt.datetime.fromisoformat(body["read"]).tzinfo is None:
                raise ValueError("a time without its zone")
            found[path.stem] = {"read": body["read"], "services": {n: s for n, s in body["services"].items() if s["seen"]}}  # fmt: skip
        except (OSError, ValueError, TypeError, KeyError):
            lost += 1
    if not found:
        raise Unread("the IOC logs could not be read" if lost else "the folder of IOC logs is empty")  # fmt: skip
    return found


def _ioc_file(path: Path) -> Answer:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        if dt.datetime.fromisoformat(body["checked"]).tzinfo is None:
            raise ValueError("a time without its zone")
        [(h["host"], h["ok"], [(s["name"], s["state"]) for s in h["services"]]) for h in body["hosts"]]  # fmt: skip
    except OSError as exc:
        raise Unread("the IOC status file is not there") from exc
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise Unread("the IOC status file could not be read") from exc
    return body
