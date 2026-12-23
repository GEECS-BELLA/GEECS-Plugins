"""The home file: which experiments, rooms, services and hosts one facility's front page shows.

A facility value like any other: the file lives on the services box, named by
``GEECS_CONTROL_ROOM_HOME_FILE`` in ``site.env``; ``examples/home-site.yaml``
shows its shape. It is not the experiment's ``home.yaml`` in the configs
repository, which lists that experiment's screens. URLs named ``server_*`` are
read by this process; every other one is opened by the browser.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Annotated, Literal, Optional, Union
from urllib.parse import urlsplit

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


class SiteError(ValueError):
    """The site file is missing or does not validate."""


def _http(url: str) -> str:
    if not url:
        return url
    parts = urlsplit(url)
    # .port raises ValueError for a port that is not one
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.port == 0:
        raise ValueError(f"not an http(s) address: {url!r}")
    return url.rstrip("/")


#: The page's own device lists, beside the rooms (``#devices/<experiment>/<list>``).
RESERVED_ROOMS = ("attention", "unsure", "unplaced")

Url = Annotated[str, AfterValidator(_http)]
Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]*$")]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Link(_Model):
    """A button or a card: its label, where the browser goes, one line about it."""

    title: str
    url: Url
    note: str = ""


class Service(Link):
    """A service every experiment shares; without ``server_health_url`` it is a link only."""

    server_health_url: Url = ""


class Room(_Model):
    """A place, and the devices in it; ``spans`` marks one that runs across the others (timing)."""

    id: Slug
    title: str
    spans: bool = False
    devices: list[str] = []


class Dormant(_Model):
    """A device that is off on purpose: why, and when somebody should look again."""

    why: str
    review: dt.date


class Experiment(_Model):
    """One experiment's tab.

    The experiment this Control Room serves is the one whose id is its GEECS
    name in lower case (``own_id``): its devices, screens and scanner need no
    address here. Another's devices are read from its own Control Room.
    ``devices`` is ``all`` (every device its Control Room lists) or the names
    it uses.
    """

    id: Slug
    title: str
    server_scanner_url: Url = ""
    server_control_room_url: Url = ""
    control_room_url: Url = ""
    links: list[Link] = []
    screens: list[Link] = []
    devices: Union[Literal["all"], list[str]] = "all"
    dormant: dict[str, Dormant] = {}


class Site(_Model):
    """One facility's home.

    ``server_ioc_status_file`` is the file the facility's IOC status check
    writes on this machine (its shape: ``README.md``); without it there is no
    Systems page.
    """

    facility: str
    experiments: list[Experiment] = Field(min_length=1)
    rooms: list[Room] = []
    services: list[Service] = []
    server_ioc_status_file: Optional[Path] = None

    @model_validator(mode="after")
    def _unique(self) -> "Site":
        if taken := sorted({r.id for r in self.rooms} & set(RESERVED_ROOMS)):
            raise ValueError(f"room id reserved for the page: {', '.join(taken)}")
        for what, ids in (
            ("experiment", [e.id for e in self.experiments]),
            ("room", [r.id for r in self.rooms]),
            ("device placed in a room", [d for r in self.rooms for d in r.devices]),
        ):
            twice = sorted({i for i in ids if ids.count(i) > 1})
            if twice:
                raise ValueError(f"{what} listed twice: {', '.join(twice)}")
        return self

    @classmethod
    def from_path(cls, path: Path) -> "Site":
        """Read and validate the file; ``SiteError`` says what is wrong with it."""
        try:
            return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, yaml.YAMLError, ValueError) as exc:
            raise SiteError(f"{path}: {exc}") from exc


def own_id(experiment: str) -> str:
    """The id a GEECS experiment has in the home file: ``Test Stand 2`` is ``test-stand-2``."""
    return re.sub(r"[^a-z0-9]+", "-", experiment.lower()).strip("-") or "experiment"


def load_site(path: Optional[Path], experiment: str) -> tuple[Site, str]:
    """The home file, or the experiment alone and what is wrong with the file: a bad one must not take the device pages down."""
    alone = Site(facility=experiment, experiments=[Experiment(id=own_id(experiment), title=experiment)])  # fmt: skip
    if path is None:
        return alone, ""
    try:
        site = Site.from_path(path)
    except SiteError as exc:
        return alone, str(exc)
    if any(e.id == own_id(experiment) for e in site.experiments):
        return site, ""
    experiments = alone.experiments + site.experiments
    return site.model_copy(update={"experiments": experiments}), f"{path}: no experiment has the id {own_id(experiment)!r}, this Control Room's"  # fmt: skip
