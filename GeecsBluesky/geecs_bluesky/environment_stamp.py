"""What the worker loaded when its environment opened, so a client can tell the configs it runs from the configs on disk.

The worker reads its trigger profiles, the scan-variable catalogue, the
default trigger profile, the native-device registry, the panel devices and the
shot offsets once, at environment open (:meth:`~geecs_bluesky.config_resolver.ConfigsRepoResolver.environment_inputs`).
A profile saved after that is unknown to it until the next reopen, and an
edited one runs as it was loaded. The startup profile writes one stamp per
open, ``environment.json`` in the engine's state directory
(``GEECS_TILED_WRITER_STATE``, the folder the web scanner already reads on
the same host): the loaded profile names, the default, and a digest of every
input, taken **before** the reads, so a file saved during an open reads as
changed, never as loaded.

:func:`changes` answers which of a scan's inputs differ between the stamp
and the disk: the scan's own trigger profile and the shared inputs, never
another profile's file. The web scanner reopens the environment before
queuing when they differ and nothing runs or waits; otherwise the
pre-submit check (``qs_client.submit_preflight.check_worker_configs``)
refuses a profile the worker does not hold, or asks about edited ones.

Standard library and Pydantic only; nothing here is a gate by itself.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, ValidationError

from geecs_bluesky._fs import replace_text

logger = logging.getLogger(__name__)

#: The stamp's file name, in the engine's state directory.
STAMP_FILENAME = "environment.json"

#: The trigger-profile folder, as :meth:`environment_inputs` spells its paths.
_PROFILES_PREFIX = "shot_control_configurations/"


class EnvironmentStamp(BaseModel):
    """One environment open: when, for which experiment, what it loaded, and the digests it loaded from."""

    experiment: str
    opened_at: str = Field(description="Aware local ISO time the open began.")
    profiles: list[str] = Field(
        default_factory=list, description="The trigger profiles the worker loaded."
    )
    default_profile: Optional[str] = Field(
        None, description="The experiment default it loaded (None: none usable)."
    )
    inputs: dict[str, str] = Field(
        default_factory=dict,
        description="path (relative to the experiment folder) → sha256, before the reads.",
    )

    @property
    def opened_hhmm(self) -> str:
        """The open's local time as ``HH:MM`` (the whole string when it does not parse)."""
        try:
            return datetime.fromisoformat(self.opened_at).strftime("%H:%M")
        except ValueError:
            return self.opened_at


def stamp_path(env: Optional[Mapping[str, str]] = None) -> Path:
    """Where the stamp is on this host: ``<GEECS_TILED_WRITER_STATE>/environment.json``."""
    from geecs_bluesky.tiled.spool import default_state_dir

    return default_state_dir(env) / STAMP_FILENAME


def now_iso() -> str:
    """The aware local time, as a stamp's ``opened_at``."""
    return datetime.now(timezone.utc).astimezone().isoformat()


def write_stamp(path: Path, stamp: EnvironmentStamp) -> None:
    """Replace the stamp at *path* atomically; its directory must exist (never created here)."""
    replace_text(path, stamp.model_dump_json(indent=2) + "\n", fsync=False)


def read_stamp(path: Path) -> Optional[EnvironmentStamp]:
    """The stamp at *path*, or ``None`` when there is none or it does not read (logged)."""
    try:
        return EnvironmentStamp.model_validate_json(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValidationError, ValueError) as exc:
        logger.warning("environment stamp %s unreadable: %s", path, exc)
        return None


def changes(
    stamp: EnvironmentStamp, current: Mapping[str, str], profile: Optional[str]
) -> list[str]:
    """The inputs of a scan under *profile* that differ between *stamp* and *current*, sorted.

    A path counts when it was added, removed or edited, and is a shared
    input or the trigger profile *profile* itself (``.yaml`` or ``.yml``);
    another profile's file never counts, so a colleague's new profile does
    not reopen anyone's scan. *profile* ``None`` (the scan names none)
    stands for the stamp's default.
    """
    name = profile if profile is not None else stamp.default_profile
    own = {f"{_PROFILES_PREFIX}{name}.yaml", f"{_PROFILES_PREFIX}{name}.yml"}

    def counts(path: str) -> bool:
        return not path.startswith(_PROFILES_PREFIX) or path in own

    paths = set(stamp.inputs) | set(current)
    return sorted(
        p for p in paths if counts(p) and stamp.inputs.get(p) != current.get(p)
    )


def unknown_profile_message(
    name: str, loaded: Sequence[str], opened_at: str | None
) -> str:
    """Why a run naming *name* cannot start, and the fix: the one wording the worker and the pre-submit check share.

    The worker reads trigger profiles only when its environment opens, so a
    profile saved since is unknown to it until the next reopen.
    """
    when = ""
    if opened_at:
        try:
            when = f" at {datetime.fromisoformat(opened_at):%H:%M}"
        except ValueError:
            when = f" at {opened_at}"
    return (
        f"unknown trigger profile {name!r}: the worker loaded "
        f"{', '.join(loaded) or 'none'} when its environment opened{when}. "
        "A profile saved since then loads at the next environment reopen, "
        "which the configurator runs once the queue is idle and empty and "
        "the web scanner runs itself before queuing a scan while nothing "
        "runs or waits: submit it again then. Check the spelling if the "
        "profile is older than the open."
    )


__all__ = [
    "STAMP_FILENAME",
    "EnvironmentStamp",
    "changes",
    "now_iso",
    "read_stamp",
    "stamp_path",
    "unknown_profile_message",
    "write_stamp",
]
