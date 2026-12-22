"""Every numeric settable of the experiment, alias-first — the movable panel's list.

The filter and the order live in GEECS-Core (:func:`geecs_core.db.numeric_settables`,
one list for every picker); this module only fetches the rows from the DB
and wraps them as the API's model.

The DB roster is read once and kept until the worker environment reopens
(``ScannerService.reopen_environment`` calls each source's ``forget``):
the worker reads the same roster at environment open, so the lists follow
the worker's rather than polling the DB behind every page load.
A failed read is not cached — the next request tries again.

A device served by its own EPICS IOC is not in the DB: its axes come from
the native device registry (:mod:`.native_settables`), re-read per
request, as rows of the same shape through the same filter and order.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Generic, Protocol, TypeVar

from geecs_scanner.service.models import SettableOut, SettablesOut

logger = logging.getLogger(__name__)

T = TypeVar("T")


class SettablesSource(Protocol):
    """Where the list comes from: the DB in production, a fixed list in demo."""

    def settables(self) -> SettablesOut:
        """The list, alias-first, with where it came from."""


def build_settables(
    rows_by_device: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[SettableOut]:
    """The core's alias-first numeric settables, as the API's model."""
    from dataclasses import asdict

    from geecs_core.db import numeric_settables

    return [SettableOut(**asdict(row)) for row in numeric_settables(rows_by_device)]


class CachedDbRead(Generic[T]):
    """One GEECS DB read, kept after the first success until :meth:`forget`; a failure is reported, not kept.

    Shared by every DB-backed list the page shows (the settables, the
    scan-log picker), so the caching and failure rule exist once.
    """

    def __init__(self, read: Callable[[Any], T], *, what: str, db: Any = None) -> None:
        self._read = read
        self._what = what
        self._db = db  # the GeecsDb class; tests inject a double
        self._cache: T | None = None
        self._stale = False
        self._lock = threading.Lock()

    def get(self) -> tuple[T | None, str]:
        """``(value, "")``, or why the DB did not answer beside the value kept from before (``None``: none)."""
        with self._lock:
            if self._cache is not None and not self._stale:
                return self._cache, ""
            try:
                db = self._db
                if db is None:
                    from geecs_core.db import GeecsDb

                    db = GeecsDb
                value = self._read(db)
            except Exception as exc:  # noqa: BLE001 — the DB is a remote service; say so, retry next time
                logger.warning("%s unavailable from the GEECS DB: %s", self._what, exc)
                kept = "; showing the list read before" if self._cache is not None else ""  # fmt: skip
                return self._cache, f"GEECS DB: {exc}{kept}"
            self._cache, self._stale = value, False
            return value, ""

    def forget(self) -> None:
        """Read the DB again on the next request; what is kept stands until a read succeeds."""
        with self._lock:
            self._stale = True


class DbSettables:
    """The experiment's numeric settables: the GEECS DB's (kept until :meth:`forget`) and the native registry's.

    Parameters
    ----------
    experiment : str
        The experiment (the DB's and the PV prefix's).
    db : GeecsDb-like, optional
        Tests inject a double.
    native : NativeSettables-like, optional
        The registry's axes (``rows()``); ``None`` lists the DB alone.
    """

    def __init__(self, experiment: str, *, db: Any = None, native: Any = None) -> None:
        self._read = CachedDbRead(
            lambda db: dict(db.get_experiment_device_variables(experiment)),
            what="settables",
            db=db,
        )
        self.native = native

    def forget(self) -> None:
        """Read the DB again on the next request (the registry always is)."""
        self._read.forget()

    def settables(self) -> SettablesOut:
        """The DB's rows (cached; a failed read reported, not cached) beside the registry's, one order.

        One owner per device: the worker refuses to open when a registry
        device is also an enabled DB device (compared normalized), so such
        a device lists its registry axes only, and the detail names it.
        """
        from geecs_core.pv_naming import normalize_component

        db_rows, detail = self._read.get()
        rows: dict[str, Sequence[Mapping[str, Any]]] = dict(db_rows or {})
        details = [detail] if detail else []
        if self.native is not None:
            native_rows, native_detail = self.native.rows()
            if native_detail:
                details.append(native_detail)
            owners = {normalize_component(d) for d in native_rows}
            both = sorted(d for d in rows if normalize_component(d) in owners)
            for device in both:
                del rows[device]
            if both:
                details.append(
                    f"in the GEECS DB and the native device registry: {', '.join(both)} "
                    "(the worker refuses to open; listed from the registry)"
                )
            rows.update(native_rows)
        return SettablesOut(
            items=build_settables(rows), source="db", detail="; ".join(details)
        )


class DbDeviceTypes:
    """Each enabled device of the experiment and its device type, from the GEECS DB, kept until :meth:`forget`."""

    def __init__(self, experiment: str, *, db: Any = None) -> None:
        self._read = CachedDbRead(
            lambda db: dict(db.get_experiment_device_types(experiment)),
            what="device types",
            db=db,
        )

    def forget(self) -> None:
        """Read the DB again on the next request."""
        self._read.forget()

    def by_device(self) -> dict[str, str] | None:
        """``{device: devicetype}``, or ``None`` when the DB has never answered (not cached)."""
        types, _detail = self._read.get()
        return types
