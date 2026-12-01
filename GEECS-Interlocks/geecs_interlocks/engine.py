"""The engine: the interlocks file, its source, its monitor, Master Control's stream and the shot gate, as one unit.

The streams outlive a reload: it reads :meth:`Engine.snapshot`, which goes to
whichever monitor is current, so Master Control stays connected while the
file is re-read. So do the external-signal listeners, which keep the last
state each sender reported. A reload that does not validate, or names a UDP
port that cannot be bound, keeps the old interlocks running and says why.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from geecs_schemas import ExternalCondition, InterlockSet

from geecs_interlocks.conditions import watched
from geecs_interlocks.config import Settings, load_interlocks
from geecs_interlocks.external import ExternalSignals
from geecs_interlocks.gate import render_gate, render_gate_stalled
from geecs_interlocks.monitor import Event, Monitor, Snapshot
from geecs_interlocks.sources import DeviceReading, DeviceSource, Source
from geecs_interlocks.status_server import StatusServer

logger = logging.getLogger(__name__)

#: Builds the source for one interlocks document (a reload builds a new one).
SourceFactory = Callable[[InterlockSet], Source]


def device_variables(interlocks: InterlockSet) -> dict[str, set[str]]:
    """``device → variables`` every armed interlock in *interlocks* reads."""
    out: dict[str, set[str]] = {}
    for interlock in interlocks.interlocks:
        if not interlock.enabled:
            continue
        for condition in interlock.conditions:
            for device, variable in watched(condition):
                variables = out.setdefault(device, set())
                if variable is not None:
                    variables.add(variable)
    return out


def external_ports(interlocks: InterlockSet) -> set[int]:
    """The UDP ports the armed interlocks in *interlocks* listen on."""
    return {
        c.port
        for i in interlocks.interlocks
        if i.enabled
        for c in i.conditions
        if isinstance(c, ExternalCondition)
    }


def geecs_sources(
    endpoints: dict[str, tuple[str, int]] | None = None,
) -> SourceFactory:
    """The real source factory: ``DeviceSource`` over the devices each document reads."""

    def make(interlocks: InterlockSet) -> Source:
        return DeviceSource(device_variables(interlocks), endpoints)

    return make


@dataclass(frozen=True)
class ReloadResult:
    """What a reload did: ``ok`` false when it was refused and the old interlocks kept."""

    ok: bool
    message: str


class Engine:
    """Run the interlocks at *path* over sources from *make_source*.

    Parameters
    ----------
    path :
        The interlocks file (``None``: no configs repo — reports ``NO INTERLOCKS``).
    make_source :
        Builds the source for a document.
    settings :
        Where the stream and the external signals listen, and the wire format.
    on_tick :
        Called after every successful evaluation of whichever monitor runs
        (the systemd watchdog, :class:`~geecs_interlocks.notify.Notifier`).
    """

    def __init__(
        self,
        path: Path | None,
        make_source: SourceFactory,
        settings: Settings,
        *,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        self.path = path
        self._on_tick = on_tick
        self.settings = settings
        self._make_source = make_source
        self._lock = threading.Lock()
        self._reloading = (
            threading.Lock()
        )  # one reload at a time (a reload may come from any thread)
        interlocks, origin = load_interlocks(path)  # invalid at start: raise
        self._interlocks = interlocks
        self.signals = ExternalSignals(settings.external_host)
        self._monitor = self._build(interlocks, origin)
        self.stream = StatusServer(
            self.snapshot,
            settings.status_host,
            settings.status_port,
        )
        #: The shot gate (``None`` without ``gate_port``): the same snapshot
        #: as the scan worker's ShotGate reads it, on the stream's host.
        self.gate: StatusServer | None = (
            None
            if settings.gate_port is None
            else StatusServer(
                self.snapshot,
                settings.status_host,
                settings.gate_port,
                render=render_gate,
                render_stalled=render_gate_stalled,
                name="shot gate",
            )
        )

    def _build(self, interlocks: InterlockSet, origin: str) -> Monitor:
        return Monitor(
            interlocks,
            self._make_source(interlocks),
            signals=self.signals,
            origin=origin,
            on_tick=self._on_tick,
        )

    def start(self) -> None:
        """Listen for external signals, start the monitor, then the streams.

        Raises
        ------
        OSError
            A UDP port, the stream's or the gate's port cannot be bound;
            nothing is left running.
        """
        self.signals.open(external_ports(self._interlocks))
        try:
            self._monitor.start()
            self.stream.start()
            if self.gate is not None:
                self.gate.start()
        except OSError:
            self.stream.stop()
            self._monitor.stop()
            self.signals.stop()
            raise

    def stop(self) -> None:
        """Stop the streams, the monitor and the external-signal listeners."""
        if self.gate is not None:
            self.gate.stop()
        self.stream.stop()
        with self._lock:
            self._monitor.stop()
        self.signals.stop()

    @property
    def interlocks(self) -> InterlockSet:
        """The document the current monitor runs."""
        with self._lock:
            return self._interlocks

    @property
    def monitor(self) -> Monitor:
        """The current monitor (replaced by :meth:`reload`)."""
        with self._lock:
            return self._monitor

    def snapshot(self) -> Snapshot:
        """The current monitor's latest snapshot."""
        return self.monitor.snapshot()

    def events(self) -> list[Event]:
        """The current monitor's state changes."""
        return self.monitor.events()

    def reading(self, device: str) -> DeviceReading:
        """The current monitor's latest reading of *device*."""
        return self.monitor.reading(device)

    def arm(self, name: str | None = None) -> list[str]:
        """Arm the current monitor's ``config_change`` conditions (see :meth:`Monitor.arm`)."""
        return self.monitor.arm(name)

    def reload(self, path: Path | None = None) -> ReloadResult:
        """Re-read the file (or switch to *path*) and swap in a fresh monitor; what happened.

        An invalid file leaves the running interlocks (and the path) untouched. The new
        monitor starts with every armed interlock waiting, so the verdict is
        unsafe until fresh readings arrive — a reload never carries an old
        OK over. Waiting counts as tripped (the band applies, and OK comes
        through ``settle_s``), so a reload never ends a trip early either.
        """
        with self._reloading:
            return self._reload(self.path if path is None else path)

    def configurations(self) -> list[str]:
        """The configurations saved beside the running file, by name (empty: no file to look beside).

        The running file lives in the experiment's ``interlocks/`` folder, so
        its siblings are the experiment's saved configurations; a switch can
        name only one of them (:meth:`switch`).
        """
        if self.path is None or not self.path.parent.is_dir():
            return []
        return sorted(p.stem for p in self.path.parent.glob("*.yaml"))

    def switch(self, name: str) -> ReloadResult:
        """Run the saved configuration *name* instead: a :meth:`reload` of ``<folder>/<name>.yaml``.

        Only a name :meth:`configurations` lists is accepted (never a path),
        so a switch stays inside the experiment's ``interlocks/`` folder. The
        switch lasts until the next start: a restart runs the file the
        server was started with.
        """
        if name not in self.configurations():
            return ReloadResult(
                False,
                f"switch refused, old interlocks kept: no saved configuration {name!r}",
            )
        assert self.path is not None  # configurations() is empty without one
        return self.reload(self.path.parent / f"{name}.yaml")

    def _reload(self, target: Path | None) -> ReloadResult:
        before = set(self.signals.ports())
        fresh: Monitor | None = None
        try:
            interlocks, origin = load_interlocks(target)
            ports = external_ports(interlocks)
            self.signals.open(ports)
            fresh = self._build(interlocks, origin)
            fresh.start()
        except Exception as exc:
            logger.exception("reload refused")
            if fresh is not None:
                fresh.stop()
            self.signals.retain(before)  # close only what this reload opened
            return ReloadResult(False, f"reload refused, old interlocks kept: {exc}")
        with self._lock:
            old, self._monitor = self._monitor, fresh
            self._interlocks = interlocks
            self.path = target
        message = f"reloaded {len(interlocks.interlocks)} interlock(s) from {origin}"
        try:  # the new monitor already runs: a fault here must not unsay the reload
            old.stop()
            self.signals.retain(ports)
        except Exception:
            logger.exception("reload: closing the old monitor or ports failed")
            message += " (closing the old monitor failed; see the server log)"
        logger.info(message)
        return ReloadResult(True, message)


__all__ = [
    "Engine",
    "ReloadResult",
    "SourceFactory",
    "device_variables",
    "external_ports",
    "geecs_sources",
]
