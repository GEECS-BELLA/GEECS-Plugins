"""A TCP stream of the snapshot: one framed message per client every interval.

Master Control's stream renders :func:`~geecs_interlocks.wire.render_status`
(the default); the shot gate's renders :func:`~geecs_interlocks.gate.render_gate`.

One accept thread, one sender thread per client. Every sender reads the
monitor's current snapshot and sends the message rendered for it, rendered
once per snapshot however many clients are connected. A client that stops
reading is dropped after :data:`SEND_TIMEOUT_S`. A peer address holds at
most :data:`MAX_PER_PEER` connections: its next one closes its oldest, so a
consumer reconnecting past half-open sockets always gets back in. Beyond
:data:`MAX_CLIENTS` in all a new connection is closed at once, so idle
connections cannot exhaust the process's files or threads. The accept loop ends only on :meth:`stop`: an
accept error (a pending connection's network error, file or thread
exhaustion) is logged and retried after :data:`ACCEPT_BACKOFF_S`.
"""

from __future__ import annotations

import contextlib
import logging
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from geecs_interlocks.monitor import Snapshot
from geecs_interlocks.present import stall_age
from geecs_interlocks.wire import (
    SEND_INTERVAL_S,
    frame,
    render_stalled,
    render_status,
)

logger = logging.getLogger(__name__)

#: A client that stops reading for this long is dropped (``sendall`` would
#: otherwise block its thread for good once the socket buffer fills).
SEND_TIMEOUT_S = 5.0
#: How often the accept loop wakes to notice :meth:`StatusServer.stop`.
ACCEPT_POLL_S = 0.5
#: Seconds the accept loop waits after an accept error before it retries.
ACCEPT_BACKOFF_S = 0.5
#: Clients served at once per stream (Master Control, a scan worker, a few
#: ``listen`` sessions); a connection beyond it is closed at once.
MAX_CLIENTS = 16
#: Connections one peer address holds at once; its next one evicts its
#: oldest (a reconnect after a network drop leaves the old one half-open).
MAX_PER_PEER = 4


@dataclass(frozen=True)
class StreamClient:
    """One client connected to the stream."""

    address: str
    #: Wall-clock seconds (``time.time()``) when it connected.
    since: float


class StatusServer:
    """Serve the status stream of *snapshot* on ``(host, port)``.

    Parameters
    ----------
    snapshot :
        Returns the current snapshot (``Monitor.snapshot``).
    host, port :
        Where to listen; port ``0`` picks a free one (tests).
    interval :
        Seconds between frames to one client.
    render, render_stalled :
        The message for a snapshot, and for an evaluation stalled this many
        seconds (default: Master Control's).
    name :
        What the stream is called in the log.
    """

    def __init__(
        self,
        snapshot: Callable[[], Snapshot],
        host: str,
        port: int,
        *,
        interval: float = SEND_INTERVAL_S,
        render: Callable[[Snapshot], str] = render_status,
        render_stalled: Callable[[float], str] = render_stalled,
        name: str = "Master Control stream",
    ) -> None:
        self._snapshot = snapshot
        self._render, self._render_stalled = render, render_stalled
        self.name = name
        self._host, self._port = host, port
        self._interval = interval
        self._stop = threading.Event()
        self._socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._clients: dict[int, StreamClient] = {}
        #: Each client's socket and peer host, in connection order (oldest first).
        self._conns: dict[int, tuple[socket.socket, str]] = {}
        self._frames_sent = 0
        self._rendered: tuple[Snapshot | None, bytes] = (None, b"")

    @property
    def address(self) -> tuple[str, int]:
        """The bound ``(host, port)``; the requested one before :meth:`start`."""
        if self._socket is not None:
            host, port = self._socket.getsockname()[:2]
            return host, port
        return self._host, self._port

    @property
    def frames_sent(self) -> int:
        """Frames sent so far, to every client together."""
        with self._lock:
            return self._frames_sent

    def clients(self) -> list[StreamClient]:
        """The clients connected now, oldest first."""
        with self._lock:
            return sorted(self._clients.values(), key=lambda c: c.since)

    def current_message(self) -> str:
        """The message a frame sent now would carry (for a status display)."""
        return self._frame()[4:].decode("utf-8")

    def start(self) -> None:
        """Bind and start accepting (``OSError`` if the port is taken)."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self._host, self._port))
            sock.listen()
        except OSError:
            sock.close()
            raise
        sock.settimeout(ACCEPT_POLL_S)
        self._socket = sock
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._accept_loop, name="interlock-status", daemon=True
        )
        self._thread.start()
        logger.info("%s on %s:%d", self.name, *self.address)

    def stop(self) -> None:
        """Stop accepting and close every client (each within one interval)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(ACCEPT_POLL_S * 4)
        if self._socket is not None:
            self._socket.close()
            self._socket = None  # address falls back to the requested one

    def _frame(self) -> bytes:
        snapshot = self._snapshot()
        stalled = stall_age(snapshot)
        if stalled is not None:
            # The loop has stopped replacing the snapshot: never re-send its verdict.
            return frame(self._render_stalled(stalled))
        with self._lock:
            rendered_for, data = self._rendered
            if rendered_for is not snapshot:
                data = frame(self._render(snapshot))
                self._rendered = (snapshot, data)
            return data

    def _accept_loop(self) -> None:
        sock = self._socket
        assert sock is not None
        while not self._stop.is_set():
            try:
                conn, addr = sock.accept()
            except TimeoutError:
                continue
            except OSError as exc:
                if self._stop.is_set():
                    return
                logger.warning("%s: accept failed (%s); retrying", self.name, exc)
                self._stop.wait(ACCEPT_BACKOFF_S)
                continue
            self._admit(conn, addr)

    def _admit(self, conn: socket.socket, addr: tuple) -> None:
        """Serve *conn* on its own thread, or close it when full or the thread fails."""
        key, host = id(conn), addr[0]
        evicted: socket.socket | None = None
        with self._lock:
            mine = [k for k, (_, h) in self._conns.items() if h == host]
            if len(mine) >= MAX_PER_PEER:
                evicted = self._conns.pop(mine[0])[0]
                self._clients.pop(mine[0], None)
            full = len(self._clients) >= MAX_CLIENTS
            if not full:
                self._clients[key] = StreamClient(f"{host}:{addr[1]}", time.time())
                self._conns[key] = (conn, host)
        if evicted is not None:
            logger.warning(
                "%s: %s holds %d connections; closed its oldest",
                self.name,
                host,
                MAX_PER_PEER,
            )
            with contextlib.suppress(OSError):  # its thread ends on its next send
                evicted.shutdown(socket.SHUT_RDWR)
        if full:
            logger.warning(
                "%s: refused %s, already %d clients", self.name, addr[0], MAX_CLIENTS
            )
            conn.close()
            return
        try:
            threading.Thread(
                target=self._serve,
                args=(conn, addr, key),
                name=f"interlock-status-{addr[0]}",
                daemon=True,
            ).start()
        except RuntimeError as exc:  # no thread to be had: drop this client only
            with self._lock:
                self._clients.pop(key, None)
                self._conns.pop(key, None)
            conn.close()
            logger.warning("%s: cannot serve %s (%s)", self.name, addr[0], exc)
            self._stop.wait(ACCEPT_BACKOFF_S)

    def _serve(self, conn: socket.socket, addr: tuple, key: int) -> None:
        logger.info("%s: client %s connected", self.name, addr[0])
        conn.settimeout(SEND_TIMEOUT_S)
        try:
            with conn:
                while not self._stop.is_set():
                    conn.sendall(self._frame())
                    with self._lock:
                        self._frames_sent += 1
                    self._stop.wait(self._interval)
        except OSError:
            pass  # the client went away (or stopped reading): drop it
        finally:
            with self._lock:
                self._clients.pop(key, None)
                self._conns.pop(key, None)
        logger.info("%s: client %s disconnected", self.name, addr[0])


__all__ = [
    "ACCEPT_BACKOFF_S",
    "ACCEPT_POLL_S",
    "MAX_CLIENTS",
    "MAX_PER_PEER",
    "SEND_TIMEOUT_S",
    "StatusServer",
    "StreamClient",
]
