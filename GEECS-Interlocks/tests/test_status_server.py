"""The Master Control stream over a real socket: every client, the same frames."""

import dataclasses
import socket
import time

import pytest

from geecs_interlocks.monitor import InterlockStatus, Snapshot
from geecs_interlocks.status_server import StatusServer
from geecs_interlocks.wire import parse_status, read_frame


def fresh(snapshot):
    """*snapshot* as a running monitor publishes it: taken just now."""
    return dataclasses.replace(snapshot, taken=time.time(), mono=time.monotonic())


@pytest.fixture
def server():
    current = {"snap": Snapshot((InterlockStatus("a", "", "", "ok"),))}
    srv = StatusServer(
        lambda: fresh(current["snap"]),
        "127.0.0.1",
        0,
        interval=0.02,
    )
    srv.start()
    srv.current = current
    yield srv
    srv.stop()


def connect(srv):
    return socket.create_connection(srv.address, timeout=2)


def test_every_client_reads_the_verdict(server):
    with connect(server) as one, connect(server) as two:
        assert read_frame(one) == read_frame(two) == "SAFE | OK: a"
        deadline = time.time() + 2
        while len(server.clients()) < 2 and time.time() < deadline:
            time.sleep(0.01)
        assert len(server.clients()) == 2


def test_frames_follow_the_snapshot(server):
    with connect(server) as sock:
        read_frame(sock)
        server.current["snap"] = Snapshot(
            (InterlockStatus("a", "", "", "tripped", "P=5"),)
        )
        deadline = time.time() + 2
        while time.time() < deadline:
            if not parse_status(read_frame(sock)).safe:
                break
        else:
            pytest.fail("the trip never reached the stream")
    assert server.current_message() == "WARNING! TRIPPED | TRIPPED: a - P=5"


def test_a_departed_client_is_dropped(server):
    sock = connect(server)
    read_frame(sock)
    sock.close()
    deadline = time.time() + 3
    while server.clients() and time.time() < deadline:
        time.sleep(0.02)
    assert server.clients() == []
    assert server.frames_sent > 0


def test_the_address_after_stop_is_the_requested_one():
    srv = StatusServer(lambda: Snapshot(), "127.0.0.1", 0)
    srv.start()
    srv.stop()
    assert srv.address == ("127.0.0.1", 0)


def test_a_taken_port_raises(server):
    other = StatusServer(lambda: Snapshot(), "127.0.0.1", server.address[1])
    with pytest.raises(OSError):
        other.start()


def test_the_stream_sends_the_summary_frame():
    srv = StatusServer(
        lambda: fresh(Snapshot((InterlockStatus("a", "", "", "tripped", "P=5"),))),
        "127.0.0.1",
        0,
        interval=0.02,
    )
    srv.start()
    try:
        with connect(srv) as sock:
            assert read_frame(sock) == "WARNING! TRIPPED | TRIPPED: a - P=5"
    finally:
        srv.stop()


def test_a_stalled_evaluation_trips_the_stream():
    """A last verdict of SAFE must not be re-sent once the loop stops replacing it."""
    safe = Snapshot(
        (InterlockStatus("a", "", "", "ok"),),
        taken=time.time(),  # the wall clock says now: only the monotonic stamp is old
        mono=time.monotonic() - 5,
    )
    assert safe.safe
    srv = StatusServer(lambda: safe, "127.0.0.1", 0, interval=0.02)
    srv.start()
    try:
        with connect(srv) as sock:
            message = read_frame(sock)
    finally:
        srv.stop()
    assert "WARNING" in message and "SAFE" not in message.upper().replace("UNSAFE", "")
    assert "evaluation stopped 5 s ago" in message
    assert not parse_status(message).safe


def make_server():
    snap = Snapshot((InterlockStatus("a", "", "", "ok"),))
    srv = StatusServer(lambda: fresh(snap), "127.0.0.1", 0, interval=0.02)
    srv.start()
    return srv


def test_an_accept_error_does_not_end_the_stream(monkeypatch):
    """A pending connection's error (or EMFILE) is retried, never the loop's end."""
    from geecs_interlocks import status_server

    monkeypatch.setattr(status_server, "ACCEPT_BACKOFF_S", 0.01)
    original, failures = socket.socket.accept, [OSError(24, "Too many open files")]

    def accept(sock):
        if failures:
            raise failures.pop()
        return original(sock)

    monkeypatch.setattr(socket.socket, "accept", accept)
    srv = make_server()
    try:
        with connect(srv) as sock:
            assert read_frame(sock) == "SAFE | OK: a"
        assert not failures
    finally:
        srv.stop()


def test_a_failed_thread_start_drops_only_that_client(monkeypatch):
    from geecs_interlocks import status_server

    srv = make_server()
    real, fail = status_server.threading.Thread, [True]

    class Thread(real):
        def start(self):
            if fail:
                fail.pop()
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(status_server, "ACCEPT_BACKOFF_S", 0.01)
    monkeypatch.setattr(status_server.threading, "Thread", Thread)
    try:
        with connect(srv) as first:
            with pytest.raises(ConnectionError):
                read_frame(first)
        with connect(srv) as second:
            assert read_frame(second) == "SAFE | OK: a"
        assert len(srv.clients()) <= 1
    finally:
        srv.stop()


def test_clients_beyond_the_cap_are_closed(monkeypatch):
    from geecs_interlocks import status_server

    monkeypatch.setattr(status_server, "MAX_CLIENTS", 2)
    srv = make_server()
    try:
        with connect(srv) as one, connect(srv) as two:
            read_frame(one), read_frame(two)
            with connect(srv) as three:
                with pytest.raises(ConnectionError):
                    read_frame(three)
            assert len(srv.clients()) == 2
    finally:
        srv.stop()


def drain_until_closed(sock, timeout=3.0):
    """Read frames until the server closes the stream; whether it did in time."""
    sock.settimeout(timeout)
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            read_frame(sock)
    except ConnectionError:
        return True
    except TimeoutError:
        pass
    return False


def test_a_peer_at_its_cap_loses_its_oldest_connection(monkeypatch):
    """A reconnecting consumer always gets back in; another peer is untouched."""
    from geecs_interlocks import status_server

    monkeypatch.setattr(status_server, "MAX_PER_PEER", 2)
    srv = make_server()
    pairs = [socket.socketpair() for _ in range(4)]
    try:
        peers = ["10.0.0.5", "10.0.0.5", "10.0.0.9", "10.0.0.5"]
        for (ours, _), host in zip(pairs, peers, strict=True):
            srv._admit(ours, (host, 1000))
        oldest, second, other, newest = (theirs for _, theirs in pairs)
        assert drain_until_closed(oldest)
        for sock in (second, other, newest):
            sock.settimeout(2)
            assert read_frame(sock) == "SAFE | OK: a"
        hosts = sorted(c.address.split(":")[0] for c in srv.clients())
        assert hosts == ["10.0.0.5", "10.0.0.5", "10.0.0.9"]
    finally:
        srv.stop()
        for a, b in pairs:
            a.close(), b.close()
