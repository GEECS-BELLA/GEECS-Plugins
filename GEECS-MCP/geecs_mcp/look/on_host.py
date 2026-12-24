#!/usr/bin/python3 -I
"""``geecs-look``: what may be looked at on an IOC host, and nothing else. It runs on the host.

This file is the one copy of these commands. ``hosts.py`` sends it the words
over ssh. Installed as ``/usr/local/bin/geecs-look`` and set as an ssh key's
forced command, it is all that key can do there, whatever is asked for; on a
host without it, ``hosts.py`` sends this file's text along.

    containers | network | usb | load | kernel
    ping <private IPv4 address>
    log <container> [<since> or - [<until>]]
    values <container> <PV>...

The words come as arguments, or in ``SSH_ORIGINAL_COMMAND``. No shell ever
reads them: each is checked against a pattern and handed on as an argument.
Python's own library alone: the host has nothing of this repo.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shlex
import sys

#: Here too: a client that goes away does not end a command.
TIMEOUT_S = 45
#: The most of a log that is read, its newest part: about two seconds of work to tell.
LOG_BYTES = 40_000_000
#: Each may take a second and a half when it is not served: together below TIMEOUT_S.
MAX_PVS = 20

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
PV = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:.$\-]{0,119}")
TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d(\.\d+)?)?(Z|[+-]\d\d:\d\d)|\d{1,5}[mh]", re.ASCII)  # fmt: skip

#: What can be asked of a host, and the line that answers it.
TOPICS = {
    "containers": "docker ps -a --format '{{.Names}} | {{.Status}} | {{.Image}}'",
    "network": "ip -br addr show; echo; ip neigh show",
    "usb": "lsusb 2>&1; echo; ls -l /dev/serial/by-id 2>&1 || true",
    "load": "uptime; free -m; df -h /",
    "kernel": "journalctl -k --no-pager --since -48h 2>&1 | grep -vF ' systemd[1]: ' | tail -n 150",
}
#: No answer is an answer: ping's own exit code is not the command's.
PING = 'ping -c 4 -i 0.3 -W 1 "$1" 2>&1 || true'
LOG = f'set -o pipefail; docker logs --timestamps "$@" 2>&1 | tail -c {LOG_BYTES} | gzip -c'  # fmt: skip
#: Inside the IOC's container. One value at a time: with several, one that is not served hides the rest.
CAGET = (
    'export EPICS_CA_AUTO_ADDR_LIST=NO EPICS_CA_ADDR_LIST="127.0.0.1:$EPICS_CAS_SERVER_PORT"; '
    "get=$(ls /epics/epics-base/bin/*/caget 2>/dev/null | head -1); "
    '[ -n "$get" ] || { echo "this container has no caget" >&2; exit 3; }; '
    'for p in "$@"; do "$get" -w 1.5 -a -S -# 256 "$p" 2>/dev/null || echo "$p not served"; done'
)


class Refused(ValueError):
    """Not one of the things that can be looked at; the text says why."""


def _checked(what: str, value: str, pattern: re.Pattern[str]) -> str:
    if not pattern.fullmatch(value):
        raise Refused(f"not a {what}: {value!r}")
    return value


def _address(value: str) -> str:
    """A device's address on a private network; version 4 alone, since a version 6 one may carry any words after a %."""
    try:
        ip = ipaddress.IPv4Address(value)
    except ValueError:
        raise Refused(f"not an address: {value!r}") from None
    if not ip.is_private or ip.is_multicast or ip.is_unspecified:
        raise Refused(f"not a device's address on a private network: {value}")
    return str(ip)


def command(words: list[str]) -> list[str]:
    """The program that answers the words, with its arguments; ``Refused`` for all else."""
    verb, *rest = words or [""]
    if verb in TOPICS and not rest:
        return ["bash", "-c", TOPICS[verb]]
    if verb == "ping" and len(rest) == 1:
        return ["bash", "-c", PING, "_", _address(rest[0])]
    if verb == "log" and 1 <= len(rest) <= 3:
        name = _checked("container's name", rest[0], NAME)
        bounds = [
            w
            for option, value in zip(("--since", "--until"), rest[1:])
            if value != "-"
            for w in (option, _checked("time (2026-12-23T18:00:00Z, or an age such as 90m or 6h)", value, TIME))
        ]  # fmt: skip
        return ["bash", "-c", LOG, "_", *bounds, name]
    if verb == "values" and rest:
        name = _checked("container's name", rest[0], NAME)
        if not 1 <= len(rest) - 1 <= MAX_PVS:
            raise Refused(f"name 1 to {MAX_PVS} PVs")
        return ["docker", "exec", name, "sh", "-c", CAGET, "_", *(_checked("PV name", p, PV) for p in rest[1:])]  # fmt: skip
    raise Refused(f"only these are answered here: {', '.join(TOPICS)}, ping, log and values")  # fmt: skip


def main() -> None:
    """Become the program that answers; 2 when the words are refused."""
    try:
        words = sys.argv[1:] or shlex.split(os.environ.get("SSH_ORIGINAL_COMMAND", ""))
        program = command(words[1:] if words[:1] == ["geecs-look"] else words)
    except ValueError as exc:
        print(f"geecs-look: {exc}", file=sys.stderr)
        sys.exit(2)
    os.execvp("timeout", ["timeout", str(TIMEOUT_S), *program])


if __name__ == "__main__":
    main()
