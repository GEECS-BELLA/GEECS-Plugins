"""The IOC hosts over ssh: which they are, and the few fixed commands run there.

This is the one place that is not an HTTP client. The ssh account can do
anything on a host, so what keeps this read-only is here: a command is one
of the functions below, each a fixed line that only reads, and whatever a
caller gives is checked against a pattern and quoted.
"""

from __future__ import annotations

import gzip
import ipaddress
import re
import shlex
import subprocess
from pathlib import Path
from typing import Optional

import anyio
import yaml

from geecs_mcp import config
from geecs_mcp.clients import ServiceUnavailable
from geecs_mcp.identity import InvalidArgument

SSH_TIMEOUT_S = 45.0
#: The most of a log that is read, its newest part: about two seconds of work to tell.
LOG_BYTES = 40_000_000
#: Each may take a second and a half when it is not served: together below SSH_TIMEOUT_S.
MAX_PVS = 20

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
_PV = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:.$\-]{0,119}")
_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d(\.\d+)?)?(Z|[+-]\d\d:\d\d)|\d{1,5}[mh]")  # fmt: skip

#: What can be asked of a host, and the line that answers it.
TOPICS = {
    "containers": "docker ps -a --format '{{.Names}} | {{.Status}} | {{.Image}}'",
    "network": "ip -br addr show; echo; ip neigh show",
    "usb": "lsusb 2>&1; echo; ls -l /dev/serial/by-id 2>&1 || true",
    "load": "uptime; free -m; df -h /",
    "kernel": "journalctl -k --no-pager --since -48h 2>&1 | grep -vF ' systemd[1]: ' | tail -n 150",
}

#: One value at a time: with several, one that is not served hides the rest.
_CAGET = (
    'export EPICS_CA_AUTO_ADDR_LIST=NO EPICS_CA_ADDR_LIST="127.0.0.1:$EPICS_CAS_SERVER_PORT"; '
    "get=$(ls /epics/epics-base/bin/*/caget 2>/dev/null | head -1); "
    '[ -n "$get" ] || { echo "this container has no caget" >&2; exit 3; }; '
    'for p in "$@"; do "$get" -w 1.5 -a -S -# 256 "$p" 2>/dev/null || echo "$p not served"; done'
)


def _checked(what: str, value: str, pattern: re.Pattern[str]) -> str:
    if not pattern.fullmatch(value or ""):
        raise InvalidArgument(f"not a {what}: {value!r}")
    return value


def inventory() -> dict[str, str]:
    """Each IOC host's ssh target, from the facility's Ansible inventory (group ``ioc_hosts``)."""
    path, account = config.look_setting("inventory"), config.look_setting("ssh_user")
    if not path or not account:
        raise ServiceUnavailable("IOC hosts", "(unconfigured)", f"set [look] inventory and ssh_user in {config.CONFIG_PATH}")  # fmt: skip
    try:
        tree = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
        hosts = tree["all"]["children"]["ioc_hosts"]["hosts"]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        raise ServiceUnavailable("IOC hosts", path, f"the inventory could not be read: {type(exc).__name__}: {exc}") from exc  # fmt: skip
    return {n: f"{(v or {}).get('ansible_user', account)}@{(v or {}).get('ansible_host', n)}" for n, v in hosts.items()}  # fmt: skip


async def _ssh(host: str, line: str) -> bytes:
    """Run one of this module's lines on *host*; its output."""
    hosts = inventory()
    if host not in hosts:
        raise InvalidArgument(f"not an IOC host: {host!r}; they are {', '.join(sorted(hosts))}")  # fmt: skip
    # ``timeout`` there too: a client that goes away does not end a command
    # never this process's own input: it is the client's requests, and ssh would take them
    command = ["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "--", hosts[host], f"timeout {SSH_TIMEOUT_S:.0f} bash -c {shlex.quote(line)}"]  # fmt: skip
    try:
        with anyio.fail_after(SSH_TIMEOUT_S + 10):
            done = await anyio.run_process(
                command, stdin=subprocess.DEVNULL, check=False
            )
    except TimeoutError as exc:
        raise ServiceUnavailable(host, hosts[host], "no answer in time") from exc
    if done.returncode != 0:
        why = done.stderr.decode(errors="replace").strip()[-400:]
        raise ServiceUnavailable(host, hosts[host], why or f"the command ended with {done.returncode}")  # fmt: skip
    return done.stdout


async def topic(host: str, name: str) -> str:
    """One of ``TOPICS`` on *host*."""
    if name not in TOPICS:
        raise InvalidArgument(f"not a topic: {name!r}; they are {', '.join(TOPICS)}")
    return (await _ssh(host, TOPICS[name])).decode(errors="replace")


async def ping(host: str, address: str) -> str:
    """Whether *address*, a device's on a private network, answers *host*."""
    try:
        # version 4 alone: a version 6 address may carry any words after a %
        ip = ipaddress.IPv4Address(address)
    except ValueError as exc:
        raise InvalidArgument(f"not an address: {address!r}") from exc
    if not ip.is_private or ip.is_multicast or ip.is_unspecified:
        raise InvalidArgument(f"not a device's address on a private network: {address}")
    # no answer is an answer: ping's own exit code is not the command's
    return (await _ssh(host, f"ping -c 4 -i 0.3 -W 1 {shlex.quote(str(ip))} 2>&1 || true")).decode(errors="replace")  # fmt: skip


async def log(host: str, container: str, since: Optional[str], until: Optional[str]) -> bytes:  # fmt: skip
    """A container's log with Docker's own times, its newest ``LOG_BYTES``, packed."""
    name = _checked("container's name", container, _NAME)
    bounds = "".join(
        f" --{k} {_checked('time (2026-12-23T18:00:00Z, or an age such as 90m or 6h)', v, _TIME)}"
        for k, v in (("since", since), ("until", until))
        if v
    )
    line = f"set -o pipefail; docker logs --timestamps{bounds} {name} 2>&1 | tail -c {LOG_BYTES} | gzip -c"
    return await _ssh(host, line)


def unpacked(log: bytes) -> tuple[str, bool]:
    """The log's words, and whether an older part of it was left out."""
    whole = gzip.decompress(log)
    cut = len(whole) >= LOG_BYTES
    text = whole.decode(errors="replace")
    return (text.partition("\n")[2] if cut else text), cut


async def values(host: str, container: str, pvs: list[str]) -> str:
    """The present values an IOC serves, asked inside its own container."""
    name = _checked("container's name", container, _NAME)
    if not pvs or len(pvs) > MAX_PVS:
        raise InvalidArgument(f"name 1 to {MAX_PVS} PVs")
    names = " ".join(shlex.quote(_checked("PV name", p, _PV)) for p in pvs)
    line = f"docker exec {name} sh -c {shlex.quote(_CAGET)} _ {names}"
    return (await _ssh(host, line)).decode(errors="replace")
