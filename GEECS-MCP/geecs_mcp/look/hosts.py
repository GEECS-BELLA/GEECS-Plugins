"""The IOC hosts over ssh: which they are, and what is asked of them.

This is the one place that is not an HTTP client. What can be asked is
``on_host.py``, which runs there: a few fixed commands that only read. A
person's own ssh account can do anything on a host, so the words are checked
here too, by that same file, before anything is sent; a service's key can be
held to that file by the host itself (``deploy/DEPLOYMENT.md``).
"""

from __future__ import annotations

import gzip
import shlex
import subprocess
from pathlib import Path
from typing import Optional

import anyio
import yaml

from geecs_mcp import config
from geecs_mcp.clients import ServiceUnavailable
from geecs_mcp.identity import InvalidArgument
from geecs_mcp.look import on_host
from geecs_mcp.look.on_host import LOG_BYTES, TOPICS

#: What runs there, sent along to a host that has not got it.
SCRIPT = Path(on_host.__file__).read_text(encoding="utf-8")
#: The ssh targets found to be such hosts.
_without: set[str] = set()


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


async def _ssh(target: str, line: str) -> subprocess.CompletedProcess[bytes]:
    # never this process's own input: it is the client's requests, and ssh would take them
    command = ["ssh", "-n", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "--", target, line]  # fmt: skip
    return await anyio.run_process(command, stdin=subprocess.DEVNULL, check=False)


async def _ask(host: str, *words: str) -> bytes:
    """What *host* answers to one of ``on_host``'s questions."""
    try:
        on_host.command(list(words))
    except on_host.Refused as exc:
        raise InvalidArgument(str(exc)) from exc
    hosts = inventory()
    if host not in hosts:
        raise InvalidArgument(f"not an IOC host: {host!r}; they are {', '.join(sorted(hosts))}")  # fmt: skip
    target, said = hosts[host], shlex.join(words)
    try:
        with anyio.fail_after(on_host.TIMEOUT_S + 10):
            if target not in _without:
                done = await _ssh(target, f"geecs-look {said}")
                # the far shell knows no such command; a program that it ran may end with 127 too
                if done.returncode == 127 and b"geecs-look" in done.stderr:
                    _without.add(target)
            if target in _without:
                done = await _ssh(target, f"python3 -I -c {shlex.quote(SCRIPT)} {said}")
    except TimeoutError as exc:
        raise ServiceUnavailable(host, target, "no answer in time") from exc
    if done.returncode != 0:
        why = done.stderr.decode(errors="replace").strip()[-400:]
        raise ServiceUnavailable(host, target, why or f"the command ended with {done.returncode}")  # fmt: skip
    return done.stdout


async def topic(host: str, name: str) -> str:
    """One of ``TOPICS`` on *host*."""
    if name not in TOPICS:
        raise InvalidArgument(f"not a topic: {name!r}; they are {', '.join(TOPICS)}")
    return (await _ask(host, name)).decode(errors="replace")


async def ping(host: str, address: str) -> str:
    """Whether *address*, a device's on a private network, answers *host*."""
    return (await _ask(host, "ping", address)).decode(errors="replace")


async def log(host: str, container: str, since: Optional[str], until: Optional[str]) -> bytes:  # fmt: skip
    """A container's log with Docker's own times, its newest ``LOG_BYTES``, packed."""
    return await _ask(host, "log", container, since or "-", until or "-")


def unpacked(log: bytes) -> tuple[str, bool]:
    """The log's words, and whether an older part of it was left out."""
    whole = gzip.decompress(log)
    cut = len(whole) >= LOG_BYTES
    text = whole.decode(errors="replace")
    return (text.partition("\n")[2] if cut else text), cut


async def values(host: str, container: str, pvs: list[str]) -> str:
    """The present values an IOC serves, asked inside its own container."""
    return (await _ask(host, "values", container, *pvs)).decode(errors="replace")
