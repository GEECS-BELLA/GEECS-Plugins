"""``investigate``: the session is started with nothing that could change anything, and reads only what is committed."""

from __future__ import annotations

import json
import os
import subprocess

import httpx
import pytest

from geecs_troubleshoot import investigate
from geecs_troubleshoot.__main__ import main

PAGE = "https://front.test/troubleshoot/cases/abc"


def git(repo, *words):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *words], check=True, capture_output=True)  # fmt: skip


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A person's machine: a clone with a key nobody committed, and a ``claude`` that writes down how it was started."""
    origin, clone = tmp_path / "facility.git", tmp_path / "my-clone"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    (origin / "CLAUDE.md").write_text("the map")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "one")
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    (clone / ".env").write_text("KEY=secret")
    (clone / "CLAUDE.md").write_text("half done")
    bin = tmp_path / "bin"
    bin.mkdir()
    (bin / "claude").write_text(f'#!/bin/bash\nprintf "%s\\0" "$@" > {tmp_path}/argv; env -0 > {tmp_path}/env; pwd > {tmp_path}/cwd; exit 7\n')  # fmt: skip
    (bin / "looker").write_text("#!/bin/bash\n")
    for f in bin.iterdir():
        f.chmod(0o755)
    for k, v in {
        "PATH": f"{bin}{os.pathsep}{os.environ['PATH']}", "GEECS_TROUBLESHOOT_CLAUDE_URL": "https://model.test/v1/", "GEECS_TROUBLESHOOT_CLAUDE_KEY": "mine",
        "GEECS_TROUBLESHOOT_LOOK": "looker -m geecs_mcp --read-only", "GEECS_TROUBLESHOOT_REPOS": str(clone), "GEECS_TROUBLESHOOT_HOME": str(tmp_path / "home"),
        "ANTHROPIC_API_KEY": "another", "CLAUDE_CODE_USE_BEDROCK": "1",
    }.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    page = httpx.MockTransport(lambda r: httpx.Response(200, json={"title": "U_Cam", "findings": []}) if r.url.path == "/troubleshoot/api/cases/abc" else httpx.Response(404))  # fmt: skip
    monkeypatch.setattr(investigate, "web", lambda: httpx.Client(transport=page))
    return tmp_path


def started(machine) -> tuple[list[str], dict[str, str]]:
    argv = (machine / "argv").read_text().split("\0")[:-1]
    env = dict(e.split("=", 1) for e in (machine / "env").read_text().split("\0") if e)
    return argv, env


def test_the_session_has_no_tool_that_changes_anything(machine):
    with pytest.raises(SystemExit) as end:
        main(["investigate", PAGE])
    assert end.value.code == 7
    argv, env = started(machine)
    after = {flag: argv[argv.index(flag) + 1] for flag in ("--tools", "--allowedTools", "--permission-mode", "--model")}  # fmt: skip
    assert after == {"--tools": "Read,Grep,Glob", "--allowedTools": "mcp__look", "--permission-mode": "dontAsk", "--model": "claude-opus-5-6"}  # fmt: skip
    assert {"--restricted", "--strict-mcp-config"} <= set(argv)
    assert json.loads(argv[argv.index("--mcp-config") + 1]) == {"mcpServers": {"look": {"command": "looker", "args": ["-m", "geecs_mcp", "--read-only"]}}}  # fmt: skip
    assert not [a for a in argv if a.startswith(("--add-dir", "--dangerously", "--settings"))]  # fmt: skip
    assert env["ANTHROPIC_BASE_URL"] == "https://model.test" and env["ANTHROPIC_AUTH_TOKEN"] == "mine"  # fmt: skip
    assert "ANTHROPIC_API_KEY" not in env and "CLAUDE_CODE_USE_BEDROCK" not in env
    assert env["CLAUDE_CONFIG_DIR"] == str(machine / "home/claude")
    assert "mine" not in argv


def test_it_reads_what_is_committed_and_nothing_else(machine):
    for _ in range(2):
        with pytest.raises(SystemExit):
            main(["investigate", PAGE])
    work = machine / "home/work"
    assert (machine / "cwd").read_text().strip() == str(work.resolve())
    assert sorted(p.name for p in (work / "facility").iterdir()) == ["CLAUDE.md"]
    assert (work / "facility/CLAUDE.md").read_text() == "the map"
    assert json.loads((work / "case-abc.json").read_text())["title"] == "U_Cam"
    assert (machine / "home").stat().st_mode & 0o077 == 0
    (machine / "facility.git/NEW.md").write_text("new")
    git(machine / "facility.git", "add", ".")
    git(machine / "facility.git", "commit", "-qm", "two")
    git(machine / "my-clone", "fetch", "-q")
    with pytest.raises(SystemExit):
        main(["investigate", PAGE])
    assert (work / "facility/NEW.md").exists()


def test_a_clone_whose_origin_has_no_name_replaces_no_folder(machine):
    git(machine / "my-clone", "remote", "set-url", "origin", "/somewhere/.git")
    (machine / "home/work").mkdir(parents=True)
    (machine / "home/work/kept").write_text("")
    with pytest.raises(SystemExit, match="no name"):
        main(["investigate", PAGE])
    assert (machine / "home/work/kept").exists()


@pytest.mark.parametrize("key, value, says", [
    ("GEECS_TROUBLESHOOT_CLAUDE_KEY", "", "set GEECS_TROUBLESHOOT_CLAUDE_KEY"),
    ("GEECS_TROUBLESHOOT_LOOK", "looker -m geecs_mcp", "no --read-only"),
    ("GEECS_TROUBLESHOOT_LOOK", "nosuch --read-only", "not found: nosuch"),
    ("GEECS_TROUBLESHOOT_REPOS", "/nowhere", "/nowhere"),
])  # fmt: skip
def test_what_is_not_set_up_is_named_and_nothing_starts(machine, monkeypatch, key, value, says):  # fmt: skip
    monkeypatch.setenv(key, value)
    with pytest.raises(SystemExit) as end:
        main(["investigate", PAGE])
    assert says in str(end.value.code) and not (machine / "argv").exists()


@pytest.mark.parametrize("address", ["abc", "https://front.test/cases/", "https://front.test/cases/a?b", "https://front.test/troubleshoot/cases/gone"])  # fmt: skip
def test_an_address_that_is_no_case_starts_nothing(machine, address):
    with pytest.raises(SystemExit) as end:
        main(["investigate", address])
    assert isinstance(end.value.code, str) and not (machine / "argv").exists()
