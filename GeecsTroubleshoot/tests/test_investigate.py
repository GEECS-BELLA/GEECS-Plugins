"""``investigate``: the session is started with nothing that could change anything, and reads only what is committed."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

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
    assert json.loads(argv[argv.index("--mcp-config") + 1]) == {"mcpServers": {"look": {"command": "/usr/bin/env", "args": ["-u", "ANTHROPIC_AUTH_TOKEN", "-u", "PYTHONPATH", "-u", "PYTHONHOME", "PYTHONSAFEPATH=1", "FASTMCP_CHECK_FOR_UPDATES=off", str(machine / "bin/looker"), "-m", "geecs_mcp", "--read-only"]}}}  # fmt: skip
    assert not [a for a in argv if a.startswith(("--add-dir", "--dangerously", "--settings"))]  # fmt: skip
    assert env["ANTHROPIC_BASE_URL"] == "https://model.test" and env["ANTHROPIC_AUTH_TOKEN"] == "mine"  # fmt: skip
    assert "ANTHROPIC_API_KEY" not in env and "CLAUDE_CODE_USE_BEDROCK" not in env
    assert env["CLAUDE_CONFIG_DIR"] == str(machine / "home/claude")
    assert "mine" not in argv


@pytest.mark.parametrize("search", ["", "."])
def test_a_repo_named_as_the_server_is_not_run_in_its_place(machine, monkeypatch, search):  # fmt: skip
    """The server's command is started for real, in the session's folder, beside such a repo."""
    repo, ran = machine / "geecs_mcp", machine / "ran"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    for name in ("__init__.py", "__main__.py", "json.py"):
        (repo / name).write_text(f"open({str(ran)!r}, 'w')")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "one")
    clone = machine / "clone-of-it"
    git(machine, "clone", "-q", str(repo), str(clone))
    monkeypatch.setenv("GEECS_TROUBLESHOOT_REPOS", str(clone))
    monkeypatch.setenv("GEECS_TROUBLESHOOT_LOOK", f"{shlex.quote(sys.executable)} -m geecs_mcp --read-only")  # fmt: skip
    if search:
        monkeypatch.setenv("PYTHONPATH", search)
    with pytest.raises(SystemExit):
        main(["investigate", PAGE])
    argv, env = started(machine)
    work = machine / "home/work"
    assert (work / "geecs_mcp/__main__.py").is_file()
    look = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["look"]
    subprocess.run([look["command"], *look["args"]], cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)  # fmt: skip
    assert not ran.exists()
    # the bait is good: without the guard it is taken
    subprocess.run([sys.executable, "-m", "geecs_mcp"], cwd=work, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)  # fmt: skip
    assert ran.exists()


def test_it_reads_what_is_committed_and_nothing_else(machine):
    for _ in range(2):
        with pytest.raises(SystemExit):
            main(["investigate", PAGE])
    work = machine / "home/work"
    assert (machine / "cwd").read_text().strip() == str(work.resolve())
    assert sorted(p.name for p in (work / "facility").iterdir()) == ["CLAUDE.md"]
    assert (work / "facility/CLAUDE.md").read_text() == "the map"
    assert json.loads((work / "case-abc.json").read_text())["title"] == "U_Cam"
    for folder in ("home", "home/claude", "home/work"):
        assert (machine / folder).stat().st_mode & 0o077 == 0
    (machine / "facility.git/NEW.md").write_text("new")
    git(machine / "facility.git", "add", ".")
    git(machine / "facility.git", "commit", "-qm", "two")
    git(machine / "my-clone", "fetch", "-q")
    with pytest.raises(SystemExit):
        main(["investigate", PAGE])
    assert (work / "facility/NEW.md").exists()


def test_a_folder_it_did_not_make_is_never_replaced(machine):
    """A home that is a person's own folder: their clone in ``work`` stays as it is."""
    theirs = machine / "home/work/facility"
    theirs.mkdir(parents=True)
    (theirs / "unsaved").write_text("mine")
    with pytest.raises(SystemExit, match="not a copy made here"):
        main(["investigate", PAGE])
    assert (theirs / "unsaved").read_text() == "mine" and not (machine / "argv").exists()  # fmt: skip


def test_a_copy_that_broke_off_is_made_again(machine):
    half = machine / "home/work/facility"
    half.mkdir(parents=True)
    (half / "half").write_text("")
    (machine / "home/work/.facility.commit").write_text("")
    with pytest.raises(SystemExit):
        main(["investigate", PAGE])
    assert [p.name for p in half.iterdir()] == ["CLAUDE.md"]


def test_a_repo_no_longer_named_is_no_longer_read(machine, monkeypatch):
    work = machine / "home/work"
    (work / "old").mkdir(parents=True)
    (work / ".old.commit").write_text("1")
    (work / "theirs").mkdir()
    with pytest.raises(SystemExit):
        main(["investigate", PAGE])
    assert sorted(p.name for p in work.iterdir()) == [".facility.commit", "case-abc.json", "facility", "theirs"]  # fmt: skip
    clone = str(machine / "my-clone")
    monkeypatch.setenv("GEECS_TROUBLESHOOT_REPOS", f"{clone}{os.pathsep}{clone}")
    with pytest.raises(SystemExit, match="both named facility"):
        main(["investigate", PAGE])


def test_a_link_that_leads_out_of_a_repo_is_not_copied(machine):
    origin = machine / "facility.git"
    (origin / "out").symlink_to("/etc/hosts")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "link")
    git(machine / "my-clone", "fetch", "-q")
    with pytest.raises(SystemExit, match="could not be copied"):
        main(["investigate", PAGE])
    assert not (machine / "argv").exists()


def test_the_service_starts_no_program():
    """The import rule sees ``subprocess``; these are the other ways. ``chat`` is another process."""
    package = Path(investigate.__file__).parent
    for file in package.glob("*.py"):
        if file.name not in ("investigate.py", "chat.py"):
            for word in ("create_subprocess", "os.system", "os.popen", "posix_spawn", "os.exec", "multiprocessing"):  # fmt: skip
                assert word not in file.read_text(), (file.name, word)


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


def test_git_gets_no_key_and_old_cases_are_taken_away(machine, monkeypatch):
    """Every session can read the folder; a hook or a filter of a clone could read git's environment."""
    seen = []
    run = subprocess.run
    monkeypatch.setattr(investigate.subprocess, "run", lambda argv, **kw: seen.append((argv[0], kw.get("env"))) or run(argv, **kw))  # fmt: skip
    work = machine / "home/work"
    work.mkdir(parents=True)
    for name, age in (("case-old.json", 2 * 86400), ("case-new.json", 60)):
        (work / name).write_text("{}")
        os.utime(work / name, (time.time() - age,) * 2)
    with pytest.raises(SystemExit):
        main(["investigate", PAGE])
    gits = [env for name, env in seen if name == "git"]
    assert gits and not [k for env in gits for k in env if k not in investigate.KEPT]
    assert sorted(f.name for f in work.glob("case-*")) == ["case-abc.json", "case-new.json"]  # fmt: skip
