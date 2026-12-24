"""The look tools: the lines run on a host only read, what a caller gives cannot add to them, and the answers are told briefly."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys

import anyio
import httpx
import pytest

from geecs_mcp import clients, config, tool_names
from geecs_mcp.look import hosts, logs, on_host, tools
from geecs_mcp.server import create_read_only_server

STATE = {
    "experiments": [{"title": "Lab", "devices": {"state": "ok", "live": 1, "total": 2, "attention": [{"name": "U_Cam", "word": "error", "cause": "detector"}], "unsure": [], "dormant": []}}],
    "services": [{"title": "Portal", "health": {"word": "up"}}, {"title": "Docs", "health": None}],
    "systems": {"state": "ok", "checked": "now", "stale": False, "hosts": [
        {"host": "host1", "ok": True, "services": [{"name": "u-cam", "state": "running"}, {"name": "relay", "state": "running"}, {"name": "u-stage", "state": "exited", "restarts": 3}]},
        {"host": "host2", "ok": True, "services": [{"name": "relay", "state": "running"}]},
    ]},
}  # fmt: skip


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A facility: its config.ini, its inventory, its web services, and an ``ssh`` that runs the line here, with a ``docker`` of its own."""
    (tmp_path / "hosts.yml").write_text(
        "all:\n  children:\n    services_box: {hosts: {box: {ansible_host: 10.0.0.1}}}\n"
        "    ioc_hosts:\n      hosts:\n        host1: {ansible_host: 10.0.0.2}\n        host2:\n"
    )
    ini = tmp_path / "config.ini"
    ini.write_text(
        "[mcp]\ncontrol_room_url = http://room\nlogbook_url = http://log\n[archiver]\nurl = http://arch\n"
        f"[look]\ninventory = {tmp_path / 'hosts.yml'}\nssh_user = me\n"
    )
    monkeypatch.setattr(config, "CONFIG_PATH", ini)
    config.clear_config_cache()
    bin = tmp_path / "bin"
    bin.mkdir()
    ran = tmp_path / "ran"
    for name, body in {
        # as the real one: it takes what its input holds, then runs the line as the far shell would
        "ssh": f'cat > {tmp_path / "taken"}; while [ "$1" != -- ]; do shift; done; echo "$2 ${{3:0:12}}" >> {ran}; shift 2; exec bash -c "$*"',
        "timeout": 'shift; exec "$@"',
        "docker": f'printf "%s\\n" "$*" >> {ran}; [ "$1" = logs ] && cat {tmp_path / "log"} || printf "[%s]\\n" "$@"',
        "ping": f'printf "ping %s\\n" "$*" >> {ran}; echo "0% packet loss"; exit 1',
    }.items():
        (bin / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin}{os.pathsep}{os.environ['PATH']}")
    answers: dict[str, object] = {"/api/state": STATE}
    asked: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        body = answers.get(request.url.path)
        return httpx.Response(404, json={"detail": "none"}) if body is None else httpx.Response(200, json=body)  # fmt: skip

    monkeypatch.setattr(clients, "transport_for", lambda service: httpx.MockTransport(answer))  # fmt: skip
    clients._clients.clear()
    hosts._without.clear()
    yield type("Site", (), {"answers": answers, "asked": asked, "ran": ran, "log": tmp_path / "log", "ini": ini, "bin": bin})  # fmt: skip
    clients._clients.clear()
    config.clear_config_cache()


async def test_the_facility_is_told_with_its_faults(site):
    got = json.loads(await tools.look_facility())
    assert got["ok"] and got["experiments"][0]["faults"][0]["name"] == "U_Cam"
    assert got["ioc_status"]["state"] == got["experiments"][0]["device_list"]["state"] == "ok"  # fmt: skip
    assert got["ioc_hosts"][0]["running"] == ["u-cam", "relay"]
    assert got["ioc_hosts"][0]["not_running"][0]["name"] == "u-stage"


async def test_a_source_that_was_not_read_is_not_told_as_healthy(site):
    unread = {"state": "unread", "detail": "the status file is not there"}
    site.answers["/api/state"] = {"experiments": [{"title": "Lab", "devices": {"state": "reading", "detail": "first read"}}, {"title": "Other", "devices": {"state": "none"}}], "systems": unread}  # fmt: skip
    got = json.loads(await tools.look_facility())
    assert [e["device_list"] for e in got["experiments"]] == [{"state": "reading", "why": "first read"}, {"state": "none"}]  # fmt: skip
    assert got["ioc_status"] == {"state": "unread", "why": unread["detail"], "checked": None, "stale": None}  # fmt: skip
    refused = await tools.look_ioc_log("u-cam")
    assert "not known" in refused and unread["detail"] in refused


async def test_a_device_is_told_with_short_arrays_and_its_writes(site):
    site.answers["/api/devices/U_Cam"] = {"name": "U_Cam", "state": "error", "roles": [{"role": "image", "value": list(range(500)), "locked": False}, {"role": "gain", "value": None}]}  # fmt: skip
    got = json.loads(await tools.look_device("U_Cam"))
    assert got["roles"][0]["value"] == {"first": list(range(16)), "of": 500}
    assert got["writes_from_the_web_pages"].startswith("not read")
    site.answers["/api/devices/U_Cam/writes"] = {"writes": [{"id": n} for n in range(50)]}  # fmt: skip
    got = json.loads(await tools.look_device("U_Cam"))
    assert [w["id"] for w in got["writes_from_the_web_pages"]] == list(range(30, 50))
    assert {r.method for r in site.asked} == {"GET"}


async def test_a_log_is_told_by_kinds_with_what_began_when(site):
    site.log.write_text(
        "2026-12-22T20:00:00Z \x1b[1mstarted\x1b[0m\n2026-12-22T23:37:55Z 2026/12/22 23:37:55.8 Connect write error\n"
        + "".join(f"2026-12-22T23:38:{n:02d}Z 2026/12/22 23:38:{n:02d}.8 POLL error, status=3 value={n}\n" for n in range(60))
    )  # fmt: skip
    got = json.loads(await tools.look_ioc_log("u-cam", last=2))
    assert got["host"] == "host1" and got["lines_read"] == 62
    assert [(k["text"][-13:], k["times"]) for k in got["kinds"]][0] == ("started", 1)
    assert got["kinds"][2]["times"] == 60 and got["kinds"][2]["last"].endswith("38:59Z")
    assert len(got["last"]) == 2 and "first" not in got
    got = json.loads(await tools.look_ioc_log("u-cam", contains="CONNECT", first=5, since="6h"))  # fmt: skip
    assert got["lines_matched"] == 1 and len(got["first"]) == 1
    assert "logs --timestamps --since 6h u-cam" in site.ran.read_text()
    assert site.ran.read_text().startswith("me@10.0.0.2 geecs-look l\n")


async def test_values_are_asked_in_the_iocs_own_container(site):
    got = json.loads(await tools.look_ioc_values("u-cam", ["lab:cam:State_RBV", "lab:cam:Gain.VAL"]))  # fmt: skip
    assert got["ok"], got
    assert got["values"][:4] == ["[exec]", "[u-cam]", "[sh]", "[-c]"]
    assert got["values"][-3:] == ["[_]", "[lab:cam:State_RBV]", "[lab:cam:Gain.VAL]"]


async def test_a_device_that_does_not_answer_a_ping_is_an_answer(site):
    got = json.loads(await tools.look_ping("host1", "10.0.0.9"))
    assert got["ok"] and "packet loss" in got["output"]


BAD = ["; touch {0}", "$(touch {0})", "`touch {0}`", "a\ntouch {0}", "a' ; touch {0} ; '", "--help", "-x", "", "a b", "fe80::1%;touch {0}", "fe80::1%$(touch {0})", "::1"]  # fmt: skip


@pytest.mark.parametrize("bad", BAD)
async def test_nothing_a_caller_gives_adds_a_command(site, tmp_path, monkeypatch, bad):
    made = tmp_path / "made"
    bad = bad.format(made)

    async def host1(ioc: str) -> str:
        return "host1"

    monkeypatch.setattr(tools, "_where", host1)
    said = [
        await tools.look_ioc_log(bad), await tools.look_ioc_log("u-cam", since=bad or "x"), await tools.look_ioc_log("u-cam", until=bad or "x"),
        await tools.look_ioc_values(bad, ["a:b"]), await tools.look_ioc_values("u-cam", [bad]),
        await tools.look_host(bad, "load"), await tools.look_host("host1", bad),
        await tools.look_ping(bad, "10.0.0.9"), await tools.look_ping("host1", bad),
    ]  # fmt: skip
    assert [json.loads(s)["error_kind"] for s in said] == ["invalid_request"] * len(said)  # fmt: skip
    assert not made.exists() and not site.ran.exists()


@pytest.mark.parametrize("address", ["8.8.8.8", "224.0.0.1", "0.0.0.0", "htu.example.org", "10.0.0.0/8"])  # fmt: skip
async def test_only_a_private_address_is_pinged(site, address):
    assert json.loads(await tools.look_ping("host1", address))["error_kind"] == "invalid_request"  # fmt: skip


async def test_the_services_box_is_no_ioc_host(site):
    assert json.loads(await tools.look_host("box", "load"))["error_kind"] == "invalid_request"  # fmt: skip


async def test_an_ioc_on_no_host_or_on_two_is_not_guessed(site):
    for ioc in ("u-none", "relay"):
        assert json.loads(await tools.look_ioc_log(ioc))["error_kind"] == "not_found"


def test_every_line_run_on_a_host_only_reads():
    """The words that change something on a host are in none of them; a new line is judged here."""
    lines = [*on_host.TOPICS.values(), on_host.PING, on_host.LOG, on_host.CAGET]
    for line in lines:
        for word in ("caput", "restart", "stop", "kill", "rm ", "sudo", "compose", "> ", ">>", "tee", "docker exec"):  # fmt: skip
            assert word not in line.replace("2>&1", "").replace("2>/dev/null", "").replace(">&2", ""), (word, line)  # fmt: skip


def forced(site, asked: str) -> subprocess.CompletedProcess[str]:
    """What a key held to the script gets for *asked*, sent as any ssh client can."""
    return subprocess.run([sys.executable, "-I", on_host.__file__], env={"PATH": os.environ["PATH"], "SSH_ORIGINAL_COMMAND": asked}, capture_output=True, text=True, errors="replace", timeout=20)  # fmt: skip


async def test_a_host_that_has_the_script_is_asked_with_words_alone(site):
    """And one that has not is asked with the script's text, once it said so."""
    await tools.look_ping("host1", "10.0.0.9")
    await tools.look_ping("host1", "10.0.0.9")
    sent = [line for line in site.ran.read_text().splitlines() if line.startswith("me@")]  # fmt: skip
    assert sent == ["me@10.0.0.2 geecs-look p", *["me@10.0.0.2 python3 -I -"] * 2]
    site.ran.unlink()
    hosts._without.clear()
    there = site.bin / "geecs-look"
    there.write_text(f'#!/bin/bash\nexec {sys.executable} -I {on_host.__file__} "$@"\n')
    there.chmod(0o755)
    got = json.loads(await tools.look_ioc_values("u-cam", ["lab:cam:State.VAL$"]))
    assert got["values"][-1] == "[lab:cam:State.VAL$]"
    sent = [line for line in site.ran.read_text().splitlines() if line.startswith("me@")]  # fmt: skip
    assert sent == ["me@10.0.0.2 geecs-look v"]


async def test_a_container_without_a_shell_is_no_host_without_the_script(site):
    """docker ends with 127 as well, and a held key gets no answer to the script's text."""
    there = site.bin / "geecs-look"
    there.write_text(f'#!/bin/bash\nexec {sys.executable} -I {on_host.__file__} "$@"\n')
    there.chmod(0o755)
    (site.bin / "docker").write_text("#!/bin/bash\necho 'exec: \"sh\": executable file not found in $PATH' >&2; exit 127\n")  # fmt: skip
    got = json.loads(await tools.look_ioc_values("u-cam", ["a:b"]))
    assert "executable file not found" in got["message"] and not hosts._without
    assert json.loads(await tools.look_ping("host1", "10.0.0.9"))["ok"]


@pytest.mark.parametrize("asked, ran", [
    ("geecs-look log u-cam 6h -", "logs --timestamps --since 6h u-cam"),
    ("log u-cam - 90m", "logs --timestamps --until 90m u-cam"),
    ("log u-cam", "logs --timestamps u-cam"),
    ("geecs-look ping 10.0.0.9", "ping -c 4 -i 0.3 -W 1 10.0.0.9"),
    ("containers", "ps -a --format"),
    ("values u-cam 'a:b.VAL$' c:d", "_ a:b.VAL$ c:d"),
])  # fmt: skip
def test_a_held_key_gets_what_can_be_looked_at(site, asked, ran):
    site.log.write_text("")
    done = forced(site, asked)
    assert done.returncode == 0 and ran in site.ran.read_text(), done.stderr


@pytest.mark.parametrize("asked", [
    "", "bash", "geecs-look", "geecs-look geecs-look load", "load; touch {0}", "load\ntouch {0}", "load x", "ping 10.0.0.9 -f", "ping 8.8.8.8", "ping $(touch {0})",
    "log --help", "log u-cam '6h; touch {0}'", "log u-cam 6h - more", "log u-cam \u0666h", "log 'u-cam", "values u-cam", "values u-cam '$(touch {0})'", "values -it x",
    "values u-cam " + "a:b " * 21, "docker exec u-cam caput a 1", "python3 -I -c 'open(\"{0}\", \"w\")'", "scp -t /tmp", "/usr/lib/openssh/sftp-server",
])  # fmt: skip
def test_a_held_key_gets_nothing_else(site, tmp_path, asked):
    made = tmp_path / "made"
    done = forced(site, asked.format(made))
    assert done.returncode == 2 and done.stderr.startswith("geecs-look: ")
    assert not made.exists() and not site.ran.exists()


async def test_the_past_is_thinned_and_an_unarchived_name_says_so(site):
    site.answers["/retrieval/data/getData.json"] = [{"data": [{"secs": 1798000000 + n, "val": n, "severity": 0} for n in range(1000)]}]  # fmt: skip
    got = json.loads(await tools.look_history("a:b", start="2026-12-22T15:00:00-08:00"))
    assert got["samples"] == 1000 and got["every"] == 4 and len(got["points"]) == 250
    assert got["from"] == "2026-12-22T23:00:00Z"
    del site.answers["/retrieval/data/getData.json"]
    assert "not archived" in json.loads(await tools.look_history("a:b"))["message"]
    assert json.loads(await tools.look_history("a:b", start="yesterday"))["error_kind"] == "invalid_request"  # fmt: skip


async def test_the_logbook_is_searched_by_a_devices_name(wired):
    """Against the logbook's own routes: an entry deleted since is not told."""

    async def post(body: str) -> str:
        entry = {"day": "2026-07-12", "book": "ops", "kind": "note", "author": "Ada", "body_md": body}  # fmt: skip
        return (await clients.call("logbook", "POST", "/api/entries", json=entry))["entry_id"]  # fmt: skip

    kept, gone, _ = await post(r"**U\_Cam: error**"), await post("U_Cam again"), await post("lunch")  # fmt: skip
    await clients.call("logbook", "DELETE", f"/api/entries/{gone}", params={"version": 1, "author": "Ada"})  # fmt: skip
    got = json.loads(await tools.look_logbook("u_cam"))
    assert [e["entry_id"] for e in got["entries"]] == [kept] and got["complete"], got


async def test_a_logbook_too_slow_to_read_whole_says_so(site, monkeypatch):
    site.answers["/api/entries"] = {"entries": [{"entry_id": "1", "body_md": "U_Cam"}], "next_cursor": "more"}  # fmt: skip
    monkeypatch.setattr(tools, "SEARCH_S", 0.2)
    got = json.loads(await tools.look_logbook("U_Cam"))
    assert got["ok"] and got["complete"] is False and got["entries"]


async def test_ssh_takes_none_of_the_clients_requests(site, tmp_path):
    """The server is spoken to over its own input: an ssh that shares it eats the next requests."""
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    start = f"import sys; from pathlib import Path; from geecs_mcp import config; config.CONFIG_PATH = Path({str(site.ini)!r}); sys.argv = ['geecs_mcp', '--read-only']; from geecs_mcp.__main__ import main; main()"  # fmt: skip
    transport = StdioTransport(sys.executable, ["-c", start], env=dict(os.environ))
    async with Client(transport) as client:
        with anyio.fail_after(30):
            async with anyio.create_task_group() as many:
                for _ in range(6):
                    many.start_soon(client.call_tool, "look_ping", {"host": "host1", "address": "10.0.0.9"})  # fmt: skip
    assert (tmp_path / "taken").read_text() == ""


async def test_a_step_up_the_address_is_no_device(site):
    assert json.loads(await tools.look_device(".."))["error_kind"] == "invalid_request"
    assert not site.asked


async def test_a_long_log_is_told_from_its_newest_part(site, monkeypatch):
    monkeypatch.setattr(hosts, "LOG_BYTES", 300)
    monkeypatch.setattr(hosts, "SCRIPT", hosts.SCRIPT.replace("40_000_000", "300"))
    site.log.write_text("".join(f"2026-12-22T20:00:{n:02d}Z line {n}\n" for n in range(60)))  # fmt: skip
    got = json.loads(await tools.look_ioc_log("u-cam"))
    assert got["older_part_left_out"] and got["lines_read"] < 12
    assert got["last"][-1].endswith("line 59")


async def test_a_page_that_is_no_archiver_is_the_services_fault(site, monkeypatch):
    page = httpx.MockTransport(lambda r: httpx.Response(200, text="<html>sign in</html>"))  # fmt: skip
    monkeypatch.setattr(clients, "transport_for", lambda service: page)
    got = json.loads(await tools.look_history("a:b"))
    assert got["error_kind"] == "service_unreachable" and got["service"] == "archiver"


async def test_a_packed_history_is_not_taken_for_a_cut_one(site, monkeypatch):
    packed = httpx.MockTransport(lambda r: httpx.Response(200, content=gzip.compress(b"[]"), headers={"content-encoding": "gzip"}))  # fmt: skip
    monkeypatch.setattr(clients, "transport_for", lambda service: packed)
    assert json.loads(await tools.look_history("a:b"))["samples"] == 0


async def test_a_history_too_long_is_refused_not_cut(site, monkeypatch):
    site.answers["/retrieval/data/getData.json"] = [{"data": [{"secs": 1, "val": 1}] * 99}]  # fmt: skip
    monkeypatch.setattr(tools, "HISTORY_BYTES", 100)
    assert "shorter" in json.loads(await tools.look_history("a:b"))["message"]


async def test_an_unset_inventory_names_its_key(site):
    site.ini.write_text("[mcp]\ncontrol_room_url = http://room\n")
    got = json.loads(await tools.look_host("host1", "load"))
    assert got["error_kind"] == "service_unreachable" and "[look]" in got["message"]


def test_the_read_only_server_has_no_tool_that_writes_or_halts():
    names = {t.name for t in anyio.run(create_read_only_server().list_tools)}
    assert names == {*tool_names.READ_TOOLS, *tool_names.LOOK_TOOLS}
    assert not names & {*tool_names.WRITE_TOOLS, *tool_names.STOP_TOOLS}


def test_the_look_tools_are_not_served_on_the_network():
    done = subprocess.run([sys.executable, "-m", "geecs_mcp", "--read-only", "--transport", "http"], capture_output=True, text=True, timeout=60)  # fmt: skip
    assert done.returncode == 2 and "stdio alone" in done.stderr


def test_a_fault_that_goes_on_is_told_however_early_it_began():
    kinds = [f"word{chr(97 + n // 26)}{chr(97 + n % 26)}" for n in range(100)]
    lines = ["fault", *kinds, "fault"]
    text = "\n".join(f"2026-12-22T20:{n // 60:02d}:{n % 60:02d}Z {w}" for n, w in enumerate(lines))  # fmt: skip
    got = logs.tell(text, None, 0, 0)["kinds"]
    assert got[0]["text"] == "fault" and got[0]["times"] == 2 and len(got) == 60


def test_many_kinds_keep_the_newest():
    text = "\n".join(f"2026-12-22T20:00:00Z word{chr(97 + n // 26)}{chr(97 + n % 26)}" for n in range(100))  # fmt: skip
    got = logs.tell(text, None, 1, 0)
    assert got["kinds_left_out"] == 40 and got["kinds"][-1]["text"] == "worddv"
