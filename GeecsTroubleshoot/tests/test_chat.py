"""``chat``: a case's page talks with a session that has ``investigate``'s lock, one message at a time, and nothing is left running."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from conftest import CAMERA, finished, report
from fastapi.testclient import TestClient

from geecs_troubleshoot import chat, investigate
from geecs_troubleshoot.settings import Settings, SettingsError

#: Claude Code's part: notes how it was started, answers as the message says, starts a child as it does, and knows the conversations in ``kept``.
CLAUDE = """#!{python}
import json, os, signal, subprocess, sys, time
said = sys.stdin.read()
note = dict(argv=sys.argv[1:], said=said, env=dict(os.environ), cwd=os.getcwd())
open("{root}/runs", "a").write(json.dumps(note) + "\\n")
said = said.split("\\n\\n")[-1]  # not what was said before
def out(type, **more): print(json.dumps(dict(type=type, **more)), flush=True)
def model(*content, model="claude-opus-5-6"): out("assistant", message=dict(model=model, content=list(content)))
if "dead" in said: sys.exit("broken: secret")
kept = "{root}/kept-" + sys.argv[sys.argv.index("--resume" if "--resume" in sys.argv else "--session-id") + 1]
if "--resume" in sys.argv and not os.path.exists(kept):
    why = "No conversation found with session ID: " + kept[-36:]
    out("result", subtype="error_during_execution", is_error=True, num_turns=0, errors=[why], startup_failure_reason="resume_target_not_found"); sys.exit(why)
out("system", subtype="init")
print("not json", flush=True)
if "down" in said:
    model(dict(type="text", text="API Error"), model="<synthetic>")
    out("result", subtype="success", is_error=True, result="API Error: 401 no such key: secret"); sys.exit(1)
open(kept, "w").close()
out("stream_event", event=dict(type="message_start"))
out("stream_event", event=dict(type="content_block_delta", delta=dict(type="text_delta", text="I look first")))
model(dict(type="tool_use", name="mcp__look__look_ioc_log", input=dict(ioc="cam1", since="6h")), dict(type="tool_use", name="Read", input=dict(file_path=os.getcwd() + "/facility/CLAUDE.md")))
if "hang" in said:
    if "deaf" in said: signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen(["sleep", "300"]); open("{root}/pids", "w").write(f"{{os.getpid()}} {{child.pid}}"); time.sleep(300)
if "long" in said: out("result", subtype="error_max_turns"); sys.exit(1)
out("result", subtype="success", is_error=False, result="Restart it. <b>now</b>")
if "linger" in said: signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)
"""


def git(repo: Path, *words: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *words], check=True, capture_output=True)  # fmt: skip


@pytest.fixture
def box(tmp_path, monkeypatch) -> Path:
    """The services box: the service's settings, a facility repo with its clone, and a stand-in for Claude Code."""
    root = tmp_path / "box"
    origin, bin = root / "facility.git", root / "bin"
    for folder in (origin, bin):
        folder.mkdir(parents=True)
    git(origin, "init", "-q", "-b", "main")
    (origin / "CLAUDE.md").write_text("the map")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "one")
    git(root, "clone", "-q", str(origin), str(root / "clone"))
    (bin / "claude").write_text(CLAUDE.format(python=sys.executable, root=root))
    (bin / "looker").write_text("#!/bin/bash\n")
    for f in bin.iterdir():
        f.chmod(0o755)
    for k, v in {
        "PATH": f"{bin}{os.pathsep}{os.environ['PATH']}", "GEECS_TROUBLESHOOT_CLAUDE_URL": "https://model.test", "GEECS_TROUBLESHOOT_CLAUDE_KEY": "secret",
        "GEECS_TROUBLESHOOT_LOOK": "looker --read-only", "GEECS_TROUBLESHOOT_REPOS": str(root / "clone"), "GEECS_TROUBLESHOOT_HOME": str(root / "home"),
        "SOME_OTHER_TOKEN": "not for a session",
    }.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    return root


@pytest.fixture
def service(box) -> Iterator[TestClient]:
    with TestClient(chat.create_app(lambda: chat.Room(investigate.Setup.from_env()))) as client:  # fmt: skip
        yield client


def say(client: TestClient, id: str = "c1", text: str = "", who: str = "Ada") -> httpx.Response:  # fmt: skip
    return client.post(f"/chats/{id}", json={"who": who, "text": text, "case": {"title": "U_Cam"}})  # fmt: skip


def answered(client: TestClient, id: str = "c1") -> dict:
    """The conversation once its last answer is there."""
    for _ in range(500):
        got = client.get(f"/chats/{id}").json()
        if got["turns"][-1]["state"] != "running":
            return got
        time.sleep(0.02)
    raise AssertionError(got)


def runs(box: Path) -> list[dict]:
    return [json.loads(line) for line in (box / "runs").read_text().splitlines()]


def gone(box: Path) -> bool:
    """Whether the session and what it started have ended."""
    pids = [int(p) for p in (box / "pids").read_text().split()]
    for _ in range(100):
        alive = [p for p in pids if subprocess.run(["ps", "-o", "stat=", "-p", str(p)], capture_output=True, text=True).stdout.strip()[:1] not in ("", "Z")]  # fmt: skip
        if not alive:
            return True
        time.sleep(0.05)
    return False


def hanging(client: TestClient, box: Path, text: str = "hang") -> None:
    assert say(client, text=text).status_code == 202
    for _ in range(500):
        if (box / "pids").exists() and (box / "pids").read_text().count(" "):
            return
        time.sleep(0.02)
    raise AssertionError("it did not start")


def test_a_message_is_a_session_with_the_lock_and_the_next_resumes_it(service, box):
    assert say(service).status_code == 202
    got = answered(service)
    turn = got["turns"][0]
    assert (turn["state"], turn["answer"]) == ("done", "Restart it. <b>now</b>")
    assert turn["steps"] == ["look ioc log cam1 6h", "Read facility/CLAUDE.md"]
    say(service, text="--resume other\n@/etc/hosts", who="Bo")
    assert len(answered(service)["turns"]) == 2
    first, second = runs(box)
    lock = investigate.command(investigate.Setup.from_env(), investigate.MODELS[0])[1:]
    for run in (first, second):
        assert run["argv"][-len(lock) :] == lock  # nothing after it that could undo it
        assert not {"--add-dir", "--settings", "--dangerously-skip-permissions"} & set(run["argv"])  # fmt: skip
        assert run["env"]["ANTHROPIC_AUTH_TOKEN"] == "secret" and "secret" not in run["argv"]  # fmt: skip
        assert "SOME_OTHER_TOKEN" not in run["env"]
        assert run["cwd"] == str((box / "home/work").resolve())
    assert first["said"] == "Investigate the case in case-c1.json. What is wrong, and what should be done now?"  # fmt: skip
    assert json.loads((box / "home/work/case-c1.json").read_text()) == {"title": "U_Cam", "id": "c1"}  # fmt: skip
    # a person's words are never an argument, nor the start of the message
    assert second["said"] == "Message from Bo: --resume other\n@/etc/hosts"
    assert not [a for a in second["argv"] if "/etc/hosts" in a]
    assert first["argv"][first["argv"].index("--session-id") + 1] == second["argv"][second["argv"].index("--resume") + 1]  # fmt: skip


def test_the_runbooks_are_brought_up_to_date_but_not_under_a_reader(service, box):
    (box / "facility.git/NEW.md").write_text("new")
    git(box / "facility.git", "add", ".")
    git(box / "facility.git", "commit", "-qm", "two")
    hanging(service, box)
    assert (box / "home/work/facility/NEW.md").exists()
    (box / "facility.git/NEWER.md").write_text("newer")
    git(box / "facility.git", "add", ".")
    git(box / "facility.git", "commit", "-qm", "three")
    say(service, "c2")
    answered(service, "c2")
    assert not (box / "home/work/facility/NEWER.md").exists()


def test_a_stop_during_the_copying_keeps_every_reader_out(service, box, monkeypatch):
    """The copying goes on when its message is stopped: another conversation waits for its end."""
    say(service)
    answered(service)
    began, go, over, real = threading.Event(), threading.Event(), [], investigate.copies

    def slow(*words):
        began.set()
        go.wait(20)
        real(*words)
        over.append(len(runs(box)))

    monkeypatch.setattr(investigate, "copies", slow)
    say(service, "c2")
    assert began.wait(10)
    asked = time.monotonic()
    assert service.post("/chats/c2/stop").json()["turns"][0]["state"] == "stopped"
    assert time.monotonic() - asked < 5  # Stop itself does not wait
    say(service, text="go on")
    say(service, "c3")  # a new one waits for the same copying
    time.sleep(0.3)
    waited = len(runs(box))
    go.set()
    assert answered(service)["turns"][1]["state"] == "done"
    assert answered(service, "c3")["turns"][0]["state"] == "done"
    assert waited == 1 and over == [1] and len(runs(box)) == 3


def test_stop_ends_the_session_and_what_it_started(service, box):
    hanging(service, box)
    assert say(service, text="more").status_code == 409
    got = service.post("/chats/c1/stop").json()
    assert got["turns"][-1]["state"] == "stopped" and gone(box)
    # the conversation goes on
    say(service, text="go on")
    assert answered(service)["turns"][-1]["state"] == "done"
    assert "--resume" in runs(box)[-1]["argv"]


def test_too_long_an_answer_is_ended(service, box, monkeypatch):
    monkeypatch.setattr(chat, "TURN_S", 1.5)
    hanging(service, box)
    turn = answered(service)["turns"][0]
    assert turn["state"] == "failed" and "longer than" in turn["why"] and gone(box)


def test_the_end_of_the_service_ends_every_session(box):
    with TestClient(chat.create_app(lambda: chat.Room(investigate.Setup.from_env()))) as client:  # fmt: skip
        hanging(client, box)
    assert gone(box)


def test_a_conversation_outlives_the_service_and_a_cut_off_answer_says_so(box):
    def room():
        return TestClient(chat.create_app(lambda: chat.Room(investigate.Setup.from_env())))  # fmt: skip

    with room() as client:
        say(client)
        before = answered(client)
    with room() as client:
        assert client.get("/chats/c1").json() == before
    file = box / "home/chats/c1.json"
    file.write_text(json.dumps(before | {"turns": [before["turns"][0] | {"state": "running"}]}))  # fmt: skip
    with room() as client:
        turn = client.get("/chats/c1").json()["turns"][0]
        assert (turn["state"], turn["why"]) == ("failed", "It was cut off. Ask again.")


@pytest.mark.parametrize("text, says, resumes", [
    ("down", "The model did not answer (error 401)", False),
    ("dead", "Claude Code ended without an answer", False),
    ("long", "steps without an answer", True),
])  # fmt: skip
def test_what_went_wrong_is_said_and_can_be_tried_again(service, box, caplog, text, says, resumes):  # fmt: skip
    say(service, text=text)
    got = answered(service)
    assert got["turns"][0]["state"] == "failed" and says in got["turns"][0]["why"]
    assert bool(got["session"]) is got["turns"][0]["spoke"] is resumes
    # another program's words are for the log, without the key
    assert "secret" not in json.dumps(got) + caplog.text and ("***" in caplog.text or resumes)  # fmt: skip
    assert say(service, text="again").status_code == 202
    assert answered(service)["turns"][1]["state"] == "done"
    assert ("--resume" in runs(box)[-1]["argv"]) is resumes


def test_a_session_that_is_no_longer_kept_starts_anew_in_the_same_message(service, box):
    """Claude Code clears a conversation away after a month; what the page still shows is told."""
    say(service)
    old = answered(service)["session"]
    say(service, text="the cable is fine")
    answered(service)
    next(box.glob("kept-*")).unlink()
    say(service, text="again")
    got = answered(service)
    assert got["turns"][-1]["state"] == "done" and got["session"] not in ("", old)
    tried, new = runs(box)[-2:]
    assert "--resume" in tried["argv"] and "--session-id" in new["argv"]
    first, known, *between, last = new["said"].split("\n\n")
    assert first.startswith("Investigate the case in case-c1.json") and last == "Message from Ada: again"  # fmt: skip
    assert "do not remember" in known and between == ["Ada: Investigate this case.\nYou: Restart it. <b>now</b>", "Ada: the cable is fine\nYou: Restart it. <b>now</b>"]  # fmt: skip


def test_a_session_that_dies_early_is_not_forgotten(service, box):
    say(service)
    session = answered(service)["session"]
    say(service, text="dead")
    assert answered(service)["session"] == session
    say(service, text="again")
    assert answered(service)["turns"][-1]["state"] == "done"
    assert session in runs(box)[-1]["argv"]


def test_an_answer_is_settled_only_when_its_session_is_gone(service, box, monkeypatch):
    """Else the next message's session would be one that Stop does not reach."""
    monkeypatch.setattr(chat, "STOP_S", 0.5)
    say(service, text="linger")
    for _ in range(100):
        if (got := service.get("/chats/c1").json()["turns"][0])["steps"]:
            break
        time.sleep(0.02)
    assert got["state"] == "running" and say(service, text="more").status_code == 409
    assert answered(service)["turns"][0]["state"] == "done"
    hanging(service, box)
    assert service.post("/chats/c1/stop").json()["turns"][-1]["state"] == "stopped"
    assert gone(box)


def test_a_stop_while_the_session_ends_keeps_the_answer(service, monkeypatch):
    monkeypatch.setattr(chat, "STOP_S", 1.0)
    say(service, text="linger")
    for _ in range(100):
        if service.get("/chats/c1").json()["turns"][0]["steps"]:
            break
        time.sleep(0.02)
    time.sleep(0.3)
    turn = service.post("/chats/c1/stop").json()["turns"][0]
    assert (turn["state"], turn["answer"]) == ("done", "Restart it. <b>now</b>")


def test_a_stop_before_the_answer_began_leaves_nothing_behind(box):
    async def both() -> chat.Chat:
        room = chat.Room(investigate.Setup.from_env())
        room.say("c1", chat.Message(who="Ada", text="", case={}))
        stopped = await room.stop("c1")
        assert not room._live and room.get("c1").turns == stopped.turns
        return stopped

    assert asyncio.run(both()).turns[0].state == "stopped" and not (box / "runs").exists()  # fmt: skip


def test_the_time_limit_during_a_stop_still_ends_a_deaf_session(service, box, monkeypatch):  # fmt: skip
    monkeypatch.setattr(chat, "TURN_S", 2.0)
    monkeypatch.setattr(chat, "STOP_S", 1.5)
    hanging(service, box, "hang deaf")
    time.sleep(1.0)
    assert service.post("/chats/c1/stop").json()["turns"][-1]["state"] != "running"
    assert gone(box)


def test_the_limits_are_said(service, box, monkeypatch):
    hanging(service, box)
    monkeypatch.setattr(chat, "AT_ONCE", 1)
    assert "busy" in say(service, "c2").json()["detail"]
    service.post("/chats/c1/stop")
    monkeypatch.setattr(chat, "TURNS", 1)
    assert "longest" in say(service, text="more").json()["detail"]
    monkeypatch.setattr(chat, "TURNS", 40)
    monkeypatch.setattr(chat, "MOST", 1)
    assert "longest" in say(service, text="more").json()["detail"]
    monkeypatch.setattr(chat, "MOST", 100)
    monkeypatch.setattr(chat, "CASE_A_DAY", 1)
    assert "on this case" in say(service, text="more").json()["detail"]
    monkeypatch.setattr(chat, "A_DAY", 1)
    assert "limit" in say(service, "c2").json()["detail"]
    # a restart does not start the day again
    with TestClient(chat.create_app(lambda: chat.Room(investigate.Setup.from_env()))) as again:  # fmt: skip
        assert "limit" in say(again, "c2").json()["detail"]


def test_a_model_that_does_not_answer_uses_up_no_limit(service, monkeypatch):
    monkeypatch.setattr(chat, "A_DAY", 1)
    for _ in range(3):
        assert say(service, text="down").status_code == 202
        answered(service)
    assert say(service, "c2").status_code == 202


def test_no_words_go_on_with_nothing(service):
    say(service)
    answered(service)
    assert say(service, text="  ").status_code == 422


@pytest.mark.parametrize("id", ["..", "a.b", "a%2Fb", "x" * 65])
def test_an_odd_case_id_reaches_no_file(service, id):
    assert service.get(f"/chats/{id}").status_code == 404
    assert say(service, id).status_code in (404, 405)


def test_the_page_hands_on_the_words_with_the_case(facility, serve, monkeypatch):
    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), json.loads(request.content or "null")))  # fmt: skip
        if request.url.path.endswith("/stop"):
            return httpx.Response(503, json={"detail": "Claude is busy"})
        return httpx.Response(200, json={"id": "x", "session": "", "turns": []})

    client = serve(GEECS_TROUBLESHOOT_CHAT_PORT="8951", chat_transport=httpx.MockTransport(answer))  # fmt: skip
    id = finished(client, report(client, "device", CAMERA, "error").json()["id"])["id"]
    assert client.get(f"/api/cases/{id}/chat").json()["turns"] == []
    assert client.post(f"/api/cases/{id}/chat", json={"who": " Ada ", "text": "hi"}).status_code == 202  # fmt: skip
    method, url, sent = seen[-1]
    assert (method, url) == ("POST", f"http://127.0.0.1:8951/chats/{id}")
    assert (sent["who"], sent["text"], sent["case"]["title"]) == ("Ada", "hi", CAMERA)
    chat.Message.model_validate(sent)
    stop = client.post(f"/api/cases/{id}/chat/stop")
    assert (stop.status_code, stop.json()["detail"]) == (503, "Claude is busy")
    count = len(seen)
    assert client.post(f"/api/cases/{id}/chat", json={"who": " ", "text": "hi"}).status_code == 422  # fmt: skip
    assert client.post(f"/api/cases/{id}/chat", json={"who": "Ada", "text": "x" * 4001}).status_code == 422  # fmt: skip
    assert client.post("/api/cases/nosuch/chat", json={"who": "Ada"}).status_code == 404
    assert len(seen) == count
    page = client.get(f"/cases/{id}").text
    assert 'id="claude"' in page and "chat.js" in page


def test_without_the_service_the_page_says_so_or_has_no_such_part(facility, serve):
    down = serve(GEECS_TROUBLESHOOT_CHAT_PORT="1")
    id = finished(down, report(down, "device", CAMERA, "error").json()["id"])["id"]
    got = down.get(f"/api/cases/{id}/chat")
    assert got.status_code == 502 and "not running" in got.json()["detail"]
    none = serve()
    assert "claude" not in none.get(f"/cases/{id}").text
    assert none.get(f"/api/cases/{id}/chat").status_code == 404


def test_settings_name_what_is_missing(box, monkeypatch, capsys):
    assert chat.main() == 2 and "CHAT_PORT is not set" in capsys.readouterr().err
    monkeypatch.setenv("GEECS_TROUBLESHOOT_CHAT_PORT", "8951")
    monkeypatch.setenv("GEECS_TROUBLESHOOT_CLAUDE_KEY", "")
    assert chat.main() == 2 and "CLAUDE_KEY" in capsys.readouterr().err
    with pytest.raises(SettingsError):
        Settings.from_env({"GEECS_EXPERIMENT": "Lab", "GEECS_TROUBLESHOOT_STATE_DIR": "/x", "GEECS_TROUBLESHOOT_CHAT_PORT": "no"})  # fmt: skip


def test_the_service_listens_on_this_machine_alone(box, monkeypatch):
    monkeypatch.setenv("GEECS_TROUBLESHOOT_CHAT_PORT", "8951")
    ran = {}
    monkeypatch.setattr(chat.uvicorn, "run", lambda app, **kw: ran.update(kw))
    assert chat.main() == 0 and (ran["host"], ran["port"]) == ("127.0.0.1", 8951)


def test_the_page_makes_no_markup_of_an_answer():
    script = (Path(chat.__file__).parent / "static/chat.js").read_text()
    for word in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "href"):  # fmt: skip
        assert word not in script
