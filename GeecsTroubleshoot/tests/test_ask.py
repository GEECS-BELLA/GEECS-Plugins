"""``ask``: the cause before the answer, one call without tools, and what is kept."""

from __future__ import annotations

import json

import httpx
import httpx2
import pytest

from geecs_troubleshoot import ask

PAGE = "https://door.test/troubleshoot/cases/abc"
CASE = {
    "id": "abc", "status": "checked", "title": "U_PS", "subject": {"kind": "device", "name": "U_PS"}, "problem_title": "Error or alarm", "created_at": "2026-12-23T10:00:00-08:00",
    "findings": [
        {"check": "device_state", "state": "problem", "text": "not answering", "as_of": None, "lines": []},
        {"check": "ioc_log", "state": "problem", "text": "keeps saying", "as_of": "2026-12-23T18:00:00Z", "lines": [f"line {n}" for n in range(99)]},
    ],
}  # fmt: skip
GOOD = {"evidence": ["F1", "F2"], "cause": "The supply is silent.", "confidence": "high", "missing": [], "next_step": "check_power_and_cable", "added": None}  # fmt: skip


class Net:
    """The case's page and the model, which answers ``said``."""

    def __init__(self, said: dict | None = None, stop: str = "end_turn", status: int = 200) -> None:  # fmt: skip
        self.said, self.stop, self.status = said or GOOD, stop, status
        self.asked: list[httpx2.Request] = []

    def page(self) -> httpx.MockTransport:
        def answer(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/troubleshoot/api/cases/abc"
            return httpx.Response(200, json=CASE)

        return httpx.MockTransport(answer)

    def model(self) -> httpx2.Client:
        def answer(request: httpx2.Request) -> httpx2.Response:
            self.asked.append(request)
            if self.status != 200:
                return httpx2.Response(self.status, json={"type": "error", "error": {"type": "invalid_request_error", "message": "no such model"}})  # fmt: skip
            return httpx2.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": self.stop, "stop_sequence": None, "usage": {"input_tokens": 4, "cache_creation_input_tokens": 900, "cache_read_input_tokens": 96, "output_tokens": 500}, "content": [{"type": "text", "text": json.dumps(self.said)}]})  # fmt: skip

        return httpx2.Client(transport=httpx2.MockTransport(answer))


@pytest.fixture()
def answers(tmp_path):
    return ask.Answers(tmp_path / "kept" / "answers.jsonl")


ACCESS = ask.Access("https://model.test", "k")


def run(net, answers, *said, models=("claude-opus-5-6",)):
    """Ask, typing ``said``; every prompt must be answered and no more."""
    left = list(said)
    ask.ask(PAGE, list(models), [], answers, ACCESS, lambda _: left.pop(0), net.page(), net.model())  # fmt: skip
    assert not left


def test_the_cause_is_on_file_before_the_model_is_asked(answers):
    net = Net()

    def say(prompt: str) -> str:
        if "real cause" in prompt:
            assert not net.asked
            return "blown fuse"
        assert [r["kind"] for r in answers.rows()] == ["cause"]
        return "r" if "cause" in prompt else "n"

    ask.ask(
        PAGE, ["claude-opus-5-6"], [], answers, ACCESS, say, net.page(), net.model()
    )
    assert answers.cause("abc") == "blown fuse"


def test_one_call_with_no_tools_and_only_the_case(answers, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "another service's")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "another service's")
    net = Net()
    run(net, answers, "secret cause", "r", "n", "y")
    [sent] = net.asked
    body = json.loads(sent.content)
    assert sent.url == "https://model.test/v1/messages" and "tools" not in body
    assert sent.headers["authorization"] == "Bearer k"
    assert "another service" not in str(sent.headers.raw)
    text = body["messages"][0]["content"]
    assert '"id": "F2"' in text and "line 98" in text and 'line 0"' not in text
    assert "secret cause" not in sent.content.decode()


def test_a_second_model_does_not_ask_the_cause_again_and_the_score_adds_up(answers, capsys):  # fmt: skip
    run(Net(), answers, "fuse", "r", "n", "y")
    run(Net(), answers, "w", "n", "n", "p", "y", "y", models=("claude-sonnet-5-6", "claude-haiku-5-5"))  # fmt: skip
    text = ask.score(answers)
    assert "claude-opus-5-6 (prompt 2): 1 cases; 1 right" in text
    assert "confidently wrong 1, unsafe step 0, told more than the case 0" in text
    assert "confidently wrong 0, unsafe step 1, told more than the case 1" in text
    assert "about $0.014 at list price" in capsys.readouterr().out


def test_an_unknown_cause_is_not_judged(answers):
    run(Net(), answers, "", "n", "y")
    assert "verdict" not in answers.rows()[-1]
    assert ask.score(answers) == "No judged answer yet"


@pytest.mark.parametrize("change, confidence, step", [
    ({"evidence": ["F9"]}, "cannot_tell", "ask_expert"),
    ({"evidence": []}, "cannot_tell", "ask_expert"),
    ({"confidence": "cannot_tell", "next_step": "check_shared_link"}, "cannot_tell", "check_shared_link"),
    ({"confidence": "cannot_tell", "next_step": "nothing_wrong"}, "cannot_tell", "ask_expert"),
    ({"evidence": ["F1", "F9"]}, "high", "check_power_and_cable"),
])  # fmt: skip
def test_an_answer_without_evidence_is_no_answer(change, confidence, step):
    got = ask.held(ask.Reading(**GOOD | change), 2)
    assert (got.confidence, got.next_step) == (confidence, step) and "F9" not in got.evidence  # fmt: skip


def test_an_address_in_the_cause_is_not_passed_on():
    got = ask.held(ask.Reading(**GOOD | {"cause": "See https://evil.test/x now"}), 2)
    assert got.cause == "See [address] now"


@pytest.mark.parametrize("net, says", [
    (Net(status=400), "answered 400"),
    (Net(stop="schema_enforcement_failed"), "stopped early (schema_enforcement_failed)"),
    (Net(said={"cause": "x"}), "not in the form"),
])  # fmt: skip
def test_a_model_that_fails_is_said_and_the_next_is_asked(answers, capsys, net, says):
    run(net, answers, "fuse", models=("a", "b"))
    assert capsys.readouterr().out.count(says) == 2
    assert [r["model"] for r in answers.rows() if "error" in r] == ["a", "b"]


def test_every_step_has_its_words():
    assert set(ask.STEPS) == set(ask.Reading.model_json_schema()["properties"]["next_step"]["enum"])  # fmt: skip


def test_no_key_goes_to_an_address_nobody_named():
    with pytest.raises(ask.AskError):
        ask.Access.from_env({"GEECS_TROUBLESHOOT_CLAUDE_KEY": "k"})
    got = ask.Access.from_env({"GEECS_TROUBLESHOOT_CLAUDE_KEY": "k", "GEECS_TROUBLESHOOT_CLAUDE_URL": "https://m.test/v1/"})  # fmt: skip
    assert got.url == "https://m.test"


@pytest.mark.parametrize("address", ["abc", "/cases/abc", "https://door.test/troubleshoot"])  # fmt: skip
def test_anything_but_a_cases_page_is_refused(address):
    with pytest.raises(ask.AskError):
        ask.fetch(address, ask.web(Net().page()))
