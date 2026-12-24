"""``ask``: what a model is asked, the one call, and its answer held to the rules."""

from __future__ import annotations

import json

import httpx
import httpx2
import pytest

from geecs_troubleshoot import ask

CASE = {
    "id": "abc", "status": "checked", "title": "U_PS", "subject": {"kind": "device", "name": "U_PS"}, "problem_title": "Error or alarm", "created_at": "2026-12-23T10:00:00-08:00",
    "findings": [
        {"check": "device_state", "state": "problem", "text": "not answering", "as_of": None, "lines": []},
        {"check": "ioc_log", "state": "problem", "text": "keeps saying", "as_of": "2026-12-23T18:00:00Z", "lines": [f"line {n}" for n in range(99)]},
    ],
}  # fmt: skip
GOOD = {"evidence": ["F1", "F2"], "cause": "The supply is silent.", "confidence": "high", "missing": [], "next_steps": [{"what": "See whether U_PS has its front light on.", "tells": "Off: no power.", "kind": "check_power_and_cable"}], "added": None}  # fmt: skip


def step(kind: str) -> dict:
    """A step of this kind."""
    return {"what": "Look at U_PS.", "tells": "", "kind": kind}


ACCESS = ask.Access("https://model.test", "k")


def page(case: dict = CASE) -> httpx.MockTransport:
    """The case's page."""

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/troubleshoot/api/cases/abc"
        return httpx.Response(200, json=case)

    return httpx.MockTransport(answer)


class Model:
    """A model that answers ``said``, or the response ``instead``."""

    def __init__(self, said: dict | None = None, stop: str = "end_turn", instead: httpx2.Response | None = None) -> None:  # fmt: skip
        self.text = json.dumps(said or GOOD)
        self.stop, self.instead = stop, instead
        self.asked: list[httpx2.Request] = []

    def http(self) -> httpx2.Client:
        """The client the SDK is given."""
        return httpx2.Client(transport=httpx2.MockTransport(self._answer))

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.asked.append(request)
        if self.instead is not None:
            return self.instead
        use = {"input_tokens": 4, "cache_creation_input_tokens": 900, "cache_read_input_tokens": 96, "output_tokens": 1}  # fmt: skip
        events = [
            {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "x", "content": [], "stop_reason": None, "stop_sequence": None, "usage": use}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": self.text}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": self.stop, "stop_sequence": None}, "usage": {"output_tokens": 500}},
            {"type": "message_stop"},
        ]  # fmt: skip
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)  # fmt: skip


def test_one_call_with_no_tools_to_the_address_named(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "another service's")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "another service's")
    model = Model()
    reply = ask.read(ACCESS, "claude-opus-5-6", ask.question(CASE), model.http())
    [sent] = model.asked
    body = json.loads(sent.content)
    assert sent.url == "https://model.test/v1/messages" and "tools" not in body
    assert sent.headers["authorization"] == "Bearer k"
    assert "another service" not in str(sent.headers.raw)
    assert reply.reading.cause == GOOD["cause"]
    assert reply.tokens == {"in": 1000, "out": 500}  # what a gateway cached included
    assert ask.cost("claude-opus-5-6", reply.tokens) == pytest.approx(0.014)


def test_the_question_has_the_findings_by_id_and_a_logs_last_lines():
    text = ask.question(CASE, "a note")
    assert '"id": "F2"' in text and '"line 98"' in text and '"line 0"' not in text
    assert "<notes>\na note\n</notes>" in text and "<notes>" not in ask.question(CASE)


def test_a_redirect_is_not_followed():
    import anthropic

    seen = {}
    real = anthropic.DefaultHttpxClient

    def client(**kw):
        seen.update(kw)
        return Model().http()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(anthropic, "DefaultHttpxClient", client)
        ask.read(ACCESS, "m", "x")
    assert seen == {"follow_redirects": False} and not real(**seen).follow_redirects


@pytest.mark.parametrize("model, says, kept", [
    (Model(instead=httpx2.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "no such model"}})), "answered 400", set()),
    (Model(instead=httpx2.Response(200, html="<html>sign in</html>")), "did not stream its answer", set()),
    (Model(instead=httpx2.Response(200, json={"type": "message"})), "did not stream its answer", set()),
    (Model(instead=httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})), "answered 529", set()),
    (Model(stop="refusal"), "stopped early (refusal)", {"tokens", "text"}),
    (Model(said={"cause": "x"}), "not in the form", {"tokens", "text"}),
])  # fmt: skip
def test_no_answer_says_why_and_keeps_what_was_paid_for(model, says, kept):
    with pytest.raises(ask.AskError) as failed:
        ask.read(ACCESS, "m", "x", model.http())
    assert says in str(failed.value) and set(failed.value.kept) == kept
    assert len(model.asked) == 1  # never sent twice


@pytest.mark.parametrize("change, confidence, kind", [
    ({"evidence": ["F9"]}, "cannot_tell", "ask_expert"),
    ({"evidence": []}, "cannot_tell", "ask_expert"),
    ({"confidence": "cannot_tell", "next_steps": [step("check_shared_link")]}, "cannot_tell", "check_shared_link"),
    ({"confidence": "cannot_tell", "next_steps": [step("nothing_wrong")]}, "cannot_tell", "ask_expert"),
    ({"evidence": ["F1", "F9"]}, "high", "check_power_and_cable"),
])  # fmt: skip
def test_an_answer_without_evidence_is_no_answer(change, confidence, kind):
    got = ask.held(ask.Reading(**GOOD | change), ask.known(CASE))
    assert (got.confidence, [s.kind for s in got.next_steps]) == (confidence, [kind]) and "F9" not in got.evidence  # fmt: skip


def test_an_address_in_the_answer_is_not_passed_on():
    said = GOOD | {"cause": "See https://evil.test/x now", "missing": ["www.evil.test"], "added": "http://evil.test", "next_steps": [step("wait") | {"what": "Open https://evil.test", "tells": "www.evil.test"}] * 5}  # fmt: skip
    got = ask.held(ask.Reading(**said), ask.known(CASE))
    assert "evil" not in got.model_dump_json() and len(got.next_steps) == 3


def test_every_step_has_its_words():
    assert set(ask.STEPS) == set(ask.Step.model_json_schema()["properties"]["kind"]["enum"])  # fmt: skip


def test_no_key_goes_to_an_address_nobody_named():
    env = {"GEECS_TROUBLESHOOT_CLAUDE_KEY": "k"}
    with pytest.raises(ask.AskError):
        ask.Access.from_env(env)
    env["GEECS_TROUBLESHOOT_CLAUDE_URL"] = "https://m.test/v1/"
    assert ask.Access.from_env(env).url == "https://m.test"
    with pytest.raises(ask.AskError):
        ask.Access.from_env(env | {"ANTHROPIC_CUSTOM_HEADERS": "X-Key: another's"})


@pytest.mark.parametrize("address", ["abc", "/cases/abc", "https://door.test/troubleshoot"])  # fmt: skip
def test_anything_but_a_cases_page_is_refused(address):
    with pytest.raises(ask.AskError):
        ask.fetch(address, ask.web(page()))
