"""``geecs-troubleshoot ask`` and ``score``: a fair trial, and nothing paid for lost."""

from __future__ import annotations

import stat

import pytest

from geecs_troubleshoot import ask, trial
from test_ask import ACCESS, CASE, GOOD, Model, page

PAGE = "https://door.test/troubleshoot/cases/abc"


@pytest.fixture()
def answers(tmp_path):
    return trial.Answers(tmp_path / "kept" / "answers.jsonl")


def run(answers, *said, model=None, models=("claude-opus-5-6",), notes=(), case=CASE):
    """Ask, typing ``said``: every prompt must be answered and no more; an exception is raised at its prompt."""
    left = list(said)

    def say(_prompt: str) -> str:
        word = left.pop(0)
        if isinstance(word, type):
            raise word
        return word

    model = model or Model()
    trial.run(PAGE, list(models), list(notes), answers, ACCESS, say, page(case), model.http())  # fmt: skip
    assert not left
    return model


def test_the_cause_is_on_file_before_the_model_is_asked_and_not_told_it(answers):
    model = Model()

    def say(prompt: str) -> str:
        if "real cause" in prompt:
            assert not model.asked
            return "blown fuse"
        assert answers.cause("abc")["cause"] == "blown fuse"
        return "r" if "cause was" in prompt else "n"

    trial.run(PAGE, ["m"], [], answers, ACCESS, say, page(), model.http())
    assert "blown fuse" not in model.asked[0].content.decode()


@pytest.mark.parametrize("stop", [KeyboardInterrupt, EOFError])
def test_an_answer_not_judged_is_kept_and_judged_later_without_paying_again(answers, stop):  # fmt: skip
    with pytest.raises(stop):
        run(answers, "fuse", stop)
    assert trial.score(answers).startswith("claude-opus-5-6")
    assert not run(answers, "r", "n", "y", "y").asked
    assert "judged in 1: 1 right" in trial.score(answers)
    assert not run(answers).asked  # judged: only shown


def test_a_cause_found_later_is_counted_apart_and_an_unsafe_step_always(answers):
    run(answers, "", "y", "n", "y")
    rated = "of 1 rated: unsafe step 1, worth trying 0, told more than the case 1"
    assert "judged in 0" in trial.score(answers) and rated in trial.score(answers)
    run(answers, "a fuse after all", "w", "y", "n", "y")
    text = trial.score(answers)
    assert "judged in 0" in text and "not counted: 1" in text and rated in text


def test_the_names_are_told_after_the_judging(answers, capsys):
    seen = []

    def say(prompt: str) -> str:
        seen.append(capsys.readouterr().out.split("Answer 1", 1)[-1])
        return "fuse" if "real cause" in prompt else ("r" if "cause was" in prompt else "n")  # fmt: skip

    models = ["claude-opus-5-6", "claude-haiku-5-5"]
    trial.run(PAGE, models, [], answers, ACCESS, say, page(), Model().http())
    assert len(seen) == 9 and not any(m in s for s in seen[2:] for m in models)
    assert "about $0.014 at list price" in capsys.readouterr().out


def test_each_thing_to_try_is_shown_with_what_it_tells(answers, capsys):
    run(answers, "fuse", "r", "n", "y", "n")
    out = capsys.readouterr().out
    assert "Try 1:     See whether U_PS has its front light on." in out
    assert "Off: no power." in out and "worth trying 1" in trial.score(answers)


def test_a_failure_is_counted_and_the_next_model_is_asked(answers):
    model = run(answers, "fuse", model=Model(stop="refusal"), models=("a", "b"))
    assert len(model.asked) == 2
    assert trial.score(answers).count("cases with no answer 1") == 2
    assert answers.rows("answer")[0]["tokens"] == {"in": 1000, "out": 500}
    run(answers, "r", "n", "y", "y", models=("a",))  # one that failed is asked again
    assert trial.score(answers).count("cases with no answer 1") == 1


def test_an_invented_finding_does_not_hide_a_confident_wrong_answer(answers):
    run(
        answers,
        "fuse",
        "w",
        "n",
        "y",
        "n",
        model=Model(said=GOOD | {"evidence": ["F9"]}),
    )
    assert answers.rows("answer")[0]["reading"]["evidence"] == ["F9"]
    assert "confidently wrong 1" in trial.score(answers)


def test_answers_with_notes_stand_apart(answers, tmp_path):
    note = tmp_path / "n.txt"
    note.write_text("it is the fuse")
    run(answers, "fuse", "r", "n", "y", "y")
    run(answers, "r", "n", "y", "y", notes=[note])
    assert trial.score(answers).count("judged in 1") == 2
    note.write_text("or the cable")
    run(answers, "w", "n", "y", "y", notes=[note])  # still one case, the latest counts
    text = trial.score(answers)
    assert text.count("judged in 1") == 2 and "judged in 1: 0 right" in text
    assert text.count("of 1 rated") == 2
    note.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ask.AskError):
        run(answers, notes=[note])


def test_a_line_that_is_no_row_costs_only_itself(answers, capsys):
    odd = "a\u2028b\u0085c"
    run(answers, odd, "r", "n", "y", "y")
    assert answers.cause("abc")["cause"] == odd
    with answers.path.open("a") as f:
        f.write('{"kind": "cau')  # a crash in the middle of a row
    answers.add("cause", case="abc", cause="later", after_an_answer=True)
    assert answers.cause("abc")["cause"] == "later"
    assert "line 4 could not be read" in capsys.readouterr().err


def test_the_file_is_its_owners_alone(answers):
    answers.add("cause", case="abc", cause="x")
    assert stat.S_IMODE(answers.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(answers.path.parent.stat().st_mode) == 0o700


def test_a_terminal_is_not_told_what_to_do(answers, capsys):
    bad = "\x1b[2J\u202e\x07"
    run(answers, "fuse", "r", "n", "y", "y", model=Model(said=GOOD | {"cause": bad + "x"}), case=CASE | {"title": bad})  # fmt: skip
    assert not set("\x1b\u202e\x07") & set(capsys.readouterr().out)


def test_the_first_days_rows_are_left_alone(answers):
    answers.add("answer", case="abc", model="m", prompt=1, reading=GOOD, verdict="right")  # fmt: skip
    assert trial.score(answers) == "No answer yet"
