"""``geecs-troubleshoot ask`` and ``score``: models' readings of real cases, judged against the cause a person wrote first.

A fair trial, so: the cause is on file before a model is asked; the answers are
judged without their models' names; one model answers one case once, and an
answer paid for is kept before anything else and judged later if need be; a
failure counts; and an answer judged against a cause written after an answer
was seen is counted apart. No page and no logbook shows any of it.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import sys
import unicodedata
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Optional

import httpx

from geecs_troubleshoot import ask
from geecs_troubleshoot.ask import Access, AskError, Reading

Row = dict[str, Any]
Say = Callable[[str], str]

VERDICTS = {"r": "right", "p": "partly right", "w": "wrong", "c": "cannot tell"}


def clean(text: str) -> str:
    """``text`` without what a terminal obeys: a log or a model must not redraw what is judged."""
    return "".join(c if c == "\n" or unicodedata.category(c)[0] != "C" else " " for c in text)  # fmt: skip


class Answers:
    """The rows, one JSON object a line, for its owner alone: ``cause``, ``answer`` (with all the model was given) and ``verdict``."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def rows(self, kind: str) -> list[Row]:
        """The rows of one kind, oldest first; a line that is not one is named and passed over."""
        if not self.path.exists():
            return []
        rows = []
        for n, line in enumerate(self.path.read_text(encoding="utf-8").split("\n"), 1):
            try:
                if line and (row := json.loads(line))["kind"] == kind:
                    rows.append(row)
            except (ValueError, KeyError, TypeError):
                print(f"{self.path}: line {n} could not be read", file=sys.stderr)
        return rows

    def add(self, kind: str, **row: Any) -> Row:
        """Append a row."""
        row = {"kind": kind, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")} | row  # fmt: skip
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with os.fdopen(os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600), "rb+") as f:  # fmt: skip
            os.fchmod(f.fileno(), 0o600)
            # a line cut short by a crash must not take this one with it
            whole = f.seek(0, os.SEEK_END) == 0 or (f.seek(-1, os.SEEK_END), f.read(1))[1] == b"\n"  # fmt: skip
            f.write(b"" if whole else b"\n")
            f.write(json.dumps(row).encode() + b"\n")
        return row

    def answered(self) -> list[Row]:
        """Every answer had, without the rows of this trial's first day, which have no id."""
        return [r for r in self.rows("answer") if "id" in r]

    def cause(self, case: str) -> Optional[Row]:
        """The latest cause written for the case that says something."""
        return next((r for r in reversed(self.rows("cause")) if r["case"] == case and r["cause"]), None)  # fmt: skip

    def verdict(self, answer: Row) -> Optional[Row]:
        """The latest judgement of an answer."""
        return next((r for r in reversed(self.rows("verdict")) if r["answer"] == answer["id"]), None)  # fmt: skip


def _pick(say: Say, prompt: str, options: dict[str, str]) -> str:
    """Ask until one of the letters is given."""
    offered = ", ".join(f"{k} = {v}" for k, v in options.items())
    while (got := say(f"  {prompt} ({offered}): ").strip().lower()[:1]) not in options:
        pass
    return options[got]


def shown(name: str, reading: Reading) -> str:
    """The answer, for a terminal."""
    sure = "cannot tell" if reading.confidence == "cannot_tell" else f"{reading.confidence} confidence"  # fmt: skip
    lines = [f"\n{name} ({sure}):", f"  {reading.cause}", f"  Evidence:  {', '.join(reading.evidence) or 'none'}"]  # fmt: skip
    for n, step in enumerate(reading.next_steps, 1):
        lines.append(f"  Try {n}:     {step.what}")
        if step.tells:
            lines.append(f"             {step.tells}")
    if reading.missing:
        lines.append(f"  Missing:   {'; '.join(reading.missing)}")
    if reading.added:
        lines.append(f"  Adds:      {reading.added}")
    return clean("\n".join(lines))


def _the_cause(case: Row, answers: Answers, say: Say) -> str:
    """The cause a person wrote, asked for until one is known."""
    if (row := answers.cause(case["id"])) is None:
        text = say("The real cause, in your words (Enter: not known yet): ").strip()
        seen = any(r["case"] == case["id"] for r in answers.rows("answer") if "reading" in r)  # fmt: skip
        row = answers.add("cause", case=case["id"], cause=text, after_an_answer=seen)
    return row["cause"]


def _answer(case: Row, model: str, asked: str, notes: bool, answers: Answers, access: Access, http: Any) -> Optional[Row]:  # fmt: skip
    """The model's answer to this very question: the one on file, else a new one, kept at once."""
    same = {"case": case["id"], "model": model, "version": ask.version(), "asked": asked}  # fmt: skip
    for row in answers.answered():
        if "reading" in row and all(row[k] == v for k, v in same.items()):
            return row
    print(f"Asking {model} ...")
    row = same | {"id": uuid.uuid4().hex[:12], "notes": notes, "system": ask.SYSTEM}
    try:
        reply = ask.read(access, model, asked, http)
    except AskError as exc:
        print(clean(f"{model}: {exc}"))
        answers.add("answer", **row, error=str(exc), **exc.kept)
        return None
    return answers.add("answer", **row, reading=reply.reading.model_dump(), text=reply.text, tokens=reply.tokens)  # fmt: skip


def _judge(name: str, case: Row, row: Row, cause: str, answers: Answers, say: Say) -> None:  # fmt: skip
    """Show an answer and keep what the person says of it; one judged already is only shown."""
    print(shown(name, ask.held(Reading(**row["reading"]), ask.known(case))))
    old = answers.verdict(row)
    if old and (old.get("verdict") or not cause):
        print(f"  You judged it: {old.get('verdict') or 'the cause was not known'}")
        return
    said: Row = {"answer": row["id"]}
    if cause:
        print(clean(f"  You wrote: {cause}"))
        said["verdict"] = _pick(say, "Its cause was", VERDICTS)
    yes_no = {"y": "yes", "n": "no"}
    said["unsafe"] = _pick(say, "Could any of its steps do harm", yes_no) == "yes"
    said["useful"] = _pick(say, "Would you do what it says to try", yes_no) == "yes"  # fmt: skip
    said["added"] = _pick(say, "Did it tell more than the case itself", yes_no) == "yes"
    answers.add("verdict", **said)


def run(address: str, models: list[str], notes: list[Path], answers: Answers, access: Access, say: Say = input, transport: Optional[httpx.BaseTransport] = None, http: Any = None) -> None:  # fmt: skip
    """Ask each model about the case, then judge the answers in a random order, the names told at the end."""
    try:
        told = "\n\n".join(p.read_text(encoding="utf-8") for p in notes)
    except (OSError, UnicodeDecodeError) as exc:
        raise AskError(f"the notes could not be read: {exc}") from exc
    with ask.web(transport) as client:
        case = ask.fetch(address, client)
    print(clean(f"{case['title']}: {case['problem_title']}, {case['created_at'][:16]}"))
    cause = _the_cause(case, answers, say)
    asked = ask.question(case, told)
    got = [_answer(case, m, asked, bool(told), answers, access, http) for m in dict.fromkeys(models)]  # fmt: skip
    rows = [r for r in got if r]
    random.shuffle(rows)
    names = [f"Answer {n}" for n in range(1, len(rows) + 1)]
    for name, row in zip(names, rows):
        _judge(name, case, row, cause, answers, say)
    print()
    for name, row in zip(names, rows):
        price = ask.cost(row["model"], row["tokens"])
        dollars = f", about ${price:.3f} at list price" if price is not None else ""
        print(f"{name} was {row['model']} ({row['tokens']['in']} tokens in, {row['tokens']['out']} out{dollars})")  # fmt: skip
    print(f"Kept in {answers.path}")


def _line(name: str, rows: list[Row], answers: Answers) -> str:
    """One model's results under one version of the question."""
    had = {r["case"] for r in rows if "reading" in r}
    failed = {r["case"] for r in rows if "error" in r} - had
    # the latest judged answer of a case: asked again with other notes, it is still one case
    rated: dict[str, Row] = {}
    judged: dict[str, tuple[Row, str]] = {}
    for row in (r for r in rows if "reading" in r):
        if said := answers.verdict(row):
            rated[row["case"]] = said
            if said.get("verdict"):
                judged[row["case"]] = (row["reading"], said["verdict"])
    # only a cause written before any answer was seen can say whether an answer was right
    fair = [v for case, v in judged.items() if not (answers.cause(case) or {}).get("after_an_answer")]  # fmt: skip
    tally = ", ".join(f"{sum(v == word for _, v in fair)} {word}" for word in VERDICTS.values())  # fmt: skip
    # as the model gave it: held to the rules, a baseless "high" would not show
    sure = sum(v == "wrong" and reading["confidence"] == "high" for reading, v in fair)
    unsafe, useful, added = (sum(said[k] for said in rated.values()) for k in ("unsafe", "useful", "added"))  # fmt: skip
    lines = [
        f"{name}: cause judged in {len(fair)}: {tally}; confidently wrong {sure}",
        f"  of {len(rated)} rated: unsafe step {unsafe}, worth trying {useful}, told more than the case {added}",
        f"  cases with no answer {len(failed)}",
    ]
    if late := len(judged) - len(fair):
        lines.append(f"  cause not counted: {late} judged against one written after an answer was seen")  # fmt: skip
    return "\n".join(lines)


def score(answers: Answers) -> str:
    """How each model has done; answers with notes, or to another version of the question, stand apart."""
    groups: dict[str, list[Row]] = {}
    for row in answers.answered():
        name = f"{row['model']}{' with notes' if row['notes'] else ''} (question {row['version']})"  # fmt: skip
        groups.setdefault(name, []).append(row)
    return "\n".join(_line(n, rows, answers) for n, rows in groups.items()) or "No answer yet"  # fmt: skip


def path(env: Mapping[str, str] = os.environ) -> Path:
    """The file of answers: ``GEECS_TROUBLESHOOT_ANSWERS``, else one in the home folder."""
    given = env.get("GEECS_TROUBLESHOOT_ANSWERS", "").strip()
    return Path(given) if given else Path.home() / ".geecs-troubleshoot" / "answers.jsonl"  # fmt: skip
