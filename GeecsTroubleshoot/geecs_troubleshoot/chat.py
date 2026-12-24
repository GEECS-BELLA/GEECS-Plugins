"""``geecs-troubleshoot chat``: the service that runs a Claude session for a case's page.

A process and an account of its own, on this machine alone: it holds the
model's key, and the page's process (``talk.py``) only hands it words. The
session is ``investigate``'s, with the same lock (``investigate.command``).

Each message is one run of Claude Code that ends with its answer, and the next
one resumes the conversation. So nothing waits between two messages, and a
restart of this service loses no conversation.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import re
import signal
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Coroutine, Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from geecs_troubleshoot import investigate
from geecs_troubleshoot.settings import SettingsError, chat_port
from geecs_troubleshoot.talk import Said

logger = logging.getLogger(__name__)

#: Answers being written at once, on all cases; the longest one may take; the steps in one.
AT_ONCE, TURN_S, STEPS = 2, 600.0, 80
#: Messages the model answered in one conversation, in a day on one case, and in a day on all: anyone at the page spends the facility's key.
TURNS, CASE_A_DAY, A_DAY = 40, 20, 150
#: Messages of any kind in one conversation, the failed ones too: each is a program started and a line kept.
MOST = 100
#: The most of an earlier conversation, its end, that a session which does not remember it is told.
EARLIER = 30_000
#: Claude Code's own words for a conversation it has not kept.
GONE = "No conversation found"
STOP_S = 5.0
#: How often a model that does not answer is asked again: a person is waiting.
RETRIES = 2
FETCH_S = 30
#: The longest line read of a session: what a tool returned comes as one.
LINE = 64 * 2**20


class Turn(BaseModel):
    """One message and its answer."""

    who: str
    text: str
    at: dt.datetime
    state: Literal["running", "done", "failed", "stopped"] = "running"
    #: What it looked at, in order.
    steps: list[str] = []
    #: While it runs, what it is writing now.
    answer: str = ""
    why: str = ""
    #: Whether the model said anything, which is what costs.
    spoke: bool = False


class Chat(BaseModel):
    """The conversation on one case."""

    id: str
    #: Claude Code's own name for it; empty until there is something to resume.
    session: str = ""
    turns: list[Turn] = []

    @property
    def running(self) -> bool:
        """Whether an answer is being written."""
        return bool(self.turns) and self.turns[-1].state == "running"


class Message(Said):
    """What the page's process sends: the case with the words, since the cases are not this account's to read."""

    case: dict[str, Any]


def step(name: str, given: Mapping[str, Any], work: str) -> str:
    """A tool's use as one short line; a file is named from the session's folder."""
    words = [
        str(v).replace(f"{work}/", "")
        for v in given.values()
        if isinstance(v, (str, int, float))
    ]
    return " ".join([name.removeprefix("mcp__look__").replace("_", " "), *words])[:200]


def spoke(event: Mapping[str, Any]) -> bool:
    """Whether the model said this, not Claude Code of its own failure."""
    kind = event.get("type")
    if kind == "stream_event":
        return (event.get("event") or {}).get("type") == "message_start"
    return kind == "assistant" and event["message"].get("model") != "<synthetic>"


def take(turn: Turn, event: Mapping[str, Any], work: str) -> None:
    """Put one line of Claude Code's output into the turn; its last one, ``result``, settles it."""
    kind = event.get("type")
    if kind == "stream_event":
        inner = event.get("event") or {}
        if inner.get("type") == "message_start":
            turn.answer = ""
        elif (delta := inner.get("delta") or {}).get("type") == "text_delta":
            turn.answer += delta["text"]
    elif kind == "assistant":
        for block in event["message"]["content"]:
            if block.get("type") == "tool_use":
                turn.steps.append(step(block["name"], block.get("input") or {}, work))
    elif kind == "result":
        said = str(event.get("result") or "")
        if event.get("subtype") == "error_max_turns":
            turn.state, turn.why = "failed", f"It stopped after {STEPS} steps without an answer. Ask it to go on, or ask something narrower."  # fmt: skip
        elif event.get("is_error") or event.get("subtype") != "success":
            turn.state, turn.answer = "failed", ""
            status = re.search(r"\b[45]\d\d\b", said)
            turn.why = f"The model did not answer{f' (error {status[0]})' if status else ''}. Ask again. This service's log says why."  # fmt: skip
        else:
            turn.state, turn.answer = "done", said or turn.answer


class Room:
    """Every conversation, on disk and running. Called from the event loop alone."""

    def __init__(self, setup: investigate.Setup, model: str = investigate.MODELS[0]) -> None:  # fmt: skip
        self._setup, self._model = setup, model
        self._work = investigate.folders(setup)
        self._folder = setup.home / "chats"
        self._folder.mkdir(mode=0o700, exist_ok=True)
        self._live: dict[str, tuple[Chat, asyncio.Task[None]]] = {}
        self._copying = asyncio.Lock()
        self._refresh: Optional[asyncio.Task[None]] = None
        self._reading = 0
        self._sent: list[tuple[str, dt.datetime]] = []
        for file in self._folder.glob("*.json"):
            self._sent += [(file.stem, t.at) for t in self.get(file.stem).turns if t.spoke]  # fmt: skip

    def _file(self, id: str) -> Path:
        if not re.fullmatch(r"[\w-]{1,64}", id):
            raise HTTPException(404, "no such case")
        return self._folder / f"{id}.json"

    def _save(self, chat: Chat) -> None:
        file = self._file(chat.id)
        part = file.with_suffix(".part")
        part.write_text(chat.model_dump_json(), encoding="utf-8")
        part.replace(file)

    def get(self, id: str) -> Chat:
        """The conversation as it is now; an empty one where nothing was said."""
        if id in self._live:
            return self._live[id][0]
        file = self._file(id)
        try:
            chat = Chat.model_validate_json(file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Chat(id=id)
        except (OSError, ValueError):
            logger.exception("the conversation on %s could not be read", id)
            return Chat(id=id)
        if chat.running:  # this service ended in the middle of it
            chat.turns[-1].state, chat.turns[-1].why = "failed", "It was cut off. Ask again."  # fmt: skip
        return chat

    def say(self, id: str, message: Message) -> Chat:
        """Start the answer to a message."""
        chat, now = self.get(id), dt.datetime.now().astimezone()
        if id in self._live:
            raise HTTPException(409, "Claude is still answering. Wait for it, or stop it.")  # fmt: skip
        if chat.session and not message.text.strip():
            raise HTTPException(422, "Write something first")
        if sum(t.spoke for t in chat.turns) >= TURNS or len(chat.turns) >= MOST:
            raise HTTPException(409, "This conversation is at its longest. Once this case is half an hour old, reporting the problem again starts a new one.")  # fmt: skip
        if len(self._live) >= AT_ONCE:
            raise HTTPException(503, "Claude is busy with other cases. Try again in a few minutes.")  # fmt: skip
        self._sent = [(i, t) for i, t in self._sent if now - t < dt.timedelta(days=1)]
        if len(self._sent) >= A_DAY:
            raise HTTPException(503, "Today's limit of questions to Claude is reached.")
        if sum(i == id for i, _ in self._sent) >= CASE_A_DAY:
            raise HTTPException(503, "Today's limit of questions on this case is reached.")  # fmt: skip
        chat.turns.append(Turn(who=message.who, text=message.text.strip(), at=now))
        self._save(chat)
        task = asyncio.create_task(self._answer(chat, message.case | {"id": id}))
        self._live[id] = chat, task
        task.add_done_callback(lambda _: self._never_began(chat, task))
        return chat

    def _never_began(self, chat: Chat, task: asyncio.Task[None]) -> None:
        """Settle a message stopped before its task had run at all; ``_answer`` settles every other."""
        if self._live.get(chat.id, (chat, None))[1] is task:
            del self._live[chat.id]
            chat.turns[-1].state, chat.turns[-1].why = "stopped", "Stopped."
            self._save(chat)

    async def stop(self, id: str) -> Chat:
        """End the answer being written, if there is one."""
        chat = self.get(id)
        if id in self._live:
            task = self._live[id][1]
            if (
                not task.cancelling()
            ):  # a second one would break off the ending of the first
                task.cancel()
            await asyncio.wait([task])
        return chat

    async def close(self) -> None:
        """End every answer: no session outlives this service."""
        for id in list(self._live):
            await self.stop(id)

    async def _answer(self, chat: Chat, case: dict[str, Any]) -> None:
        turn = chat.turns[-1]
        try:
            async with asyncio.timeout(TURN_S):
                ended, why = await self._run(chat, turn, await self._words(chat, case))
                if chat.session and GONE in f"{(ended or {}).get('errors')} {why}":
                    chat.session = ""  # Claude Code clears old ones away: a new one, told what was said
                    ended, why = await self._run(chat, turn, await self._words(chat, case))  # fmt: skip
            # settled only now that it has written down the conversation and is gone
            if ended:
                take(turn, ended, str(self._work))
            else:
                turn.state, turn.why = "failed", "Claude Code ended without an answer. Ask again. This service's log says why."  # fmt: skip
            if turn.state == "failed":
                said = (ended or {}).get("result") or (ended or {}).get("errors") or ""
                logger.warning("case %s: %s", chat.id, self._masked(f"{said} {why}"))
        except asyncio.CancelledError:
            turn.state, turn.why = "stopped", "Stopped."
        except TimeoutError:
            turn.state, turn.why = "failed", f"It took longer than {TURN_S / 60:.0f} minutes and was ended. Ask it to go on, or ask something narrower."  # fmt: skip
        except investigate.InvestigateError as exc:
            logger.warning("case %s: %s", chat.id, self._masked(str(exc)))
            turn.state, turn.why = "failed", "The runbooks could not be read. This service's log says why."  # fmt: skip
        except Exception as exc:
            logger.exception("the session on case %s broke", chat.id)
            turn.state, turn.why = "failed", f"The session broke off ({type(exc).__name__}). Ask again."  # fmt: skip
        finally:
            del self._live[chat.id]  # its own: ``say`` starts none beside it
            self._save(chat)
        logger.info("case %s: %s, %d steps", chat.id, turn.state, len(turn.steps))

    def _masked(self, words: str) -> str:
        """What another program said, fit for the log: a gateway may repeat the key it refuses."""
        return words.replace(self._setup.key, "***").strip()[-500:]

    async def _words(self, chat: Chat, case: dict[str, Any]) -> str:
        """The message as the session gets it; a new session's begins with the case and what was said before."""
        *earlier, turn = chat.turns
        # fixed words first: a name that starts with a slash is no command
        said = f"Message from {turn.who}: {turn.text}" if turn.text else ""
        if not chat.session:
            if self._refresh is None or self._refresh.done():
                self._refresh = asyncio.create_task(self._copy())
            await asyncio.shield(self._refresh)  # a Stop ends the wait, not the copying
        async with self._copying:
            pass  # no await from here until ``_run`` counts itself a reader
        first = investigate.put_case(case, self._work)
        if chat.session:
            return said
        known = "\n\n".join(f"{t.who}: {t.text or 'Investigate this case.'}\nYou: {t.answer or '(no answer)'}" for t in earlier if t.text or t.answer)[-EARLIER:]  # fmt: skip
        if known:
            known = f"You do not remember it, but this was said on this case before, and the person still sees it:\n\n{known}"  # fmt: skip
        return "\n\n".join(filter(None, (first, known, said)))

    async def _copy(self) -> None:
        """Bring the repos' copies up to date, unless a session reads them; none begins until this is over."""
        async with self._copying:
            if not self._reading:
                await asyncio.to_thread(self._copy_all)

    def _copy_all(self) -> None:
        for repo in self._setup.repos:
            quiet = {**investigate.kept(), "GIT_TERMINAL_PROMPT": "0", "GIT_SSH_COMMAND": "ssh -o BatchMode=yes"}  # fmt: skip
            try:
                subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin"], env=quiet, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=FETCH_S)  # fmt: skip
            except (OSError, subprocess.SubprocessError):  # an older copy still helps
                logger.warning("%s could not be brought up to date", repo)
        investigate.copies(self._setup.repos, self._work)

    async def _run(self, chat: Chat, turn: Turn, said: str) -> tuple[Optional[dict[str, Any]], str]:  # fmt: skip
        """One run of Claude Code: its ``result``, if it gave one, and its errors. It and all it started are gone when this returns."""
        new = chat.session or str(uuid.uuid4())
        words = ["-p", "--output-format", "stream-json", "--include-partial-messages", "--verbose", "--disable-slash-commands", "--max-turns", str(STEPS)]  # fmt: skip
        words += ["--resume" if chat.session else "--session-id", new]
        env = investigate.environment(self._setup, investigate.kept())
        env["CLAUDE_CODE_MAX_RETRIES"] = str(RETRIES)
        self._reading += 1
        process: Optional[asyncio.subprocess.Process] = None
        ended: Optional[dict[str, Any]] = None
        try:
            process = await asyncio.create_subprocess_exec(
                *investigate.command(self._setup, self._model, *words), cwd=self._work, env=env, limit=LINE, start_new_session=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )  # fmt: skip
            assert process.stdin and process.stdout and process.stderr
            errors = asyncio.create_task(process.stderr.read())
            # not an argument: those can be read by every account on this machine
            process.stdin.write(said.encode())
            process.stdin.close()
            async for line in process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "result":
                    ended = event
                    break
                if not turn.spoke and spoke(event):
                    # from here it costs, and there is something to go on with
                    turn.spoke, chat.session = True, new
                    self._sent.append((chat.id, turn.at))
                    self._save(chat)
                take(turn, event, str(self._work))
            # what it started may hold its error output open
            stopped = await _whole(asyncio.wait([errors, asyncio.create_task(process.wait())], timeout=STOP_S))  # fmt: skip
            why = errors.result().decode(errors="replace") if errors.done() else ""
        finally:
            self._reading -= 1
            late = await _whole(_end(process)) if process else False
        # an answer that is there is kept, though Stop was pressed while its session ended
        if (stopped or late) and (not ended or ended.get("is_error")):
            raise asyncio.CancelledError
        return ended, why


async def _whole(work: Coroutine[Any, Any, Any]) -> bool:
    """Do all of ``work``; whether a Stop or the time limit came meanwhile."""
    task, stopped = asyncio.create_task(work), False
    while not task.done():
        try:
            await asyncio.wait([task])
        except asyncio.CancelledError:
            stopped = True
    return stopped


async def _end(process: asyncio.subprocess.Process) -> None:
    """End the session and what it started: asked first, then not."""
    for word in (signal.SIGTERM, signal.SIGKILL):
        # nothing left: macOS says it the second way
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, word)
        if process.returncode is None:
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), STOP_S)


def create_app(room_of: Any) -> FastAPI:
    """Build the service; ``room_of`` makes the ``Room`` once the event loop runs."""
    rooms: list[Room] = []

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        rooms.append(room_of())
        yield
        await rooms[0].close()

    app = FastAPI(title="GEECS Troubleshoot: Claude", lifespan=lifespan)

    @app.get("/chats/{id}")
    async def one(id: str) -> Chat:
        return rooms[0].get(id)

    @app.post("/chats/{id}", status_code=202)
    async def say(id: str, body: Message) -> Chat:
        return rooms[0].say(id, body)

    @app.post("/chats/{id}/stop")
    async def stop(id: str) -> Chat:
        return await rooms[0].stop(id)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


def main() -> int:
    """Serve on this machine alone: the page's process is the only one that asks. 2: a setting is missing."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")  # fmt: skip
    try:
        if not (port := chat_port()):
            raise SettingsError("GEECS_TROUBLESHOOT_CHAT_PORT is not set")
        setup = investigate.Setup.from_env()
        model = os.environ.get("GEECS_TROUBLESHOOT_CHAT_MODEL", "").strip() or investigate.MODELS[0]  # fmt: skip
        if model not in investigate.MODELS:
            raise SettingsError(f"GEECS_TROUBLESHOOT_CHAT_MODEL: not a model offered here: {model}")  # fmt: skip
    except (SettingsError, investigate.InvestigateError) as exc:
        print(exc, file=sys.stderr)
        return 2
    uvicorn.run(create_app(lambda: Room(setup, model)), host="127.0.0.1", port=port, log_level="warning")  # fmt: skip
    return 0
