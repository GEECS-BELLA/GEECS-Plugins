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
import threading
import uuid
from collections.abc import AsyncIterator, Mapping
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
#: Messages in one conversation, and in a day on all cases: anyone at the page spends the facility's key.
TURNS, A_DAY = 40, 150
STOP_S = 5.0
#: How often a model that does not answer is asked again: a person is waiting.
RETRIES = 2
FETCH_S = 30
#: The longest line read of a session: what a tool returned comes as one.
LINE = 64 * 2**20
#: What a session gets of this process's environment, beside its own settings.
KEPT = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "TZ")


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
            turn.why = f"The model did not answer: {said or event.get('subtype')}"[:400]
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
        self._copying, self._copy_lock = asyncio.Lock(), threading.Lock()
        self._reading = 0
        self._sent: list[dt.datetime] = []
        for file in self._folder.glob("*.json"):
            self._sent += [t.at for t in self.get(file.stem).turns]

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
        if chat.running:
            raise HTTPException(409, "Claude is still answering. Wait for it, or stop it.")  # fmt: skip
        if chat.session and not message.text.strip():
            raise HTTPException(422, "Write something first")
        if len(chat.turns) >= TURNS:
            raise HTTPException(409, "This conversation is at its longest. Report the problem again to start a new one.")  # fmt: skip
        if len(self._live) >= AT_ONCE:
            raise HTTPException(503, "Claude is busy with other cases. Try again in a few minutes.")  # fmt: skip
        self._sent = [t for t in self._sent if now - t < dt.timedelta(days=1)]
        if len(self._sent) >= A_DAY:
            raise HTTPException(503, "Today's limit of questions to Claude is reached.")
        self._sent.append(now)
        chat.turns.append(Turn(who=message.who, text=message.text.strip(), at=now))
        self._save(chat)
        self._live[id] = chat, asyncio.create_task(self._answer(chat, message.case | {"id": id}))  # fmt: skip
        return chat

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
                said = f"{turn.who} says: {turn.text}" if turn.text else ""
                async with (
                    self._copying
                ):  # what a session reads is not replaced under it
                    if not chat.session and not self._reading:
                        await asyncio.to_thread(self._copy)
                if not chat.session:
                    said = "\n\n".join(filter(None, (investigate.put_case(case, self._work), said)))  # fmt: skip
                await self._run(chat, turn, said)
        except asyncio.CancelledError:
            turn.state, turn.why = "stopped", "Stopped."
        except TimeoutError:
            turn.state, turn.why = "failed", f"It took longer than {TURN_S / 60:.0f} minutes and was ended. Ask it to go on, or ask something narrower."  # fmt: skip
        except investigate.InvestigateError as exc:
            turn.state, turn.why = "failed", f"The runbooks could not be read: {exc}"
        except Exception as exc:
            logger.exception("the session on case %s broke", chat.id)
            turn.state, turn.why = "failed", f"The session broke off ({type(exc).__name__}). Ask again."  # fmt: skip
        finally:
            del self._live[chat.id]
            self._save(chat)
        logger.info("case %s: %s, %d steps", chat.id, turn.state, len(turn.steps))

    def _copy(self) -> None:
        """Bring the repos' copies up to date."""
        with self._copy_lock:  # a stopped message leaves its thread at work
            self._copy_all()

    def _copy_all(self) -> None:
        for repo in self._setup.repos:
            quiet = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_SSH_COMMAND": "ssh -o BatchMode=yes"}  # fmt: skip
            try:
                subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin"], env=quiet, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=FETCH_S)  # fmt: skip
            except (OSError, subprocess.SubprocessError):  # an older copy still helps
                logger.warning("%s could not be brought up to date", repo)
        investigate.copies(self._setup.repos, self._work)

    async def _run(self, chat: Chat, turn: Turn, said: str) -> None:
        """One run of Claude Code; it and all it started are gone when this returns."""
        new = chat.session or str(uuid.uuid4())
        words = ["-p", "--output-format", "stream-json", "--include-partial-messages", "--verbose", "--disable-slash-commands", "--max-turns", str(STEPS)]  # fmt: skip
        words += ["--resume" if chat.session else "--session-id", new]
        env = investigate.environment(self._setup, {k: os.environ[k] for k in KEPT if k in os.environ})  # fmt: skip
        env["CLAUDE_CODE_MAX_RETRIES"] = str(RETRIES)
        self._reading += 1
        errors: Optional[asyncio.Task[bytes]] = None
        process: Optional[asyncio.subprocess.Process] = None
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
            started, ended = False, None
            async for line in process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "assistant" and event["message"].get("model") != "<synthetic>":  # fmt: skip
                    chat.session = new  # the model spoke (not Claude Code of its failure): from here there is something to go on with
                started = started or event.get("type") == "system"
                if event.get("type") == "result":
                    ended = event
                    break
                take(turn, event, str(self._work))
            if ended:  # settled once it has written down the conversation, which the next message resumes
                await asyncio.wait([asyncio.create_task(process.wait())], timeout=STOP_S)  # fmt: skip
                take(turn, ended, str(self._work))
            else:
                why = (await errors).decode(errors="replace").strip()[-300:]
                if (
                    not started
                ):  # nothing to resume, or not any more: the next message starts anew
                    chat.session = ""
                turn.state, turn.why = "failed", f"Claude Code ended without an answer: {why or 'it gave no reason'}"  # fmt: skip
        finally:
            self._reading -= 1
            if process:
                await _end(process)
            if errors:
                errors.cancel()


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
