"""A case page's way to the Claude service (``chat.py``): this process hands on the words and starts nothing.

That service is another process and another account, on this machine alone: it
holds the model's key and starts the sessions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from geecs_troubleshoot.models import Case, named

#: The longest message; the service has the same limit through this one.
TEXT = 4000


class Said(BaseModel):
    """What a person sends: nothing, to start the investigation, or what they have to say."""

    model_config = ConfigDict(extra="forbid")

    who: str = Field(max_length=120)
    text: str = Field("", max_length=TEXT)

    _named = field_validator("who")(named)


def add_chat(app: FastAPI, url: str, find: Callable[[str], Optional[Case]], transport: Optional[httpx.AsyncBaseTransport] = None) -> None:  # fmt: skip
    """Add the three calls the page makes; ``find`` gives a case as its page shows it."""

    async def ask(method: str, path: str, **kw: Any) -> Any:
        try:
            async with httpx.AsyncClient(transport=transport, timeout=10) as client:
                answer = await client.request(method, url + path, **kw)
            body = answer.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(502, "The Claude service is not running. The checks above are not affected.") from exc  # fmt: skip
        if answer.is_error:
            said = body.get("detail") if isinstance(body, dict) else None
            raise HTTPException(answer.status_code, said if isinstance(said, str) else "The Claude service refused it")  # fmt: skip
        return body

    def case(id: str) -> Case:
        if (found := find(id)) is None:
            raise HTTPException(404, f"no case {id}")
        return found

    @app.get("/api/cases/{id}/chat")
    async def conversation(id: str) -> Any:
        """What was said so far, the answer being written included."""
        return await ask("GET", f"/chats/{case(id).id}")

    @app.post("/api/cases/{id}/chat", status_code=202)
    async def say(id: str, body: Said) -> Any:
        """Start the investigation, or go on with it; the answer is read with GET."""
        if (found := case(id)).status != "checked":
            raise HTTPException(409, "The checks are still running")
        return await ask("POST", f"/chats/{found.id}", json={"case": found.model_dump(mode="json"), **body.model_dump()})  # fmt: skip

    @app.post("/api/cases/{id}/chat/stop")
    async def stop(id: str) -> Any:
        """End the answer being written."""
        return await ask("POST", f"/chats/{case(id).id}/stop")
