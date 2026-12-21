"""A scan's type: the picker's two verbs. Only with a store and ``--portal-url``.

``POST /api/day/{day}/scans/{n}/type``        choose a type: the note, then the post
``POST /api/day/{day}/scans/{n}/type-plots``  post the scan's type again

Choosing writes an ordinary kept note claiming the type
(:mod:`geecs_logbook.scan_type`) in the chooser's name, then asks the portal
to post the type's plots (:mod:`geecs_logbook.type_posts`). The note is
written first and stays whatever the portal answers: the claim is the
person's, the post is a service's, and the card says how it went.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from geecs_logbook.routes._common import Context, parse_day
from geecs_logbook.scan_type import claimed_type, note_body


class TypeChoice(BaseModel):
    """Who chooses which type."""

    scan_type: str = Field(min_length=1, max_length=64)
    author: str = Field(min_length=1, max_length=120, pattern=r"\S")


class PostAgain(BaseModel):
    """Who asks for the post again."""

    author: str = Field(min_length=1, max_length=120, pattern=r"\S")


def register(router: APIRouter, ctx: Context) -> None:
    """Add the type verbs to ``router``. Requires a store and a portal."""
    store = ctx.store
    poster = ctx.type_poster
    assert store is not None and poster is not None

    def _scan(day: str, n: int) -> str:
        when = parse_day(day)
        if n < 1:
            raise HTTPException(status_code=422, detail="scans start at 1")
        if n not in {s.number for s in ctx.load_day(when).scans}:
            raise HTTPException(status_code=404, detail=f"no scan {n} on {day}")
        return when.isoformat()

    def _answer(day: str, n: int, entry_id: str) -> dict:
        post = poster.posts_for(day)[n]
        return {
            "entry_id": entry_id,
            "post": {"stem": post.stem, "state": post.state, "detail": post.detail},
        }

    @router.post("/api/day/{day}/scans/{n}/type", status_code=201)
    def _choose(day: str, n: int, body: TypeChoice) -> dict:
        """Claim type ``scan_type`` for the scan in a kept note, then post its plots."""
        key = _scan(day, n)
        title = poster.types().get(body.scan_type)
        if title is None:
            raise HTTPException(
                status_code=404,
                detail=f"the portal offers no scan type {body.scan_type!r}",
            )
        author = body.author.strip()
        entry = store.create(
            day=key,
            author=author,
            body_md=note_body(body.scan_type, title),
            scan=n,
        )
        ctx.mirror(entry.entry_id)
        poster.request(key, n, body.scan_type, author)
        return _answer(key, n, entry.entry_id)

    @router.post("/api/day/{day}/scans/{n}/type-plots", status_code=202)
    def _post_again(day: str, n: int, body: PostAgain) -> dict:
        """Post the scan's claimed type again (after a failure, or a typed tag)."""
        key = _scan(day, n)
        claim = claimed_type(e for e in store.for_day(key, book="scans") if e.scan == n)
        if claim is None:
            raise HTTPException(status_code=404, detail="the scan has no type")
        poster.request(key, n, claim.stem, body.author.strip())
        return _answer(key, n, claim.entry_id)
