"""A scan's type: the picker's two verbs. Only with a store and ``--portal-url``.

``GET  /api/scan-types``                      the types the portal offers
``POST /api/day/{day}/scans/{n}/type``        choose a type: the note, then the post
``POST /api/day/{day}/scans/{n}/type-plots``  post the scan's type (again)

The last is also the web scanner's, at the end of a run it stamped with a
type: the scan's type is the newest note's, else the stamp, so a person's
claim made while the scan ran is the one posted.

Choosing writes an ordinary kept note claiming the type
(:mod:`geecs_logbook.scan_type`) in the chooser's name, then asks the portal
to post the type's plots (:mod:`geecs_logbook.type_posts`). The note is
written first and stays whatever the portal answers: the claim is the
person's, the post is a service's, and the card says how it went.
"""

from __future__ import annotations

from typing import Optional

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


def _register_list(router: APIRouter, poster) -> None:
    """``GET /api/scan-types``: the portal's types for the web scanner's form."""

    @router.get("/api/scan-types")
    def _types() -> dict:
        """The types the portal offers, stem and title, as the picker lists them."""
        return {
            "types": [
                {"id": stem, "title": title}
                for stem, title in sorted(poster.types().items(), key=lambda kv: kv[1])
            ]
        }


def register(router: APIRouter, ctx: Context) -> None:
    """Add the type verbs to ``router``. Requires a store and a portal."""
    store = ctx.store
    poster = ctx.type_poster
    assert store is not None and poster is not None
    _register_list(router, poster)

    def _scan(day: str, n: int) -> tuple[str, Optional[str]]:
        """The day's key and the scan's stamped type; 404 for a scan not on the share."""
        when = parse_day(day)
        if n < 1:
            raise HTTPException(status_code=422, detail="scans start at 1")
        for scan in ctx.load_day(when).scans:
            if scan.number == n:
                return when.isoformat(), scan.stamped_type
        raise HTTPException(status_code=404, detail=f"no scan {n} on {day}")

    def _answer(day: str, n: int, entry_id: str) -> dict:
        post = poster.posts_for(day)[n]
        return {
            "entry_id": entry_id,
            "post": {"stem": post.stem, "state": post.state, "detail": post.detail},
        }

    @router.post("/api/day/{day}/scans/{n}/type", status_code=201)
    def _choose(day: str, n: int, body: TypeChoice) -> dict:
        """Claim type ``scan_type`` for the scan in a kept note, then post its plots."""
        key, _ = _scan(day, n)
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
        """Post the scan's type: its newest type note's, else the scanner's stamp."""
        key, stamped = _scan(day, n)
        claim = claimed_type(
            (e for e in store.for_day(key, book="scans") if e.scan == n), stamped
        )
        if claim is None:
            raise HTTPException(status_code=404, detail="the scan has no type")
        poster.request(key, n, claim.stem, body.author.strip())
        return _answer(key, n, claim.entry_id)
