"""A scan's type: which standard plots it gets, claimed by a person in a note.

A type is an ordinary kept note on the scan whose body carries a
``#type-<stem>`` tag, ``<stem>`` a file in the experiment's ``scan_types/``
folder of the configs repo (GEECS-Schemas' ``scan_type`` kind). Nothing
marks it but the tag, the rule every note type here follows (``tags``,
``conclusion``): remove the tag and it is a plain note again. The newest
kept one counts. An agent's draft never sets a type: what kind of scan it
was is a person's claim.

The picker writes the note (:func:`note_body`) and then asks the portal to
post the type's plots (:mod:`geecs_logbook.type_posts`); a typed tag sets
the type the same way, and is posted by the card's "post" button.

A scan the web scanner ran may carry the type it was submitted with in its
ScanInfo (``[Scan Type]``, the scan's ``stamped_type``). That is the type
until a person claims another in a note: the person's claim wins, the
stamp is the default. The scanner asks for its post when the run ends
(``POST .../type-plots``, the card's own verb).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional

from geecs_schemas.log_entry import LogEntry

#: A type's tag is this prefix and the type's file stem.
TAG_PREFIX = "type-"


@dataclass(frozen=True)
class TypeClaim:
    """The type a scan's head shows.

    Attributes
    ----------
    stem : str
        The type's file stem (its tag without the prefix), lower-cased.
    author : str
        Who claimed it.
    created_at : datetime
        When.
    entry_id : str
        The note that claims it; empty for the scanner's stamp.
    """

    stem: str
    author: str
    created_at: Optional[datetime]
    entry_id: str

    @property
    def stamped(self) -> bool:
        """Whether the claim is the scanner's stamp rather than a note."""
        return not self.entry_id


#: Who a stamped type is shown as claimed by.
STAMP_AUTHOR = "the scanner"


def type_tag(stem: str) -> str:
    """The tag that claims type *stem*."""
    return TAG_PREFIX + stem


def _stem(entry: LogEntry) -> Optional[str]:
    """The first ``#type-*`` tag in a note, as a stem, or None."""
    for tag in entry.tags:
        if tag.startswith(TAG_PREFIX) and len(tag) > len(TAG_PREFIX):
            return tag[len(TAG_PREFIX) :]
    return None


def claimed_type(
    entries: Iterable[LogEntry], stamped: Optional[str] = None
) -> Optional[TypeClaim]:
    """The newest kept note on one scan that claims a type, else the scanner's stamp, or None.

    *stamped* is the type the scan was submitted with (its ScanInfo's
    ``[Scan Type]``, ``ScanSummary.stamped_type``).
    """
    found = sorted(
        (e for e in entries if e.status != "draft" and _stem(e) is not None),
        key=lambda e: e.created_at,
    )
    if not found:
        if stamped:
            return TypeClaim(
                stem=stamped, author=STAMP_AUTHOR, created_at=None, entry_id=""
            )
        return None
    e = found[-1]
    return TypeClaim(
        stem=_stem(e) or "",
        author=e.author,
        created_at=e.created_at,
        entry_id=e.entry_id,
    )


def note_body(stem: str, title: str) -> str:
    """The note the picker writes: the type's title and its tag, one line."""
    return f"Scan type: {title} #{type_tag(stem)}"


#: The payload ``analyzer`` on the portal's posted note (GEECS-DataPortal's
#: ``type_plots.MARKER``): how a scan's posted plots are found here.
POSTED_MARKER = "scan_type_plots"

#: The editor name of the portal's own rewrites of that note, and the
#: author of the agent drafts earlier portals posted (GEECS-DataPortal's
#: ``type_plots.EDITOR``): never a person.
POSTER = "type-plots"


def is_posted_plots(entry: LogEntry) -> bool:
    """Whether *entry* is the portal's post of a type's plots (or an earlier draft of one)."""
    payload = entry.payload
    if payload is not None and getattr(payload, "analyzer", None) == POSTED_MARKER:
        return True
    return entry.author == POSTER and entry.kind == "agent_draft"


#: A post's state as the kit's status word, and the words the card shows.
_SHOWN = {
    "waiting": ("queued", "waiting"),
    "posting": ("running", "posting"),
    "posted": ("ok", "posted"),
    "nothing": ("unknown", "nothing to post"),
    "failed": ("failed", "not posted"),
}


@dataclass(frozen=True)
class TypeHead:
    """What a scan's head shows of its type.

    Attributes
    ----------
    stem, title : str
        The type, and its title (the stem when the portal no longer offers it).
    author : str
        Who claimed it.
    state : str
        A kit status word for the chip.
    word : str
        The chip's text.
    detail : str
        The portal's words, when it said any.
    draft_id : str or None
        The newest posted-plots entry on the scan, to link.
    live : bool
        A post is still waiting or running (no "post" button meanwhile).
    """

    stem: str
    title: str
    author: str
    state: str
    word: str
    detail: str
    draft_id: Optional[str]
    live: bool


def type_head(
    claim: TypeClaim,
    title: Optional[str],
    post: Optional[object],
    entries: Iterable[LogEntry],
) -> TypeHead:
    """The head of a scan whose type is *claim*.

    *post* is this process's last post on the scan (``type_posts.Post``),
    counted only when it posted this type; *entries* are the scan's notes,
    where the portal's post is found: the newest posted-plots note
    (:func:`is_posted_plots`) whose heading line names this type's stem. Without a post of this type
    here (a restart, a typed tag), that draft's presence says whether it
    was posted.
    """
    # the portal's draft names its type's stem in its heading line
    # ("**Title** — this scan type's standard plots (`stem`), …"): a draft of
    # another type (the scan's earlier one) is not this type's plots
    named = f"(`{claim.stem}`)"
    drafts = sorted(
        (
            e
            for e in entries
            if is_posted_plots(e) and named in e.body_md.split("\n", 1)[0]
        ),
        key=lambda e: e.created_at,
    )
    draft_id = drafts[-1].entry_id if drafts else None
    state = (
        getattr(post, "state", None)
        if getattr(post, "stem", None) == claim.stem
        else None
    )
    detail = getattr(post, "detail", "") if state else ""
    if state is None:
        chip, word = ("ok", "posted") if draft_id else ("unknown", "not posted")
    else:
        chip, word = _SHOWN.get(state, ("unknown", state))
        if state == "posted" and detail:
            chip = "degraded"
    return TypeHead(
        stem=claim.stem,
        title=title or claim.stem,
        author=claim.author,
        state=chip,
        word=word,
        detail=detail,
        draft_id=draft_id,
        live=state in ("waiting", "posting"),
    )
