"""A scan type's standard plots, posted into the scan's logbook entry.

A scan type (GEECS-Schemas' ``scan_type`` kind,
``<experiment>/scan_types/<name>.yaml`` in the configs repo) names the
analyses whose summary figures show what a scan of that kind did. On an
operator's request the portal runs those analyses on the scan where their
outputs are not there yet, collects their summary figures, and posts them
into **one note** on the scan's logbook card: an ordinary kept note
signed by the operator who asked (who submitted the scan, or pressed
post), since the plots are their scan's record, not an agent's claim.

One note per scan, never one per request
----------------------------------------
The note is found again by its payload (``{"kind": "analysis",
"analyzer": MARKER}``, :data:`MARKER`) and its scan, from the logbook's
own day listing (``GET /api/day/{day}/entries``), never from portal state,
so a restart loses nothing. A request:

- with **no note** for the scan creates one;
- with a note only this poster has written (never edited, or last edited
  under :data:`EDITOR`) **rewrites it in place**: a new body over newly
  uploaded figures, so a re-run or a change of type never leaves two;
- with a note **a person edited** (its last editor is not
  :data:`EDITOR`) leaves it alone and creates a new note, whose first
  line links the newest edited one. Nothing a person wrote is rewritten
  by a machine.

The poster's own writes are made under :data:`EDITOR`, never the
operator's name, so a person's edit, the author's own included, is told
from the poster's. A rewrite replaces the body, so the 409 retry re-reads
and re-checks the editor: someone who saved the note in between has made
it theirs, and the post becomes a new note rather than eating their edit.
The figures a rewritten note no longer links stay in its attachment
manifest (the logbook has no attachment delete): orphans it can list,
never lost words. The agent drafts earlier versions posted (author
``type-plots``, kind ``agent_draft``) are never rewritten: a post beside
one creates a note.

Nothing here imports GeecsLogbook: the conversation is its public HTTP
API, with GEECS-Schemas' ``EntryCreate`` as the create body, like the
Plot tab's send (:mod:`geecs_portal.logbook_send`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx
import yaml
from geecs_schemas import KIND_STORAGE, STORAGE_ROOT_PATHS, ScanType
from geecs_schemas.log_entry import EntryCreate
from geecs_schemas.scan_type import (
    POSTED_PLOTS_ANALYZER,
    POSTED_PLOTS_EDITOR,
    SCAN_TYPE_STEM,
    SCAN_TYPES_FOLDER,
    posts_as_agent,
)
from pydantic import ValidationError

from geecs_portal import analysis_runs
from geecs_portal.logbook_send import (
    TIMEOUT_SECONDS,
    LogbookRefused,
    LogbookUnreachable,
    SentFit,
    _checked,
    _field,
    _text,
    _upload_settings,
    fit_item,
    frozen_settings,
    image_markdown,
    with_fit_items,
    with_settings_link,
)

logger = logging.getLogger(__name__)

#: The editor name of this poster's own rewrites (and the author of the
#: agent drafts earlier versions posted): an edit under any other name is a
#: person's, and makes the note theirs.
EDITOR = POSTED_PLOTS_EDITOR

#: The payload ``analyzer`` that marks a posted note; how a later request
#: (and the logbook's card) finds its own.
MARKER = POSTED_PLOTS_ANALYZER

#: The posted note's payload (the logbook keeps it as given, never edited).
PAYLOAD = {"kind": "analysis", "analyzer": MARKER}

#: The most figures one post carries (a type of many recipes, each a few summaries).
MAX_FIGURES = 24

#: What the configurator writes and lists (``KIND_STORAGE``): a file it
#: cannot open is never offered here either.
_SUFFIXES = KIND_STORAGE["scan_type"].suffixes


def scan_types_folder(configs_root: Path, experiment: str) -> Path:
    """The experiment's ``scan_types`` folder under the configs repo's root."""
    experiments = STORAGE_ROOT_PATHS["experiment"].replace("<experiment>", experiment)
    return configs_root / experiments / SCAN_TYPES_FOLDER


def load_scan_types(folder: Optional[Path]) -> dict[str, ScanType]:
    """Every type in *folder*, by its stem, in stem order.

    Read per request (a handful of small files): a type saved in the
    configurator is offered as soon as the share's clone has it. A file
    that does not validate, or whose stem cannot be a logbook tag, is
    logged and left out — one broken file never hides the rest.
    """
    if folder is None or not folder.is_dir():
        return {}
    types: dict[str, ScanType] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix not in _SUFFIXES or not path.is_file():
            continue
        if not SCAN_TYPE_STEM.match(path.stem):
            logger.warning(
                "scan type %s: the name cannot be a logbook tag; skipped", path
            )
            continue
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            types[path.stem] = ScanType.model_validate({} if raw is None else raw)
        except (OSError, yaml.YAMLError, ValidationError) as exc:
            logger.warning("scan type %s does not load; skipped: %s", path, exc)
    return types


def summary_images(analysis_folder: Path, output_name: str) -> list[str]:
    """The inline summary figures under an analysis's output folder, as the run listing names them.

    The classification is the Analysis tab's (:func:`analysis_runs.describe_artifacts`,
    ScanAnalysis' own output-name contract): scan-level summaries that
    are raster images, in the tab's order. Per-bin figures are not posted.
    """
    files = analysis_runs.list_artifacts(analysis_folder, output_name)
    described = analysis_runs.describe_artifacts(
        analysis_folder, files, known_files=set(files)
    )
    return [d["path"] for d in described if d["kind"] == "summary" and d["inline"]]


@dataclass(frozen=True)
class Figure:
    """One figure on its way to the note."""

    #: Where it came from, as the run listing names it.
    path: str
    data: bytes
    filename: str
    content_type: str
    #: Alt text: which analysis or settings set drew it.
    caption: str
    #: A plot set's picture: the set as drawn, frozen beside the image as a
    #: hand-sent plot's is; ``None`` for an analysis figure.
    frozen: Optional["FrozenSet"] = None


@dataclass(frozen=True)
class FrozenSet:
    """What a plot set's picture was drawn from, stored with it."""

    set_name: str
    settings: dict
    source_url: str
    #: The plot's fit tables, written as text in the body as a send writes them.
    fits: tuple[SentFit, ...] = ()


@dataclass
class Uploaded:
    """A post's stored attachments, as the body names them."""

    #: ``(caption, attachments/<entry_id>/<file>)`` per figure, in order.
    links: list[tuple[str, str]] = field(default_factory=list)
    #: ``(caption, link)`` of each plot set's frozen settings.
    settings: list[tuple[str, str]] = field(default_factory=list)
    #: The fit-results list's items, as a send writes them.
    fit_items: list[str] = field(default_factory=list)


@dataclass
class PostResult:
    """What a post did to the scan's note."""

    entry_id: str
    #: ``created`` (no note could take it) or ``rewritten``.
    action: str
    #: The ``attachments/<entry_id>/<file>`` links now in the body, in order.
    links: list[str] = field(default_factory=list)


def note_body(
    *,
    title: str,
    stem: str,
    operator: str,
    links: list[tuple[str, str]],
    notes: list[str],
    kept_id: Optional[str],
    settings: tuple[tuple[str, str], ...] = (),
    fit_items: tuple[str, ...] = (),
) -> str:
    """The note's whole text: what it is, what was not posted, then the figures as one run.

    The heading is the entry's first line, which the logbook shows as its
    summary. It names the type without its ``#tag``: the type is a
    person's claim, made in their own note (the logbook's scan-type tag),
    never in a machine's post. The plot sets' settings line and fit
    results sit directly above the first image, as a hand send puts them
    (:func:`~geecs_portal.logbook_send.with_settings_link`). The images are
    the last paragraphs, consecutive, so the logbook draws them as one grid.
    """
    lines = [
        f"**{_text(title)}** — this scan type's standard plots "
        f"(`{stem}`), requested by {_text(operator)}."
    ]
    if kept_id:
        lines.append(
            f"An earlier post is kept as it is: [earlier plots](entry/{kept_id})."
        )
    if notes:
        lines.append("Not posted:\n" + "\n".join(f"- {_text(n)}" for n in notes))
    lines += [image_markdown(caption, link) for caption, link in links]
    body = "\n\n".join(lines) + "\n"
    for caption, link in settings:
        body = with_settings_link(body, caption, link)
    return _untagged(with_fit_items(body, list(fit_items)))


#: A ``#`` that the logbook would read as the start of a tag.
_TAG_START = re.compile(r"#(?=[A-Za-z])")


def _untagged(body: str) -> str:
    """The body with every would-be tag's ``#`` written as ``&#35;``.

    A kept note's tags count (``#conclusion``, ``#type-…``), and the post's
    text is a machine's — titles, captions, error messages
    (``waiting for locator '#plot'``) — so none of it may claim anything.
    The entity draws as ``#``; the logbook's tag reader refuses a ``#``
    after ``&``.
    """
    return _TAG_START.sub("&#35;", body)


def _own_entries(http: httpx.Client, base: str, day: str, scan: int) -> list[dict]:
    """Return the live notes this poster made on the scan, oldest first."""
    response = http.get(f"{base}/api/day/{day}/entries", params={"book": "scans"})
    if response.status_code >= 400:
        _checked(response)  # raises LogbookRefused with the logbook's own words
    try:
        listed = response.json()
    except ValueError as exc:
        raise LogbookRefused(502, "the logbook's day listing is not JSON") from exc
    if not isinstance(listed, list):
        raise LogbookRefused(502, "the logbook's day listing is not a list")
    return [
        e
        for e in listed
        if isinstance(e, dict)
        and e.get("scan") == scan
        and is_posted(e)
        and not e.get("deleted_at")
    ]


def is_posted(entry: dict) -> bool:
    """Whether a listed entry is a posted note (its payload carries :data:`MARKER`)."""
    payload = entry.get("payload")
    return isinstance(payload, dict) and payload.get("analyzer") == MARKER


def _untouched(entry: dict, agent: bool) -> bool:
    """Whether the poster may rewrite *entry* for a requester who is (not) an *agent*.

    No person has edited it (``edited_by`` none or :data:`EDITOR`), and it
    is what this requester would create: an unkept agent draft for an
    agent, a note for a person. So an agent's request never fills a
    person's note, a person's never stays in an agent's draft, and a draft
    someone kept is theirs.
    """
    if entry.get("edited_by") not in (None, EDITOR):
        return False
    is_agent_draft = (
        entry.get("kind") == "agent_draft" and entry.get("status") == "draft"
    )
    return is_agent_draft if agent else entry.get("kind") == "note"


def post_figures(
    *,
    base_url: str,
    day: str,
    scan: int,
    stem: str,
    title: str,
    operator: str,
    figures: list[Figure],
    notes: list[str],
    client: Optional[httpx.Client] = None,
) -> PostResult:
    """Put *figures* into the scan's one note of standard plots.

    Parameters
    ----------
    base_url : str
        The logbook's absolute base URL.
    day, scan : str, int
        The scan's ISO day and number (the resolved folder's).
    stem, title : str
        The type's file stem and what a page calls it.
    operator : str
        Who asked: the note's author, and named in its body.
    figures : list of Figure
        What to post, in order. At least one.
    notes : list of str
        What the type names but could not post, one line each.
    client : httpx.Client, optional
        Injected in tests; a short-lived client is made otherwise.

    Raises
    ------
    ValueError
        No figure, or more than :data:`MAX_FIGURES`.
    LogbookUnreachable
        No answer from the logbook.
    LogbookRefused
        An answer that was not a success.
    """
    if not figures:
        raise ValueError("nothing to post")
    if len(figures) > MAX_FIGURES:
        raise ValueError(
            f"{len(figures)} figures, over the {MAX_FIGURES} a post carries"
        )
    base = base_url.rstrip("/")
    owned = client is None
    http = client or httpx.Client(timeout=TIMEOUT_SECONDS)
    try:
        return _post(http, base, day, scan, stem, title, operator, figures, notes)
    except httpx.HTTPError as exc:
        raise LogbookUnreachable(f"no answer from the logbook at {base}") from exc
    finally:
        if owned:
            http.close()


def _post(
    http: httpx.Client,
    base: str,
    day: str,
    scan: int,
    stem: str,
    title: str,
    operator: str,
    figures: list[Figure],
    notes: list[str],
) -> PostResult:
    mine = _own_entries(http, base, day, scan)
    agent = posts_as_agent(operator)
    edited = [e for e in mine if not _untouched(e, agent)]
    kept_id = str(edited[-1]["entry_id"]) if edited else None
    mine_untouched = [e for e in mine if _untouched(e, agent)]

    def body(uploaded: Uploaded) -> str:
        return note_body(
            title=title,
            stem=stem,
            operator=operator,
            links=uploaded.links,
            notes=notes,
            kept_id=kept_id,
            settings=tuple(uploaded.settings),
            fit_items=tuple(uploaded.fit_items),
        )

    if mine_untouched:
        entry_id, action = str(mine_untouched[-1]["entry_id"]), "rewritten"
    else:
        entry_id = _create(http, base, day, scan, operator, body(Uploaded()))
        action = "created"
    links = _upload(http, base, entry_id, figures, day=day, scan=scan)
    if not _write(http, base, entry_id, body(links), agent):
        # Someone saved the note between our read and our write: it is
        # theirs now. Post the figures into a fresh note rather than
        # replace their text (one more upload each; their words kept).
        logger.info(
            "type-plots note %s was edited meanwhile; posting a new one", entry_id
        )
        entry_id = _create(http, base, day, scan, operator, body(Uploaded()))
        action = "created"
        links = _upload(http, base, entry_id, figures, day=day, scan=scan)
        if not _write(http, base, entry_id, body(links), agent):
            raise LogbookRefused(
                409, "the new note was edited before its figures landed"
            )
    return PostResult(
        entry_id=entry_id, action=action, links=[link for _, link in links.links]
    )


def _upload(
    http: httpx.Client,
    base: str,
    entry_id: str,
    figures: list[Figure],
    *,
    day: str,
    scan: int,
) -> Uploaded:
    """Store each figure against the note, a plot set's settings beside its image."""
    done = Uploaded()
    for figure in figures:
        uploaded = _checked(
            http.post(
                f"{base}/api/entries/{entry_id}/attachments",
                files={"file": (figure.filename, figure.data, figure.content_type)},
            )
        )
        link = str(_field(uploaded, "link"))
        done.links.append((figure.caption, link))
        if figure.frozen is None:
            continue
        frozen = figure.frozen
        document = frozen_settings(
            frozen.settings,
            name=frozen.set_name,
            image=link,
            day=day,
            scan=scan,
            source_url=frozen.source_url,
        )
        settings_link = _upload_settings(
            http, base=base, entry_id=entry_id, link=link, document=document
        )
        if settings_link:
            done.settings.append((figure.caption, settings_link))
        done.fit_items += [fit_item(figure.caption, fit) for fit in frozen.fits]
    return done


def _create(
    http: httpx.Client, base: str, day: str, scan: int, operator: str, body: str
) -> str:
    created = _checked(
        http.post(
            f"{base}/api/entries",
            json=EntryCreate(
                day=day,
                book="scans",
                scan=scan,
                author=operator,
                body_md=body,
                template="blank",
                kind="agent_draft" if posts_as_agent(operator) else "note",
                status="draft" if posts_as_agent(operator) else "kept",
                payload=PAYLOAD,
            ).model_dump(mode="json", exclude_unset=True),
        )
    )
    return str(_field(created, "entry_id"))


def _write(
    http: httpx.Client, base: str, entry_id: str, body: str, agent: bool
) -> bool:
    """Replace the note's body; ``False`` when a person has made it theirs meanwhile.

    The current version is read after the uploads (each one moved it), and
    the editor checked again: a person's save between the listing and now
    makes the note theirs. One retry on a 409, for the same reason.
    """
    for _ in (1, 2):
        current = _checked(http.get(f"{base}/api/entries/{entry_id}"))
        if not _untouched(current, agent):
            return False
        patch = http.patch(
            f"{base}/api/entries/{entry_id}",
            json={
                "body_md": body,
                "editor": EDITOR,
                "expected_version": _field(current, "version"),
            },
        )
        if patch.status_code != 409:
            _checked(patch)
            return True
    return False
