"""Ask the Data Portal to post a scan type's plots, and follow how it went.

The portal does the work — runs the type's recipes, draws its plot sets,
posts the figures into the scan's one note here, signed by whoever asked — over its public API
(``/api/scan-types``, ``/api/scan/{day}/{n}/type-plots``), dialled at
``--portal-url``. This module is an ordinary HTTP client of it: no import
edge, the same standing as the portal's own sends into this logbook.

The portal must serve this logbook's experiment (its type list says which):
a scan number on another experiment's portal is another scan. A portal of
another experiment, or one that names none, offers no types here and is
asked for nothing, and every request names the experiment, so the portal
refuses one that is not its own.

What it keeps is **in memory and per process**: the portal's type list
(re-read in the background when stale, the last good list kept when the
portal does not answer, so a page never waits on it) and one :class:`Post`
per scan, the last post asked for. A post a scan still recording refuses
waits, retried each tick until the scan settles or :data:`WAIT_S` passes;
an accepted one is followed until its job ends. A restart forgets every
post: the card's "post" button asks again, and the note itself is in the
store whatever happened here.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

#: ``(method, path, json body or None) -> (status, decoded json body)``;
#: a status of 0 means the portal could not be reached (the body names why).
Call = Callable[[str, str, Optional[dict]], tuple[int, Any]]

#: How long a post waits for its scan to finish recording.
WAIT_S = 2 * 3600.0
#: How often waiting and running posts are looked at.
TICK_S = 10.0
#: How old the type list may get before a page asks for it again.
TYPES_TTL_S = 60.0
#: How far the portal's clock may lag this one's (the two share a host, as
#: a rule): a job submitted this long before an unanswered POST is not its.
CLOCK_SLACK_S = 5.0
#: How soon a page asks again after the portal did not answer.
TYPES_RETRY_S = 10.0

#: A post's states. ``waiting`` and ``posting`` are live; the rest are final.
WAITING, POSTING, POSTED, NOTHING, FAILED = (
    "waiting",
    "posting",
    "posted",
    "nothing",
    "failed",
)
LIVE = (WAITING, POSTING)


def urllib_call(base_url: str, timeout: float = 30.0) -> Call:
    """A :data:`Call` over the standard library, against ``base_url``."""
    base = base_url.rstrip("/")

    def call(method: str, path: str, body: Optional[dict]) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                return res.status, _decoded(res.read())
        except urllib.error.HTTPError as exc:
            return exc.code, _decoded(exc.read() or b"")
        except (urllib.error.URLError, OSError) as exc:
            return 0, {"detail": f"the portal did not answer: {exc}"}

    return call


def _decoded(raw: bytes) -> Any:
    try:
        return json.loads(raw) if raw else {}
    except ValueError:
        return {"detail": raw[:200].decode(errors="replace")}


def _detail(body: Any, fallback: str) -> str:
    """The portal's own words for a refusal, else *fallback*."""
    if isinstance(body, dict) and isinstance(body.get("detail"), str):
        return body["detail"]
    return fallback


@dataclass
class Post:
    """The last post asked for on one scan.

    Attributes
    ----------
    stem : str
        The type posted.
    author : str
        Who asked; the portal signs the note with this name.
    state : str
        One of ``waiting``, ``posting``, ``posted``, ``nothing``, ``failed``.
    detail : str
        Why, in words: the portal's, or what went wrong reaching it.
    asked_at : float
        ``time.monotonic()`` when it was asked, for :data:`WAIT_S`.
    unanswered_at : float or None
        Wall-clock time of a POST that got no answer, else ``None``. The
        portal may have started it or not; only a job it submitted since
        then is this post's, never an earlier post's record of the type.
    """

    stem: str
    author: str
    state: str
    detail: str = ""
    asked_at: float = field(default_factory=time.monotonic)
    unanswered_at: Optional[float] = None

    @property
    def live(self) -> bool:
        """Whether the post is still waiting or running."""
        return self.state in LIVE


class TypePoster:
    """The portal's type list and every scan's last post, for one logbook.

    Parameters
    ----------
    call : Call
        How to reach the portal (:func:`urllib_call` in production).
    experiment : str
        This logbook's experiment, which the portal must serve.
    tick_s : float
        Seconds between looks at live posts; ``0`` starts no thread (tests
        call :meth:`tick`).
    """

    def __init__(self, call: Call, experiment: str, *, tick_s: float = TICK_S) -> None:
        self._call = call
        self._experiment = experiment
        self._matched = False  # the portal has said it serves this experiment
        self._tick_s = tick_s
        self._lock = threading.Lock()
        self._posts: dict[tuple[str, int], Post] = {}
        self._types: dict[str, str] = {}
        self._types_at = float("-inf")
        self._types_reading = False
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.types()  # the first read, in the background: a portal that hangs never holds the start

    # ---------------------------------------------------------- the type list

    def _mismatch(self, body: dict) -> str:
        """Why the portal answering *body* is not this experiment's, or ``""``."""
        served = str(body.get("experiment") or "")
        if served == self._experiment:
            return ""
        return (
            f"the portal serves experiment {served!r}, not {self._experiment!r}: "
            "set this logbook's --portal-url to its own experiment's portal, "
            "or leave it out"
        )

    def _read_types(self) -> str:
        """Read the type list; ``""``, or why this portal cannot be asked for a post."""
        status, body = self._call("GET", "/api/scan-types", None)
        why = _detail(body, f"the portal answered {status}")
        with self._lock:
            self._types_at = time.monotonic()
            self._types_reading = False
            if status == 200 and isinstance(body, dict):
                why = self._mismatch(body)
                self._matched = not why
                if why:
                    logger.warning("scan types: %s", why)
                self._types = {
                    str(t["id"]): str(t.get("title") or t["id"])
                    for t in ([] if why else body.get("types", []))
                    if isinstance(t, dict) and t.get("id")
                }
            elif status == 404:  # the portal offers no types
                self._types = {}
            else:
                logger.warning(
                    "scan types: the portal answered %s; keeping the last list",
                    status,
                )
                # ask again soon, not a whole TTL later
                self._types_at -= TYPES_TTL_S - TYPES_RETRY_S
        return why

    def types(self) -> dict[str, str]:
        """Every type the portal offers, stem to title; re-read in the background when stale."""
        with self._lock:
            stale = time.monotonic() - self._types_at >= TYPES_TTL_S
            kick = stale and not self._types_reading
            if kick:
                self._types_reading = True
            types = dict(self._types)
        if kick:
            threading.Thread(
                target=self._read_types, name="logbook-scan-types", daemon=True
            ).start()
        return types

    # ------------------------------------------------------------------ posts

    def request(self, day: str, scan: int, stem: str, author: str) -> Post:
        """Ask the portal to post type *stem* on scan *scan* of *day*; the post as it now stands."""
        post = Post(stem=stem, author=author, state=POSTING)
        self._ask(day, scan, post)
        with self._lock:
            self._posts[(day, scan)] = post
        if post.live:
            self._ensure_thread()
        return post

    def _ask(self, day: str, scan: int, post: Post) -> None:
        """One POST, once the portal is known to be this experiment's; sets the post's state."""
        why = "" if self._matched else self._read_types()
        if why:
            post.state, post.detail = FAILED, why
            return
        # taken before the call: a slow portal submits its job before the
        # timeout this side waits out
        sent = time.time()
        status, body = self._call(
            "POST",
            f"/api/scan/{day}/{scan}/type-plots",
            {
                "scan_type": post.stem,
                "author": post.author,
                "experiment": self._experiment,
            },
        )
        job = body.get("job") if isinstance(body, dict) else None
        post.unanswered_at = sent - CLOCK_SLACK_S if status == 0 else None
        if status == 202:
            post.state, post.detail = POSTING, ""
        elif (
            status == 409
            and isinstance(job, dict)
            and job.get("analyzer_id") == f"type:{post.stem}"
        ):
            # this very type is already being posted: follow that job, never
            # post it a second time once it ends
            post.state, post.detail = POSTING, ""
        elif status == 409 and not (isinstance(body, dict) and body.get("experiment")):
            # (a 409 naming an experiment is the portal's refusal of ours: final)
            # still recording, or another analysis on the scan: either way, later
            post.state = WAITING
            post.detail = (
                "waits for the analysis running on this scan"
                if job is not None
                else "waits for the scan to finish"
            )
        elif status == 0:
            # no answer is not "not started": the portal may have accepted it
            # and been slow to say so. Follow; the next look says which.
            post.state, post.detail = POSTING, ""
        else:
            post.state = FAILED
            post.detail = _detail(body, f"the portal refused it ({status})")

    def _follow(self, day: str, scan: int, post: Post) -> None:
        """One GET of the scan's jobs; sets the post's state from its job."""
        named = urllib.parse.urlencode({"experiment": self._experiment})
        status, body = self._call(
            "GET", f"/api/scan/{day}/{scan}/type-plots?{named}", None
        )
        if status != 200 or not isinstance(body, dict):
            post.state = FAILED
            post.detail = _detail(body, f"the portal answered {status}")
            return
        job = body.get("jobs", {}).get(post.stem)
        if post.unanswered_at is not None and (
            job is None or (job.get("submitted") or 0) < post.unanswered_at
        ):
            # the unanswered POST started nothing: what is there is an
            # earlier post's record, not this one's
            post.state, post.detail = FAILED, "the portal did not answer"
            return
        if job is None:
            post.state, post.detail = FAILED, "the portal has no such post (restarted?)"
            return
        state = job.get("state")
        if state in ("queued", "running"):
            return
        words = job.get("error") or ""
        if state == "done":
            post.state, post.detail = POSTED, words
        elif state == "no_data":
            post.state, post.detail = NOTHING, words or "nothing to post"
        else:
            post.state, post.detail = FAILED, words or f"the post ended {state}"

    def tick(self) -> None:
        """Look at every live post once: ask a waiting one again, follow a running one."""
        with self._lock:
            live = [(key, p) for key, p in self._posts.items() if p.live]
        for (day, scan), post in live:
            if post.state == WAITING:
                if time.monotonic() - post.asked_at > WAIT_S:
                    post.state = FAILED
                    post.detail = "the scan did not finish within two hours"
                else:
                    self._ask(day, scan, post)
            else:
                self._follow(day, scan, post)

    def _ensure_thread(self) -> None:
        if self._tick_s <= 0:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self._wake.set()
                return
            self._thread = threading.Thread(
                target=self._run, name="logbook-type-posts", daemon=True
            )
            self._thread.start()

    def _run(self) -> None:
        """Tick while any post is live, then end (the next request starts it again)."""
        while True:
            self._wake.wait(self._tick_s)
            self._wake.clear()
            try:
                self.tick()
            except Exception:
                logger.exception("type posts: a tick failed")
            with self._lock:
                if not any(p.live for p in self._posts.values()):
                    self._thread = None
                    return

    def posts_for(self, day: str) -> dict[int, Post]:
        """The day's posts, by scan number (copies: the page reads them, never changes them)."""
        with self._lock:
            return {
                scan: Post(**vars(p))
                for (d, scan), p in self._posts.items()
                if d == day
            }

    def mark(self, day: str) -> str:
        """What the day page shows of its posts, for the day's stamp."""
        posts = self.posts_for(day)
        return ";".join(
            f"{n}:{p.stem}:{p.state}:{p.detail}" for n, p in sorted(posts.items())
        )
