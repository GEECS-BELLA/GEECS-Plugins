"""Scan types: the form's choices, and the post of a typed scan's plots when it ends.

A preset may name a scan type (GEECS-Schemas' ``Preset.scan_type``, the stem
of a ``scan_types/`` file); the form's choice is written into the preset it
posts, ``expand_preset`` copies it into ``md["geecs"]["scan_type"]`` and the
worker writes it into the scan's ScanInfo (``[Scan Type]``).

Both halves go through the **logbook** (``--logbook-url``, a site value: the
logbook as this process reaches it), never the portal:

- the choices are the logbook's ``GET /api/scan-types`` (the types its
  portal offers), read again a minute after the last read, the last good
  list kept while it does not answer;
- when a run whose start document carries a type ends **successfully**, the
  scanner asks the logbook to post the scan's type
  (``POST /api/day/{day}/scans/{n}/type-plots``, the scan card's own
  "post" verb). The logbook works out the type (a person's note, else the
  stamp), waits while the scan's files settle, follows the portal's job and
  shows it on the card. An aborted or failed run posts nothing; its card
  offers "post".

The asking happens on one daemon thread fed by the stream cache (a run's
end arrives on the document stream's thread, which must not wait on HTTP);
an answer that is not an acceptance is retried a few times, then logged.
The logbook must serve this scanner's experiment (its ``/health`` says
which): an experiment instance's scanner reads the site's shared flags, and
a scan number on another experiment's logbook is another scan. A logbook of
another experiment offers no types and is posted nothing.

It sees every run the stream carries, whoever queued it, and only those:
a scanner restarted mid-run never saw the start and posts nothing (the
card's "post" covers it). Nothing of the logbook is imported: a peer
service, the standard library's HTTP client.
"""

from __future__ import annotations

import http.client
import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from geecs_scanner.service.models import ScanTypeOut, ScanTypesOut

logger = logging.getLogger(__name__)

#: ``(method, url, json body or None) -> (status, decoded body)``; status 0: no answer.
Call = Callable[[str, str, Optional[dict]], tuple[int, Any]]

#: How old the type list may get before a form asks again (seconds).
TYPES_TTL_S = 60.0
#: One request's bound (seconds): above the logbook's own wait on the portal
#: (30 s, its ``type_posts``), so a slow portal is not taken for no answer.
TIMEOUT_S = 45.0
#: How many times a run's post is asked for, and the wait between tries (seconds).
POST_TRIES = 3
RETRY_S = 10.0


def urllib_call(timeout: float = TIMEOUT_S) -> Call:
    """One JSON exchange over the standard library: never raises."""

    def call(method: str, url: str, body: Optional[dict]) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Accept", "application/json")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, _decoded(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, _decoded(exc.read())
        except (OSError, ValueError, http.client.HTTPException) as exc:
            return 0, {"detail": f"the logbook did not answer: {exc}"}

    return call


def _decoded(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8")) if raw else None
    except ValueError:
        return raw[:200].decode("utf-8", "replace")


def _detail(body: Any, fallback: str) -> str:
    if isinstance(body, dict) and isinstance(body.get("detail"), str):
        return body["detail"]
    return fallback


@dataclass(frozen=True)
class RunPost:
    """One ended run whose type is to be posted: the scan by day and number, and who asks."""

    day: str
    scan: int
    author: str


def run_post(
    start: Mapping[str, Any], stop: Mapping[str, Any], fallback_author: str
) -> Optional[RunPost]:
    """The post a run's end asks for, or ``None``: no type, not a success, or no scan tag.

    The author is the run's operator (``md["geecs"]["operator"]``, whoever
    queued it), else *fallback_author* (this scanner's identity).
    """
    geecs = start.get("geecs")
    if not isinstance(geecs, Mapping) or not geecs.get("scan_type"):
        return None
    if stop.get("exit_status") != "success":
        return None
    tag = start.get("scan_tag")
    if not isinstance(tag, Mapping):
        return None
    try:
        day = f"{int(tag['year']):04d}-{int(tag['month']):02d}-{int(tag['day']):02d}"
        number = int(tag["number"])
    except (KeyError, TypeError, ValueError):
        return None
    author = str(geecs.get("operator") or "").strip() or fallback_author
    return RunPost(day=day, scan=number, author=author)


class LogbookScanTypes:
    """The logbook's scan types for the form, and the posts of typed runs that ended.

    Parameters
    ----------
    base_url : str
        The logbook as this process reaches it (``http://127.0.0.1:8400``).
    experiment : str
        This scanner's experiment; the logbook must serve the same one.
    identity : str
        Who asks when a run names no operator.
    call : Call, optional
        The HTTP exchange (tests pass a fake).
    retry_s : float
        The wait between tries of one post.
    """

    def __init__(
        self,
        base_url: str,
        *,
        experiment: str,
        identity: str,
        call: Optional[Call] = None,
        retry_s: float = RETRY_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(
                f"--logbook-url must be absolute (http://host:port), not {base_url!r}"
            )
        self._base = base_url.rstrip("/")
        self._experiment = experiment
        self._matched = False
        self._identity = identity
        self._call = call or urllib_call()
        self._retry_s = retry_s
        self._clock = clock
        self._lock = threading.Lock()
        self._types: Optional[ScanTypesOut] = None
        self._read_at = float("-inf")
        self._queue: queue.Queue[RunPost] = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ match

    def _mismatch(self) -> Optional[str]:
        """Why this logbook is not this experiment's, or None (a match is remembered; a miss is asked again)."""
        if self._matched:
            return None
        status, body = self._call("GET", f"{self._base}/health", None)
        if status != 200 or not isinstance(body, dict):
            return _detail(body, f"the logbook's /health answered {status}")
        served = str(body.get("experiment") or "")
        if served != self._experiment:
            return (
                f"the logbook at {self._base} serves experiment {served!r}, "
                f"not {self._experiment!r}: set this scanner's --logbook-url "
                "to its own experiment's logbook"
            )
        self._matched = True
        return None

    # ------------------------------------------------------------------ types

    def types(self) -> ScanTypesOut:
        """The types the logbook offers (cached for :data:`TYPES_TTL_S`; never raises)."""
        with self._lock:
            if self._types is not None and self._clock() - self._read_at < TYPES_TTL_S:
                return self._types.model_copy(deep=True)
        wrong = self._mismatch()
        if wrong is not None:
            with self._lock:
                self._read_at = self._clock()
                self._types = ScanTypesOut(enabled=True, state="failed", detail=wrong)
                return self._types.model_copy(deep=True)
        status, body = self._call("GET", f"{self._base}/api/scan-types", None)
        with self._lock:
            self._read_at = self._clock()
            if status == 200 and isinstance(body, dict):
                self._types = ScanTypesOut(
                    enabled=True,
                    state="ok",
                    types=[
                        ScanTypeOut(
                            id=str(t["id"]), title=str(t.get("title") or t["id"])
                        )
                        for t in body.get("types", [])
                        if isinstance(t, dict) and t.get("id")
                    ],
                )
            elif status == 404:
                self._types = ScanTypesOut(
                    enabled=True,
                    state="unknown",
                    detail="the logbook posts no scan types (no --portal-url there)",
                )
            else:
                kept = self._types.types if self._types else []
                self._types = ScanTypesOut(
                    enabled=True,
                    state="failed",
                    types=kept,
                    detail=_detail(body, f"the logbook answered {status}"),
                )
            return self._types.model_copy(deep=True)

    # ------------------------------------------------------------------ posts

    def on_run_end(self, start: Mapping[str, Any], stop: Mapping[str, Any]) -> None:
        """A run ended: queue its type's post when it names one and succeeded (never blocks)."""
        post = run_post(start, stop, self._identity)
        if post is None:
            return
        self._queue.put(post)
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, name="geecs-scanner-type-posts", daemon=True
                )
                self._thread.start()

    def _run(self) -> None:
        while True:
            post = self._queue.get()
            try:
                self.post(post)
            except Exception:
                logger.exception(
                    "scan type post of %s scan %d failed", post.day, post.scan
                )

    def post(self, post: RunPost) -> bool:
        """Ask the logbook to post one scan's type, retrying an answer that is not an acceptance."""
        url = f"{self._base}/api/day/{post.day}/scans/{post.scan}/type-plots"
        status, body = 0, None
        for attempt in range(POST_TRIES):
            if attempt:
                time.sleep(self._retry_s)
            wrong = self._mismatch()
            if wrong is not None:
                status, body = 0, {"detail": wrong}
                continue
            status, body = self._call("POST", url, {"author": post.author})
            if status in (200, 202):
                logger.info("scan type posted for %s scan %d", post.day, post.scan)
                return True
            if status in (400, 422):
                break  # a refusal another try will not change
        logger.warning(
            "scan type of %s scan %d %s: %s",
            post.day,
            post.scan,
            "may not have been posted (no answer)" if status == 0 else "not posted",
            _detail(body, f"the logbook answered {status}"),
        )
        return False


class NoScanTypes:
    """No logbook configured: no choices, and nothing posted."""

    def types(self) -> ScanTypesOut:
        """Disabled: the form hides the choice."""
        return ScanTypesOut(
            enabled=False,
            detail="no logbook is configured for this scanner (--logbook-url)",
        )

    def on_run_end(self, start: Mapping[str, Any], stop: Mapping[str, Any]) -> None:
        """Nothing to post to."""
