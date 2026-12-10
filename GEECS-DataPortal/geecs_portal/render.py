"""The Plot and Images pages' pictures, drawn headless for a scan type's plots.

The pictures are the pages' own: a headless Chromium opens the portal's
page for a shared settings set on one scan and asks it for the picture its
Send button posts (``window.GeecsRender.picture()`` in the plotter's
``plot_tools.js``: the XY plot or the 2-D map through Plotly's export, the
Images grid through ``strip_export.js``), with the set as Send freezes it.
Nothing is drawn a second time in Python, so a posted plot is the one an
operator would have sent by hand.

A render never writes: opening a set writes nothing, and every request the
page makes that is not a ``GET`` is refused in the browser before it
leaves (a save is a ``POST``), whatever the page's script does.

Playwright is the ``render`` extra; without it (or without its browser,
``playwright install chromium``) :func:`make_renderer` answers ``None`` and
the scan type's plot sets are listed as not posted, with the reason.
"""

from __future__ import annotations

import base64
import importlib.util
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib.parse import urlencode

logger = logging.getLogger(__name__)

#: How long one page may take to draw (a cold Images strip reads every tile).
TIMEOUT_SECONDS = 120.0

#: The page's window: wide enough for a grid of tiles at a readable size.
VIEWPORT = {"width": 1600, "height": 1000}

_PNG_DATA_URL = "data:image/png;base64,"


class RenderFailed(RuntimeError):
    """The page did not draw: its own error text, or the renderer's."""


@dataclass(frozen=True)
class Rendered:
    """One page's picture and what it was drawn from."""

    png: bytes
    #: What the page calls the picture (the plot's caption, the grid's title).
    caption: str
    #: The set's name on the page (``shared/<stem>``).
    set_name: str
    #: The set as Send freezes it: the settings document, whole.
    settings: dict
    #: The page the picture was drawn on.
    source_url: str
    #: The plot's fit tables, as Send writes them (none for a grid).
    fits: list[dict] = field(default_factory=list)


#: Draws ``url`` and answers its picture. The seam tests replace.
Renderer = Callable[[str], Rendered]


def page_url(base_url: str, *, page: str, set_stem: str, day: str, scan: int) -> str:
    """The plotter page that draws shared set *set_stem* on one scan."""
    path = "/plot/images" if page == "images" else "/plot/"
    query = urlencode({"day": day, "scan": scan, "set": f"shared/{set_stem}"})
    return f"{base_url.rstrip('/')}{path}?{query}"


def available() -> bool:
    """Whether the ``render`` extra (Playwright) is installed."""
    return importlib.util.find_spec("playwright") is not None


def make_renderer(
    *, channel: Optional[str] = None, timeout: float = TIMEOUT_SECONDS
) -> Optional[Renderer]:
    """A renderer over Playwright's Chromium, or ``None`` without the extra.

    *channel* picks an installed browser instead of Playwright's own
    (``"chrome"``), for a host where ``playwright install`` cannot run.
    """
    if not available():
        return None

    def render(url: str) -> Rendered:
        return render_page(url, channel=channel, timeout=timeout)

    return render


def _get_only(route) -> None:  # route: playwright's Route
    """Let a GET through; refuse anything else (a save) before it leaves."""
    if route.request.method in ("GET", "HEAD"):
        route.continue_()
    else:
        logger.warning(
            "render: refused the page's %s %s", route.request.method, route.request.url
        )
        route.abort()


def render_page(
    url: str, *, channel: Optional[str] = None, timeout: float = TIMEOUT_SECONDS
) -> Rendered:
    """Open *url* headless and answer the picture its Send would post.

    A browser per call: a scan type draws a few sets, seconds apart, and a
    browser left running in this long-lived process would hold its memory
    between posts.

    Raises
    ------
    RenderFailed
        The page showed an error, gave no picture, or took longer than
        *timeout* seconds; the browser could not start.
    """
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    ms = timeout * 1000
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, channel=channel)
            try:
                context = browser.new_context(
                    viewport=VIEWPORT, color_scheme="light", device_scale_factor=1
                )
                page = context.new_page()
                page.set_default_timeout(ms)
                page.route("**/*", _get_only)
                response = page.goto(url, wait_until="load")
                if response is None or not response.ok:
                    status = response.status if response is not None else "no answer"
                    raise RenderFailed(f"the page answered {status}")
                page.wait_for_function("() => Boolean(window.GeecsRender)")
                shown = page.evaluate(
                    "(ms) => Promise.race([window.GeecsRender.picture(),"
                    " new Promise((_, no) => setTimeout(() => no(new Error("
                    "'the page did not draw within ' + ms / 1000 + ' s')), ms))])",
                    ms,
                )
            finally:
                browser.close()
    except PlaywrightError as exc:
        raise RenderFailed(_reason(exc)) from exc
    return _rendered(shown)


def _reason(exc: Exception) -> str:
    """The page's own words from a Playwright error, without its call log."""
    text = str(exc).split("\n", 1)[0]
    return text.removeprefix("Error: ").removeprefix("page.evaluate: Error: ")


def _rendered(shown: object) -> Rendered:
    if not isinstance(shown, dict) or not str(shown.get("image", "")).startswith(
        _PNG_DATA_URL
    ):
        raise RenderFailed("the page gave no PNG")
    settings = shown.get("settings")
    if not isinstance(settings, dict):
        raise RenderFailed("the page gave no settings set")
    fits = shown.get("fits")
    return Rendered(
        png=base64.b64decode(str(shown["image"])[len(_PNG_DATA_URL) :]),
        caption=str(shown.get("caption") or "plot"),
        set_name=str(shown.get("set") or ""),
        settings=settings,
        source_url=str(shown.get("source_url") or ""),
        fits=[f for f in fits if isinstance(f, dict)] if isinstance(fits, list) else [],
    )
