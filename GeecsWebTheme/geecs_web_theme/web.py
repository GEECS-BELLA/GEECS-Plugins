"""The FastAPI glue every GEECS web surface needs, written once.

Three surfaces (the Data Portal, the logbook, the scanner) each carried a
copy of the same three things: the ``X-Forwarded-Prefix`` middleware that
lets a page live behind a reverse proxy, the ``/theme`` mount that serves
this package's stylesheets, and a template environment that puts ``root``
in every context. The copies were verbatim by intent and drifted anyway
(the portal computed ``root`` in Python, the logbook in Jinja, the scanner
in a context processor). This module is the one copy.

It needs FastAPI and Jinja2, so it lives behind the ``web`` extra::

    geecs-web-theme = { path = "../GeecsWebTheme", extras = ["web"] }

Importing :mod:`geecs_web_theme` itself still needs nothing — the theme is a
static directory first, and this module is opt-in glue for hosts that are
FastAPI apps.

Usage::

    from geecs_web_theme.web import ForwardedPrefixMiddleware, make_templates, mount_theme

    app = FastAPI(root_path=static_prefix)
    app.add_middleware(ForwardedPrefixMiddleware)
    mount_theme(app)                                   # /theme/…
    templates = make_templates(TEMPLATES_DIR)          # {{ root }} in every context

and in a template, ``{{ root }}/theme/theme-boot.js`` — every link, form,
fetch base and asset URL goes through ``root`` so a mount prefix carries.
"""

from __future__ import annotations

import os
import re
from html import escape
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Union
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from starlette.requests import Request
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from geecs_web_theme import static_dir

__all__ = [
    "FORWARDED_PREFIX_HEADER",
    "ForwardedPrefixMiddleware",
    "RevalidatingStaticFiles",
    "SURFACES_ENV",
    "Surface",
    "clean_prefix",
    "make_templates",
    "mount_theme",
    "root_of",
    "surface_menu",
    "surfaces_from_env",
]

#: Requests carrying a proxy mount prefix — the Grafana/JupyterHub
#: convention every reverse proxy speaks.
FORWARDED_PREFIX_HEADER = b"x-forwarded-prefix"

#: A valid mount prefix: non-empty ``/segment`` parts of RFC-3986-ish path
#: characters — no ``//``, no query/fragment/quote characters, no
#: whitespace or backslashes.
_PREFIX_RE = re.compile(r"(?:/[A-Za-z0-9._~%@+-]+)+")


def clean_prefix(raw: str) -> str:
    """Normalize a mount prefix: ``/portal/`` → ``/portal``; anything bad → ``""``.

    Accepts only what :data:`_PREFIX_RE` matches — anything else is
    treated as no prefix rather than propagated into every link on the
    page. A bare ``/`` means "mounted at root", i.e. no prefix.

    Parameters
    ----------
    raw : str
        The header value as the proxy sent it.

    Returns
    -------
    str
        The prefix without a trailing slash, or ``""``.
    """
    prefix = raw.strip().rstrip("/")
    if not prefix or _PREFIX_RE.fullmatch(prefix) is None:
        return ""
    return prefix


class ForwardedPrefixMiddleware:
    """Adopt the proxy's ``X-Forwarded-Prefix`` as the ASGI ``root_path``.

    Behind ``proxy /portal → portal:8200`` the app itself never sees the
    mount point; the proxy names it in this header. Setting
    ``scope["root_path"]`` makes every link, form, redirect and JS fetch
    (all built through the one ``root`` context value) carry the prefix,
    so the surface works at root and under any mount point. A client
    faking the header only rewrites its own page's links. The header
    overrides ``FastAPI(root_path=…)``, but not ``uvicorn.run(root_path=…)``
    (below): there the two prefixes stack, so never set both.

    **Two proxy shapes, one setting each — not interchangeable.** A
    *prefix-stripping* proxy (nginx ``proxy_pass …/``, Caddy
    ``handle_path``) forwards the bare path and must send this header. A
    *prefix-preserving* proxy (forwards ``/portal/run/…`` as is, sends no
    header) is what ``FastAPI(root_path=…)`` / ``--root-path`` is for:
    the app then expects the prefixed upstream path — Starlette's plain
    routes still answer unprefixed, but a ``Mount`` (``/static``,
    ``/theme``) resolves files against its own prefixed ``root_path`` and
    answers the prefixed path **only**. So ``--root-path`` is not a
    fallback for a stripping proxy that omits the header: that pairing
    serves the HTML and loses every stylesheet and script (a styleless
    page, not a 404). Verified on the logbook and the portal, 2026-09-13.

    That holds for ``FastAPI(root_path=…)`` (the logbook's and the
    scanner's ``--root-path``). ``uvicorn.run(root_path=…)`` (the
    portal's, the Control Room's and the configurator's, and Canopy's
    ``--root-path``) is the opposite shape: uvicorn prepends the root path
    to every request itself, so the app answers ``/run/…`` and
    ``/theme/…`` and 404s ``/portal/…``. It suits a stripping proxy that
    sends no header, and only that: with the header too, this middleware
    prepends the prefix a second time (``/portal/portal/…``, a 404).
    Verified on the portal with uvicorn 0.52.4, 2026-11-16 and
    2026-11-20.

    The path is re-prefixed too (the ASGI-canonical shape: ``path``
    includes ``root_path``). Starlette's router strips ``root_path`` from
    the FRONT of ``path`` wherever it happens to match, so the
    proxy-stripped path alone would double-strip under a mount named like
    a route head (``/run``, ``/api``, …), 404ing that whole route family —
    and its trailing-slash redirects build the Location from ``path``,
    which would drop the prefix. Re-prefixing makes the strip exact and
    the redirects complete.
    """

    def __init__(self, app: Callable[..., Any]) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
    ) -> None:
        """Rewrite ``root_path`` and ``path`` from the header, then pass through."""
        if scope["type"] == "http":
            for name, value in scope.get("headers", []):
                if name == FORWARDED_PREFIX_HEADER:
                    prefix = clean_prefix(value.decode("latin-1"))
                    if prefix:
                        scope["root_path"] = prefix
                        scope["path"] = prefix + scope["path"]
                    break
        await self.app(scope, receive, send)


def root_of(request: Request) -> str:
    """Return the request's URL prefix (``""`` at root) — prepend it to every path."""
    return request.scope.get("root_path", "").rstrip("/")


class RevalidatingStaticFiles(StaticFiles):
    """``StaticFiles`` whose answers say ``Cache-Control: no-cache``.

    Without a freshness header a browser guesses one from ``Last-Modified``
    and keeps serving its old copy without asking — so after a deploy a page
    ran the new script against the old stylesheet (the logbook's lookup
    panel, unstyled, until a hard reload). ``no-cache`` means *revalidate
    every time*, not *never store*: the ETag starlette already sends makes
    an unchanged file a 304 with no body. Every surface's ``/static`` and
    the ``/theme`` mount use this.
    """

    # Any: passed through untouched to starlette's own file_response.
    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        """Starlette's file response, with the revalidate header."""
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def mount_theme(app: FastAPI, path: str = "/theme", *, name: str = "theme") -> None:
    """Serve this package's static directory from *app* at *path*.

    Every surface mounts the theme itself, so its pages reach
    ``{{ root }}/theme/…`` on their own origin — no cross-origin fetch, and
    the kit's reference page appears at ``<path>/kit.html`` for free.

    Parameters
    ----------
    app : FastAPI
        The host application.
    path : str, default "/theme"
        Where to mount. Templates assume ``/theme``; change both or neither.
    name : str, default "theme"
        The mount's route name, for ``url_for``.
    """
    app.mount(path, RevalidatingStaticFiles(directory=str(static_dir())), name=name)


def make_templates(
    directory: Union[Path, str],
    *,
    globals: Optional[Mapping[str, Any]] = None,
    filters: Optional[Mapping[str, Callable[..., Any]]] = None,
    context_processors: Iterable[Callable[[Request], dict[str, Any]]] = (),
) -> Jinja2Templates:
    """Build a template environment with ``root`` in every context.

    ``root`` is :func:`root_of` for the rendering request, so a template
    writes ``{{ root }}/theme/kit.css`` and ``{{ root }}/api/…`` and the
    page works at root and under any proxy mount. ``surface_menu`` is a
    global too (:func:`surface_menu`), so every top bar writes
    ``{{ surface_menu() }}`` after its brand. Pass a surface's own
    globals, filters and further context processors through; they are
    installed on the environment in that order.

    Parameters
    ----------
    directory : Path or str
        The template directory.
    globals : mapping, optional
        Names installed as Jinja globals (a vocabulary such as ``STATES``).
    filters : mapping, optional
        Jinja filters to install.
    context_processors : iterable of callables, optional
        Further ``request -> dict`` processors, run after the ``root`` one.

    Returns
    -------
    Jinja2Templates
        Ready for ``templates.TemplateResponse(request, name, context)``.
    """
    templates = Jinja2Templates(
        directory=str(directory),
        context_processors=[
            lambda request: {"root": root_of(request)},
            *context_processors,
        ],
    )
    templates.env.globals["surface_menu"] = surface_menu
    if globals:
        templates.env.globals.update(globals)
    if filters:
        templates.env.filters.update(filters)
    return templates


#: The environment variable listing the web pages the top bar's switcher
#: offers: ``Label=URL`` entries separated by ``;``, in menu order. It is
#: a facility value, so it lives in ``site.env`` (every service unit loads
#: it) or an experiment instance's own env file.
SURFACES_ENV = "GEECS_SURFACES"


class Surface(NamedTuple):
    """One entry of the switcher: the label shown and the address opened."""

    label: str
    url: str


def surfaces_from_env(environ: Optional[Mapping[str, str]] = None) -> list[Surface]:
    """Read the switcher's entries from :data:`SURFACES_ENV`.

    An entry is ``Label=URL``; entries are separated by ``;``, blank ones
    skipped. An entry with no label, or whose URL is not an absolute
    ``http``/``https`` address, is dropped rather than drawn: the menu
    never offers a link that cannot be opened, and never a ``javascript:``
    one.

    Parameters
    ----------
    environ : mapping, optional
        Where to read the variable; the process environment by default.

    Returns
    -------
    list of Surface
        The entries in the order written; empty when the variable is unset.
    """
    raw = (os.environ if environ is None else environ).get(SURFACES_ENV, "")
    surfaces = []
    for entry in raw.split(";"):
        label, sep, url = entry.partition("=")
        label, url = label.strip(), url.strip()
        if not sep or not label:
            continue
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            continue
        surfaces.append(Surface(label, url))
    return surfaces


def surface_menu(environ: Optional[Mapping[str, str]] = None) -> Markup:
    """Render the top bar's switcher: a small button opening the page list.

    Every entry opens in a **new tab or window** (``target="_blank"``), never
    in place: an operator keeps the page they are on and works in several at
    once. The list is the platform's ``[popover]``, so it opens, and Esc or
    a click outside closes it, with ``kit.js`` absent; ``kit.js`` places it
    under its button and marks the entry for the page already open. With
    no entries (the variable unset, as on a laptop running one surface)
    it renders nothing.

    Parameters
    ----------
    environ : mapping, optional
        Where to read :data:`SURFACES_ENV`; the process environment by default.

    Returns
    -------
    Markup
        The button and its popover, or an empty string.
    """
    surfaces = surfaces_from_env(environ)
    if not surfaces:
        return Markup("")
    links = "".join(
        f'<a href="{escape(s.url)}" target="_blank" rel="noopener">{escape(s.label)}</a>'
        for s in surfaces
    )
    return Markup(
        '<button type="button" class="surfaces" popovertarget="geecs-surfaces"'
        ' aria-label="Other GEECS pages" title="Open another GEECS page in a new window">'
        '<span aria-hidden="true">\u25be</span></button>'
        '<nav popover id="geecs-surfaces" class="surfaces-pop picklist"'
        f' aria-label="GEECS pages">{links}</nav>'
    )
