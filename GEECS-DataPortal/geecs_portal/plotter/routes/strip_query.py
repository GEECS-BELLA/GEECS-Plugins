"""A strip's identity: which shots its tiles, its levels and its traces describe.

:class:`StripQuery` is the one declaration of the parameters the image
routes share: :func:`strip_query` parses it from a request, and its
``tile_url`` and ``levels_url`` write it back. A new strip option is one
field here. What only draws a tile (its colour map, ROI, axes, black and
white) is not identity and stays on the routes that take it.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields, replace
from datetime import date
from inspect import Parameter, Signature
from typing import Annotated, Any, Literal, Mapping, Optional, Sequence, get_type_hints
from urllib.parse import urlencode

from fastapi import Depends, Query

from geecs_portal.plotter.images import XWindow

Strip = Literal["bins", "shots", "pick"]

#: The order the levels' URL names its parameters in (any other: after these).
_LEVELS_ORDER = (
    *("day", "scan", "device", "strip", "roi", "rows", "hits", "centre", "filters"),
    *("bg", "channel", "scans", "mtol", "bx", "bins"),
)


@dataclass(frozen=True)
class StripQuery:
    """The parameters that define a strip, named as in its URLs, unchecked.

    Each field is a query parameter: its annotation carries the bounds and
    the description, its default is what a URL without it means.
    """

    day: date
    scan: int
    device: str
    strip: Strip = "bins"
    #: The shot filters. A bin's index is its place among the bins they leave.
    filters: Annotated[str, Query(description="the shot filters (JSON)")] = ""
    bins: Annotated[
        str,
        Query(
            description="manual bins (BinningConfig JSON): their column, width, count or quantiles"
        ),
    ] = ""
    bg: Annotated[str, Query(description="a background scan, YYYY-MM-DD:N")] = ""
    #: Empty for a camera's strip, whose URLs name no channel.
    channel: Annotated[
        tuple[int, ...],
        Query(description="a scope's channels, repeated: overlaid"),
    ] = (0,)
    scans: Annotated[
        str, Query(description="more scans: YYYY-MM-DD:N, comma-separated")
    ] = ""
    mtol: Annotated[
        Optional[float],
        Query(ge=0, description="pool two scans' bins this close in X"),
    ] = None
    bx: Annotated[
        Optional[str],
        Query(description="the column pooled bins are placed by; empty: none"),
    ] = None
    xmin: Annotated[
        Optional[float], Query(description="a trace row's x window: from")
    ] = None
    xmax: Annotated[Optional[float], Query(description="… to")] = None
    hits: Annotated[str, Query(description="the X-ray-hit filter")] = "none"
    centre: Annotated[
        Optional[float], Query(description="centre on the beam: the threshold")
    ] = None

    @property
    def window(self) -> Optional[XWindow]:
        """A trace row's x window; ``None`` without either bound."""
        window = (self.xmin, self.xmax)
        return None if window == (None, None) else window

    def query(self) -> dict[str, object]:
        """The parameters that say something, in field order.

        A field at its default is left out (the strip and the channels are
        always named), as is one that means nothing here: manual bins
        without a tile per bin, the pooling of one scan.
        """
        moot = set() if self.strip == "bins" else {"bins"}
        if not self.scans:
            moot |= {"mtol", "bx"}
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return {
            f.name: values[f.name]
            for f in fields(self)
            if f.name not in moot
            and (f.name in ("strip", "channel") or values[f.name] != f.default)
        }

    def tile_url(self, index: int) -> str:
        """A tile's PNG URL, relative to the app root; the page adds the display.

        A bin's one shot (``pick``) is a shot tile: its index is its row,
        which no shot filter moves.
        """
        tile = (
            self if self.strip == "bins" else replace(self, strip="shots", filters="")
        )
        first = ("day", "scan", "device", "strip", "index")
        return _url("tile.png", {**tile.query(), "index": index}, first)

    def levels_url(self, **own: object) -> str:
        """The shared scale's URL, relative to the app root, with the route's *own* parameters."""
        return _url("levels", {**self.query(), **own}, _LEVELS_ORDER)


def _url(route: str, query: Mapping[str, object], first: Sequence[str]) -> str:
    """An image route's URL: the *first* parameters in that order, then the rest."""
    ordered = {name: query[name] for name in first if name in query} | dict(query)
    return f"api/images/{route}?{urlencode(ordered, doseq=True)}"


def strip_query(  # Any: FastAPI's Depends marker, a route parameter's default
    without: Sequence[str] = (), **described: str
) -> Any:
    """The dependency that parses a route's :class:`StripQuery`.

    Parameters
    ----------
    without : sequence of str
        The fields the route does not take; they keep their defaults (the
        device, which has none, is empty). A name that is no field is refused.
    **described : str
        A field's description where this route means it more narrowly.
    """
    unknown = set(without) - {f.name for f in fields(StripQuery)}
    if unknown:
        raise ValueError(f"not a strip field: {', '.join(sorted(unknown))}")
    hints = get_type_hints(StripQuery, include_extras=True)
    for name, text in described.items():
        hints[name] = Annotated[hints[name], Query(description=text)]
    signature = Signature(
        [
            Parameter(
                f.name,
                Parameter.KEYWORD_ONLY,
                default=Parameter.empty if f.default is MISSING else f.default,
                annotation=hints[f.name],
            )
            for f in fields(StripQuery)
            if f.name not in without
        ]
    )

    async def parsed(**values: object) -> StripQuery:
        return StripQuery(**{"device": "", **values})

    parsed.__signature__ = signature  # type: ignore[attr-defined]
    return Depends(parsed)
