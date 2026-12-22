"""Shared wire-value coercion for the GEECS transport layers."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any


def coerce_scalar(s: str) -> Any:
    """Best-effort numeric conversion; non-numeric text passes through as-is.

    Lossy for text that merely *looks* numeric (``'007'`` → ``7``) — string-typed
    variables must bypass this (the subscriber's ``text_variables`` parameter).
    Non-finite numerics (``inf``/``nan``) pass through as the raw string.
    """
    try:
        f = float(s)
    except ValueError:
        return s
    if not math.isfinite(f):
        return s
    return int(f) if f == int(f) and "." not in s else f


def format_float(value: float) -> str:
    """Render a float for the wire: at most 15 significant digits, shortest form.

    The outbound pair of :func:`coerce_scalar`. The value is rounded to 15
    significant digits, then written in Python's shortest round-trip form
    (``repr``), so the digits sent are the digits a person typed:
    ``40854.24625`` transmits as ``40854.24625``, never a fixed-precision
    expansion such as ``40854.246249999997`` that LabVIEW's parser rejects as
    "not a number" (issue #819). The rounding removes arithmetic noise: a
    sweep's spaced position or a relative move's sum such as
    ``0.0020452699999999996`` goes out as ``0.00204527``. A device whose
    driver checks that its setting equals the command (the SRS delay
    generators do) refuses the noisy digits. Rounding removes noise only: a
    value genuinely finer than a device's resolution (``0.002014285714285714``,
    eight points over an uneven range) still goes out at 15 significant
    digits, and such a driver still refuses it; that is the device's
    resolution, which this formatter does not know. Fifteen digits is the
    most every double carries faithfully, so a number of up to 15
    significant digits goes out intact, and one of more is rounded (an
    integral float such as ``2**53`` included, to ``9007199254740990.0``).
    ``1e-05`` (a DB minimum) and ``0.001`` (a DB tolerance) are never zeroed,
    as a fixed-decimals format would zero them.

    Exponent notation, which LabVIEW may not parse, is expanded to a plain
    decimal (``1e-07`` → ``0.0000001``, ``1e+16`` → ``10000000000000000.0``).
    Every finite value carries a decimal point, as the previous ``%.12f``
    format did. Non-finite values (``inf``/``nan``) pass through as their
    ``repr``, unchanged from before.
    """
    text = repr(float(f"{float(value):.15g}"))
    if "e" not in text:  # also inf/nan: repr carries no exponent marker
        return text
    # repr chose exponent form (|value| < 1e-4 or >= 1e16): expand the same
    # shortest digits — Decimal(text) is exact — into plain positional form.
    expanded = format(Decimal(text), "f")
    return expanded if "." in expanded else expanded + ".0"
