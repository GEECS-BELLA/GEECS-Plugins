"""The GEECS variable type, resolved from the DB the one way every consumer agrees on.

The canonical type of a GEECS variable is ``devicetype_variable.choice_id``
→ the ``choice`` table: ids 1–4 are the base types (``numeric``, ``string``,
``1darray``, ``image``; ``path`` also appears as a descriptor) and every row
from 5 up is an enum option list (``on,off``).  The ``variabletype`` column
on the same table is a secondary annotation, blank on roughly half the rows.
:func:`effective_vartype` folds the two into one answer, descriptor first.
Known DB defect for the type sweep (Sam, 2026-09-09): 18 Undulator rows
carry ``variabletype='numeric'`` with a filter-wheel style option list
(``1,2,3,4,5,6``) that names configurations, not numbers.  They *should* be
``choice`` — fix them in the DB (``variabletype``), not here: this rule is
what the gateway serves today, and every consumer's declared type must keep
matching the served PV (changing the rule alone would break the existing
scan path's ``float`` declarations for those variables).

This is the rule the CA gateway types its PVs with (``GeecsCAGateway``), the
PVA gateway picks image variables with, and GeecsBluesky declares its ophyd
signal types with — so a variable's declared client type always matches
the served PV.  It lived in ``geecs_ca_gateway.config`` until 2026-09-09
and moved here (GEECS-Core 0.5.0) so that no package has to import a
gateway's config module to know a variable's type.
"""

from __future__ import annotations

# Raw GEECS acquisition stamps use the LabVIEW (1904) epoch.


import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, cast

LABVIEW_EPOCH_OFFSET = 2_082_844_800

logger = logging.getLogger(__name__)

#: The served-PV shape of a scalar variable, as the CA gateway names them.
DType = Literal["float", "int", "string", "path", "enum"]

#: GEECS effective type → served scalar dtype.  Types absent here (``image``,
#: ``1darray``) are not scalar CA data.  ``path`` is distinct from ``string``:
#: EPICS DBR_STRING caps at 40 characters, so path variables (file/save paths
#: routinely exceed that) are served as char-array PVs — the standard EPICS
#: long-string convention (areaDetector ``FilePath`` does the same).  A plain
#: ``string`` stays a native 40-char string PV.
VARTYPE_TO_DTYPE: dict[str, DType] = {
    "numeric": "float",
    "string": "string",
    "path": "path",
    "choice": "enum",
}

#: Effective types that are not scalar CA data (served over PVA, if at all).
SKIP_VARTYPES: frozenset[str] = frozenset({"image", "1darray"})

#: ``choices`` values that are bare type descriptors rather than option lists
#: (the ``choice`` table's low IDs double as type descriptors in the GEECS DB).
CHOICE_TYPE_DESCRIPTORS: frozenset[str] = SKIP_VARTYPES | {"numeric", "string", "path"}


def has_set_tolerance(tolerance: object) -> bool:
    """Whether a DB ``tolerance`` is set: a number above zero (``0``/NULL/unparsable: none).

    A settable with one converges: the device answers its set only once the
    value settled within it.  The one rule for both readers of the column:
    GeecsBluesky binds such a float settable as a ``CaMotor`` (confirm on
    the readback), and the CA gateway gives its set the long reply ceiling
    (every other set the short one), so a variable the worker treats as a
    move is never one the gateway treats as an instant set.
    """
    try:
        return tolerance is not None and float(tolerance) > 0  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def effective_vartype(variabletype: str | None, choices: str | None) -> str:
    """Resolve the effective GEECS variable type from DB metadata.

    The ``choice`` table's low IDs double as type descriptors, so when
    ``choices`` is a bare descriptor word (``image``, ``1darray``, ``numeric``,
    ``string``, ``path``) it is the AUTHORITATIVE type — even when
    ``variabletype`` says otherwise (e.g. ``variabletype='choice'`` with
    ``choices='image'`` is an image variable streaming raw bytes, not a
    one-option enum).  Otherwise trust ``variabletype``; if it is blank, a real
    option list is a ``choice``, else fall back to ``numeric``.

    Parameters
    ----------
    variabletype : str or None
        The DB ``variabletype`` column (may be blank/None).
    choices : str or None
        The DB ``choices`` column (an option list, a bare type descriptor,
        or blank/None).

    Returns
    -------
    str
        The effective type, lower-cased: one of the descriptor words above,
        a ``variabletype`` value, or ``"choice"`` / ``"numeric"`` fallbacks.
    """
    vartype = (variabletype or "").strip().lower()
    raw_choices = (choices or "").strip()
    descriptor = raw_choices.lower()
    if descriptor in CHOICE_TYPE_DESCRIPTORS:
        return descriptor
    if vartype:
        return vartype
    if "," in raw_choices:
        return "choice"
    return "numeric"


#: EPICS DBR_ENUM limits: at most 16 states, each label at most 26 chars. A GEECS
#: ``choice`` exceeding either cannot be a CA enum, so the CA gateway serves it as
#: a string PV (the option value still round-trips as text; only the dropdown is lost).
MAX_ENUM_STATES, MAX_ENUM_STRING_LEN = 16, 26


def choice_options(choices: str | None) -> list[str]:
    """A ``choice`` variable's options as the DB lists them, whether or not they fit a CA enum."""
    return [c.strip() for c in (choices or "").split(",") if c.strip()]


def enum_choices(choices: str | None) -> list[str] | None:
    """A ``choice`` variable's options as the CA gateway serves them, or ``None`` when they cannot be a CA enum (served as a string)."""
    options = choice_options(choices)
    too_many = len(options) > MAX_ENUM_STATES
    if not options or too_many or any(len(c) > MAX_ENUM_STRING_LEN for c in options):
        return None
    return options


def is_scalar_vartype(effective: str) -> bool:
    """Whether an effective type is scalar CA data (not an image / array)."""
    return effective not in SKIP_VARTYPES


def image_variables(rows) -> list[str]:
    """Names of the image-typed variables among one device's DB metadata rows.

    The camera test shared by the PVA gateway (which serves them) and the
    worker's namespace (which makes such a device plugin-backed, #806):
    ``effective_vartype(variabletype, choices) == "image"``, sorted.
    """
    return sorted(
        str(row["name"])
        for row in rows
        if effective_vartype(row.get("variabletype"), row.get("choices")) == "image"
    )


def array_variables(rows) -> list[str]:
    """Names of the ``1darray``-typed variables among one device's DB metadata rows.

    The array twin of :func:`image_variables`, shared by the PVA gateway (which
    serves them as 1-D or ``(n, 2)`` NTNDArrays) and the worker's namespace
    (which may capture them): ``effective_vartype(...) == "1darray"``, sorted.
    Which of them a devicetype actually pushes — and which are excluded from
    serving — is :mod:`geecs_core.db.device_streams`' business, not this rule's.
    """
    return sorted(
        str(row["name"])
        for row in rows
        if effective_vartype(row.get("variabletype"), row.get("choices")) == "1darray"
    )


def rows_by_lower(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    """Lower-cased variable name → the first metadata row that spells it.

    The one case-insensitive index over a device's rows.  The GEECS DB spells
    the same variable differently across tables and the device looks names
    up case-insensitively, so every rule that matches declared or subscribed
    names against rows — :func:`scalar_attribute_variables` here, the capture
    declaration in :mod:`geecs_core.db.device_streams` — goes through this
    and answers with the row's spelling, rather than each growing its own
    index.
    """
    out: dict[str, Mapping[str, object]] = {}
    for row in rows:
        out.setdefault(str(row["name"]).lower(), row)
    return out


#: The timestamp ladder the gateways subscribe for every device beside its
#: variables — ``acq_timestamp`` preferred, ``systimestamp`` fallback (the CA
#: gateway's PV_CONTRACT ladder; the PVA gateway's frame stamp).  One
#: constant so the PVA server's subscription and the per-frame scalar
#: filter below cannot drift apart.
TIMESTAMP_LADDER: tuple[str, ...] = ("acq_timestamp", "systimestamp")

#: Effective DB types the PVA file plugin writes as a ``DOUBLE`` per-frame
#: attribute.  Numbers only: an enum's wire value is its text label on both
#: gateways (the CA gateway keeps labels verbatim for ``enum_index``), so a
#: ``choice`` variable would be ``NaN`` in every row; ``string``/``path``/
#: ``image``/``1darray`` are not per-frame scalars.  A camera's enum and
#: text columns therefore ride only in its strict row, never in its stack.
SCALAR_ATTRIBUTE_VARTYPES: frozenset[str] = frozenset({"numeric"})


def scalar_attribute_variables(
    rows: Sequence[Mapping[str, object]],
    subscribed: Sequence[str],
    *,
    normalize: Callable[[str], str] | None = None,
) -> list[str]:
    """The subscribed scalars the PVA file plugin writes per frame for one device.

    The subscribed (``get='yes'``) list in DB order — the list the worker's
    namespace makes a device's event columns from, so its stack attributes
    and its event columns carry the same numeric scalars — restricted to
    :data:`SCALAR_ATTRIBUTE_VARTYPES` and minus :data:`TIMESTAMP_LADDER`
    (already the frame's stamp attributes).  Names match the metadata
    rows **case-insensitively** — the GEECS DB spells the same variable
    differently across tables, and the worker's namespace lower-matches
    the subscribed list too (a strict row has the column either way) —
    and the **metadata row's spelling** is what is returned, subscribed
    and written.  A subscribed name with no metadata row has no type and
    is skipped.  With *normalize* (the PV naming contract's
    ``normalize_component``, which the plugin names its datasets with), a
    second variable normalizing to an earlier one's name is dropped with
    a warning rather than colliding in the file.

    The one home for this rule, beside :func:`image_variables`: the
    gateway builds its roster from it and the worker (phase 2c's s-file
    writer) recovers the row's columns through it.
    """
    by_lower = rows_by_lower(rows)
    ladder = {v.lower() for v in TIMESTAMP_LADDER}
    out: list[str] = []
    seen: set[str] = set()
    for subscribed_name in subscribed:
        row = by_lower.get(subscribed_name.lower())
        if row is None or subscribed_name.lower() in ladder:
            continue
        name = str(row["name"])
        vartype = effective_vartype(
            cast("str | None", row.get("variabletype")),
            cast("str | None", row.get("choices")),
        )
        if vartype not in SCALAR_ATTRIBUTE_VARTYPES:
            continue
        key = normalize(name) if normalize is not None else name
        if key in seen:
            if name not in out:
                logger.warning(
                    "subscribed variable %r normalizes to %r, already taken by "
                    "another variable of the device; not written as a per-frame "
                    "attribute (curate the DB)",
                    name,
                    key,
                )
            continue
        seen.add(key)
        out.append(name)
    return out
