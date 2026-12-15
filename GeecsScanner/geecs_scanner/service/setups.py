"""A setup flattened for the scanner's diff: its steps in order, its digest and its file.

The scanner runs no setup: the Control Room's setups page applies one
through Canopy's device module. What stays here is read-only, the diff
(``GET /api/setups/{name}/diff``) the configurator shows, over
:func:`geecs_schemas.flatten_setup`, the walk every executor runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from geecs_scanner.service.errors import ScannerError


@dataclass
class Flattened:
    """One setup resolved for the scanner: its steps in order, digest and file."""

    name: str
    description: str
    steps: list[tuple[Any, Optional[str]]]
    digest: str
    path: str


def flatten(name: str, setup: Any, setups: Mapping[str, Any], path: str) -> Flattened:
    """Every concrete step of *setup*, nested ``apply`` steps inlined, with its digest.

    Raises
    ------
    ScannerError
        ``invalid_request`` for an ``apply`` naming an unknown setup, or a loop.
    """
    from geecs_schemas import (
        SetupCycleError,
        SetupNotFoundError,
        flatten_setup,
        setup_digest,
    )

    try:
        steps = flatten_setup(setup, setups=setups)
    except (SetupNotFoundError, SetupCycleError) as exc:
        raise ScannerError("invalid_request", f"setup {name!r}: {exc}") from exc
    return Flattened(name, setup.description, steps, setup_digest(steps), path)
