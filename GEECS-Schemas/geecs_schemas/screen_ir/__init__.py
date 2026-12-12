"""Validate Canopy Screen IR 1.0 and resolve the GEECS pilot's bindings.

screen-ir.schema.json is the upstream file shipped in
@slaclab/canopy-screen-ir 0.3.0 (license alongside). The preview test
compares the installed SDK copy byte for byte. pilot.schema.json is the
local profile applied on top of that schema by both readers.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import cache
from importlib.resources import files
from typing import Any, cast

from jsonschema import Draft202012Validator

from geecs_schemas.epics import NativeDevices
from geecs_schemas.epics.family import load_families
from geecs_schemas.epics.panel_devices import PanelDevices
from geecs_schemas.screens import Binding, axis_misfit, device_roles


@cache
def _validator(name: str) -> Draft202012Validator:
    schema = json.loads(files(__name__).joinpath(name).read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _walk(node: dict) -> Iterator[dict]:
    yield node
    for child in node.get("children", []):
        yield from _walk(child)


def _binding(address: str) -> Binding:
    if not address.startswith("geecs://"):
        return Binding.model_validate({"pv": address})
    device, role, *axis = address.removeprefix("geecs://").split("/")
    return Binding.model_validate(
        {"device": device, "role": role, "axis": axis[0] if axis else None}
    )


def _check_role(
    address: str, write: bool, panel: PanelDevices, native: NativeDevices
) -> bool:
    """Return False for a DB candidate that only the live module can resolve."""
    binding = _binding(address)
    name = binding.device
    if name is None:
        return True  # the shared profile allows bare PVs only for reads
    if name not in native.devices and name not in panel.devices:
        return False
    family, roles, axes = device_roles(name, load_families(), panel, native)
    role = roles.get(binding.role or "")
    if role is None:
        raise ValueError(f"{address}: unknown role")
    if why := axis_misfit(binding, axes, role.shared):
        raise ValueError(why)
    if not write and role.read_mode == "never":
        raise ValueError(f"{address}: role is not readable")
    if write and not role.writable:
        raise ValueError(f"{address}: role is not writable")
    entry = panel.devices.get(name)
    if (
        write
        and entry
        and family.actions
        and not any(
            role.name in family.actions[action].roles
            for action in entry.allowed_actions(family)
        )
    ):
        raise ValueError(f"{address}: role is not enabled by the panel actions")
    return True


def validate_screen_ir(
    document: Any, panel: PanelDevices, native: NativeDevices
) -> set[str]:
    """Validate one operator screen; return DB candidates requiring live resolution.

    Raises ValueError on structural, vocabulary or known registry binding failures.
    Both the Python gate and the offline viewer consume the same widget profile.
    """
    return {
        address
        for address, write in sorted(screen_bindings(document))
        if not _check_role(address, write, panel, native)
    }


def screen_bindings(document: Any) -> set[tuple[str, bool]]:
    """Check the IR and return its addresses paired with their write requirement."""
    json.dumps(document, allow_nan=False)  # JSON.parse cannot produce NaN literals
    profile = _validator("pilot.schema.json")
    for validator in (_validator("screen-ir.schema.json"), profile):
        if error := next(validator.iter_errors(document), None):
            raise ValueError(f"{error.json_path}: {error.message}")
    formulas: dict[str, set[str]] = {}
    bindings: set[tuple[str, bool]] = set()
    for formula in document.get("formulas", []):
        name = formula["name"]
        if name in formulas:
            raise ValueError(f"duplicate formula {name!r}")
        sources = formula.get("bindings", {}).values()
        formulas[name] = {
            "/".join(a.split("/")[:3]) if a.startswith("geecs://") else a
            for a in sources
        }
        bindings.update((a, False) for a in sources)
    bindings.update(
        _widget_bindings(
            document["root"], formulas, cast(dict, profile.schema)["$defs"]
        )
    )
    return bindings


def _widget_bindings(
    root: dict, formulas: dict[str, set[str]], definitions: dict
) -> Iterator[tuple[str, bool]]:
    """Yield read/write bindings after checking IDs and the rule references."""
    top = {widget["id"]: widget["type"] for widget in root.get("children", [])}
    ids: set[str] = set()
    for node in _walk(root):
        if node["id"] in ids:
            raise ValueError(f"duplicate widget id {node['id']!r}")
        ids.add(node["id"])
        if node["type"] == "geecs-select" and (
            node["id"] not in top
            or any(
                top.get(ref) in (None, "geecs-select") for ref in node["props"]["shows"]
            )
        ):
            raise ValueError(f"{node['id']}: selection needs top-level detail widgets")
        properties = definitions[node["type"]]["properties"]
        for key, value in node["props"].items():
            if (
                isinstance(value, str)
                and value.startswith("formula://")
                and value.removeprefix("formula://") not in formulas
            ):
                raise ValueError(f"{node['id']}.{key}: undeclared formula {value!r}")
            ref = properties[key]["$ref"]
            if ref in {"#/$defs/read", "#/$defs/write"}:
                yield value, ref == "#/$defs/write"
        for rule in node.get("rules", []):
            sources = formulas.get(rule["formula"])
            if sources is None or len(sources) > 1:
                raise ValueError(
                    f"{node['id']}: geometry needs a declared formula with at most one device"
                )
