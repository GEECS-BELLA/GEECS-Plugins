"""Gate Canopy IR files in the operator-screen folder without listing them in the YAML editor."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

import yaml
from geecs_schemas import NativeDevices, PanelDevices
from geecs_schemas.epics import NATIVE_DEVICES_FILENAME
from geecs_schemas.epics.panel_devices import PANEL_DEVICES_FILENAME
from geecs_schemas.screens import SCREENS_DIRNAME
from geecs_configurator.ownership import EXPERIMENTS_ROOT

_REGISTRIES = {NATIVE_DEVICES_FILENAME, PANEL_DEVICES_FILENAME}


def _registries(folder: Path, root: Path) -> tuple[PanelDevices, NativeDevices]:
    panel = folder / PANEL_DEVICES_FILENAME
    native = folder / NATIVE_DEVICES_FILENAME
    if any(not p.resolve().is_relative_to(root) for p in (panel, native)):
        raise ValueError("device registry outside configs root")
    return (
        PanelDevices.from_path(panel) if panel.exists() else PanelDevices(),
        NativeDevices.from_path(native)
        if native.exists()
        else NativeDevices.model_validate({}),
    )


def screen_paths(root: Path, experiments: Iterable[str]) -> Iterator[str]:
    """Yield IR paths under the named experiments for the gate's symlink expansion."""
    for experiment in experiments:
        folder = root / EXPERIMENTS_ROOT / experiment / SCREENS_DIRNAME
        if folder.resolve().is_relative_to(root.resolve()):
            for path in folder.glob("*.screen.json"):
                yield path.relative_to(root).as_posix()


def screen_problems(root: Path, paths: set[str], deleted: set[str]) -> list[str]:
    """Check edited screens and the screens affected by changed or removed device registries."""
    root = root.resolve()
    experiments = root / EXPERIMENTS_ROOT
    selected: set[Path] = set()
    for rel in paths | deleted:
        path = root / rel
        if path.parent.parent == experiments and path.name in _REGISTRIES:
            folder = path.parent / SCREENS_DIRNAME
            if not folder.resolve().is_relative_to(root):
                return [f"{folder}: screen folder outside configs root"]
            selected.update(folder.glob("*.screen.json"))
        elif (
            rel in paths
            and path.parent.parent.parent == experiments
            and path.parent.name == SCREENS_DIRNAME
            and path.name.endswith(".screen.json")
        ):
            selected.add(path)

    problems = []
    for path in sorted(selected):
        try:
            if not path.resolve().is_relative_to(root):
                raise ValueError("screen outside configs root")
            panel, native = _registries(path.parent.parent, root)
            from geecs_schemas.screen_ir import validate_screen_ir

            pending = validate_screen_ir(
                json.loads(path.read_text(encoding="utf-8")), panel, native
            )
            if pending:
                logging.getLogger(__name__).warning(
                    "%s: device bindings awaiting module roster resolution: %s",
                    path.relative_to(root),
                    ", ".join(sorted(pending)),
                )
        except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
            problems.append(f"{path.relative_to(root)}: {exc}")
    return problems
