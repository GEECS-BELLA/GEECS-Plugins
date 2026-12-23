"""Gate camera panels against their experiment's registry: every camera a panel names is one of its cameras.

The model checks a panel's shape (1 to 8 cameras, each once); whether a name
is a camera of the experiment is the registry's (``registry_cameras``: a
device of a camera family in either registry file, as the Control Room's
camera pages list them). A registry that does not load is the panel's
problem too, unless the registry is itself among the changes (it then
reports itself). Checked for a changed panel, and for every panel of an experiment whose
``native_devices.yaml`` or ``panel_devices.yaml`` changed or went, so a
registry edit that drops a camera a panel names is refused like a broken
screen binding.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from geecs_schemas import (
    CAMERA_PANELS_FOLDER,
    CameraPanel,
    NativeDevices,
    PanelDevices,
    registry_cameras,
)
from geecs_schemas.epics import NATIVE_DEVICES_FILENAME
from pydantic import ValidationError

from geecs_configurator.ownership import EXPERIMENTS_ROOT
from geecs_configurator.screen_ir_validation import _REGISTRIES, _registries


def camera_panel_problems(root: Path, paths: set[str], deleted: set[str]) -> list[str]:
    """``"<path>: <why>"`` for each panel, changed or affected by a registry change, that names a camera its experiment has not."""
    root = root.resolve()
    problems = []
    for path in sorted(_selected(root, paths, deleted)):
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        try:
            if not path.resolve().is_relative_to(root):
                raise ValueError("camera panel outside configs root")
            panel = CameraPanel.from_path(path)
        except ValidationError:
            continue  # a malformed panel: the document's own validation reports it
        except (OSError, ValueError, yaml.YAMLError) as exc:
            problems.append(f"{rel}: {exc}")
            continue
        cameras, problem = _cameras(path.parent.parent, root, paths)
        if problem:
            problems.append(f"{rel}: {problem}")
        if cameras is None:
            continue
        if missing := [t.camera for t in panel.cameras if t.camera not in cameras]:
            problems.append(f"{rel}: not a camera of this experiment: {', '.join(missing)}")  # fmt: skip
    return problems


def _selected(root: Path, paths: set[str], deleted: set[str]) -> set[Path]:
    """The panels to check: each changed one, and every panel of an experiment whose registry changed or went."""
    experiments = root / EXPERIMENTS_ROOT
    selected: set[Path] = set()
    for rel in paths | deleted:
        path = root / rel
        if path.parent.parent == experiments and path.name in _REGISTRIES:
            selected.update((path.parent / CAMERA_PANELS_FOLDER).glob("*.yaml"))
        elif (
            rel in paths
            and path.parent.parent.parent == experiments
            and path.parent.name == CAMERA_PANELS_FOLDER
            and path.suffix == ".yaml"
        ):
            selected.add(path)
    return selected


def _why(exc: Exception) -> str:
    """An error in one line: a validation error's first error (where and what), else the message's first line."""
    if isinstance(exc, ValidationError) and exc.errors():
        first = exc.errors()[0]
        return f"{exc.title}: {'.'.join(str(p) for p in first['loc'])}: {first['msg']}"
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__


def _cameras(
    folder: Path, root: Path, paths: set[str]
) -> tuple[frozenset[str] | None, str]:
    """The experiment's cameras, else ``None`` and why: a registry file that does not load, unless that file is itself changed (it reports itself)."""
    try:
        panel_devices, native = _registries(folder, root)
        return registry_cameras(native, panel_devices), ""
    except (OSError, ValueError, yaml.YAMLError) as exc:  # ValidationError included
        changed = {(root / r).resolve() for r in paths}
        failing = [n for n in sorted(_REGISTRIES) if _fails(folder / n)]
        if failing and all((folder / n).resolve() in changed for n in failing):
            return None, ""
        return None, f"the experiment's device registry does not load, so its cameras cannot be checked: {_why(exc)}"  # fmt: skip


def _fails(path: Path) -> bool:
    """Whether one registry file exists and does not load."""
    model = NativeDevices if path.name == NATIVE_DEVICES_FILENAME else PanelDevices
    try:
        if path.exists():
            model.from_path(path)
    except (OSError, ValueError, yaml.YAMLError):
        return True
    return False
