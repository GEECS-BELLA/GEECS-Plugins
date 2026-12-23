"""Gate a registry change on its aliases: each names a scan axis of its device.

``PanelDevices`` checks an alias's text and that it names one axis in the
file; whether its key is an axis of the device is the registry's
(``alias_axis_problems``: the entry's axes, else the panel row's), which
neither file alone can see. Checked for every experiment whose
``native_devices.yaml`` or ``panel_devices.yaml`` changed or went, so removing an
axis from the registry, or the registry itself, is refused while an alias still names it. A
registry file that does not load reports itself through its own
document's validation.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import yaml
from geecs_schemas import alias_axis_problems

from geecs_configurator.ownership import EXPERIMENTS_ROOT
from geecs_configurator.screen_ir_validation import _REGISTRIES, _registries


def alias_problems(
    root: Path, paths: set[str], deleted: Iterable[str] = ()
) -> list[str]:
    """``"<panel file>: <why>"`` for each alias naming no scan axis, in each experiment whose registry changed or went."""
    root = root.resolve()
    experiments = root / EXPERIMENTS_ROOT
    folders = sorted(
        {
            (root / rel).parent
            for rel in paths | set(deleted)
            if (root / rel).parent.parent == experiments
            and (root / rel).name in _REGISTRIES
        }
    )
    out = []
    for folder in folders:
        try:
            panel, native = _registries(folder, root)
        except (OSError, ValueError, yaml.YAMLError):
            continue  # the changed file's own validation reports it
        rel = (folder / "panel_devices.yaml").relative_to(root)
        out.extend(f"{rel}: {why}" for why in alias_axis_problems(native, panel))
    return out
