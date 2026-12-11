"""Prepare synthetic screens and device documents under a simulator-only root."""

import json
import sys
from pathlib import Path


def prepare(root: Path) -> None:
    """Create the chicane, ten overlapping dense screens and a formula-loss example."""
    screens = root / "scanner_configs/experiments/Sim/screens"
    screens.mkdir(parents=True, exist_ok=True)
    example = Path(__file__).resolve().parents[1] / "examples/chicane.screen.json"
    source = json.loads(example.read_text())
    (screens / example.name).write_text(json.dumps(source))
    devices = {
        "Compression": {"family": "chicane_r56", "prefix": "SIM:Compression:"},
        "EnergySlit": {
            "family": "motor_record",
            "axes": ["m1", "m2"],
            "prefix": "SIM:EnergySlit:",
            "allow": ["stop"],
        },
    }
    for name in ["InnerSupply", "OuterSupply", *(f"D{i}" for i in range(29))]:
        devices[name] = {"family": "fastps", "prefix": f"SIM:{name}:"}
    (screens.parent / "panel_devices.yaml").write_text(json.dumps({"devices": devices}))
    grants = [
        {"operators": ["sim"], "families": ["fastps", "motor_record", "chicane_r56"]}
    ]
    (screens.parent / "operator_policy.yaml").write_text(json.dumps({"grants": grants}))
    for shift in range(10):
        children = []
        for index in range(80):
            name = f"D{shift + index // 4}"
            role = ["current", "voltage", "fault", "output"][index % 4]
            children.append(
                {
                    "id": f"r{index}",
                    "type": "geecs-readout",
                    "geometry": {
                        "x": index % 8 * 130,
                        "y": index // 8 * 45,
                        "width": 125,
                        "height": 40,
                    },
                    "props": {
                        "label": f"{name} {role}",
                        "pv": f"geecs://{name}/{role}",
                    },
                }
            )
        document = source | {
            "id": f"dense{shift}",
            "formulas": [],
            "root": source["root"] | {"children": children},
        }
        (screens / f"dense{shift}.screen.json").write_text(json.dumps(document))
    shape = {
        "id": "marker",
        "type": "geecs-readout",
        "props": {"label": "Position marker", "pv": "geecs://Compression/r56"},
        "geometry": {"x": 0, "y": 0, "width": 100, "height": 30},
        "rules": [
            {
                "id": "position",
                "name": "position",
                "formula": "offset",
                "targetProperty": "x",
                "default": 0,
            }
        ],
    }
    readback = shape | {
        "id": "independent",
        "rules": [],
        "geometry": shape["geometry"] | {"y": 60},
        "props": {"label": "Independent readback", "pv": "geecs://Compression/r56"},
    }
    text = {
        "id": "units",
        "type": "pv-label",
        "geometry": shape["geometry"] | {"y": 100},
        "props": {"pv": "geecs://EnergySlit/egu/m1"},
    }
    document = source | {
        "formulas": [
            {
                "name": "offset",
                "expression": "a / 10",
                "bindings": {"a": "geecs://Compression/r56"},
            }
        ],
        "root": source["root"] | {"children": [shape, readback, text]},
    }
    (screens / "formula.screen.json").write_text(json.dumps(document))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
