"""Compile a schematic and shutter declarations to Canopy screen and fixture documents."""

import argparse
import json
from pathlib import Path


FIELDS = {
    "state": {
        "0": "Moving",
        "1": "Inserted",
        "2": "Retracted",
        "3": "Position conflict",
    },
    "expected": {"0": "Unknown", "1": "Inserted", "2": "Retracted"},
    "busy": {"0": "Idle", "1": "Busy"},
    "timeout": {"0": "OK", "1": "Timed out"},
    "mismatch": {"0": "Clear", "1": "Mismatch"},
}
ALARM = {"state": "3", "timeout": "1", "mismatch": "1"}
CARD_WIDTH, CARD_HEIGHT = 184, 90


def read(directory: Path, name: str) -> dict | list:
    """Read a UTF-8 JSON source document."""
    return json.loads((directory / name).read_text(encoding="utf-8"))


def widget(
    id: str, kind: str, x: int, y: int, width: int, height: int, props: dict
) -> dict:
    """Construct a positioned screen widget."""
    return dict(
        id=id,
        type=kind,
        geometry=dict(x=x, y=y, width=width, height=height),
        props=props,
    )


def text(id: str, value: str, x: int, y: int, width: int) -> dict:
    """Construct a schematic label."""
    return widget(
        id,
        "text-label",
        x,
        y,
        width,
        18,
        dict(text=value, fontSize=13, foregroundColor="#d9e2e6"),
    )


def rectangle(id: str, x: int, y: int, w: int, h: int, color: str, fill: bool) -> dict:
    """Construct a blade or frame rectangle."""
    return widget(
        id,
        "rectangle",
        x,
        y,
        w,
        h,
        dict(fill=fill, fillColor=color, lineColor=color, lineWidth=int(not fill)),
    )


def shutter(d: dict, layout: dict, row: int, formulas: list) -> list[dict]:
    """Expand one shutter declaration into its display and controls."""
    k, title, b = d["symbol"], d["title"], d["bindings"]
    x, y = d["card"]
    bx, by = d["blade"]
    direction = {"horizontal-path": "y", "vertical-path": "x"}[d["orientation"]]
    sizes = {"blade": [(0, 24)], "aperture": [(0, 9), (13, 9)]}[d["glyph"]]
    parts = []
    for i, (offset, length) in enumerate(sizes):
        vertical = direction == "y"
        px, py = (bx, by + offset) if vertical else (bx + offset, by)
        glyph = rectangle(
            f"{k}blade{i}",
            px,
            py,
            6 if vertical else length,
            length if vertical else 6,
            "#f6f5ef",
            True,
        )
        origin = py if vertical else px
        glyph["rules"] = []
        for prop, expr, default in [
            (direction, f"{origin} - {layout['bladeTravel']} * (s == 2)", origin),
            (
                "height" if vertical else "width",
                f"{length} * ((s == 1) or (s == 2))",
                0,
            ),
        ]:
            ident = glyph["id"] + prop
            formulas.append(
                dict(name=ident, expression=expr, bindings={"s": b["state"]})
            )
            glyph["rules"].append(
                dict(
                    id=ident,
                    name=ident,
                    formula=ident,
                    targetProperty=prop,
                    default=default,
                )
            )
        parts.append(glyph)
    parts.extend(
        [
            rectangle(k + "frame", x, y, CARD_WIDTH, CARD_HEIGHT, "#475761", False),
            text(k + "name", d["caption"], x + 6, y + 1, CARD_WIDTH - 12),
            text(k + "row", d["caption"], 24, row + 2, 200),
        ]
    )
    for field, (rx, ry, rw) in zip(
        FIELDS,
        [
            (x + 6, y + 18, CARD_WIDTH - 12),
            (302, row, 135),
            (480, row, 135),
            (620, row, 135),
            (775, row, 135),
        ],
    ):
        label = "position" if field == "state" else field
        props = dict(
            pv=b[field],
            label=f"{title} {label}",
            labels=FIELDS[field],
            fontSize=13,
            foregroundColor="#dce7ed",
        )
        if field in ALARM:
            code = ALARM[field]
            props["majorLabels"] = {code: FIELDS[field][code]}
        parts.append(widget(k + field, "geecs-readout", rx, ry, rw, 20, props))
    width, gap = layout["buttonWidth"], layout["buttonGap"]
    if width <= 0 or gap < 0 or 2 * width + gap > CARD_WIDTH - 12:
        raise ValueError(f"{title}: buttons exceed card width or invalid spacing")
    actions = []
    for i, (action, value) in enumerate([("Insert", 1), ("Retract", 0)]):
        actions.append(
            widget(
                k + action,
                "geecs-command",
                x + 6 + i * (width + gap),
                y + 39,
                width,
                49,
                dict(
                    label=action, value=value, target=b["command"], readback=b["state"]
                ),
            )
        )
    parts.append(
        widget(
            k + "Select",
            "geecs-select",
            x,
            y,
            CARD_WIDTH,
            38,
            dict(
                label="Select " + title,
                actionGroup=title,
                shows=[a["id"] for a in actions],
            ),
        )
    )
    return parts + actions


def add_fixture(d: dict, fixture: dict, refs: dict) -> None:
    """Register a shutter and its simulated readbacks."""
    if d.get("fixtureOnly"):
        raise ValueError("Fixture-only shutters belong in offline experiments")
    b = d["bindings"]
    k = d["symbol"]
    if set(b) != set(FIELDS) | {"command"} or b["command"] in fixture["targets"]:
        raise ValueError(f"{k}: missing, duplicate or unexpected binding")
    for field in FIELDS:
        pv = b[field]
        refs[f"@{k}.{field}"] = pv
        if pv in fixture["channels"]:
            raise ValueError(f"{k}: duplicate readback {pv}")
        fixture["channels"][pv] = dict(value=d["initial"][field], units="", precision=0)
    fixture["targets"].append(b["command"])
    for case in fixture["cases"]:
        if "responses" in case:
            case["responses"][b["command"]] = {
                str(cmd): {b["state"]: v, b["expected"]: v}
                for cmd, v in [(1, 1), (0, 2)]
            }


def build(source: Path) -> tuple[dict, dict]:
    """Resolve schematic references and compile screen and fixture documents."""
    screen, fixture = read(source, "schematic.json"), read(source, "base.fixtures.json")
    devices, layout = read(source, "shutters.json"), read(source, "shutter-layout.json")
    if not screen["id"] or Path(screen["id"]).name != screen["id"]:
        raise ValueError("Screen id must be a file name")
    screen.pop("beamPaths")  # full-route geometry used by the layout test
    refs = {}
    headers = {w["id"]: w for w in screen["root"]["children"]}
    first_row = headers["colDevice"]["geometry"]["y"] + 27
    for index, d in enumerate(devices):
        add_fixture(d, fixture, refs)
        screen["root"]["children"].extend(
            shutter(d, layout, first_row + index * 29, screen["formulas"])
        )
    for f in screen["formulas"]:
        for alias, address in f["bindings"].items():
            if address.startswith("@"):
                f["bindings"][alias] = refs[address]
    for case in fixture["cases"]:
        case["channels"] = {
            refs[k] if k.startswith("@") else k: v for k, v in case["channels"].items()
        }
    height = max(
        screen["metadata"]["size"]["height"], first_row + len(devices) * 29 + 10
    )
    screen["root"]["geometry"]["height"] = screen["metadata"]["size"]["height"] = height
    return screen, fixture


def outputs(source: Path, directory: Path, check: bool = False) -> None:
    """Write the generated documents or check their exact contents."""
    screen, fixture = build(source)
    for kind, data in zip(("screen", "fixtures"), (screen, fixture)):
        p = directory / f"{screen['id']}.{kind}.json"
        encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
        if check:
            if not p.exists() or p.read_bytes() != encoded:
                raise SystemExit(f"Stale generated output: {p.name}")
        else:
            p.write_bytes(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare both outputs without writing"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    outputs(args.source, args.output, args.check)
