"""form.js over every published file-kind schema with real documents: a no-op touch changes nothing, every error shows.

For each file kind, documents (GEECS-Schemas' own validating fixtures, the
synthetic documents below, and the kind's default) are mounted under node,
every enabled control is touched with the text it shows, and the document
must come back equal with an empty diff. Real pydantic error locations for
broken drafts go through ``setErrors`` and every message must be drawn. The
script's tier list must be GEECS-Schemas' own.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml
from geecs_schemas import KIND_STORAGE, SCHEMA_REGISTRY, TIERS, FileStorage
from geecs_web_theme import static_dir
from geecs_web_theme.testing import node_available
from pydantic import ValidationError

pytestmark = pytest.mark.skipif(not node_available(), reason="node is not installed")

_FIXTURES = Path(__file__).resolve().parents[2] / "GEECS-Schemas/tests/fixtures"
#: GEECS-Schemas' fixture folders, by the kind their files are.
_FIXTURE_KINDS = {"optimizer_configs": "optimizer_config", "setups": "setup", "groups": "analysis_group"}  # fmt: skip

SYNTHETIC = {
    "plot_settings": {
        "day": "2026-11-23",
        "scan": 12,
        "y": "charge",
        "y_count": 2,
        "y_fit": "gaussian",
        "extra_scans": [{"day": "2026-11-22", "scan": 4}],
        "image_device": "UC_TopView",
        "image_bg": {"day": "2026-11-20", "scan": 1},
        "image_rois": {"UC_TopView": [100, 80, 500, 400]},
        "image_more": [
            {"device": "UC_Side", "zscale": "fixed", "zmin": 0.0, "zmax": 900.0}
        ],
        "image_scalars": ["charge"],
    },
    "setup": {
        "name": "high_power",
        "description": "Pumps up, attenuator out.",
        "steps": [
            {"do": "set", "device": "U_AmpPump", "variable": "Current", "value": 38.5},
            {"do": "set", "device": "U_Att", "variable": "Position", "value": "4.0"},
            {"do": "wait", "seconds": 5},
            {
                "do": "check",
                "device": "U_AmpPump",
                "variable": "Current",
                "expected": 38.5,
                "tolerance": 0.2,
            },  # fmt: skip
            {"do": "apply", "setup": "probe_high"},
        ],
        "captured": {
            "by": "Operator",
            "at": "2026-11-07T14:02:00",
            "readbacks": [{"device": "U_AmpPump", "variable": "Current"}],
        },  # fmt: skip
    },
    "archive_policy": {
        "include_setpoints": True,
        "exclude": ["*:connected"],
        "default_sampling_period": 1.0,
    },  # fmt: skip
    "scan_variables": {
        "variables": {
            "jet_z": {"target": "U_ESP_JetXYZ:Position.Axis 3", "kind": "motor"},
            "gas_pressure": {"target": "U_HP_Daq:AnalogOutput.Channel 1"},
        }
    },
    "native_devices": {
        "devices": {
            "UC_ExampleCam": {"kind": "aravis_camera", "trigger_source": "software"},
            "U_ESP_JetXYZ": {"kind": "epics_motor", "axes": ["x", "y", "z"]},
        }
    },
    "trigger_profile": {
        "name": "laser_off",
        "states": {
            "SCAN": [
                {"device": "U_DG645", "variable": "Amplitude.Ch AB", "value": "4.0"}
            ]
        },  # fmt: skip
    },
    "himg_job": {"kind": "himg_compact", "device": "CamA"},
    "scalar_job": {
        "kind": "scalar_columns",
        "columns": [
            {
                "name": "x (mm)",
                "expr": "x * 0.0244",
                "inputs": {"x": "CamA centroid_x"},
            },
            {
                "name": "target",
                "inputs": {"z": "Stage Position"},
                "cases": [{"when": "4.0 <= z <= 6.5", "label": "Al foil"}],
                "otherwise": "nothing",
            },
        ],
    },
}

#: A valid optimizer config: its measurements are the corpus's undiscriminated union of variants.
_OPTIMIZER = {
    "vocs": {"variables": {"U_S1H:Current": [-1, 1]}, "objectives": {"m": "MAXIMIZE"}},
    "measurements": {"m": {"signal": "U_S3H:Current"}},
    "generator": {"name": "bayes_turbo_standard"},
}

#: Broken drafts whose pydantic locations must all be drawn.
BROKEN = {
    "setup": {
        "name": "x",
        "steps": [
            {"do": "set", "device": "A", "variable": "V", "value": [1]},
            {"do": "wait", "seconds": -1, "bogus": 1},
        ],
    },  # fmt: skip
    "archive_policy": {
        "include_setpoints": "maybe",
        "sampling_overrides": [{"pattern": 3}],
    },
    "scan_variables": {"variables": {"a": {"kind": "motor"}}},
    # an undiscriminated union (SignalMeasurement | DiagnosticMeasurement): "b" fails both
    "optimizer_config": {
        **_OPTIMIZER,
        "measurements": {
            "m": {"signal": "U_S3H:Current"},
            "b": {"signal": "nocolon", "frames": 3},
        },
    },  # fmt: skip
    "native_devices": {
        "devices": {"UC": {"kind": "aravis_camera", "trigger_source": "nope"}}
    },
    "trigger_profile": {"states": {"SCAN": [{"device": ""}]}},
}

_DOM = r"""
let ids = 0;
function el(tag) {
  const n = { tagName: tag.toUpperCase(), children: [], attrs: {}, on: {}, value: "", parentNode: null, _t: "",
    setAttribute(k, v) { this.attrs[k] = String(v); },
    removeAttribute(k) { delete this.attrs[k]; },
    appendChild(c) { c.parentNode = this; this.children.push(c); if (this.tagName === "SELECT" && c.attrs.selected !== undefined) this.value = c.attrs.value; return c; },
    removeChild(c) { this.children = this.children.filter((x) => x !== c); },
    addEventListener(k, fn) { this.on[k] = fn; },
    get firstChild() { return this.children[0] || null; },
    get textContent() { return this._t + this.children.map((c) => c.textContent).join(""); },
    set textContent(v) { this._t = String(v); this.children = []; } };
  return n;
}
global.document = { createElement: el, createTextNode: (t) => Object.assign(el("#text"), { _t: t }) };
const walk = (n, f, out = []) => { if (f(n)) out.push(n); n.children.forEach((c) => walk(c, f, out)); return out; };
const F = require(process.argv[1]);
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map(([S, D, errs]) => {
  if (D === null) D = F.defaultFor(S, S);
  const host = el("div"), form = F.mount(host, { schema: S, value: D });
  if (errs) {
    form.setErrors(errs);
    // each message, by the data-path of the drawn node that shows it ("" for the document's banner)
    const where = (n) => { for (let p = n.parentNode; p; p = p.parentNode) if (p.attrs && p.attrs["data-path"] !== undefined) return p.attrs["data-path"]; return ""; };
    const shown = walk(host, (n) => n.attrs.class === "err" || n.attrs.class === "banner").filter((n) => n.textContent);
    const at = {};
    errs.forEach((e) => { const n = shown.find((x) => x.textContent.indexOf(e.msg) >= 0); if (n) at[e.msg] = where(n); });
    return at;
  }
  // a folded item's fields are drawn when it is opened: open every one, nested ones too
  for (let b; (b = walk(host, (n) => n.attrs["aria-expanded"] === "false")[0]); ) b.on.click();
  const controls = walk(host, (n) => ["INPUT", "SELECT", "TEXTAREA"].includes(n.tagName) && n.attrs.disabled === undefined && n.attrs["aria-label"] !== "new key");
  controls.forEach((c) => { c.value = c.tagName === "TEXTAREA" ? c.textContent : c.value; (c.on.input || c.on.change)({ target: c }); });
  return [controls.length, F.equal(form.value(), D), F.diff(D, form.value(), S).changes.map((c) => c.path.join("."))];
})));
"""


def _node(cases: list) -> list:
    done = subprocess.run(["node", "-e", _DOM, str(static_dir() / "form.js")], input=json.dumps(cases), text=True, capture_output=True, timeout=60)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _documents() -> list[tuple[str, str, dict | None]]:
    docs: list[tuple[str, str, dict | None]] = []
    for folder, kind in _FIXTURE_KINDS.items():
        for path in sorted(_FIXTURES.rglob(f"{folder}/*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            try:
                SCHEMA_REGISTRY[kind].model_validate(raw)
            except ValidationError:
                continue
            docs.append((kind, path.name, raw))
    for kind, raw in SYNTHETIC.items():
        SCHEMA_REGISTRY[kind].model_validate(
            raw
        )  # the synthetic documents are real ones
        docs.append((kind, "synthetic", raw))
    files = [k for k, s in KIND_STORAGE.items() if isinstance(s, FileStorage)]
    return docs + [(k, "default", None) for k in files]


def test_a_no_op_touch_of_every_control_changes_no_document() -> None:
    docs = _documents()
    got = _node(
        [[SCHEMA_REGISTRY[k].model_json_schema(), raw, None] for k, _, raw in docs]
    )
    bad = {f"{k}:{name}": r for (k, name, _), r in zip(docs, got) if not (r[1] and r[2] == [])}  # fmt: skip
    assert bad == {}
    assert sum(r[0] for r in got) > 100  # the touch reached the controls
    assert {k for k, name, _ in docs if name != "default"} >= {"setup", "scan_variables", "optimizer_config", "native_devices"}  # fmt: skip


def _drawn_at(
    kind: str, raw: dict, extra: list[dict] | None = None
) -> tuple[list[dict], dict]:
    try:
        SCHEMA_REGISTRY[kind].model_validate(raw)
        errs = []
    except ValidationError as exc:
        errs = [{"loc": list(e["loc"]), "msg": f"{e['msg']} #{i}"} for i, e in enumerate(exc.errors())]  # fmt: skip
    errs += extra or []
    return errs, _node([[SCHEMA_REGISTRY[kind].model_json_schema(), raw, errs]])[0]


def test_every_pydantic_error_is_drawn_unless_it_names_an_undrawn_variant() -> None:
    total = 0
    for kind, raw in BROKEN.items():
        errs, at = _drawn_at(kind, raw)
        missing = [".".join(map(str, e["loc"])) for e in errs if e["msg"] not in at]
        # the undrawn variant's errors are dropped while the drawn one has its own
        undrawn = (".DiagnosticMeasurement.",)
        assert [m for m in missing if not any(u in m for u in undrawn)] == [], kind
        total += len(errs)
    assert total >= 10


def test_errors_land_at_their_drawn_node() -> None:
    errs, at = _drawn_at(
        "setup", BROKEN["setup"], [{"loc": [], "msg": "the whole document"}]
    )
    by_loc = {".".join(map(str, e["loc"])): at.get(e["msg"]) for e in errs}
    assert (
        by_loc["steps.0.set.value.str"] == "steps.0.value"
    )  # a union-of-scalars member's suffix
    assert by_loc["steps.1.wait.seconds"] == "steps.1.seconds"  # a variant tag skipped
    assert (
        by_loc["steps.1.wait.bogus"] == "steps.1.bogus"
    )  # an undeclared key is drawn, so its error is there
    assert by_loc[""] == ""  # the document's own banner
    # a list item's own error (a model validator's location) shows on the item's panel
    errs, at = _drawn_at("archive_policy", BROKEN["archive_policy"], [{"loc": ["sampling_overrides", 0], "msg": "the override as a whole"}])  # fmt: skip
    by_loc = {".".join(map(str, e["loc"])): at.get(e["msg"]) for e in errs}
    assert by_loc["sampling_overrides.0"] == "sampling_overrides.0"
    assert by_loc["sampling_overrides.0.match"] == "sampling_overrides.0.match"
    # an undrawn variant's class name: alone (the drawn variant has none) it goes to the union's banner
    _, at = _drawn_at("optimizer_config", _OPTIMIZER, [{"loc": ["measurements", "m", "DiagnosticMeasurement", "diagnostic"], "msg": "a diagnostic needs its name"}])  # fmt: skip
    assert at == {"a diagnostic needs its name": "measurements.m"}


_SWITCH = r"""
const F = require(process.argv[1]);
const [S, D] = JSON.parse(require("fs").readFileSync(0, "utf8"));
const U = S.properties.measurements.additionalProperties;
const tag = (doc) => F.tree(S, doc).children.find((c) => c.key === "measurements").items[0].choice.tag;
const there = F.choose(D, ["measurements", "m"], U, "DiagnosticMeasurement", S), back = F.choose(there, ["measurements", "m"], U, "SignalMeasurement", S);
console.log(JSON.stringify([[there.measurements.m, tag(there)], [back.measurements.m, tag(back)]]));
"""


def test_a_measurement_switches_variant_and_back_without_a_hybrid() -> None:
    schema = SCHEMA_REGISTRY["optimizer_config"].model_json_schema()
    done = subprocess.run(["node", "-e", _SWITCH, str(static_dir() / "form.js")], input=json.dumps([schema, _OPTIMIZER]), text=True, capture_output=True, timeout=30)  # fmt: skip
    (diagnostic, diagnostic_tag), (signal, signal_tag) = json.loads(done.stdout)
    assert (diagnostic_tag, "signal" in diagnostic) == ("DiagnosticMeasurement", False)
    assert signal_tag == "SignalMeasurement" and "signal" in signal
    assert not {"diagnostic", "frames", "overrides"} & set(
        signal
    )  # nothing of the diagnostic variant carried back


#: Two recipes as the analysis tree holds them: a camera recipe with a frame input, overlays and summaries, and a line one.
RECIPES = {
    "beam": {
        "schema_version": 3, "device": "UC_TopView", "description": "IR mode at the input to amp3",
        "metadata": {"location": "Room 148", "spatial_calibration": 2.44e-05, "notes": "532"},
        "input": {"kind": "camera"},
        "inputs": {"bg": {"path": "{scan_dir}/bg.png", "fallback_level": 3}},
        "steps": [
            {"step": "background_frame", "source": "bg"},
            {"step": "roi", "bounds": [[350, 600], [10, 750]]},
            {"step": "median", "kernel": 5},
            {"step": "circular_mask", "center": [200, 300], "radius": 50, "units": "axis"},
        ],
        "measure": {"kind": "beam", "compute_slopes": True},
        "scan": {"priority": 10, "average_frames_first": True},
        "figure": {"imshow": {"cmap": "viridis", "vmin": 0}, "overlays": {"com": {"color": "0.5", "hidden": False}}},
        "summaries": [{"kind": "image_grid", "panel_size": [6.0, 6.0], "columns": 4}, {"kind": "average"}],
    },
    "line": {
        "schema_version": 3, "device": "U_BCaveMagSpec", "output_name": "U_BCaveMagSpec-interpSpec",
        "input": {"kind": "line", "folder": "U_BCaveMagSpec-interpSpec", "file_tail": ".txt", "format": "device_hdf5", "loading": {"data_type": "pva_stack"}, "x_scale": 1000.0, "x_unit": "MeV"},
        "steps": [
            {"step": "background_constant", "level": 0},
            {"step": "roi", "bounds": [[60, 160]], "units": "axis"},
            {"step": "interpolate", "count": 400, "lower": 70},
        ],
        "measure": {"kind": "line"},
        "summaries": [{"kind": "waterfall", "sort_key": "U_S1:charge", "scale": "sequential"}, {"kind": "average"}],
    },
}  # fmt: skip


def test_a_recipe_round_trips_through_the_portals_bound_schema() -> None:
    """The form a recipe is edited in is the analysis core's (``recipe_schema``, the portal's ``/api/analysis/schema``).

    A no-op touch of every control changes nothing, and the core's binding
    errors (``binding_errors``) land at the step they name.
    """
    from geecs_analysis.recipe import binding_errors, recipe_schema
    from geecs_schemas.analysis import AnalysisRecipe

    from geecs_configurator.form_hints import recipe_hints

    bound = recipe_schema()
    # as the core serves it, and as this service lays it out (sections, fixed ROI rows, the frame filter)
    laid_out = recipe_hints(bound, registry=True, source="portal")
    got = _node([[s, raw, None] for s in (bound, laid_out) for raw in RECIPES.values()])  # fmt: skip
    assert [(r[1], r[2]) for r in got] == [(True, [])] * (2 * len(RECIPES))
    assert all(
        r[0] > 10 for r in got
    )  # the step and measure controls were drawn and touched
    typo = {**RECIPES["beam"], "steps": [*RECIPES["beam"]["steps"], {"step": "median", "kernel": 3, "bogus": 1}]}  # fmt: skip
    errs = binding_errors(AnalysisRecipe.model_validate(typo))
    assert errs and errs[0]["loc"][:2] == ["steps", 4]
    (at,) = _node([[bound, typo, errs]])
    assert at[errs[0]["msg"]].startswith("steps.4")


def test_the_script_knows_the_schemas_tiers() -> None:
    done = subprocess.run(["node", "-e", "console.log(JSON.stringify(require(process.argv[1]).TIERS))", str(static_dir() / "form.js")], text=True, capture_output=True, timeout=30)  # fmt: skip
    assert json.loads(done.stdout) == list(TIERS)
