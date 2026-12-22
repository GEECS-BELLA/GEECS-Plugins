"""The page: it renders on the kit, addresses its assets correctly, and its scripts parse.

The three template guards — ``url_for(...)`` always takes ``.path``, every
literal ``data-state`` is a kit word, every inline script parses under
``node --check`` — are ``geecs_web_theme.testing``'s helpers; this file
only asserts over their findings.  What is the scanner's own stays here:
the script's ``K`` table of kit words and its ``setChip`` literals, the
page's own script file parsing, and "every class the page uses is styled".
"""

from __future__ import annotations

import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_web_theme.testing import (
    bare_url_for_calls,
    classes_used,
    inline_scripts,
    javascript_syntax_error,
    node_available,
    styled_classes,
    unknown_data_states,
)

_PKG = Path(__file__).resolve().parents[1] / "geecs_scanner"
_TEMPLATES = sorted((_PKG / "templates").glob("*.html"))
_SCRIPTS = sorted((_PKG / "static").glob("*.js"))


def test_page_renders_on_the_kit(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    html = r.text
    assert '<body class="kit"' in html
    assert 'src="/theme/theme-boot.js"' in html and 'href="/theme/kit.css"' in html
    assert 'href="/static/scanner.css"' in html and 'src="/static/scanner.js"' in html
    assert "data-density-picker" in html and "data-theme-picker" in html
    assert "GEECS Scanner" in html and "Demo" in html
    # the assets the page names are actually served
    assert client.get("/static/scanner.js").status_code == 200
    assert client.get("/static/scanner.css").status_code == 200
    # the JSON pointer moved under /api
    assert client.get("/api").json()["events"] == "/api/events"


def test_page_carries_the_proxy_prefix(client: TestClient) -> None:
    html = client.get("/", headers={"X-Forwarded-Prefix": "/scan"}).text
    assert 'src="/scan/theme/theme-boot.js"' in html
    assert 'href="/scan/static/scanner.css"' in html
    assert 'data-root="/scan"' in html


@pytest.mark.parametrize("template", _TEMPLATES, ids=lambda p: p.name)
def test_every_url_for_takes_the_path(template: Path) -> None:
    bare = bare_url_for_calls(template)
    assert not bare, f"{template.name}: url_for without .path — {bare[:3]}"


def test_every_literal_data_state_is_a_kit_state() -> None:  # noqa: C901
    from geecs_web_theme import PANE_STATES, STATES

    allowed = (*STATES, *PANE_STATES)
    problems = []
    for template in _TEMPLATES:
        for value in unknown_data_states(template, allowed):
            problems.append(f"{template.name}: {value}")  # noqa: PERF401 — clearer as a loop
    # the script writes states too: every word lives in its K table, pinned
    # here, and no setChip call may pass a literal instead
    for script in _SCRIPTS:
        text = script.read_text()
        if "setChip(" not in text and not re.search(r"\bK\.", text):
            continue
        k = re.search(r"var K = \{([^}]*)\}", text)
        assert k, f"{script.name}: no K table of kit words"
        for m in re.finditer(r'"([a-z_]+)"', k.group(1)):
            if m.group(1) not in STATES:
                problems.append(f"{script.name} K: {m.group(1)}")  # noqa: PERF401 — clearer as a loop
        keys = set(re.findall(r"([a-z_]+):\s*\"", k.group(1)))
        for m in re.finditer(r"\bK\.([A-Za-z_]+)", text):
            if m.group(1) not in keys:
                problems.append(f"{script.name}: K.{m.group(1)} is not in the K table")  # noqa: PERF401 — clearer as a loop
        for m in re.finditer(r"setChip\(([^;]*?)\);", text, re.S):
            if re.search(r'^\s*[^,]+,\s*"', m.group(1)) or re.search(
                r'\?\s*"[a-z_]+"\s*:', m.group(1)
            ):
                problems.append(  # noqa: PERF401 — clearer as a loop
                    f"{script.name}: literal state in setChip({m.group(1)[:60]}…)"
                )
    assert not problems, f"data-state values the kit does not colour: {problems}"


def _need_node() -> None:
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available to parse JavaScript")


@pytest.mark.parametrize("script", _SCRIPTS, ids=lambda p: p.name)
def test_static_scripts_parse(script: Path) -> None:
    # The page's own script FILE — the shared helper covers inline blocks.
    _need_node()
    problem = javascript_syntax_error(script.read_text())
    assert problem is None, f"{script.name} does not parse:\n{problem}"


@pytest.mark.parametrize("template", _TEMPLATES, ids=lambda p: p.name)
def test_inline_scripts_parse(template: Path) -> None:
    scripts = inline_scripts(template)
    if not scripts:
        pytest.skip("no inline script in this template")
    _need_node()
    for i, block in enumerate(scripts):
        problem = javascript_syntax_error(block)
        assert problem is None, f"{template.name} inline script #{i + 1}:\n{problem}"


def test_page_uses_only_kit_or_page_classes() -> None:
    """Every class the template uses is styled by the kit, the theme or scanner.css."""
    from geecs_web_theme import kit_css, theme_css

    used: set[str] = set()
    for template in _TEMPLATES:
        used |= classes_used(template)
    styled = styled_classes(
        Path(kit_css()).read_text(),
        Path(theme_css()).read_text(),
        (_PKG / "static" / "scanner.css").read_text(),
    )
    missing = sorted(used - styled)
    assert not missing, f"console.html uses {missing} but nothing styles them"


def _script_function(script: str, name: str) -> str:
    """The body of one top-level ``function name() {...}`` of the page's IIFE."""
    m = re.search(rf"\n  function {name}\([^)]*\) \{{\n(.*?)\n  \}}\n", script, re.S)
    assert m, f"scanner.js: no function {name}()"
    return m.group(1)


def test_start_gate_needs_a_valid_form_not_a_loaded_preset() -> None:
    """#900: presets are optional — a scan composed from scratch can Start.

    The gate reads form validity only: neither ``recalc`` (which computes
    it) nor ``updateStartGate`` (which applies it) may consult the loaded
    preset document.  Then the gate itself runs under node over a stub
    DOM with a valid form and no preset ever loaded: an idle manager →
    Start enabled with no hover excuse, Save as preset enabled, the
    provenance note empty; a RUNNING plan → still enabled, the next scan
    queues behind it (#905); a PAUSED plan → disabled, since an item
    added then would be removed by the client.
    """
    script = (_PKG / "static" / "scanner.js").read_text()
    recalc, gate = (
        _script_function(script, "recalc"),
        _script_function(script, "updateStartGate"),
    )
    mirror = _script_function(script, "mirrorTopStart")
    assert "presetDoc" not in recalc, "the form's validity must not depend on a preset"
    assert "presetDoc" not in gate, "the Start gate must not depend on a preset"
    assert "load a preset" not in script
    _need_node()
    harness = "\n".join(
        [
            "var els = {};",
            'function $(id) { return els[id] || (els[id] = { disabled: true, title: "x", textContent: "x" }); }',
            'var S = { status: null, formable: true, formableNote: "", presetDoc: null, presetName: null };',
            "var valid = true;",
            f"function updateStartGate() {{\n{gate}\n}}",
            f"function mirrorTopStart() {{\n{mirror}\n}}",
            "var out = {};",
            '["idle", "running", "paused"].forEach(function (re) {',
            "  els = {}; S.status = { connected: true, re_state: re }; updateStartGate();",
            '  out[re] = { start: $("btn-start").disabled, title: $("btn-start").title,',
            '    save: $("btn-save-preset").disabled, note: $("preset-name").textContent,',
            '    top: $("btn-start-top").disabled === $("btn-start").disabled',
            '      && ($("btn-start").title === "" || $("btn-start-top").title === $("btn-start").title) };',
            "});",
            "console.log(JSON.stringify(out));",
        ]
    )
    out = subprocess.run(
        ["node", "-"], input=harness, capture_output=True, text=True, check=True
    )
    got = json.loads(out.stdout)
    enabled = {"start": False, "title": "", "save": False, "note": "", "top": True}
    assert got["idle"] == enabled, got
    assert got["running"] == enabled, got
    assert got["paused"]["start"] is True and "paused" in got["paused"]["title"], got
    assert got["paused"]["top"] is True, "the top Start carries the form Start's gate"


def test_presets_are_a_dropdown_and_setups_a_control_room_link(client: TestClient, service) -> None:  # fmt: skip
    """The rail's preset picklist is a select; Setups is a link to the Control Room's page, shown when one is set."""
    html = client.get("/").text
    assert '<select id="preset"' in html
    assert 'id="presets"' not in html and 'id="actions-list"' not in html
    assert 'id="setups"' not in html and 'id="setup-apply"' not in html
    assert '/setups"' not in html
    service.control_room_browser_url = "https://front.test/control"
    assert 'href="https://front.test/control/setups"' in client.get("/").text


def test_the_preset_mini_is_the_configurators_embedded_editor(client: TestClient, service) -> None:  # fmt: skip
    """Edit preset… loads the configurator's embed.js and the theme's form.js; no configurator, no button."""
    html = client.get("/").text
    assert 'id="btn-edit-preset"' not in html and "embed.js" not in html
    service.configurator_browser_url = "http://configurator.example:8800"
    html = client.get("/").text
    assert 'id="btn-edit-preset"' in html
    assert (
        '<script src="http://configurator.example:8800/static/embed.js" defer>' in html
    )
    assert '<script src="/theme/form.js" defer>' in html
    assert 'data-configurator="http://configurator.example:8800"' in html
    script = (Path(__file__).resolve().parents[1] / "geecs_scanner/static/scanner.js").read_text()  # fmt: skip
    # the contract's call: the loaded preset, its settings only, this page's operator
    assert 'GeecsConfigurator.open({ api: CONFIGURATOR, kind: "preset"' in script and "operator: operator" in script  # fmt: skip


def test_move_panel_carries_the_kit_live_row(client: TestClient) -> None:
    """PR 5b: the picked variable's readback sits in a kit .live row, hidden until a pick."""
    html = client.get("/").text
    assert '<div class="live" id="mv-live" hidden>' in html
    for span in ('id="mv-k"', 'id="mv-rb"', 'id="mv-age"'):
        assert span in html


def test_form_opens_on_what_every_scan_needs(client: TestClient) -> None:
    """The body opens on the fields every scan type needs; the plan-specific editors follow.

    #896 moved the optional preset picker out of the body and into the
    footer, leaving the body opening on the mode-specific controls. The
    operator sweep inverts the body itself: shots / trigger profile / shot
    period / description sit above the rule, and everything the mode buttons
    swap sits below it, so the fields an operator always fills never move
    when the mode changes. The long device table is last, below the plan, so
    shots per step sits next to the sweep's fields. The footer half of #896
    is unchanged and still pinned below.
    """
    html = client.get("/").text
    sub = html[html.index('id="submit"') : html.index('id="queue"')]
    body = sub[sub.index('<div class="body">') : sub.index("<footer>")]
    invariants = body.index('id="scan-invariants"')
    assert invariants < body.index('id="scan-plan"')
    for plan_only in (
        'id="optimizer-form"',
        'id="sweep-composer"',
    ):
        assert invariants < body.index(plan_only), plan_only
    devices = body.index('id="scan-devices"')
    assert body.index('id="scan-plan"') < devices
    assert body.index('id="sweep-composer"') < devices
    assert devices < body.index('id="devs"')
    assert body.index('id="shots"') < body.index('id="scan-plan"')
    # #896's other half: the optional picker is not in the body at all
    assert 'id="preset"' not in body
    footer = sub[sub.index("<footer>") :]
    for piece in (
        '<select id="preset"',
        'id="presets-note"',
        'id="preset-name"',
        'id="btn-save-preset"',
    ):
        assert piece in footer, piece


def _hint_texts(html: str) -> list[str]:
    """The inner text of every ``span.hint`` — through the stdlib parser, not a regex."""

    class Hints(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.texts: list[str] = []
            self._depth = 0

        def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
            if self._depth:
                self._depth += 1
            elif tag == "span" and "hint" in (dict(attrs).get("class") or "").split():
                self._depth = 1
                self.texts.append("")

        def handle_endtag(self, tag: str) -> None:
            if self._depth:
                self._depth -= 1

        def handle_data(self, data: str) -> None:
            if self._depth:
                self.texts[-1] += data

    p = Hints()
    p.feed(html)
    return p.texts


def test_hints_carry_state_or_a_unit_never_prose(client: TestClient) -> None:
    """#895: the static explanatory hints are gone; the computed ones and the unit stay."""
    html = client.get("/").text
    hints = " | ".join(_hint_texts(html))
    for prose in (
        "catalog name",
        "seeds the form below",
        "stepped inside each axis-1 point",
        "shot_control_configurations/",  # survives only as the field's hover text
        "goes to ScanInfo",
        "measure only",
        "one YAML under presets/",
        "names the manager resolves",
    ):
        assert prose not in hints, prose
    assert 'id="mode-note"' not in html
    script = (_PKG / "static" / "scanner.js").read_text()
    for prose in (
        "var NOTES",
        "mode-note",
        "seeds the form below",
        "pick one to preview",
        "listed first",
    ):
        assert prose not in script, prose
    for kept in (
        'id="sweep-message"',
        'id="shots-hint"',
        'id="presets-note"',
        'id="mv-hint"',
        'id="devq-hint"',
        '<span class="hint">seconds</span>',
        "Loading presets…",
    ):
        assert kept in html, kept


def test_optimizer_availability_preserves_failures_and_exclusions():
    _need_node()
    body = _script_function(
        (_PKG / "static/scanner.js").read_text(), "renderOptimizerAvailability"
    )
    harness = (
        """
var els = {}, button = {};
function $(id) { return els[id] || (els[id] = {}); }
var document = { querySelector: () => button };
"""
        + f"function render(listing) {{\n{body}\n}}"
        + """
var result = [];
[
 {names: [], detail: "server unreachable"},
 {names: ["good"], unavailable: {broken: "vocs missing", legacy: "retired dialect"}},
 {names: [], unavailable: {legacy: "retired dialect"}},
 {names: ["good"], unavailable: {}}
].forEach(listing => {
 render(listing);
 result.push({disabled: button.disabled, text: $("optimizer-availability").textContent, hidden: $("optimizer-availability").hidden});
});
console.log(JSON.stringify(result));
"""
    )
    result = subprocess.run(
        ["node", "-"], input=harness, text=True, capture_output=True, check=True
    )
    error, partial, legacy, healthy = json.loads(result.stdout)
    assert error["disabled"] and "server unreachable" in error["text"]
    assert "No compatible" not in error["text"]
    assert not partial["disabled"] and "broken: vocs missing" in partial["text"]
    assert "legacy: retired dialect" in partial["text"]
    assert legacy["disabled"] and not legacy["hidden"]
    assert healthy["hidden"] and not healthy["disabled"]


def test_physical_best_targets_stay_visible_after_move_is_queued():
    _need_node()
    script = (_PKG / "static/scanner.js").read_text()
    body = _script_function(script, "renderOptimization")
    gates = "\n".join(
        f"function {name}({args}) {{\n{_script_function(script, name)}\n}}"
        for name, args in (("idle", ""), ("idleTitle", ""), ("verdict", "st, field"))
    )
    harness = (
        """
var els = {};
function el() { return {children: [], appendChild(child) {this.children.push(child);},
 set textContent(value) {this.text = value; this.children = [];}}; }
function $(id) { return els[id] || (els[id] = el()); }
function td(value) { return {text: value}; }
var document = {createElement: el};
var S = {status: {connected: true, re_state: "idle", items_in_queue: 0, idle_blocker: null}, optimization: {
 run_uid: "run", config: "test", iteration: 1, max_iterations: 1, exit_status: "success", finished: true,
 measured: {bump: 0}, outputs: {}, best: {bump: 999}, valid_shots: {},
 best_moves: {"Motor1:Current": 0.123456789, "Motor2:Current": -0.5}
}};
"""
        + gates
        + "\n"
        + f"function renderOptimization() {{\n{body}\n}}"
        + """
renderOptimization();
var before = $("optimization-targets").children.map(row => row.children.map(cell => cell.text));
S.optimization.invalidated_reason = "best-settings move was queued";
renderOptimization();
console.log(JSON.stringify({before, after: $("optimization-targets").children.map(row => row.children.map(cell => cell.text)), disabled: $("btn-set-best").disabled}));
"""
    )
    result = subprocess.run(
        ["node", "-"], input=harness, text=True, capture_output=True, check=True
    )
    state = json.loads(result.stdout)
    assert (
        state["before"]
        == state["after"]
        == [["Motor1:Current", "0.123456789"], ["Motor2:Current", "-0.5"]]
    )
    assert state["disabled"]


@pytest.mark.parametrize(
    "axis",
    [
        {"kind": "list", "axis": "A", "positions": [3, 1, 3]},
        {"kind": "range", "axis": "A", "start": 2, "stop": 2, "num": 1},
        {"kind": "range", "axis": "A", "start": 2, "stop": 5, "num": 1},
    ],
)
def test_preset_trigger_control_loads_the_field_and_drops_the_kwargs_copy(axis):
    """The visible control shows the preset field; a kwargs copy is never shown and never saved (#947)."""
    _need_node()
    source = (_PKG / "static/scanner.js").read_text()
    functions = "\n".join(
        "function "
        + name
        + "("
        + args
        + ") {\n"
        + _script_function(source, name)
        + "\n}"
        for name, args in [
            ("fillFormFromPreset", "doc"),
            ("buildPreset", ""),
            ("formShape", "plan"),
        ]
    )
    harness = (
        r"""
var els = {};
function $(id) { return els[id] || (els[id] = {value: "", appendChild() {}}); }
var S = {}, composer = {load(v) {this.v = v;}, value() {return this.v;}};
function setMode(mode) {S.mode = mode;}
function setAcq(acq) {S.acq = acq;}
function setSelect(id, value) {$(id).value = value;}
function noDevicesNote() {} function recalc() {} function renderCalibration() {}
function tableDevices() {return [];}
"""
        + functions
        + r"""
S.presetDoc = {trigger_profile: "top-level", devices: [], plan: {name: "sweep", args: [], kwargs: {
 trigger_profile: "effective", shots_per_step: 3, custom_option: 42,
 sweep: {trajectory: {kind: "axes", axes: [AXIS_PAYLOAD]}}
}}};
fillFormFromPreset(S.presetDoc);
var loaded = $("trig").value;
$("trig").value = "edited";
var saved = buildPreset();
S.presetDoc.trigger_profile = null;  // the FIELD cleared; the kwargs copy still says "effective"
fillFormFromPreset(S.presetDoc);
console.log(JSON.stringify({loaded, saved, cleared: $("trig").value}));
"""
    )
    result = subprocess.run(
        ["node", "-"],
        input=harness.replace("AXIS_PAYLOAD", json.dumps(axis)),
        text=True,
        capture_output=True,
        check=True,
    )
    state = json.loads(result.stdout)
    assert state["loaded"] == "top-level"  # the field, not the kwargs copy
    assert state["saved"]["trigger_profile"] == "edited"
    assert state["cleared"] == ""
    kwargs = state["saved"]["plan"]["kwargs"]
    assert "trigger_profile" not in kwargs
    assert kwargs["custom_option"] == 42
    assert kwargs["sweep"]["trajectory"]["axes"][0] == axis


def test_native_save_control_sits_with_what_every_scan_needs(
    client: TestClient,
) -> None:
    """#738: the LabVIEW-files switch is a run-level field above the rule, three states."""
    html = client.get("/").text
    sub = html[html.index('id="submit"') : html.index('id="queue"')]
    body = sub[sub.index('<div class="body">') : sub.index("<footer>")]
    control = body.index('<select id="native-save"')
    assert body.index('id="scan-invariants"') < control < body.index('id="scan-plan"')
    for option in (
        '<option value="">experiment default</option>',
        '<option value="true">',
        '<option value="false">',
    ):
        assert option in body, option


def test_native_save_control_round_trips_the_run_level_switch():
    """The visible control owns the preset field; a kwargs copy is dropped (#738)."""
    _need_node()
    source = (_PKG / "static/scanner.js").read_text()
    functions = "\n".join(
        "function "
        + name
        + "("
        + args
        + ") {\n"
        + _script_function(source, name)
        + "\n}"
        for name, args in [
            ("fillFormFromPreset", "doc"),
            ("buildPreset", ""),
            ("formShape", "plan"),
        ]
    )
    harness = (
        r"""
var els = {};
function $(id) { return els[id] || (els[id] = {value: "", appendChild() {}}); }
var S = {}, composer = {load(v) {this.v = v;}, value() {return this.v;}, reset() {}};
function setMode(mode) {S.mode = mode;}
function setAcq(acq) {S.acq = acq;}
function setSelect(id, value) {$(id).value = value;}
function noDevicesNote() {} function recalc() {} function renderCalibration() {}
function tableDevices() {return [];}
"""
        + functions
        + r"""
S.presetDoc = {native_image_save: false, devices: [], plan: {name: "count", args: [], kwargs: {num: 3, native_image_save: true}}};
fillFormFromPreset(S.presetDoc);
var loaded = $("native-save").value;
var off = buildPreset();
$("native-save").value = "";
var unset = buildPreset();
$("native-save").value = "true";
var on = buildPreset();
fillFormFromPreset({devices: [], plan: {name: "count", args: [], kwargs: {num: 3}}});
console.log(JSON.stringify({loaded, off: off.native_image_save, unset: unset.native_image_save,
  on: on.native_image_save, kwargs: off.plan.kwargs, cleared: $("native-save").value}));
"""
    )
    result = subprocess.run(
        ["node", "-"], input=harness, text=True, capture_output=True, check=True
    )
    state = json.loads(result.stdout)
    assert state["loaded"] == "false"
    assert state["off"] is False and state["unset"] is None and state["on"] is True
    assert "native_image_save" not in state["kwargs"]
    assert state["cleared"] == ""


def test_malformed_preset_replaces_capture_fields_but_cannot_start_or_save():
    from .test_composer import run_js

    source = (_PKG / "static/scanner.js").read_text()
    functions = "\n".join(
        "function "
        + name
        + "("
        + args
        + ") {\n"
        + _script_function(source, name)
        + "\n}"
        for name, args in [
            ("formShape", "plan"),
            ("fillFormFromPreset", "doc"),
            ("recalc", ""),
            ("updateStartGate", ""),
            ("mirrorTopStart", ""),
        ]
    )
    result = run_js(
        functions
        + r"""
const $=id=>root.querySelector('#'+id);
var S={status:{connected:true,re_state:'idle'},formable:true}, valid=false;
function setMode(mode) {S.mode=mode;} function setAcq(acq) {S.acq=acq;}
function setSelect(id,v) {$(id).value=v;} function setInvalid() {} function fmtSecs() {return '';}
function noDevicesNote() {} function renderCalibration() {} function showError() {}
function deviceRow(name) {const row=new Element('tr');row.textContent=name;return row;}
const composer=window.GEECS_SWEEP.create(root,()=>Promise.resolve(sample),recalc);
let cases=[];
for (const bad of [undefined,{trajectory:{kind:'unknown'}},{trajectory:{kind:'axes',axes:[{kind:'list',axis:'A',positions:42}]}}]) {
 $('devs').replaceChildren();
 fillFormFromPreset({devices:[{device:'Old'}],plan:{name:'sweep',kwargs:{sweep:good,shots_per_step:3}}});
 const pending=$('btn-start').disabled; await tick(); const before=$('btn-start').disabled;
 // Simulate DOM textContent clearing, which the real browser performs.
 $('devs').replaceChildren();
 fillFormFromPreset({devices:[{device:'New'}],plan:{name:'sweep',kwargs:{sweep:bad,shots_per_step:7}}});
 cases.push({pending,before,start:$('btn-start').disabled,save:$('btn-save-preset').disabled,shots:$('shots').value,device:$('devs').children[0].textContent,result:composer.result()});
}
console.log(JSON.stringify(cases));
"""
    )
    assert (
        result
        == [
            {
                "pending": False,
                "before": False,
                "start": True,
                "save": True,
                "shots": 7,
                "device": "New",
                "result": None,
            }
        ]
        * 3
    )


@pytest.mark.parametrize(
    ("mode", "eyebrow", "note_hidden"),
    [("count", "Count", False), ("sweep", "Sweep · trajectory", True)],
)
def test_count_mode_names_itself_and_says_it_moves_nothing(
    client: TestClient, mode, eyebrow, note_hidden
):
    """Count mode has no options of its own: a true heading and a note, no empty group."""
    html = client.get("/").text
    assert (
        '<span class="dim note" id="count-note" hidden>A count moves nothing: '
        "the shots above are the whole plan.</span>"
    ) in html
    assert "count's own options" not in html and 'id="count-options"' not in html
    _need_node()
    source = (_PKG / "static/scanner.js").read_text()
    harness = (
        "var els={};\n"
        "function $(id){return els[id]||(els[id]={hidden:false,textContent:'',"
        "querySelectorAll:function(){return [];}});}\n"
        "var S={};function setAcq(){}function lockOptimizerDevices(){}function recalc(){}\n"
        "function setMode(mode, silent){\n"
        + _script_function(source, "setMode")
        + "\n}\nsetMode(MODE, true);\n".replace("MODE", json.dumps(mode))
        + "console.log(JSON.stringify({eyebrow:$('plan-eyebrow').textContent,"
        "note:$('count-note').hidden}));"
    )
    result = subprocess.run(
        ["node", "-"], input=harness, text=True, capture_output=True, check=True
    )
    assert json.loads(result.stdout) == {"eyebrow": eyebrow, "note": note_hidden}


def test_add_device_is_the_kit_drawer_picker() -> None:
    """The device drawer's selection (toggle, shift-range, one Add) is GeecsKit.picker's.

    Its behaviour is pinned once, in GeecsWebTheme/tests/test_kit_picker.py;
    this page only says what the rows are and what Add does.
    """
    source = (_PKG / "static/scanner.js").read_text()
    assert "window.GeecsKit.picker({" in source and "onAdd: addDevices" in source
    assert "function pickDevice" not in source


def test_the_move_variable_picker_can_be_typed_into(client: TestClient) -> None:
    """Hundreds of settables behind a bare <select> is unusable; the picker filters as you type."""
    html = client.get("/").text
    assert '<input id="mv-var" list="mv-variables"' in html
    assert '<datalist id="mv-variables">' in html


def _settable_match(typed: str) -> str | None:
    """Resolve *typed* against a fixed settable list, through the page's own function."""
    _need_node()
    source = (_PKG / "static/scanner.js").read_text()
    harness = (
        "var S = {settables: ["
        "{name: 'U_S1H:Current', alias: 'Jet X'},"
        "{name: 'U_Hexapod:ypos'},"
        "{name: 'U_EMQ:Ch1', alias: 'shared'},"
        "{name: 'U_EMQ:Ch2', alias: 'shared'}]};\n"
        "function settableFor(name) {\n"
        + _script_function(source, "settableFor")
        + "\n}\nfunction settableMatch(text) {\n"
        + _script_function(source, "settableMatch")
        + "\n}\nvar m = settableMatch("
        + json.dumps(typed)
        + ");\nconsole.log(JSON.stringify(m ? m.name : null));"
    )
    result = subprocess.run(
        ["node", "-"], input=harness, text=True, capture_output=True, check=True
    )
    return json.loads(result.stdout)


def test_a_typed_variable_resolves_the_way_a_person_types_it() -> None:
    """The picker is an input now: pasted whitespace and the wrong case still name the variable.

    A <select> made those states unreachable; refusing them here would be a
    regression dressed as validation. Only the canonical name is ever sent.
    """
    assert _settable_match("U_S1H:Current") == "U_S1H:Current"
    assert (
        _settable_match("  U_S1H:Current ") == "U_S1H:Current"
    )  # pasted off a log line
    assert _settable_match("u_s1h:current") == "U_S1H:Current"
    assert _settable_match("U_S1H") is None  # a prefix is not a variable
    assert _settable_match("   ") is None


def test_the_alias_resolves_when_it_names_one_variable() -> None:
    """The alias is what the labels show and what operators say, so typing it has to work.

    An alias the DB has put on two variables names neither — the scanner
    refuses rather than guessing which magnet was meant.
    """
    assert _settable_match("Jet X") == "U_S1H:Current"
    assert _settable_match("jet x") == "U_S1H:Current"
    assert _settable_match("shared") is None


def test_start_confirms_the_scan_title_behind_a_checkbox(client: TestClient) -> None:
    """#1280: Start opens a title dialog prefilled from the description, toggled beside it."""
    html = client.get("/").text
    footer = html[html.index('id="submit"') : html.index('id="queue"')]
    footer = footer[footer.index("<footer>") :]
    assert '<input type="checkbox" id="confirm-title" checked>' in footer
    assert footer.index('id="confirm-title"') < footer.index('id="btn-start"')
    dialog = html[html.index('<dialog id="dlg-title"') :]
    dialog = dialog[: dialog.index("</dialog>")]
    for piece in ('id="title-box"', "data-dialog-close", 'id="do-title"'):
        assert piece in dialog, piece
    script = (_PKG / "static" / "scanner.js").read_text()
    confirm = script[script.index('$("do-title").addEventListener') :]
    confirm = confirm[: confirm.index("  });")]
    assert '$("desc").value = $("title-box").value' in confirm
    assert "startScan();" in confirm
    assert '$("btn-start").disabled' in confirm
    start = script[script.index('$("btn-start").addEventListener("click"') :]
    start = start[: start.index("  });")]
    assert 'if (!$("confirm-title").checked) { startScan(); return; }' in start


def test_queue_sections_and_add_to_queue_beside_start(client: TestClient) -> None:
    """#1281: Ongoing / Waiting / History, each a fold; Add to Queue appends and skips the title dialog."""
    html = client.get("/").text
    queue = html[html.index('id="queue"') :]
    queue = queue[: queue.index("</section>")]
    spots = [queue.index(f'id="{i}"') for i in ("q-run", "q-wait", "q-done")]
    assert spots == sorted(spots)
    for word in ("Ongoing", "Waiting", "History"):
        assert f">{word}</summary>" in queue, word
    assert queue.count('<details class="fold" open>') == 3
    footer = html[html.index('id="submit"') : html.index('id="queue"')]
    assert footer.index('id="btn-append"') < footer.index('id="btn-start"')
    script = (_PKG / "static" / "scanner.js").read_text()
    handler = script[script.index('$("btn-append").addEventListener') :]
    handler = handler[: handler.index("\n")]
    assert "startScan(true)" in handler and "dlg-title" not in handler
    assert "append: !!S.pendingAppend" in script
    # The running row's scan number arrives with the start document, after the
    # queue refresh: the progress handler redraws that one row.
    progress = script[script.index("function onProgressFrame(") :]
    progress = progress[: progress.index("\n  }\n")]
    assert 'section("q-run", [S.queue.running]' in progress
    assert 'p.state === "running" || p.state === "paused"' in script
    assert (
        '"/api/queue/" + encodeURIComponent(b.dataset.uid), { method: "DELETE" }'
        in script
    )
    # Replace clears every waiting item, so the prompt counts them (#1285 review M1)
    assert '". Clear all " + items.length + " waiting items' in script


def test_portal_links_name_this_scanners_experiment() -> None:
    """The portal browses every experiment on the share and takes the
    experiment as a query (its own default otherwise: the main experiment's),
    so an instance scanner's day and run links must carry its experiment or
    they land on the main experiment's day.  Both links go through
    ``portalHref``, which runs here under node: the query is appended and
    URL-encoded (a DB experiment name may hold spaces), and an empty
    experiment adds none.
    """
    script = (_PKG / "static" / "scanner.js").read_text()
    assert 'portalHref("/day/" + day)' in script
    assert 'portalHref("/run/" + encodeURIComponent(r.run_uids[0]))' in script
    # Any spacing or quoting of a bare `PORTAL + "/…"` link, not just the form this PR replaced.
    assert re.search(r"""PORTAL\s*\+\s*['"]/""", script) is None, (
        "a portal link built without the experiment"
    )
    _need_node()
    body = _script_function(script, "portalHref")
    harness = "\n".join(
        [
            'var PORTAL = "http://portal:8200", EXPERIMENT = "Second stand";',
            f"function portalHref(path) {{\n{body}\n}}",
            'var out = { day: portalHref("/day/2026-10-31"), run: portalHref("/run/abc") };',
            'EXPERIMENT = ""; out.bare = portalHref("/day/2026-10-31");',
            "console.log(JSON.stringify(out));",
        ]
    )
    out = subprocess.run(
        ["node", "-"], input=harness, capture_output=True, text=True, check=True
    )
    assert json.loads(out.stdout) == {
        "day": "http://portal:8200/day/2026-10-31?experiment=Second%20stand",
        "run": "http://portal:8200/run/abc?experiment=Second%20stand",
        "bare": "http://portal:8200/day/2026-10-31",
    }


def test_start_queue_sits_beside_clear_and_confirms_what_runs(
    client: TestClient,
) -> None:
    """#1290: Start queue is enabled only for a stopped, ready queue with items waiting."""
    html = client.get("/").text
    queue = html[html.index('id="queue"') :]
    footer = queue[queue.index("<footer>") : queue.index("</footer>")]
    assert footer.index('id="btn-start-queue"') < footer.index('id="btn-clear"')
    assert 'data-dialog-open="dlg-start-queue"' in footer
    assert "Start queue runs what waits, in order" in footer
    dialog = html[html.index('<dialog id="dlg-start-queue"') :]
    dialog = dialog[: dialog.index("</dialog>")]
    for piece in ('id="dlg-start-queue-first"', 'id="dlg-start-queue-rest"', "data-dialog-close", 'id="do-start-queue"'):  # fmt: skip
        assert piece in dialog, piece
    assert "A failed or stopped scan stops the queue" in dialog
    script = (_PKG / "static" / "scanner.js").read_text()
    handler = script[script.index('$("do-start-queue").addEventListener') :]
    handler = handler[: handler.index("  });")]
    assert 'verb("/api/queue/start", { operator: operator() }, refreshQueue)' in handler
    assert '"dlg-start-queue-first").textContent = q.waiting.length ? q.waiting[0].summary' in script  # fmt: skip
    # The enablement is the server's verdict (test_service's start-queue cases), relayed.
    assert 'var startable = verdict(st, "start_queue_blocker");' in script
    assert "function startQueueBlocker" not in script


def test_the_page_relays_the_servers_verdicts_and_derives_none() -> None:
    """B1: the now chip, the idle-only gates and Set to best read the status's verdicts."""
    script = (_PKG / "static" / "scanner.js").read_text()
    assert "var runKit = st.run_kit || K.unknown, runWord = st.run_word || \"unknown\";" in script  # fmt: skip
    assert 'setChip($("now-chip"), runKit, runWord);' in script
    assert 'return !verdict(S.status, "idle_blocker");' in script
    best = script[script.index('$("btn-set-best").disabled =') :]
    assert best.startswith('$("btn-set-best").disabled = !idle()')
    # no copy of the idle or start rule is left on the page
    assert 'st.connected && st.re_state === "idle"' not in script
    assert 'st.re_state !== "idle"' not in script


def test_a_verdict_the_status_does_not_carry_blocks_the_control() -> None:
    """An absent field (a scanner older than the page) blocks with a reload hint; null allows."""
    _need_node()
    script = (_PKG / "static" / "scanner.js").read_text()
    body = _script_function(script, "verdict")
    harness = "\n".join(
        [
            f"function verdict(st, field) {{\n{body}\n}}",
            "var f = 'idle_blocker';",
            "console.log(JSON.stringify({",
            "  absent: verdict({connected: true, re_state: 'idle'}, f),",
            "  allowed: verdict({idle_blocker: null}, f),",
            "  blocked: verdict({idle_blocker: 'a plan is running'}, f),",
            "  none: verdict(null, f),",
            "}));",
        ]
    )
    out = subprocess.run(["node", "-"], input=harness, capture_output=True, text=True, check=True)  # fmt: skip
    got = json.loads(out.stdout)
    assert "reload" in got["absent"]
    assert got["allowed"] == ""
    assert got["blocked"] == "a plan is running"
    assert got["none"] == "waiting for the manager"


def test_top_start_is_the_form_start(client: TestClient) -> None:
    """A Start in the Current panel's row, reachable without scrolling past the devices.

    One code path: its click is the form Start's click (title dialog,
    preflight, acknowledgement), and its gate is that button's, mirrored
    wherever the form Start's is written.
    """
    html = client.get("/").text
    now = html[html.index('id="now"') : html.index('id="submit"')]
    # At the far end of the row from Stop, and named apart from the form's Start.
    assert (
        now.index('id="btn-start-top"')
        < now.index('id="btn-pause"')
        < now.index('id="btn-stop"')
    )
    assert (
        '<button class="btn primary" type="button" id="btn-start-top" disabled>'
        "Start new scan</button>"
    ) in now
    script = (_PKG / "static" / "scanner.js").read_text()
    handler = script[script.index('$("btn-start-top").addEventListener') :]
    handler = handler[: handler.index("  });")]
    assert 'if (!$("btn-start").disabled) $("btn-start").click();' in handler
    assert "startScan" not in handler and "/api/" not in handler
    for name in ("updateStartGate", "startScan"):
        assert "mirrorTopStart();" in _script_function(script, name), name
