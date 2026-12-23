"""The interlocks choice on the page: it follows the server on a timer.

The page's own interlocks code and load-time calls are cut out of
``scanner.js`` and run under node with fake timers and a fake ``api``.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

_PAGE = r"""
var els = {}, timers = [], asked = 0, server = {enabled: true, state: "ok", running: "standard", saved: ["standard", "gas_jet"]};
var K = {ok: "ok"}, GATE_POLL_MS = 2000;
var document = {hidden: false, activeElement: null, addEventListener: function () {}};
var window = {GeecsKit: {confirm: function () { return {open: function () {}, close: function () {}}; }}};
function $(id) {
  return els[id] = els[id] || {value: "", options: [], on: {},
    addEventListener: function (ev, fn) { this.on[ev] = fn; },
    appendChild: function (o) { this.options.push(o); },
    set textContent(t) { this.text = t; this.options = []; }, get textContent() { return this.text; }};
}
function option(value) { return {value: value}; }
function operator() { return "ada"; }
function showError(text) { throw new Error(text); }
function api() { asked++; return Promise.resolve(JSON.parse(JSON.stringify(server))); }
function tickAges() {} function tickGate() {} function pollGate() {} function refreshScanTypes() {}
function setInterval(fn, ms) { timers.push({fn: fn, ms: ms}); }
function pass(ms) { timers.forEach(function (t) { if (t.ms <= ms) t.fn(); }); return settle(); }
function settle() { return new Promise(function (done) { setTimeout(done, 0); }); }
"""


def _page(steps: str) -> dict:
    """Run the page's interlocks code and its load-time calls, then *steps*, under node."""
    if not node_available():  # pragma: no cover
        pytest.skip("node is not installed")
    static = Path(__file__).resolve().parents[1] / "geecs_scanner" / "static"
    script = (static / "scanner.js").read_text()
    choice = re.search(r"\n  /\* The interlock configuration the server.*?(?=\n  /\* -+ now)", script, re.S)  # fmt: skip
    load = re.search(r"\n  setInterval\(tickAges.*?(?=\n  /\* -+ queue)", script, re.S)
    assert choice and load
    scan_types = re.compile(r"\n  function refreshScanTypes\(\) \{.*?\n  \}\n", re.S)
    code = _PAGE + scan_types.sub("\n", choice.group(0)) + load.group(0)
    code += f"\n(async function () {{ await settle(); {steps} }})();"
    out = subprocess.run(["node", "-"], input=code, text=True, capture_output=True, check=True)  # fmt: skip
    return json.loads(out.stdout)


def test_an_open_page_follows_a_switch_made_elsewhere() -> None:
    # the choice still has focus, as it does after this page's own switch
    out = _page("""document.activeElement = $("interlocks"); server.running = "gas_jet"; await pass(10000);
        console.log(JSON.stringify({value: $("interlocks").value, hint: $("interlocks-hint").textContent}));""")
    assert out == {"value": "gas_jet", "hint": "running: gas_jet"}


def test_no_tick_reads_while_a_switch_is_being_confirmed() -> None:
    out = _page("""var before = asked; $("interlocks").value = "gas_jet"; $("interlocks").on.change();
        await pass(10000); var during = asked - before; $("dlg-interlocks").on.close(); await pass(10000);
        console.log(JSON.stringify({during: during, after: asked - before}));""")
    assert out == {"during": 0, "after": 1}


def test_without_an_interlock_server_no_tick_reads() -> None:
    out = _page("""var first = asked; server = {enabled: false}; await pass(10000);
        var off = asked; await pass(10000); await pass(10000);
        console.log(JSON.stringify({told: off - first, after: asked - off}));""")
    assert out == {"told": 1, "after": 0}
