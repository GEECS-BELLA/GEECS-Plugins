"""The All devices page: every device of the scanner's list, on EPICS or LabVIEW; a look-up that says when it has none."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from geecs_web_theme.testing import node_available

from geecs_configurator.app import create_app
from geecs_configurator.settings import Settings

_JS = Path(__file__).resolve().parents[1] / "geecs_configurator/static/all-devices.js"


@pytest.fixture
def scanned(root: Path) -> TestClient:
    settings = Settings(configs_root=root, experiment="Bench", scanner_url="http://scanner.test")  # fmt: skip
    with TestClient(create_app(settings)) as c:
        yield c


def test_the_rail_opens_it_first_and_the_experiment_picker_keeps_it(scanned: TestClient) -> None:  # fmt: skip
    page = scanned.get("/?experiment=Bench&view=devices").text
    nav = page[page.index('<aside class="rail">') : page.index("</aside>")]
    assert re.findall(r">([^<]+)</a>", nav)[0] == "All devices"
    assert re.findall(r'href="([^"]*)" aria-current="page"', nav) == ["/?experiment=Bench&amp;view=devices"]  # fmt: skip
    assert '<input type="hidden" name="view" value="devices">' in page
    assert 'id="devices"' in page and page.index(
        "/static/setup-devices.js"
    ) < page.index("/static/all-devices.js")
    assert ">Files<" not in page and "Everything you can configure" not in page
    # another page's rail links it, and loads nothing of it
    other = scanned.get("/?experiment=Bench&kind=setup").text
    assert ">All devices</a>" in other and "all-devices.js" not in other


def test_labview_devices_named_in_a_panel_open_it_on_those(scanned: TestClient) -> None:
    page = scanned.get("/?experiment=Bench&kind=setup").text
    assert 'view=devices&amp;only=gateway">LabVIEW devices</a>' in page
    page = scanned.get("/?experiment=Bench&view=devices&only=gateway").text
    assert 'data-start="gateway"' in page
    assert re.findall(r'data-only="(\w*)"[^>]*aria-pressed="true"', page) == ["gateway"]
    assert 'data-start=""' in scanned.get("/?view=devices&only=%22x").text


def test_without_a_scanner_it_says_so(client: TestClient) -> None:
    page = client.get("/?experiment=Bench&view=devices").text
    assert "no scanner is configured for Bench" in page and "all-devices.js" not in page


_PAGE = r"""
function el(tag) {
  const n = { tagName: tag.toUpperCase(), children: [], attrs: {}, on: {}, value: "", _t: "", hidden: false, disabled: false, dataset: {},
    setAttribute(k, v) { this.attrs[k] = String(v); }, removeAttribute(k) { delete this.attrs[k]; },
    appendChild(c) { this.children.push(c); return c; }, removeChild(c) { this.children = this.children.filter((x) => x !== c); },
    addEventListener(k, fn) { this.on[k] = fn; },
    get firstChild() { return this.children[0] || null; },
    get textContent() { return this._t + this.children.map((c) => c.textContent).join("|"); }, set textContent(v) { this._t = String(v); this.children = []; } };
  return n;
}
const walk = (n, f, out = []) => { if (f(n)) out.push(n); n.children.forEach((c) => walk(c, f, out)); return out; };
const nodes = {}, picks = [["", "All"], ["native", "EPICS"], ["gateway", "LabVIEW"]].map(([only, label]) => Object.assign(el("button"), { dataset: { only, label } }));
global.document = { createElement: el, getElementById: (i) => (i === "devices" ? null : nodes[i] || (nodes[i] = el("div"))), querySelectorAll: () => picks };
const A = require(process.argv[1]), LIST = JSON.parse(require("fs").readFileSync(0, "utf8")), host = el("div");
const names = () => walk(host, (n) => (n.attrs.class || "") === "mono name").map((n) => n.textContent);
const note = () => (nodes["dev-note"].hidden ? "" : nodes["dev-note"].textContent);
const opener = (name) => walk(host, (n) => (n.attrs["aria-label"] || "").indexOf(name + ",") === 0)[0];
let answer = null, asked = [];
const call = (m, p) => { asked.push([m, p]); return answer instanceof Error ? Promise.reject(answer) : Promise.resolve(answer); };
const read = async (a) => { answer = a; await nodes["dev-again"].on.click(); };
(async () => {
  const out = {};
  answer = { status: 502, body: { detail: "the scanner did not answer: refused" } };
  const first = A.start(host, call, "?experiment=Bench", "");
  picks[1].on.click(); out.early = picks.map((b) => b.attrs["aria-pressed"]); picks[0].on.click();
  await first;
  out.down = [host.textContent, note(), nodes["dev-again"].disabled];
  await read({ status: 200, body: LIST });
  out.all = [names(), picks.map((b) => b.textContent), note(), nodes["dev-count"].textContent];
  out.rows = walk(host, (n) => n.tagName === "TR" && n.children[0].attrs.class === "mono name").map((n) => n.textContent);
  picks[2].on.click(); out.labview = [names(), picks.map((b) => b.attrs["aria-pressed"]), nodes["dev-count"].textContent];
  picks[0].on.click(); nodes["dev-find"].value = " CAMERA  uc "; nodes["dev-find"].on.input(); out.found = names();
  nodes["dev-find"].value = "zz"; nodes["dev-find"].on.input(); out.none = [host.textContent, picks[0].textContent];
  nodes["dev-find"].value = ""; nodes["dev-find"].on.input();
  out.closed = walk(host, (n) => n.attrs.class === "vars").length;
  opener("U_S1H").on.click();
  out.open = walk(host, (n) => n.attrs.class === "vars").map((t) => t.children[1].children.map((r) => r.children.map((c) => c.textContent)));
  await read({ status: 200, body: Object.assign({}, LIST, { complete: false, detail: "the GEECS DB did not answer" }) });
  out.partial = [names().length, note(), walk(host, (n) => n.attrs.class === "vars").length];
  const other = JSON.parse(JSON.stringify(LIST)); other.devices[2].trigger_by_gateway = true; delete other.devices[1].variables[0].scan_as;
  await read({ status: 200, body: other }); opener("UC_New").on.click();
  out.scan = walk(host, (n) => n.attrs.class === "vars").map((t) => t.children[1].children[0].children[4].textContent);
  opener("UC_New").on.click(); await read({ status: 200, body: Object.assign({}, LIST, { complete: false }) });
  await read(new Error("gone")); out.lost = [names().length, note()];
  await read({ status: 200, body: { devices: [], complete: true, detail: "" } }); out.empty = [host.textContent, note()];
  await read({ status: 200, body: { devices: [], complete: false, detail: "no source read" } }); out.unread = [host.textContent, note()];
  out.asked = asked.length; out.first = asked[0];
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _var(name: str, **over: object) -> dict:
    return {"name": name, "spellings": [], "label": name, "alias": "", "units": "", "kind": "number", "integer": False, "min": None, "max": None, "options": [], "reads": [], "writable": False, "set_as": None, "scan_as": None, "readback_pv": "p", **over}  # fmt: skip


LIST = {"complete": True, "detail": "", "devices": [
    {"name": "UC_Cam", "source": "gateway", "family": "Point Grey Camera", "description": "", "connected": None, "variables": []},
    {"name": "UC_New", "source": "native", "family": "ad_camera", "description": "pump camera", "connected": False, "variables": [_var("gain")]},
    {"name": "U_S1H", "source": "native", "family": "supply", "description": "steering", "connected": True, "variables": [
        _var("current", units="A", set_as="current_sp"), _var("current_sp", units="A", min=-5.0, max=5, writable=True, label="setpoint", alias="S1", scan_as="current"),
        _var("mode", kind="choice", options=["off", "on"], writable=True), _var("reset", kind="choice", writable=True, readback_pv=None),
        _var("fault", integer=True, min=0, max=1, reads=["ok", "tripped"]), _var("output", integer=True, min=0, max=1, reads=None, writable=True),
    ]},
]}  # fmt: skip


@pytest.fixture(scope="module")
def page() -> dict:
    if not node_available():  # pragma: no cover - CI and dev machines have it
        pytest.skip("node not available")
    done = subprocess.run(["node", "-e", _PAGE, str(_JS)], input=json.dumps(LIST), text=True, capture_output=True, timeout=30)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_every_device_is_listed_with_where_it_runs(page: dict) -> None:
    assert page["first"] == ["GET", "/api/device-list?experiment=Bench"]
    assert page["all"] == [["UC_Cam", "UC_New", "U_S1H"], ["All 3", "EPICS 2", "LabVIEW 1"], "", ""]  # fmt: skip
    assert [r.rsplit("|", 1)[0] for r in page["rows"]] == [
        "UC_Cam|LabVIEW|Point Grey Camera||not known",
        "UC_New|EPICS|ad_camera|pump camera|disconnected",
        "U_S1H|EPICS|supply|steering|connected",
    ]


def test_find_and_the_two_kinds_narrow_it(page: dict) -> None:
    assert page["labview"] == [["UC_Cam"], ["false", "false", "true"], "1 of 3 shown"]
    assert page["found"] == ["UC_Cam", "UC_New"]
    assert page["early"] == ["false", "true", "false"]  # pressed while the list is read
    assert "No device matches" in page["none"][0] and page["none"][1] == "All 3"


def test_a_device_opens_to_its_variables(page: dict) -> None:
    assert page["closed"] == 0
    assert page["open"] == [[
        ["current", "", "a number · A", "through current_sp", "yes"],
        ["current_sp", "setpoint · S1", "a number · A", "a number · -5 to 5 A", "as current"],
        ["mode", "", "one of: off, on", "one of: off, on", "no"],
        ["reset", "", "not read", "one of its states, by name", "no"],
        ["fault", "", "one of: ok, tripped", "not set", "no"],
        ["output", "", "its state's name, or 0 or 1: which it reads as is not known now", "a whole number · 0 to 1", "no"],
    ]]  # fmt: skip


def test_the_scan_column_claims_nothing_it_does_not_know(page: dict) -> None:
    """An older scanner's list says nothing of scans; a device on its way to EPICS is scanned by its GEECS names."""
    assert page["scan"] == ["not known", "by its LabVIEW name"]


def test_what_could_not_be_read_is_said_and_the_last_list_stays(page: dict) -> None:
    text, note, off = page["down"]
    assert "could not be read" in text and "refused" in text and not note and not off
    n, note, still_open = page["partial"]
    assert (
        n == 3
        and "incomplete" in note
        and "where one runs" in note
        and "the GEECS DB did not answer" in note
    )
    assert still_open == 1  # a device left open is open in the list read again
    # the list last read was a partial one, and still says so
    assert page["lost"][0] == 3 and "as last read" in page["lost"][1] and "incomplete" in page["lost"][1]  # fmt: skip
    assert "The scanner lists none" in page["empty"][0] and page["empty"][1] == ""
    # nothing read is not "none"
    assert (
        "lists none" not in page["unread"][0] and "no source read" in page["unread"][1]
    )
