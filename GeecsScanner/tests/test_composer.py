"""Exercise editor state transitions and deferred rendering using the real scripts."""

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

STATIC = Path(__file__).resolve().parents[1] / "geecs_scanner/static"

# Only DOM operations used by these components; no imitation of their logic.
DOM = r"""
class Element {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {}; this.dataset = {}; this.value = ''; this.open = false; }
  setAttribute(k,v) {this.attrs[k] = String(v); if (k.startsWith('data-')) this.dataset[k.slice(5).replace(/-([a-z])/g,(_,c)=>c.toUpperCase())] = String(v);}
  appendChild(n) { n.parent = this; this.children.push(n); return n; }
  replaceChildren() {this.children = []; this.textContent = '';}
  addEventListener() {}
  querySelector(s) {
    for (const c of this.children) { if ((s[0] === '[' && Object.hasOwn(c.attrs,s.slice(1,-1))) || c.tagName === s.toUpperCase()) return c; const found = c.querySelector(s); if (found) return found; }
    return null;
  }
  closest(s) {return s === 'details' ? disclosure : null;}
}
const document = {createElement: t=>new Element(t), createElementNS: (_,t)=>new Element(t), createTextNode: t=>{const n=new Element('text'); n.textContent=t; return n;}};
const disclosure = new Element('details'), elements = {};
const root = {querySelector: s=>elements[s] || (elements[s]=new Element('div')), querySelectorAll: ()=>[], addEventListener() {}};
const window = {};
let timers = new Map(), nextTimer = 0;
function setTimeout(fn) { timers.set(++nextTimer,fn); return nextTimer; }
function clearTimeout(id) {timers.delete(id);}
async function tick() {const first = timers.entries().next().value; if(first) {timers.delete(first[0]); first[1]();} await new Promise(setImmediate);}
const sample = {total_steps:2, sampled:false, indices:[0,1], axes:[{axis:'A',relative:false,positions:[1,2]}]};
const good = {trajectory:{kind:'axes',axes:[{kind:'list',axis:'A',positions:[1,2]}]}};
"""


def run_js(body):
    if not node_available():
        pytest.skip("Node is not installed")
    script = (
        DOM
        + (STATIC / "si-number.js").read_text()
        + (STATIC / "trajectory-view.js").read_text()
        + (STATIC / "sweep-composer.js").read_text()
    )
    result = subprocess.run(
        ["node", "-"],
        input=script
        + "\n(async()=>{\n"
        + body
        + "\n})().catch(e=>{console.error(e);process.exitCode=1});",
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_bad_load_discards_prior_result_and_cancels_pending_preview():
    result = run_js("""
let pending = [], signals = [];
const c = window.GEECS_SWEEP.create(root, (p,s)=>{signals.push(s); return new Promise(resolve=>pending.push(resolve));}, ()=>{});
c.load(good); await tick(); pending.shift()(sample); await new Promise(setImmediate);
const hadResult = !!c.result();
let failures=[];
for (const bad of [undefined,{trajectory:{kind:'unknown'}},{trajectory:{kind:'axes',axes:[{kind:'list',axis:'A',positions:42}]}}]) {
 c.load(good); await tick(); const old = pending.shift();
 try {c.load(bad);} catch(e) { failures.push(e.message); }
 old(sample); await new Promise(setImmediate);
 if (c.result() !== null) throw new Error('stale result survived');
 try {c.value(); throw new Error('old trajectory survived');} catch(e) {if(e.message==='old trajectory survived') throw e;}
}
console.log(JSON.stringify({hadResult, failures, aborted: signals.every(s=>s.aborted), timers: timers.size}));
""")
    assert result["hadResult"] and len(result["failures"]) == 3
    assert result["aborted"] and result["timers"] == 0


def test_busy_preview_retries_twice_then_stops_with_visible_message():
    result = run_js("""
let calls=0;
const c=window.GEECS_SWEEP.create(root,()=>{calls++;const e=new Error('busy');e.status=409;return Promise.reject(e);},()=>{});
c.load(good); await tick(); await tick(); await tick();
console.log(JSON.stringify({calls,timers:timers.size,message:elements['#sweep-message'].textContent,value:c.value()}));
""")
    assert result["calls"] == 3 and result["timers"] == 0
    assert "Preview queue busy" in result["message"]
    assert result["value"]["trajectory"]["axes"][0]["positions"] == [1, 2]


def test_point_table_builds_only_when_open_and_uses_latest_result():
    result = run_js("""
const plots=new Element('div'), table=new Element('div');
window.GEECS_TRAJECTORY.render(plots,table,sample); const collapsed=table.children.length;
const latest={...sample,indices:[10,11]}; window.GEECS_TRAJECTORY.render(plots,table,latest);
disclosure.open=true; disclosure.ontoggle();
const count=table.children.length, first=table.children[0].querySelector('td').textContent;
disclosure.ontoggle();
console.log(JSON.stringify({collapsed,count,first,after:table.children.length}));
""")
    assert result == {"collapsed": 0, "count": 1, "first": "11", "after": 1}


def test_step_and_points_convert_both_ways_and_snap():
    """A range axis's step is the points said another way; an uneven step snaps."""
    result = run_js("""
const G = window.GEECS_SWEEP;
console.log(JSON.stringify({
  even: G.stepToPoints(0, 1, 0.1),
  uneven: G.stepToPoints(0, 1, 0.3),
  negative_step: G.stepToPoints(0, 1, -0.25),
  descending: G.stepToPoints(5, 1, 1),
  too_big: G.stepToPoints(0, 1, 5),
  same: G.stepToPoints(2, 2, 0.5),
  zero: G.stepToPoints(0, 1, 0),
  blank: G.stepToPoints(0, 1, ''),
  back: G.pointsToStep(0, 1, 11),
  back_desc: G.pointsToStep(5, 1, 5),
  one: G.pointsToStep(0, 1, 1),
  same_back: G.pointsToStep(2, 2, 7),
  fraction: G.pointsToStep(0, 1, 2.5),
  text: [G.stepText(G.pointsToStep(0, 0.3, 4)), G.stepText(1/3), G.stepText(null)],
}));
""")
    assert result["even"] == {"num": 11, "step": 0.1}
    # 1 / 0.3 = 3.33 → 4 points, so the step runs at 1/3
    assert result["uneven"]["num"] == 4
    assert result["uneven"]["step"] == pytest.approx(1 / 3)
    assert result["negative_step"] == {"num": 5, "step": 0.25}
    # the direction is start → stop, whatever sign was typed
    assert result["descending"] == {"num": 5, "step": -1}
    assert result["too_big"] == {"num": 1, "step": None}
    assert result["same"] == {"num": 1, "step": None}
    assert result["zero"] is None and result["blank"] is None
    assert result["back"] == pytest.approx(0.1)
    assert result["back_desc"] == -1
    assert result["one"] is None and result["fraction"] is None
    assert result["same_back"] == 0
    assert result["text"] == ["0.1", "0.3333333333", ""]


# Event plumbing for the composer's own listeners: the root's handlers
# captured, attribute-value selectors and closest() over the stub's parents.
EVENTS = r"""
const listeners = {};
root.addEventListener = (t, fn) => { listeners[t] = fn; };
const plainQuery = Element.prototype.querySelector;
Element.prototype.querySelector = function (s) {
  const m = /^\[([\w-]+)="([^"]*)"\]$/.exec(s);
  if (!m) return plainQuery.call(this, s);
  for (const c of this.children) { if (c.attrs[m[1]] === m[2]) return c; const f = c.querySelector(s); if (f) return f; }
  return null;
};
Element.prototype.closest = function (s) {
  if (s === 'details') return disclosure;
  const m = /^\[([\w-]+)\]$/.exec(s);
  for (let n = this; n; n = n.parent) if (m && Object.hasOwn(n.attrs, m[1])) return n;
  return null;
};
const c = window.GEECS_SWEEP.create(root, () => new Promise(() => {}), () => {});
c.load({trajectory:{kind:'axes',combine:'zip',snake:false,axes:[{kind:'range',axis:'A',relative:false,start:0,stop:1,num:11}]}});
const row = elements['#sweep-axes'].children[0];
const f = k => row.querySelector('[data-field="' + k + '"]');
const hint = () => row.querySelector('[data-step-hint]').textContent;
function type(k, v) { const el = f(k); el.value = v; listeners.input({target: el}); }
function leave(k) { listeners.change({target: f(k)}); }
const seen = {};
"""


def test_typing_a_step_sets_points_and_is_never_submitted():
    """The step reaches the payload only as its point count; the snap is shown."""
    result = run_js(
        EVENTS
        + """
seen.initial = f('step').value;
type('step', '0.3');
seen.snap = {num: f('num').value, step: f('step').value, hint: hint()};
leave('step'); seen.left = f('step').value;
seen.payload = c.value();
console.log(JSON.stringify(seen));
"""
    )
    assert result["initial"] == "0.1"
    assert result["snap"]["num"] == 4 and result["snap"]["step"] == "0.3"
    assert result["snap"]["hint"].startswith("Snapped to 0.3333333333")
    assert result["left"] == "0.3333333333"
    axis = result["payload"]["trajectory"]["axes"][0]
    assert axis == {
        "axis": "A",
        "relative": False,
        "kind": "range",
        "start": 0,
        "stop": 1,
        "num": 4,
    }


def test_si_prefixes_reach_the_payload_as_numbers():
    """Start, stop and step take SI prefixes (list entries: test_trajectory); a unit is refused."""
    result = run_js(
        EVENTS
        + """
type('start', '1m'); type('stop', '3m'); type('step', '500u');
seen.range = {num: f('num').value, payload: c.value()};
type('stop', '3 ms');
try { c.value(); seen.unit = 'sent'; } catch (e) { seen.unit = e.message; }
console.log(JSON.stringify(seen));
"""
    )
    assert result["range"]["num"] == 5
    axis = result["range"]["payload"]["trajectory"]["axes"][0]
    assert (axis["start"], axis["stop"], axis["num"]) == (0.001, 0.003, 5)
    assert "enter a finite number" in result["unit"]


def test_start_or_stop_keeps_whichever_was_typed_last():
    """A typed step survives a new stop; typed points survive it too."""
    result = run_js(
        EVENTS
        + """
type('step', '0.5'); type('stop', '10');
seen.keep_step = {num: f('num').value, step: f('step').value};
type('num', '3'); type('stop', '4');
seen.keep_points = {num: f('num').value, step: f('step').value};
type('start', ''); type('step', '1');
seen.blank_start = {num: f('num').value, hint: hint()};
type('start', '0'); type('step', '0.1'); type('start', '');
seen.blank_kept = {step: f('step').value, num: f('num').value, hint: hint()};
type('start', '2');
seen.recovered = {step: f('step').value, num: f('num').value};
console.log(JSON.stringify(seen));
"""
    )
    assert result["keep_step"] == {"num": 21, "step": "0.5"}
    assert result["keep_points"] == {"num": "3", "step": "2"}
    assert result["blank_start"] == {
        "num": "3",
        "hint": "Enter start and stop first; points unchanged.",
    }
    # a typed step survives a moment of blank start, then drives the points
    assert result["blank_kept"] == {
        "step": "0.1",
        "num": 41,
        "hint": "Enter start and stop first; points unchanged.",
    }
    assert result["recovered"] == {"step": "0.1", "num": 21}


def test_random_order_rides_the_payload_and_a_bad_seed_is_refused():
    result = run_js(
        EVENTS
        + """
const random = {trajectory:{kind:'axes',combine:'product',snake:false,axes:[
  {kind:'range',axis:'A',relative:false,start:0,stop:1,num:3},
  {kind:'list',axis:'B',relative:false,positions:[1,2]}]}, order:'random', seed:42};
c.load(random); seen.loaded = c.value();
c.load(Object.assign({}, random, {seed: undefined})); seen.drawn = c.value();
c.load({trajectory: random.trajectory}); seen.authored = c.value();
for (const bad of ['-1', '1.5', '4294967296']) {
  try { c.load(Object.assign({}, random, {seed: bad})); c.value(); seen[bad] = 'accepted'; }
  catch (e) { seen[bad] = e.message; }
}
// Text a number field cannot parse reads as "" with validity.badInput set.
const own = new Map();
Element.prototype.addEventListener = function (t, fn) { own.set(this, Object.assign(own.get(this) || {}, {[t]: fn})); };
const c2 = window.GEECS_SWEEP.create(root, () => new Promise(() => {}), () => {});
c2.load(random);
const seedField = elements['#sweep-seed'];
seedField.value = ''; seedField.validity = {badInput: true}; own.get(seedField).input.call(seedField);
try { c2.value(); seen.badInput = 'accepted'; } catch (e) { seen.badInput = e.message; }
// A re-render keeps what the operator typed while the field cannot parse it.
seedField.value = '1e'; const combineField = elements['#sweep-combine']; combineField.value = 'zip';
own.get(combineField).change.call(combineField); seen.kept = seedField.value;
seedField.value = ''; seedField.validity = {badInput: false}; own.get(seedField).input.call(seedField);
seen.cleared = c2.value();
console.log(JSON.stringify(seen));
"""
    )
    assert result["badInput"].startswith("Seed:")
    assert result["kept"] == "1e"
    assert "seed" not in result["cleared"]
    assert result["loaded"]["order"] == "random" and result["loaded"]["seed"] == 42
    assert result["drawn"]["order"] == "random" and "seed" not in result["drawn"]
    assert "order" not in result["authored"] and "seed" not in result["authored"]
    for bad in ("-1", "1.5", "4294967296"):
        assert result[bad].startswith("Seed:"), bad


def test_a_picked_variable_seeds_only_an_absolute_range_start_or_a_center():
    result = run_js(
        """
const k = window.GEECS_SWEEP.seedKey, spiral = [['x_center'],['y_center'],['dr']], x2x = [['start'],['stop'],['num']];
console.log(JSON.stringify({
  range: k({kind:'range', relative:false}, false, 0, spiral),
  relative: k({kind:'range', relative:true}, false, 0, spiral),
  list: k({kind:'list', relative:false}, false, 0, spiral),
  log: k({kind:'log', relative:false}, false, 0, spiral),
  x: k({relative:false}, true, 0, spiral),
  y: k({relative:false}, true, 1, spiral),
  relativeCenter: k({relative:true}, true, 0, spiral),
  x2x: k({relative:false}, true, 0, x2x),
}));
"""
    )
    assert result == {
        "range": "start",
        "relative": None,
        "list": None,
        "log": None,
        "x": "x_center",
        "y": "y_center",
        "relativeCenter": None,
        "x2x": None,
    }


def test_the_now_poll_runs_only_with_a_readback_and_never_keeps_node_alive():
    result = run_js(
        """
const started = [];
globalThis.setInterval = (fn, ms) => { started.push(ms); return 1; };
document.addEventListener = (t) => { started.push(t); };
window.GEECS_SWEEP.create(root, () => new Promise(() => {}), () => {});
const without = started.length;
window.GEECS_SWEEP.create(root, () => new Promise(() => {}), () => {}, () => null);
console.log(JSON.stringify({without, with: started}));
"""
    )
    assert result["without"] == 0
    assert result["with"] == [2000, "visibilitychange"]


def test_center_out_takes_its_center_from_now_and_keeps_a_typed_one():
    result = run_js(
        """
globalThis.setInterval = () => 1; document.addEventListener = () => {};
const own = new Map(), seen = {}, root_listeners = {};
root.addEventListener = (t, fn) => { root_listeners[t] = fn; };
const plainQuery = Element.prototype.querySelector;
Element.prototype.querySelector = function (s) {
  const m = /^\[([\w-]+)="([^"]*)"\]$/.exec(s);
  if (!m) return plainQuery.call(this, s);
  for (const ch of this.children) { if (ch.attrs[m[1]] === m[2]) return ch; const f = ch.querySelector(s); if (f) return f; }
  return null;
};
Element.prototype.closest = function (s) {
  if (s === 'details') return disclosure;
  const m = /^\[([\w-]+)\]$/.exec(s);
  for (let n = this; n; n = n.parent) if (m && Object.hasOwn(n.attrs, m[1])) return n;
  return null;
};
Element.prototype.addEventListener = function (t, fn) { own.set(this, Object.assign(own.get(this) || {}, {[t]: fn})); };
const c = window.GEECS_SWEEP.create(root, () => new Promise(() => {}), () => {},
  (name) => name === 'Pseudo' ? null : Promise.resolve({ok: true, value: name === 'A' ? 2.375 : 9}));
const zip = {trajectory:{kind:'axes',combine:'zip',snake:false,axes:[
  {kind:'range',axis:'A',relative:false,start:0,stop:4,num:5},
  {kind:'range',axis:'B',relative:false,start:0,stop:8,num:5}]}};
c.load(Object.assign({}, zip, {order:'center_out', center:1.5}));
seen.loaded = c.value();
c.load(zip);
const box = elements['#sweep-center-out'], centre = elements['#sweep-center'];
box.checked = true; own.get(box).change.call(box);
await new Promise(setImmediate); await new Promise(setImmediate);
seen.seeded = c.value(); seen.field = centre.value;
centre.value = '3'; own.get(centre).input.call(centre);
seen.typed = c.value();
box.checked = false; own.get(box).change.call(box);
seen.off = c.value();
c.load(Object.assign({}, zip, {trajectory: Object.assign({}, zip.trajectory, {combine:'product'}), order:'center_out', center:0}));
try { c.value(); seen.grid = 'accepted'; } catch (e) { seen.grid = e.message; }
seen.gridBox = box.disabled;
// A new axis-1 variable with no reading clears an auto-filled centre.
c.load(zip); box.checked = true; own.get(box).change.call(box);
await new Promise(setImmediate); await new Promise(setImmediate);
const row = elements['#sweep-axes'].children[0], ax = row.querySelector('[data-field="axis"]');
const before = centre.value;
ax.value = 'Pseudo'; root_listeners.input({target: ax}); root_listeners.change({target: ax});
await new Promise(setImmediate); await new Promise(setImmediate);
seen.before = before; seen.after = centre.value;
try { c.value(); seen.stale = 'accepted'; } catch (e) { seen.stale = e.message; }
console.log(JSON.stringify(seen));
"""
    )
    assert result["loaded"]["order"] == "center_out"
    assert result["loaded"]["center"] == 1.5
    assert result["seeded"]["order"] == "center_out"
    assert result["seeded"]["center"] == 2.375 and result["field"] == 2.375
    assert result["typed"]["center"] == 3
    assert "order" not in result["off"] and "center" not in result["off"]
    assert result["grid"].startswith("Centre-out is for one axis")
    assert result["gridBox"] is False
    assert result["before"] == 2.375 and result["after"] == ""
    assert result["stale"].startswith("Centre:")
