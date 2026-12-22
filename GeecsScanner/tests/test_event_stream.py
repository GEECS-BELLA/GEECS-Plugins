"""The page's event stream recovers by itself, and one handler cannot stop it.

A browser's EventSource resumes a dropped stream on its own, but gives up
for good on a non-200 answer and never notices a connection that died
silently; a page left so froze on its last frame (Stop greyed, the shot
counter still) while another browser carried on. ``event-stream.js``
opens a new EventSource for both, with backoff, and says so.
"""

import json
import subprocess
from pathlib import Path

import pytest
from geecs_web_theme.testing import node_available

ROOT = Path(__file__).resolve().parents[1] / "geecs_scanner"
SCRIPT = ROOT / "static/event-stream.js"

# A fake EventSource and a hand-driven clock: tick(ms) runs what is due.
HARNESS = (
    r"""
var window = {};
var T = 0, timers = [], nextId = 1, made = [], errors = [], states = [], opens = [];
function setT(fn, ms) { var id = nextId++; timers.push({id: id, at: T + ms, fn: fn}); return id; }
function clearT(id) { timers = timers.filter(function (t) { return t.id !== id; }); }
function setI(fn, ms) { var id = nextId++; timers.push({id: id, at: T + ms, fn: fn, every: ms}); return id; }
function tick(ms) {
  var end = T + ms;
  for (;;) {
    var due = timers.filter(function (t) { return t.at <= end; }).sort(function (a, b) { return a.at - b.at; })[0];
    if (!due) break;
    T = due.at;
    if (due.every) due.at += due.every; else clearT(due.id);
    due.fn();
  }
  T = end;
}
var autoOpen = false;  // a server that answers the headers at once
function FakeES(url) {
  this.url = url; this.readyState = 0; this.closed = false; this.l = {}; made.push(this);
  var me = this; if (autoOpen) setT(function () { if (!me.closed) me.opened(); }, 0);
}
FakeES.prototype.addEventListener = function (n, f) { this.l[n] = f; };
FakeES.prototype.alive = function () { this.emit("status", {}); };
FakeES.prototype.close = function () { this.closed = true; this.readyState = 2; };
FakeES.prototype.emit = function (n, data) { this.l[n]({data: JSON.stringify(data)}); };
FakeES.prototype.opened = function () { this.readyState = 1; this.onopen(); };
"""
    + SCRIPT.read_text()
    + r"""
var M = window.GEECS_STREAM;
var got = [];
function start(handlers) {
  return M.open("/api/events", handlers || {
    status: function (ev) { got.push("status"); },
    progress: function (ev) { throw new Error("a sound the browser refused"); },
    console: function (ev) { got.push("console"); },
  }, {
    EventSource: FakeES, setTimeout: setT, clearTimeout: clearT, setInterval: setI,
    clearInterval: clearT, now: function () { return T; },
    log: function (e) { errors.push(String(e.message)); },
    onState: function (s, info) { states.push([s, info.attempt || 0, info.inMs]); },
    onOpen: function (fresh) { opens.push(fresh); },
  });
}
"""
)


def run(body: str) -> dict:
    """Run ``body`` after the harness in node and return its printed JSON."""
    if not node_available():
        pytest.skip("Node is not installed")
    result = subprocess.run(
        ["node", "-"],
        input=HARNESS + body,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_one_handlers_exception_never_stops_the_others() -> None:
    out = run(
        """
start(); var es = made[0]; es.opened();
es.emit("progress", {}); es.emit("status", {}); es.emit("progress", {}); es.emit("console", {});
console.log(JSON.stringify({got, errors, made: made.length}));
"""
    )
    assert out["got"] == ["status", "console"]
    assert out["errors"] == ["a sound the browser refused"] * 2
    assert out["made"] == 1


def test_a_stream_the_browser_closed_is_reopened_with_backoff() -> None:
    out = run(
        """
start(); made[0].opened();
made[0].readyState = 2; made[0].onerror();       // a 502: the browser gives up
var before = made.length; tick(999); var early = made.length; tick(1);
var second = made.length;
made[1].readyState = 2; made[1].onerror();       // and again: twice as long
tick(1999); var early2 = made.length; tick(1);
made[2].opened(); made[2].alive();
console.log(JSON.stringify({before, early, second, early2, after: made.length,
  states, opens, firstClosed: made[0].closed, delays: [M.delay(1), M.delay(2), M.delay(3), M.delay(10)]}));
"""
    )
    assert (out["before"], out["early"], out["second"]) == (1, 1, 2)
    assert (out["early2"], out["after"]) == (2, 3)
    assert out["firstClosed"] is True
    assert out["states"] == [
        ["open", 0, None],
        ["reconnecting", 1, 1000],
        ["reconnecting", 2, 2000],
        ["open", 0, None],
    ]
    # Every open of a new EventSource is fresh: no Last-Event-ID resume.
    assert out["opens"] == [True, True]
    assert out["delays"] == [1000, 2000, 4000, 30000]


def test_a_silent_stream_is_replaced_once_no_frame_arrives() -> None:
    out = run(
        """
start(); made[0].opened();
for (var i = 0; i < 20; i++) { tick(1000); made[0].emit("status", {}); }   // a live stream: kept
var live = made.length;
tick(M.STALE_MS + 3000);                         // a dead TCP connection: no frame, no error
var replaced = made.length > 1 && made[0].closed;
console.log(JSON.stringify({live, replaced, states}));
"""
    )
    assert out["live"] == 1
    assert out["replaced"] is True
    assert out["states"] == [["open", 0, None], ["reconnecting", 1, 1000]]


def test_the_browsers_own_retry_is_shown_and_its_resume_is_not_fresh() -> None:
    out = run(
        """
start(); made[0].opened();
made[0].readyState = 0; made[0].onerror();       // the browser is retrying by itself
made[0].opened();                                // and got through (Last-Event-ID resume)
console.log(JSON.stringify({made: made.length, states, opens}));
"""
    )
    assert out["made"] == 1
    assert [s[0] for s in out["states"]] == ["open", "reconnecting", "open"]
    assert out["opens"] == [True, False]


def test_reconnect_now_skips_the_backoff() -> None:
    out = run(
        """
var s = start(); made[0].opened();
made[0].readyState = 2; made[0].onerror();
s.reconnect();
var n = made.length; tick(1500);   // past the cancelled 1 s backoff
console.log(JSON.stringify({n, after: made.length}));
"""
    )
    # The pending backoff timer is cancelled: one new EventSource, not two.
    assert out == {"n": 2, "after": 2}


def test_the_page_loads_it_and_lives_on_it() -> None:
    page = (ROOT / "templates/console.html").read_text()
    assert page.index("path='event-stream.js'") < page.index("path='scanner.js'")
    assert 'id="stream-lost"' in page and 'id="stream-reconnect"' in page
    js = (ROOT / "static/scanner.js").read_text()
    assert "GEECS_STREAM.open(" in js
    assert "new EventSource(" not in js  # the module is the one place


def test_a_server_that_opens_but_never_sends_backs_off() -> None:
    """The backoff resets on a frame, not on open (headers only is not alive)."""
    out = run(
        """
autoOpen = true; start();
tick(180000);
console.log(JSON.stringify({made: made.length, delays: states.filter(function (s) { return s[0] === "reconnecting"; }).map(function (s) { return s[2]; })}));
"""
    )
    assert out["delays"][:5] == [1000, 2000, 4000, 8000, 16000]
    assert out["made"] < 10


def test_heartbeats_keep_a_waiting_stream() -> None:
    """A slow manager round: no status for a minute, a heartbeat every 5 s."""
    out = run(
        """
start(); made[0].opened(); made[0].alive();
for (var i = 0; i < 12; i++) { tick(5000); made[0].l.heartbeat({data: "{}"}); }
console.log(JSON.stringify({made: made.length, states}));
"""
    )
    assert out == {"made": 1, "states": [["open", 0, None]]}
