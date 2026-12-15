/* The page's one event stream, kept alive.

   EventSource reconnects by itself after a dropped connection, but not
   always: an answer that is not a 200 event stream (a proxy's 502, a
   server half-way through a restart) closes it for good, and a connection
   that died without a FIN (a laptop that slept, a Wi-Fi change, a NAT that
   forgot the flow) is never noticed at all. Either way the page freezes on
   its last frame while every other browser carries on. So this module:

   - opens a new EventSource, with backoff (1, 2, 4 … 30 s), when the
     browser has closed its own, and when no frame has arrived for
     STALE_MS. The server sends a status frame every second, and a
     "heartbeat" frame every 5 s while a round waits on a slow manager or
     share, so the watchdog measures the connection, never the manager.
     The backoff resets on the first frame, not on open: a server that
     answers the headers but never a frame still backs off;
   - says which state it is in through onState ("open", "reconnecting"
     with the attempt and the delay), so the page can show it;
   - runs each event's handler in its own try/catch: one handler's
     exception is logged, never lets it stop the stream or the others.

   Pure enough for node: the EventSource and the clock are injectable. */
(function () {
  "use strict";

  var STALE_MS = 15000;
  var CHECK_MS = 1000;
  var MIN_DELAY_MS = 1000;
  var MAX_DELAY_MS = 30000;
  var CLOSED = 2;

  // The wait before reconnect attempt n (1, 2, …): doubling, capped.
  function delay(n) {
    return Math.min(MAX_DELAY_MS, MIN_DELAY_MS * Math.pow(2, Math.max(0, n - 1)));
  }

  // open(url, handlers, opts) -> {close, reconnect}
  //   url       a string, or a function returning one (read on every open)
  //   handlers  {eventName: function (MessageEvent)}
  //   opts      onState(state, info), onOpen(fresh): fresh is true when
  //             this is a new EventSource (no Last-Event-ID resume), false
  //             for the browser's own reconnect; and for tests:
  //             EventSource, setTimeout, clearTimeout, setInterval,
  //             clearInterval, now, staleMs, log
  function open(url, handlers, opts) {
    opts = opts || {};
    var ES = opts.EventSource || window.EventSource;
    var setT = opts.setTimeout || window.setTimeout.bind(window);
    var clearT = opts.clearTimeout || window.clearTimeout.bind(window);
    var setI = opts.setInterval || window.setInterval.bind(window);
    var clearI = opts.clearInterval || window.clearInterval.bind(window);
    var now = opts.now || Date.now;
    var staleMs = opts.staleMs || STALE_MS;
    var log = opts.log || function (e) { if (window.console) window.console.error(e); };
    var onState = opts.onState || function () {};
    var onOpen = opts.onOpen || function () {};

    var es = null, attempt = 0, timer = null, lastAt = now(), fresh = true, stopped = false;

    function heard() { lastAt = now(); attempt = 0; }
    function guarded(name, fn) {
      return function (ev) {
        heard();
        try { fn(ev); } catch (e) { log(e); }
      };
    }

    function create() {
      timer = null;
      if (stopped) return;
      lastAt = now();
      fresh = true;
      es = new ES(typeof url === "function" ? url() : url);
      Object.keys(handlers).forEach(function (name) {
        es.addEventListener(name, guarded(name, handlers[name]));
      });
      es.addEventListener("heartbeat", heard);
      es.onopen = function () {
        lastAt = now();
        var wasFresh = fresh;
        fresh = false;
        try { onOpen(wasFresh); } catch (e) { log(e); }
        onState("open", {});
      };
      es.onerror = function () {
        if (es && es.readyState === CLOSED) schedule("the browser closed the event stream");
        else onState("reconnecting", { attempt: attempt + 1, inMs: null, why: "event stream lost; the browser is retrying" });
      };
    }

    function schedule(why) {
      if (stopped || timer) return;
      if (es) { es.onerror = null; es.onopen = null; try { es.close(); } catch (e) { /* closed */ } es = null; }
      attempt += 1;
      var ms = delay(attempt);
      onState("reconnecting", { attempt: attempt, inMs: ms, why: why });
      timer = setT(create, ms);
    }

    var watchdog = setI(function () {
      if (es && now() - lastAt > staleMs) schedule("no frame for " + Math.round((now() - lastAt) / 1000) + " s");
    }, CHECK_MS);

    create();
    return {
      close: function () { stopped = true; clearI(watchdog); if (timer) clearT(timer); if (es) es.close(); es = null; },
      // Now, without waiting out the backoff (the page's "reconnect" link).
      reconnect: function () {
        if (timer) { clearT(timer); timer = null; }
        if (es) { es.onerror = null; es.onopen = null; es.close(); es = null; }
        attempt = 0;
        create();
      },
    };
  }

  window.GEECS_STREAM = { open: open, delay: delay, STALE_MS: STALE_MS };
})();
