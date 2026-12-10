/* Audible progress, per browser and opt-in: a beep per shot whose pitch
   climbs from A4 to A6 over the scan, and a chime when a scan ends (a happy
   arpeggio when its documents say done, a falling pair when aborted), and
   two unhappy sounds: a short buzz when a shot is fired again (the run's
   refire count went up) and a longer falling one when the run pauses itself
   (the progress state turns paused: whatever the cause, never the
   operator's own Pause, which the progress picture does not mark).

   Web Audio only: no files, nothing asked of the server or the worker. The
   cues are read from the progress frames the page already receives, which
   come at most once a second; the shots a frame reports are spread over the
   next second (at most MAX_BEEPS of them), so a fast scan is heard as a
   faster patter, never as a beep per shot exactly on its fire.

   A browser plays nothing until the page has had a click or a key: ticking
   a box is one; after a reload with a box ticked, the first click or key on
   the page wakes the sound. */
(function () {
  "use strict";

  var KEY = "geecsScanner.sounds";
  var LOW = 440, HIGH = 1760;
  var MAX_BEEPS = 8;
  var SPREAD_S = 0.9;
  var TERMINAL = { done: true, aborted: true };
  var ctx = null;

  function prefs() {
    try {
      var v = JSON.parse(window.localStorage.getItem(KEY) || "{}") || {};
      // The trouble sounds are on until this browser turns them off.
      return { shots: v.shots === true, end: v.end === true, trouble: v.trouble !== false };
    } catch (e) { return { shots: false, end: false, trouble: true }; }
  }
  function save(p) {
    try { window.localStorage.setItem(KEY, JSON.stringify(p)); } catch (e) { /* private window */ }
  }

  // The pitch for a shot: a log sweep from LOW to HIGH over the planned
  // shots, so equal fractions of the scan are equal musical steps. No
  // planned total (an open-ended count): LOW throughout.
  function pitch(done, total) {
    if (!total || total <= 0) return LOW;
    var f = Math.min(1, Math.max(0, done / total));
    return LOW * Math.pow(HIGH / LOW, f);
  }

  // What one progress frame asks to be played, from the frame before it.
  // Pure: the tests drive it. beeps are pitches; end is "done", "aborted"
  // or null; refire and pause are booleans. A new scan's first frame
  // (another scan number) beeps nothing: its count is measured from the run
  // before it.
  function cues(was, p, want) {
    var out = { beeps: [], end: null, refire: false, pause: false };
    if (!was || !p) return out;
    var same = was.scan_number === p.scan_number;
    if (want.trouble && same) {
      out.refire = (p.refires || 0) > (was.refires || 0);
      out.pause = p.state === "paused" && was.state === "running";
    }
    if (want.shots && same && (p.state === "running" || was.state === "running")) {
      var from = was.shots_done || 0, n = (p.shots_done || 0) - from;
      var k = Math.min(n, MAX_BEEPS);
      for (var i = 1; i <= k; i++) out.beeps.push(pitch(from + Math.round(i * n / k), p.planned_total));
    }
    // An end: a terminal frame after a running or paused one of the same run
    // (a failed move pauses, and Stop may end it there), or after another
    // run's frame (a short scan can start and end between two polls).
    if (want.end && TERMINAL[p.state]) {
      if (same ? !TERMINAL[was.state] && was.state != null : was.scan_number != null && p.scan_number != null) out.end = p.state;
    }
    return out;
  }

  function audio() {
    var AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    if (!ctx) { try { ctx = new AC(); } catch (e) { return null; } }
    if (ctx.state === "suspended") ctx.resume();
    return ctx;
  }

  function tone(c, freq, at, len, type, level) {
    var osc = c.createOscillator(), gain = c.createGain();
    osc.type = type; osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(level, at + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + len);
    osc.connect(gain); gain.connect(c.destination);
    osc.start(at); osc.stop(at + len + 0.02);
  }

  var CHIMES = {
    // C5 E5 G5 C6, the last one held: done.
    done: [[523.25, 0, 0.18], [659.25, 0.11, 0.18], [783.99, 0.22, 0.18], [1046.5, 0.33, 0.6]],
    // G4 then C4: aborted.
    aborted: [[392.0, 0, 0.3], [261.63, 0.28, 0.6]],
  };
  // A short buzz down a minor second: a shot fired again.
  var REFIRE = [[329.63, 0, 0.1], [277.18, 0.11, 0.2]];
  // A slow fall to a held low note, about two seconds: the run paused itself.
  var PAUSE = [[440.0, 0, 0.28], [349.23, 0.3, 0.28], [293.66, 0.6, 0.28], [233.08, 0.9, 1.1]];

  function play(out) {
    if (!out.beeps.length && !out.end && !out.refire && !out.pause) return;
    var c = audio();
    if (!c || c.state !== "running") return;
    var t0 = c.currentTime + 0.02;
    var gap = out.beeps.length > 1 ? SPREAD_S / out.beeps.length : 0;
    out.beeps.forEach(function (f, i) { tone(c, f, t0 + i * gap, 0.07, "sine", 0.18); });
    if (out.refire) REFIRE.forEach(function (n) { tone(c, n[0], t0 + n[1], n[2], "square", 0.08); });
    var t1 = t0 + (out.beeps.length ? SPREAD_S : 0) + (out.refire ? 0.4 : 0);
    if (out.pause) {
      PAUSE.forEach(function (n) { tone(c, n[0], t1 + n[1], n[2], "sawtooth", 0.1); });
      t1 += 2.1;
    }
    if (out.end) CHIMES[out.end].forEach(function (n) { tone(c, n[0], t1 + n[1], n[2], "triangle", 0.25); });
  }

  function onProgress(was, p) {
    var want = prefs();
    if (want.shots || want.end || want.trouble) play(cues(was, p, want));
  }

  function bind() {
    var shots = document.getElementById("sound-shots"), end = document.getElementById("sound-end");
    var trouble = document.getElementById("sound-trouble");
    if (!shots || !end || !trouble) return;
    var p = prefs();
    shots.checked = p.shots; end.checked = p.end; trouble.checked = p.trouble;
    function changed() {
      save({ shots: shots.checked, end: end.checked, trouble: trouble.checked });
      if (shots.checked || end.checked || trouble.checked) audio();
    }
    shots.addEventListener("change", changed);
    end.addEventListener("change", changed);
    trouble.addEventListener("change", changed);
    if (p.shots || p.end || p.trouble) {
      var wake = function () { audio(); document.removeEventListener("pointerdown", wake); document.removeEventListener("keydown", wake); };
      document.addEventListener("pointerdown", wake);
      document.addEventListener("keydown", wake);
    }
  }

  window.GEECS_SOUNDS = { cues: cues, pitch: pitch, prefsForTest: prefs, onProgress: onProgress, LOW: LOW, HIGH: HIGH, MAX_BEEPS: MAX_BEEPS };
  if (typeof document !== "undefined" && document.getElementById) bind();
})();
