// The GRENOUILLE page's rules, pure: no DOM, no socket, no clock. grenouille.js hands what these say to the page
// and to Plotly through the theme's template; tests/test_grenouille_rules_js.py runs each under node.
// The curves are read by the IOC's own layout (GeecsLiveAnalysis/PV_CONTRACT.md, "The curves"): one array, one
// frame, nothing of one shot ever drawn with another's. window.GeecsGrenouilleRules, module.exports under node.
(function (rules) {
  "use strict";
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const C = 299.792458; // nm per fs: a wavelength from a frequency in 1/fs
  // The numbers with a trend, as the recipe's sample names them: [name, words, unit].
  const TRENDS = [["pulse_width_rms", "Pulse width, rms", "fs"], ["main_peak_fwhm", "Main peak", "fs"], ["spectral_fwhm", "Bandwidth", "nm"]];
  // Below this share of its peak an intensity is not drawn: the plot opens on the pulse, not on the whole grid.
  const FOOT = 0.005;

  // One frame's curves by name, {shot, count, curves: {name: {values, axes, unit, labels}}}; null when the layout is unread
  // or the array is not the one it explains. `values` is flat, rows first; a value the IOC has none for is null.
  function unpack(layout, array) {
    let entries;
    try { entries = JSON.parse(layout); } catch (_) { return null; }
    if (!Array.isArray(entries) || !Array.isArray(array)) return null;
    const curves = {};
    let at = 2; // the frame's id, and the count of frames analysed with it
    const take = (n) => { const part = array.slice(at, at + n); at += n; return part; };
    for (const { name, unit, shape, axes } of entries) {
      curves[name] = { values: take(shape.reduce((a, b) => a * b, 1)), axes: shape.map(take), unit, labels: axes, shape };
    }
    return at === array.length && finite(array[0]) ? { shot: array[0], count: array[1], curves } : null;
  }

  // A frame's name: its id comes again after a camera's restart, its id with the analysis's count does not.
  const frameName = (shot, count) => `${shot} ${count}`;

  const blank = (curve) => !curve || !curve.values.some(finite);

  // The part of an axis worth showing: where the intensity is above its foot, and a margin; null when nowhere.
  function span(x, y) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < x.length; i++) if (finite(x[i]) && finite(y[i]) && y[i] > FOOT) { lo = Math.min(lo, x[i]); hi = Math.max(hi, x[i]); }
    if (!(hi > lo)) return null;
    const m = 0.15 * (hi - lo);
    return [lo - m, hi + m];
  }

  // An intensity and its phase for Plotly: the intensity on the left axis, the phase (rad) on the right, a gap
  // where the IOC serves none. `what` is "temporal" or "spectral".
  function pulseTraces(curves, what) {
    const i = curves[`${what}_intensity`], p = curves[`${what}_phase`];
    return [
      { x: i.axes[0], y: i.values, name: "intensity", type: "scatter", mode: "lines", fill: "tozeroy" },
      { x: p.axes[0], y: p.values, name: "phase, rad", type: "scatter", mode: "lines", yaxis: "y2", connectgaps: false, line: { dash: "dash" } },
    ];
  }

  // A trace for Plotly, as the camera sees it: delay down, wavelength across. The array has a row per frequency.
  function traceMap(curve) {
    const [rows, cols] = curve.shape, [frequency, delay] = curve.axes, z = [];
    for (let d = 0; d < cols; d++) z.push(Array.from({ length: rows }, (_, f) => curve.values[f * cols + d]));
    return { x: frequency.map((f) => C / f), y: delay, z };
  }

  const gone = (word) => word === "unreachable" || word === "not answering";
  // The notices above the readings, most serious first: {state, title, text}. `cams` are the cameras the page has
  // ({word, answers, frames, acquire, lock, owner}); `pulse` the analysis's own records and the module's words.
  function notices({ cams, pulse }) {
    const out = [], say = (state, title, text) => out.push({ state, title, text }), trace = cams.find((c) => c.view === "temporal");
    for (const c of cams) if (gone(c.answers)) say("failed", `The ${c.word.toLowerCase()} camera is not answering`, "Its program is stopped, or its host is down.");
    const traceGone = !!trace && gone(trace.answers);
    if (gone(pulse.answers)) say("failed", "The pulse retrieval is not running", traceGone ? "" : "Its program is stopped. The cameras are not: their pictures still show, and scans still save.");
    else if (!traceGone && pulse.connected === 0) say("failed", "The pulse retrieval gets no frames", pulse.stream || "Its stream from the temporal camera is down.");
    else if (!traceGone && pulse.frames === "stale") {
      if (trace && trace.acquire === 0) say("degraded", "The temporal camera is stopped", "Press Start. The pulse is the last frame's.");
      else if (trace && trace.frames === "live") say("failed", "No frame is being analysed", "The temporal camera sends frames and the retrieval answers with none: it is starting, or stuck.");
      else say("degraded", "No new frame", "The temporal camera may be waiting for its trigger. The pulse is the last frame's.");
    } else if (pulse.frames === "live") {
      if (pulse.error) say("failed", "The last frame could not be analysed", pulse.error);
      else if (pulse.note) say("degraded", pulse.found ? "Look twice at this pulse" : "No pulse in this frame", pulse.note);
      if (pulse.saturated > 0) say("degraded", "Too bright: pixels at full scale", "The trace is cut off at the top, so the pulse is wrong. Shorten the temporal camera's exposure.");
    }
    if (pulse.edited && !gone(pulse.answers)) say("degraded", "The retrieval runs with changed settings", "Its numbers are not the recipe's. Back to the recipe, in the Retrieval box, undoes it.");
    for (const c of cams) if (c.lock && c.lock !== "Free") say("running", `A scan is using the ${c.word.toLowerCase()} camera`, `${c.owner ? `${c.owner} holds it. ` : ""}Its settings are refused until the scan ends.`);
    return out;
  }

  // The retrieval's numbers that differ from its recipe, {name: number}; null when none, or unread.
  function edits(text) {
    let e;
    try { e = JSON.parse(text || "null"); } catch (_) { return null; }
    return e && typeof e === "object" && !Array.isArray(e) && Object.keys(e).length && Object.values(e).every(finite) ? e : null;
  }
  // The recipe's own names, as the box labels them.
  const WORDS = { delt: "delay per pixel", dellam: "wavelength per pixel", lam0: "trace centre" };
  // The recipe's name of each setting the box draws, by its role.
  const NAMES = { iterations: "iterations", starts: "starts", target_error: "target_error", max_time: "max_time", delay_per_pixel: "delt", wavelength_per_pixel: "dellam", trace_center: "lam0" };
  // Every number running, by the recipe's names; null until all are read.
  function running(value) {
    const all = Object.fromEntries(Object.entries(NAMES).map(([role, name]) => [name, value(`${role}_taken`)]));
    return Object.values(all).every(finite) ? all : null;
  }
  // What is said under them: what differs, then why the last change was refused.
  function editWords(text, refused, connected) {
    if (gone(connected) || typeof text !== "string") return ""; // unread: nothing is claimed
    const e = edits(text);
    const now = e ? `Not the recipe's: ${Object.entries(e).map(([k, v]) => `${WORDS[k] || k.replace(/_/g, " ")} ${v}`).join(", ")}.` : "As the recipe the program started with.";
    return refused ? `${now} Refused: ${refused}` : now;
  }
  // The recipe's document by its name: "<file>.yaml@<hash>" is its stem, which no two recipes share.
  function recipeStem(identity) {
    const m = /^(.+)\.ya?ml@[0-9a-f]+$/i.exec(String(identity || ""));
    return m && m[1];
  }

  // The pane in the pulse's place: why there is none. `shot` is the frame read, null before the first.
  function noPulse(shot, said, why) {
    if (why) return { state: "error", title: "The pulse could not be read", text: why };
    if (shot === null) return { state: "loading", title: "Waiting for a pulse", text: "" };
    if (said.error) return { state: "error", title: "No pulse in this frame", text: said.error };
    return { state: "empty", title: "No pulse in this frame", text: said.note || "" };
  }

  Object.assign(rules, { TRENDS, unpack, frameName, blank, span, pulseTraces, traceMap, notices, edits, running, editWords, recipeStem, noPulse });
})(typeof module === "object" ? module.exports : (window.GeecsGrenouilleRules = {}));
