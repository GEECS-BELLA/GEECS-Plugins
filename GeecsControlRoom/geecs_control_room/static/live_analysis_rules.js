// The live-analysis page's rules, pure: no DOM, no socket, no clock. live_analysis.js hands what these say to
// the page and to Plotly through the theme's template; tests/test_live_analysis_rules_js.py runs each under node.
// The sample's elements named by the IOC's own layout (never the registry's: the family names no output), the
// flags' words (GeecsLiveAnalysis/PV_CONTRACT.md's names for the bits the IOC set), the trend kept per element,
// the source's link and the steps as text. Values are the camera page's `fmt`, reused; nothing here judges the
// analysis. window.GeecsLiveAnalysisRules in the page, module.exports under node.
(function (rules, C) {
  "use strict";

  // The sample's first two elements are the frame's, every later one the instance's own (PV_CONTRACT.md).
  const FIRST_VALUE = 2;
  // The contract's flag bits, by value.
  const FLAGS = [[1, "NoResult"], [2, "NoBeam"], [4, "Saturated"], [8, "Edited"]];
  // Points kept per element: an hour at 1 Hz. The oldest go first.
  const CAP = 3600;

  // Every element as named by the layout: the layout is append-only, so either may be the longer (an element the
  // layout does not name is `element <i>`, a name with no value yet is null).
  function readings(names, values) {
    const n = Math.max(names.length, values.length), out = [];
    for (let i = 0; i < n; i++) out.push({ index: i, name: names[i] || `element ${i}`, value: values[i] ?? null });
    return out;
  }

  // The flags word as the contract names its bits ("" while unread; "none" for 0; an unnamed bit by its number).
  function flagWords(flags) {
    if (typeof flags !== "number" || !Number.isInteger(flags) || flags < 0) return "";
    if (flags === 0) return "none";
    const words = FLAGS.filter(([bit]) => flags & bit).map(([, w]) => w);
    for (let bit = 16; bit <= flags; bit *= 2) if (flags & bit) words.push(`bit ${Math.log2(bit)}`);
    return words.join(" · ");
  }

  // A sample's identity: its frame id and its stamp; null with no id, before the first frame (the IOC's NaN
  // sample, whatever its stamp: a record never processed with a time carries the EPICS epoch).
  function frameKey(sample) {
    const id = sample.values[0] ?? null;
    return id === null ? null : `${id}|${sample.stamp}`;
  }

  // The trend kept: each element's points [ms, value] (a null value a gap, never a zero), one per frame. A sample
  // already kept (asked again within the hold) adds nothing; a new layout (the IOC restarted with other values)
  // starts every line afresh; past `cap` the oldest go. `nowMs` stamps a sample the IOC gave no time.
  function record(kept, sample, nowMs, cap = CAP) {
    const layout = sample.names.join(","), key = frameKey(sample);
    const base = kept && kept.layout === layout ? kept : { layout, key: null, points: {} };
    if (key === null || key === base.key) return base;
    const t = sample.stamp !== null && sample.stamp !== undefined ? sample.stamp * 1000 : nowMs;
    const points = { ...base.points };
    for (const r of readings(sample.names, sample.values).slice(FIRST_VALUE)) {
      const line = (points[r.name] || []).concat([[t, r.value]]);
      points[r.name] = line.length > cap ? line.slice(line.length - cap) : line;
    }
    return { layout, key, points };
  }

  // One element's line for Plotly: x the frames' times (ms, a date axis), y the values, a null a gap.
  function trendTrace(points, name) {
    return { x: points.map((p) => p[0]), y: points.map((p) => p[1]), name, type: "scatter", mode: "lines+markers", marker: { size: 3 }, connectgaps: false };  // prettier-ignore
  }

  // A value as the page shows it (the camera page's rule).
  function shown(value) {
    return C.fmt({ value }, {});
  }

  // The source line: the stream PV, and a link to the device it comes from when the registry knows it.
  function sourceLine(body, root) {
    const stream = (body && body.stream) || "";
    if (!stream) return { text: "the analysis names no stream", href: null, name: null };
    const s = body.source;
    if (!s) return { text: stream, href: null, name: null, note: "no device on the module's roster serves it" };
    if (!s.kind) return { text: stream, href: null, name: s.name, note: "no page draws its family" };
    return { text: stream, href: `${root}/device/${s.kind}/${encodeURIComponent(s.name)}`, name: s.name };
  }

  // The steps running as text: the IOC's one spelling (sorted keys, no spaces) laid out one step a line.
  function stepsText(value) {
    if (value === null || value === undefined || value === "") return "—";
    try {
      const steps = JSON.parse(value);
      if (Array.isArray(steps)) return steps.length ? steps.map((s) => JSON.stringify(s)).join("\n") : "no steps";
    } catch (_) { /* not JSON (cut at the record's length): shown as served */ }
    return String(value);
  }

  // Whether an answer is a sample (the route's body): an answer that is not (a proxy's page) is said, never drawn.
  const isSample = (body) => !!body && Array.isArray(body.names) && Array.isArray(body.values);

  Object.assign(rules, { isSample, FIRST_VALUE, CAP, readings, flagWords, frameKey, record, trendTrace, shown, sourceLine, stepsText, within: C.within });
})(
  typeof module === "object" ? module.exports : (window.GeecsLiveAnalysisRules = {}),
  typeof module === "object" ? require("./camera_rules.js") : window.GeecsCameraRules,
);
