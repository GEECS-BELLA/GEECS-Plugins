// The loop page's rules, pure: no DOM, no socket, no clock. loop_frame.js draws what these say;
// tests/test_loop_rules_js.py runs each rule under node. Where the loop's two marks go on the
// camera's raw frame, and what the frame's chip and note say: nothing here judges the loop or
// the camera (values are Hare's, verdicts the module's).
// window.GeecsLoopRules in the page, module.exports under node.
(function (rules) {
  "use strict";

  // A Hare frame's value as a number: null while unread, disconnected or not finite (a loop's NaN before a frame).
  function number(frame) {
    if (!frame || frame.connected === false) return null;
    const v = frame.value;
    return typeof v === "number" && Number.isFinite(v) ? v : null;
  }

  // A point in raw pixels from the two axes' frames: null unless both are numbers. A value v is
  // pixel v's centre (the analysis counts pixels from 0), so the mark sits at v + 0.5 of the image.
  function point(fx, fy) {
    const x = number(fx), y = number(fy);
    return x === null || y === null ? null : [x + 0.5, y + 0.5];
  }

  // The loop's reasons under which its value is no position of the beam: the engine posts a value on every
  // frame, used or not (a no-beam frame's is the background's centre of mass), so the loop's own word decides.
  const UNUSABLE = ["NoBeam", "NoFrames", "Invalid"];
  // The loop's reason as its word (the enum's choices from Hare's meta), null while unread; and that word when
  // it makes the value unusable, else null. An unread reason withholds nothing: the mark is the loop's value.
  function reasonWord(frame, meta) {
    const i = number(frame), words = (meta && meta.enumChoices) || [];
    return i === null || typeof words[i] !== "string" ? null : words[i];
  }
  const unusable = (word) => (UNUSABLE.includes(word) ? word : null);
  // An Off loop judges no frame (its reason stays None), yet posts its value: the mark is drawn, since an operator
  // reads the position before closing, and the note says the value is not judged.
  const unjudged = (modeWord) => modeWord === "Off";

  // The two marks, and whether each is on the frame: a mark off the frame is said, never drawn at its edge.
  // `sized`: a frame is held (before one, nothing is on or off it). `why`: the loop's unusable reason: no measured mark.
  function marks({ valueX, valueY, targetX, targetY }, width, height, why) {
    const sized = width > 0 && height > 0;
    const on = (p) => sized && !!p && p[0] >= 0 && p[1] >= 0 && p[0] <= width && p[1] <= height;
    const measured = why ? null : point(valueX, valueY), target = point(targetX, targetY);
    return { measured, target, measuredOn: on(measured), targetOn: on(target), sized, why: why || null };
  }

  // The header's note: where the spot is against the target; what is missing when it cannot say.
  // `unit`: the value's own unit when it is not pixels (a calibrated signal): the marks are not drawn in pixels then.
  const signed = (d) => { const t = d.toFixed(1); return (d >= 0 || Number(t) === 0 ? "+" : "") + (Number(t) === 0 ? "0.0" : t); };
  function note(m, x, y, off_) {
    const said = noteOf(m, x, y);
    return off_ && m.measured ? `${said} · loop Off: the value is not judged` : said;
  }
  function noteOf(m, x, y) {
    if (!m.target) return "no target read";
    if (m.why) return `no position: the loop says ${m.why}`;
    if (!m.measured) return "no measured position read";
    const dx = m.measured[0] - m.target[0], dy = m.measured[1] - m.target[1];
    const off = !m.sized ? "" : [!m.measuredOn && "measured off the frame", !m.targetOn && "target off the frame"].filter(Boolean).join(", ");
    return `${x} ${signed(dx)} px, ${y} ${signed(dy)} px from the target` + (off ? ` (${off})` : "");
  }

  // Whether an answered frame is a new one: its tag (the driver's counter) is not the held frame's; no tag, always.
  const moved = (tag, heldTag) => tag === null || tag === undefined || tag !== heldTag;

  // The frame's chip: new frames arriving, the same frame held, or none. `ageS`: since this page last saw the
  // frame change (never the frame's own age: a page opened on a stopped camera has seen no change, `ageS` null).
  function chip(have, ageS, failed) {
    if (failed) return { text: "no frame", state: "error" };
    if (!have) return { text: "frame unknown", state: "unknown" };
    if (ageS === null) return { text: "frame held", state: "degraded" };
    return ageS <= 5 ? { text: "frame live", state: "ok" } : { text: `no new frame for ${Math.round(ageS)} s`, state: "degraded" };
  }

  // A value's unit that is not pixels (a calibrated signal): the marks would be drawn at the wrong place, so they are not.
  const notPixels = (units) => (typeof units === "string" && units.trim() !== "" && !/^(px|pix|pixels?)$/i.test(units.trim()) ? units.trim() : null);

  // The steps that keep a frame's geometry (GEECS-Analysis' own names): a sample stays where it was. Any other
  // step before a crop (a rotation, one this page does not know) and the crop is no known rectangle of the raw frame.
  const KEEPS = ["background_constant", "background_frame", "clip_above", "clip_below", "zero_below", "median", "gaussian", "vignette", "circular_mask", "crosshair_mask", "object_filter"];
  // What the steps running (the analysis's Steps_RBV, a JSON list) crop the raw frame to: its `roi` steps in
  // sample indices, each inside the one before. A crop's bounds are numpy's order, rows (y) then columns (x),
  // each [low, high) with null an open side; the answer's sides are the raw frame's, null still open. null: no
  // steps read, text that is not a JSON list (cut at the record's length), no crop, a crop in physical units or
  // of a trace, or a crop after a step that is not in KEEPS.
  function roi(text) {
    let steps = null;
    try { steps = JSON.parse(text); } catch (_) { return null; }
    if (!Array.isArray(steps)) return null;
    const side = (v) => v === null || v === undefined || (typeof v === "number" && Number.isFinite(v) && v >= 0);
    const inside = (lo, hi, a, b) => { // [a, b) of a span that starts at lo and ends at hi (null: open)
      const from = (lo ?? 0) + (a ?? 0), to = b === null || b === undefined ? hi : (lo ?? 0) + b;
      return [a === null || a === undefined ? lo : from, hi === null || to === null ? to : Math.min(to, hi)];
    };
    let crop = null, moved = false;
    for (const s of steps) {
      if (!s || typeof s !== "object") return null;
      if (s.step !== "roi") { moved = moved || !KEEPS.includes(s.step); continue; }
      const b = s.bounds;
      if (moved || (s.units || "index") !== "index" || !Array.isArray(b) || b.length !== 2 || !b.every((p) => Array.isArray(p) && p.length === 2 && p.every(side))) return null;
      const c = crop || { x0: null, x1: null, y0: null, y1: null };
      const [x0, x1] = inside(c.x0, c.x1, b[1][0], b[1][1]), [y0, y1] = inside(c.y0, c.y1, b[0][0], b[0][1]);
      crop = { x0, x1, y0, y1 };
    }
    return crop;
  }
  // The crop the frame may draw: none while the analysis's stream is known to come from another device than the
  // frame's camera (`source`: the sample route's, null while unread or unknown: the row's pairing is then taken).
  const cropOn = (crop, source, camera) => (source && camera && source !== camera ? null : crop);
  // That crop as a rectangle of a width × height frame, in pixel edges: an open side is the frame's, a side past
  // the frame is cut to it. null with no crop, no frame, or a crop that holds no pixel of this frame.
  function roiRect(crop, width, height) {
    if (!crop || !(width > 0) || !(height > 0)) return null;
    const x0 = Math.min(crop.x0 ?? 0, width), x1 = Math.min(crop.x1 ?? width, width);
    const y0 = Math.min(crop.y0 ?? 0, height), y1 = Math.min(crop.y1 ?? height, height);
    return x1 > x0 && y1 > y0 ? { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } : null;
  }

  Object.assign(rules, { number, point, reasonWord, unusable, unjudged, marks, note, moved, chip, notPixels, KEEPS, roi, cropOn, roiRect });
})(typeof module === "object" ? module.exports : (window.GeecsLoopRules = {}));
