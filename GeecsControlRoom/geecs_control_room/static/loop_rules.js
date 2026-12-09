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

  // The two marks, and whether each is on the frame: a mark off the frame is said, never drawn at its edge.
  function marks({ valueX, valueY, targetX, targetY }, width, height) {
    const on = (p) => !!p && p[0] >= 0 && p[1] >= 0 && p[0] <= width && p[1] <= height;
    const measured = point(valueX, valueY), target = point(targetX, targetY);
    return { measured, target, measuredOn: on(measured), targetOn: on(target) };
  }

  // The header's note: where the spot is against the target, in pixels; what is missing when it cannot say.
  function note(m, x, y) {
    if (!m.target) return "no target read";
    if (!m.measured) return "no measured position (no beam, or the loop has no frame)";
    const dx = m.measured[0] - m.target[0], dy = m.measured[1] - m.target[1];
    const off = [!m.measuredOn && "measured off the frame", !m.targetOn && "target off the frame"].filter(Boolean).join(", ");
    return `${x} ${dx >= 0 ? "+" : ""}${dx.toFixed(1)} px, ${y} ${dy >= 0 ? "+" : ""}${dy.toFixed(1)} px from the target` + (off ? ` (${off})` : "");
  }

  // The frame's chip: new frames arriving, the same frame held, or none; `ageS` since the last new frame.
  function chip(have, ageS, failed) {
    if (failed) return { text: "no frame", state: "error" };
    if (!have) return { text: "frame unknown", state: "unknown" };
    return ageS <= 5 ? { text: "frame live", state: "ok" } : { text: `frame ${Math.round(ageS)} s old`, state: "degraded" };
  }

  Object.assign(rules, { number, point, marks, note, chip });
})(typeof module === "object" ? module.exports : (window.GeecsLoopRules = {}));
