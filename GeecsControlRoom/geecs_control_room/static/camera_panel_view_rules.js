/* The camera panel viewer's rules, apart from the page: each tile's state and words, its remembered display
 * (colour map and white level, per camera and per browser), and crosshair 1 in view coordinates.
 *
 * A tile's state is the kit's: ok (frames arriving, fresh), degraded (no frame yet, a held frame, the source's
 * clock ahead) or failed (the relay refused or is unreachable, or the camera is no camera of the experiment);
 * a camera with no relay mapped is unknown ("unavailable"), as the #1592 ruling has live camera widgets say it.
 * The held and clock-ahead thresholds are the camera page's (camera_rules.js's frameAgeWords).
 *
 * window.GeecsCameraPanelViewRules in a page, module.exports under node (tests/test_camera_panel_view_js.py).
 */
(function (out) {
  "use strict";
  const CR = typeof module === "object" && module.exports ? require("./camera_rules.js") : window.GeecsCameraRules;

  // The tile's state and its words (empty when all is well).
  function tileState({ problem, relay, error, frame, age }) {
    if (problem) return { state: "failed", why: problem };
    if (!relay) return { state: "unknown", why: "unavailable: no frame relay is mapped for this camera" };
    if (error) return { state: "failed", why: `no frame: ${error}` };
    if (!frame) return { state: "degraded", why: "no frame yet" };
    const held = CR.frameAgeWords(age);
    if (held) return { state: "degraded", why: held };
    return { state: "ok", why: "" };
  }

  // A camera's display in this browser, the same in every panel that shows it.
  const displayKey = (camera) => `geecs-control-room:camera-panel:${camera}:display`;
  function storedDisplay(text, maps) {
    let d = {};
    try { d = text ? JSON.parse(text) : {}; } catch (_) { d = {}; }
    const cmap = typeof d.cmap === "string" && maps.includes(d.cmap) ? d.cmap : null;
    const level = Number.isInteger(d.level) && d.level > 0 ? d.level : null;
    return { cmap, level };  // null: the default map, and the white level from each frame (auto)
  }

  // The white level a frame is drawn at: the remembered one (within the frame's full scale), else the frame's own
  // (its 99.9th percentile, as the camera page's auto levels).
  function levelFor(display, frameLevel, full) {
    return display.level ? Math.min(display.level, full) : frameLevel;
  }

  // Crosshair 1 in view coordinates: its centre at the pixel's middle, its half-spans at least 8 CSS pixels;
  // null when it is off, not finite, or outside the image (iw × ih, the transformed sensor's size).
  function crosshair(v, view, iw, ih) {
    if (![1, true].includes(v.use)) return null;
    const nums = [v.x, v.y, v.sx, v.sy, v.r, v.g, v.b];
    if (!nums.every(Number.isFinite) || !(iw > 0 && ih > 0)) return null;
    if (v.x < 0 || v.y < 0 || v.x >= iw || v.y >= ih) return null;
    const [cx, cy] = [(v.x + 0.5) * view.scale + view.ox, (v.y + 0.5) * view.scale + view.oy];
    return { cx, cy, halfX: Math.max(8, (v.sx / 2) * view.scale), halfY: Math.max(8, (v.sy / 2) * view.scale), colour: CR.crosshairColour(v.r, v.g, v.b) };
  }

  Object.assign(out, { tileState, displayKey, storedDisplay, levelFor, crosshair });
})(typeof module === "object" && module.exports ? module.exports : (window.GeecsCameraPanelViewRules = {}));
