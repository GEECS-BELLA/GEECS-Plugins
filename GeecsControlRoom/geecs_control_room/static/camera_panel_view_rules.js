/* The camera panel viewer's rules, apart from the page: each tile's state and words, its remembered display
 * (colour map, black and white levels, scale and the crosshairs hidden, per camera and per browser), the
 * crosshairs in view coordinates, the beam's centre and the reference mark, and the words a tile shows.
 *
 * A tile's state is the kit's: ok (frames arriving, fresh), degraded (no frame yet, a held frame, the source's
 * clock ahead) or failed (the relay refused or is unreachable, or the camera is no camera of the experiment);
 * a camera with no relay mapped is unknown ("unavailable"), as the #1592 ruling has live camera widgets say it.
 * The held and clock-ahead thresholds are the camera page's (camera_rules.js's frameAgeWords).
 *
 * Coordinates: a crosshair, the mark and the readout are in the drawn frame's geometry, the camera's sensor
 * after its orientation (TRANS1's, as the camera page draws its crosshairs), in whole sensor pixels.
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
  const SCALES = ["linear", "sqrt", "log"];
  const displayKey = (camera) => `geecs-control-room:camera-panel:${camera}:display`;
  const whole = (v, min) => (Number.isInteger(v) && v >= min ? v : null);
  function storedDisplay(text, maps) {
    let d = {};
    try { d = text ? JSON.parse(text) : {}; } catch (_) { d = {}; }
    if (!d || typeof d !== "object") d = {};
    const cmap = typeof d.cmap === "string" && maps.includes(d.cmap) ? d.cmap : null;
    const level = whole(d.level, 1), black = level === null ? null : whole(d.black, 0);
    const scale = SCALES.includes(d.scale) ? d.scale : "linear";
    const hide = Array.isArray(d.hide) ? [...new Set(d.hide.filter((n) => Number.isInteger(n) && n > 0))].sort((a, b) => a - b) : [];
    // null map: the default; null level: both levels from each frame (auto); a black level only beside a white one
    return { cmap, level, black, scale, hide };
  }

  // A panel's saved display for a tile (GEECS-Schemas' TileDisplay) as the viewer's display; null when it has none.
  // A colour map the viewer doesn't know is the default; no white level is auto (and its black, if any, is dropped).
  function panelDisplay(saved, maps) {
    if (!saved || typeof saved !== "object") return null;
    const level = whole(saved.white, 1);
    return { cmap: maps.includes(saved.colormap) ? saved.colormap : null, scale: SCALES.includes(saved.scale) ? saved.scale : "linear",
      level, black: level === null ? null : whole(saved.black, 0) ?? 0 };
  }
  // A tile's display as the panel saves it: its map (the default left out), scale, and levels unless auto (white kept above black).
  function displayDocument(d) {
    const out = { scale: SCALES.includes(d.scale) ? d.scale : "linear" };
    if (d.cmap) out.colormap = d.cmap;
    if (d.level) { const black = d.black || 0; Object.assign(out, { black, white: Math.max(d.level, black + 1) }); }
    return out;
  }
  // Whether two displays draw alike (the crosshairs hidden aside): the panel's, against what is shown.
  const sameShown = (a, b) => !!a && !!b && (a.cmap || null) === (b.cmap || null) && a.scale === b.scale && (a.level || null) === (b.level || null) && (a.level ? (a.black || 0) === (b.black || 0) : true);
  // This browser's own display for a tile of a panel that saves one: kept for that panel, apart from the camera's.
  const panelDisplayKey = (panel, camera) => `geecs-control-room:camera-panel:${panel}:${camera}:panel-display`;
  // Whether a saved panel (the version check's) is what this window draws: the title, the cameras in order, their
  // labels and saved displays. A window that saved a display then knows the change for its own.
  function panelIsDrawn(panel, title, tiles) {
    if (!panel || panel.title !== title || !Array.isArray(panel.cameras) || panel.cameras.length !== tiles.length) return false;
    const norm = (d) => (d ? JSON.stringify(displayDocument(panelDisplay(d, [d.colormap]))) : null);
    return panel.cameras.every((c, i) => c.camera === tiles[i].camera && (c.label || c.camera) === tiles[i].label && norm(c.display) === norm(tiles[i].display));
  }

  // A display change made on one camera, for another under All cameras: the map and scale as they are; levels as the
  // same share of each camera's full scale (a 12-bit and a 16-bit camera equally bright), auto as auto; levels
  // left out for a camera whose full scale isn't known yet (no frame). The crosshairs hidden are never shared.
  function sharedDisplay(change, fromFull, toFull) {
    const out = {};
    if ("cmap" in change) out.cmap = change.cmap;
    if ("scale" in change) out.scale = change.scale;
    if ("level" in change) {
      if (!change.level) Object.assign(out, { level: null, black: null });
      else if (fromFull > 0 && toFull > 0) {
        const black = Math.min(toFull - 1, Math.round(((change.black || 0) / fromFull) * toFull));
        Object.assign(out, { black, level: Math.max(black + 1, Math.min(toFull, Math.round((change.level / fromFull) * toFull))) });
      }
    }
    return out;
  }

  // The tiles laid out for their images: every column one width, each row as tall as its tallest image there, the
  // whole as large as fits the space (availW × availH) with no image cut and no tile taller than its image needs.
  // `aspects`: each tile's image height over width, in order (null: not known yet, taken as the known ones' middle,
  // else 3:4); `rowFixed`: a tile's header, footer and border; `border`: a tile's side borders (its frame is that
  // much narrower than its column); `margin`: the frame's border around its image. Heights round down, so the
  // whole never passes the space. Returns the column width, each row's height, and the size the tiles take.
  function gridLayout({ aspects, columns, rowFixed, gap, margin, availW, availH, border = 0 }) {
    const known = aspects.filter((a) => Number.isFinite(a) && a > 0).sort((a, b) => a - b);
    const typical = known.length ? known[Math.floor(known.length / 2)] : 0.75;
    const shape = aspects.map((a) => (Number.isFinite(a) && a > 0 ? a : typical));
    const rows = Math.ceil(shape.length / columns), tallest = [];
    for (let r = 0; r < rows; r++) tallest.push(Math.max(...shape.slice(r * columns, (r + 1) * columns)));
    const byWidth = (availW - (columns - 1) * gap) / columns;
    const byHeight = (availH - (rows - 1) * gap - rows * (rowFixed + 2 * margin)) / tallest.reduce((a, b) => a + b, 0) + 2 * margin + border;
    const w = Math.max(1, Math.floor(Math.min(byWidth, byHeight)));
    const heights = tallest.map((a) => Math.floor(rowFixed + Math.max(0, w - border - 2 * margin) * a + 2 * margin));
    return { w, heights, width: columns * w + (columns - 1) * gap, height: heights.reduce((a, b) => a + b, 0) + (rows - 1) * gap };
  }

  // The black and white levels a frame is drawn at: the remembered ones (within the frame's full scale, white
  // above black), else the frame's own (its 0.1 % and 99.9 % points, as the camera page's auto levels).
  function levelsFor(display, frameLevels, full) {
    return display.level ? CR.levels(display.black || 0, Math.min(display.level, full), full) : frameLevels;
  }

  // A crosshair's role: its number and field, or null for any other role.
  function crosshairRole(role) {
    const m = /^crosshair([1-9]\d*)_(use|x|y|sx|sy|r|g|b|name|shape)$/.exec(role || "");
    return m ? { n: Number(m[1]), key: m[2] } : null;
  }

  // A crosshair in view coordinates: its centre at the pixel's middle, its half-spans at least 8 CSS pixels;
  // null when it is off, its place not finite, or outside the image (iw × ih, the transformed sensor's size).
  // As the camera page: a span not read is 0 (the 8 px least), a colour not read null (the page's accent).
  // `box`: its record's Shape is Rectangle (drawn as the box its spans make); `name`: its label, else its number.
  function crosshair(v, view, iw, ih, n = 1, box = false) {
    if (![1, true].includes(v.use)) return null;
    if (![v.x, v.y].every(Number.isFinite) || !(iw > 0 && ih > 0)) return null;
    if (v.x < 0 || v.y < 0 || v.x >= iw || v.y >= ih) return null;
    const [cx, cy] = [(v.x + 0.5) * view.scale + view.ox, (v.y + 0.5) * view.scale + view.oy];
    const span = (s) => (Number.isFinite(s) ? Math.max(8, (s / 2) * view.scale) : 8);
    const name = typeof v.name === "string" && v.name.trim() ? v.name.trim() : String(n);
    const colour = [v.r, v.g, v.b].every(Number.isFinite) ? CR.crosshairColour(v.r, v.g, v.b) : null;
    return { n, name, box: !!box, cx, cy, halfX: span(v.sx), halfY: span(v.sy), colour };
  }

  // A frame's own levels, its 0.1 % and 99.9 % points as the camera page's auto levels (GeecsFrameViewer's
  // autoLevels), counted into `hist` (a reused Uint32Array of at least full + 1) so a frame allocates nothing.
  function frameLevels(data, full, hist) {
    hist.fill(0, 0, full + 1);
    for (let i = 0; i < data.length; i++) { const v = data[i]; hist[v > full ? full : v]++; }
    const n = data.length;
    let acc = 0, black = 0, white = full;
    for (let v = 0; v <= full; v++) { acc += hist[v]; if (acc > n * 0.001) { black = v; break; } }
    acc = 0;
    for (let v = 0; v <= full; v++) { acc += hist[v]; if (acc >= n * 0.999) { white = v; break; } }
    return CR.levels(black, white, full);
  }

  // The beam's centre in the drawn frame's sensor pixels: the weighted centre of the pixels at or above half way
  // from black to the frame's peak, each weighed by its height above black; null when nothing rises above black.
  // A binned overview's (geometry: its step and partial-edge padding) bins count at their middle sensor pixel.
  function beamCentre(data, width, height, black, geometry, iw, ih) {
    let peak = -Infinity;
    for (let i = 0; i < data.length; i++) if (data[i] > peak) peak = data[i];
    if (!(peak > black)) return null;
    const half = black + (peak - black) / 2;
    let sw = 0, sx = 0, sy = 0;
    for (let y = 0, i = 0; y < height; y++) for (let x = 0; x < width; x++, i++) {
      const v = data[i];
      if (v >= half) { const w = v - black; sw += w; sx += w * x; sy += w * y; }
    }
    let x = sx / sw, y = sy / sw;
    if (geometry) {
      const s = geometry.step;
      x = x * s - geometry.left + (s - 1) / 2; y = y * s - geometry.top + (s - 1) / 2;
    }
    const w = iw || width, h = ih || height;
    return { x: Math.round(Math.min(w - 1, Math.max(0, x))), y: Math.round(Math.min(h - 1, Math.max(0, y))) };
  }

  // A camera's reference mark in this browser: where the beam was, in the orientation it was marked at (drawn
  // only while the frame is drawn at the same one). Never a camera setting: its crosshairs are not touched.
  const referenceKey = (camera) => `geecs-control-room:camera-panel:${camera}:mark`;
  function storedReference(text) {
    let d = null;
    try { d = text ? JSON.parse(text) : null; } catch (_) { d = null; }
    if (!d || !Number.isInteger(d.x) || !Number.isInteger(d.y) || d.x < 0 || d.y < 0 || typeof d.orientation !== "string") return null;
    return { x: d.x, y: d.y, orientation: d.orientation };
  }

  // The beam against the mark, in sensor pixels: "beam +3, −2 px from mark"; "" without both.
  function offsetWords(beam, mark) {
    if (!beam || !mark) return "";
    const signed = (v) => (v > 0 ? `+${v}` : v < 0 ? `−${-v}` : "0");
    return `beam ${signed(beam.x - mark.x)}, ${signed(beam.y - mark.y)} px from mark`;
  }

  // The pixel under the cursor: "x 12 y 40 · 812" (a binned overview's value is its bin's peak).
  function readoutWords(hit, binned) {
    if (!hit) return "";
    return `x ${hit.x} y ${hit.y} · ${binned ? "bin peak " : ""}${hit.value}`;
  }

  // A local time as "2026-12-16 14:03:22" (`sep` between its hours, minutes and seconds); a Date, or its parts
  // [year, month 1-12, day, hours, minutes, seconds].
  function stamp(date, sep = ":") {
    const [y, mo, d, h, mi, s] = Array.isArray(date) ? date : [date.getFullYear(), date.getMonth() + 1, date.getDate(), date.getHours(), date.getMinutes(), date.getSeconds()];
    const p = (v) => String(v).padStart(2, "0");
    return `${y}-${p(mo)}-${p(d)} ${[h, mi, s].map(p).join(sep)}`;
  }

  // A snapshot's file name: what it shows and when, safe in any file system ("UC_A 2026-12-16 14-03-22.png").
  function snapshotName(what, date) {
    const when = stamp(date, "-");
    const safe = String(what).replace(/[^\w .-]+/g, "_").trim() || "camera";
    return `${safe} ${when}.png`;
  }

  // The caption a snapshot carries: the camera, its frame, when, and how it was drawn.
  function snapshotCaption({ label, camera, number, date, cmap, low, high, scale }) {
    const when = stamp(date);
    const name = label && label !== camera ? `${label} (${camera})` : camera;
    return [name, number != null ? `frame ${number}` : "no frame", when, `${cmap} ${low}–${high} ${scale}`].join(" · ");
  }

  Object.assign(out, { tileState, SCALES, displayKey, storedDisplay, panelDisplay, displayDocument, sameShown, panelDisplayKey, panelIsDrawn, sharedDisplay, gridLayout, levelsFor, crosshairRole, crosshair, frameLevels, beamCentre, referenceKey, storedReference, offsetWords, readoutWords, stamp, snapshotName, snapshotCaption });
})(typeof module === "object" && module.exports ? module.exports : (window.GeecsCameraPanelViewRules = {}));
