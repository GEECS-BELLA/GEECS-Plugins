// The camera page's rules, pure: no DOM, no socket, no clock. camera.js and
// camera_controls.js draw what these say; tests/test_camera_rules_js.py runs
// each rule under node. The view's coordinates, this viewer's colour map and
// levels, how a value is shown, which control is enabled: nothing here judges
// the device (verdicts are the module's, values Hare's).
// window.GeecsCameraRules in the page, module.exports under node.
(function (rules) {
  "use strict";

  const viewer = globalThis.GeecsFrameViewer || require("../../../GeecsWebTheme/geecs_web_theme/static/frame-viewer.js");
  const {MAPS, LABVIEW, NI_BINARY, knownMap, levels, lut, histogram, autoLevels} = viewer;

  // The overview and full frame each remember their levels as fractions of full scale.
  function storedLevels(stored, mode, full) {
    const f = stored && stored.levels && stored.levels[mode];
    if (f && Number.isFinite(f.black) && Number.isFinite(f.white)) return levels(f.black * full, f.white * full, full);
    return { black: 0, white: full };
  }
  function storeLevels(stored, mode, black, white, full) {
    const l = levels(black, white, full), was = (stored && stored.levels) || {};
    return { ...was, [mode]: { black: l.black / full, white: l.white / full } };
  }

  // ---- the raw frame (relay pixels: uint16 LE row-major, geometry, full scale and tag in headers)
  const ASSUMED_FULL = 4095;
  // What a poll's answer means, raw or JPEG: 200 a frame, 304 nothing new (never an error), anything else the error.
  const rawAnswer = (status) => (status === 200 ? "frame" : status === 304 ? "same" : "error");

  // The body (uint16 LE, row-major, height rows of width, gzip undone by fetch) and its headers, by name.
  function decodeRaw(buffer, h) {
    const w = Number(h.width), ht = Number(h.height), fs = Number(h.fullScale);
    if (!(Number.isInteger(w) && w > 0 && Number.isInteger(ht) && ht > 0)) return { ok: false, why: "the frame came without its geometry" };
    if (buffer.byteLength !== w * ht * 2) return { ok: false, why: `the frame is ${buffer.byteLength} bytes for ${w}×${ht}` };
    const assumed = !(h.fullScale !== null && h.fullScale !== undefined && Number.isInteger(fs) && fs > 0 && fs <= 65535);
    return { ok: true, data: new Uint16Array(buffer), width: w, height: ht, full: assumed ? ASSUMED_FULL : fs, assumed, tag: h.tag ?? null };
  }

  // TRANS1:Type → where the driver's pixel (x, y) of a w×h frame lands, as ADCore's NDPluginTransform
  // writes a mono frame (transformNDArray): Rot90 is clockwise, Mirror flips left-right.
  // The transform role's name from Hare's value: an enum's label, a string as is; null when unread.
  function transformName(frame, meta) {
    const v = frame ? frame.value : undefined;
    if (typeof v === "string") return v;
    return typeof v === "number" && meta && meta.enumChoices && meta.enumChoices[v] !== undefined ? meta.enumChoices[v] : null;
  }
  const {overviewGeometry, transformFrame} = viewer;

  // Sensor counts, transform and overlay availability for the frame drawn.
  const RAW_HINT = "The camera's 16-bit frame, levels applied in this browser; nothing is written to the camera. Raw is the driver's frame: no background subtracted, rotate / flip applied here.";
  function modeWords(s = {}) {
    const full = s.assumed ? `${ASSUMED_FULL} · full scale assumed` : s.full ? `full scale ${s.full}` : "";
    const known = s.transform !== undefined && viewer.knownOrientation(s.transform);
    const how = !known ? "rotate / flip unknown: the driver's frame as is, overlays hidden" : s.transform === "None" ? "" : `${s.transform} applied`;
    return { note: [how, full].filter(Boolean).join(" · "), hint: RAW_HINT, value: "counts", overlays: known };
  }

  // ---- the view: view = image * scale + offset (CSS pixels in the viewport)
  const toView = (v, x, y) => [x * v.scale + v.ox, y * v.scale + v.oy];
  const toImage = (v, x, y) => [(x - v.ox) / v.scale, (y - v.oy) / v.scale];
  const FIT_MARGIN = 16, MAX_ZOOM = 40;
  const fitScale = (vw, vh, iw, ih) => (!iw || !ih ? 1 : Math.max(0.01, Math.min((vw - 2 * FIT_MARGIN) / iw, (vh - 2 * FIT_MARGIN) / ih)));

  // The box at 1:1: the image at its own size and the fit margin round it (on the narrower side as needed), in
  // the frame's shape.
  const nativeBox = (iw, ih) => { const h = ih + 2 * FIT_MARGIN * Math.max(1, ih / iw); return [h * iw / ih, h]; };

  // Keep the measured non-image space and account for the browser frame at the screen edges.
  function windowFor(box, viewport, outer, available) {
    return box.map((size, i) => Math.round(Math.min(available[i], outer[i] - viewport[i] + size) - outer[i]));
  }

  function fit(vw, vh, iw, ih) {
    const scale = fitScale(vw, vh, iw, ih);
    return { scale, ox: (vw - iw * scale) / 2, oy: (vh - ih * scale) / 2, moved: false };
  }

  // Zoom by `factor`, the image point under (cx, cy) staying put; down to half the fit (or 100 %).
  function zoomAt(v, cx, cy, factor, fitted) {
    const scale = Math.min(MAX_ZOOM, Math.max(Math.min(1, fitted / 2), v.scale * factor));
    const [ix, iy] = toImage(v, cx, cy);
    return { scale, ox: cx - ix * scale, oy: cy - iy * scale, moved: true };
  }

  // ---- the analysis ROI's own pixels ↔ image pixels (STAT's results are in the ROI's)
  // One axis: {min, size, bin, reverse}; output pixel i covers MinX + i·BinX … (+BinX − 1), mirrored when reversed.
  const span = (a) => Math.floor(a.size / Math.max(a.bin, 1)) * Math.max(a.bin, 1);
  function roiToImage(a, i) {
    const b = Math.max(a.bin, 1), offset = i * b + (b - 1) / 2;
    return a.reverse ? a.min + span(a) - 1 - offset : a.min + offset;
  }
  function imageToRoi(a, x) {
    const b = Math.max(a.bin, 1), offset = a.reverse ? a.min + span(a) - 1 - x : x - a.min;
    return (offset - (b - 1) / 2) / b;
  }

  // An analysis-ROI drag: the edges the handle names follow the pointer, the others stay; inside the frame, at least 1 px.
  function dragRoi(start, handle, ix, iy, fw, fh) {
    const c = (v, lo, hi) => Math.min(hi, Math.max(lo, Math.round(v)));
    let l = start.minx, t = start.miny, r = start.minx + start.sizex, b = start.miny + start.sizey;
    if (handle.includes("w")) l = c(ix, 0, r - 1);
    if (handle.includes("e")) r = c(ix, l + 1, fw);
    if (handle.includes("n")) t = c(iy, 0, b - 1);
    if (handle.includes("s")) b = c(iy, t + 1, fh);
    return { minx: l, miny: t, sizex: r - l, sizey: b - t };
  }

  // Which ROI edges a press at (cx, cy) moves ("nw", "e", "" for none), the box in view pixels.
  function roiHandle(q, cx, cy, grab, edge) {
    const near = (a, b) => Math.abs(a - b) <= grab;
    const inX = cx >= q.l - edge && cx <= q.r + edge, inY = cy >= q.t - edge && cy <= q.b + edge;
    let h = "";
    if (inX && near(cy, q.t)) h += "n"; else if (inX && near(cy, q.b)) h += "s";
    if (inY && near(cx, q.l)) h += "w"; else if (inY && near(cx, q.r)) h += "e";
    return h;
  }

  // ---- values and controls
  // A reading as shown: an enum's label, else up to 4 significant digits, exponent outside 1e-3 … 1e5.
  function fmt(frame, meta) {
    if (!frame || frame.value === null || frame.value === undefined) return "—";
    const v = frame.value;
    if (meta && meta.enumChoices && typeof v === "number") return meta.enumChoices[v] ?? String(v);
    if (typeof v !== "number") return String(v);
    if (meta && Number.isInteger(meta.digits)) return v.toFixed(meta.digits); // a screen widget's own precision
    if (Number.isInteger(v) && Math.abs(v) < 1e7) return String(v);
    const a = Math.abs(v);
    return a !== 0 && (a >= 1e5 || a < 1e-3) ? v.toExponential(3) : String(Number(v.toPrecision(4)));
  }

  // A button pair's state (a family panel's `buttons`, e.g. acquire's Stop / Start): the button whose value the
  // role reads is pressed; unknown, neither.
  const pressed = (value, buttonValue) => typeof value === "number" && value === buttonValue;

  // A control: enabled on the module's word only (the role named, writable, the module answering, no write in
  // flight). A run-locked role stays enabled: the module refuses it while a run holds the device, and says so.
  // Shared: the trace page (trace_rules.js) takes it as is.
  function control(view, entry, busy) {
    if (!view || !view.ok) return { enabled: false, why: "the module cannot say" };
    if (!entry) return { enabled: false, why: "the module names no such role for this device" };
    if (!entry.writable) return { enabled: false, why: "read only (the module's policy)" };
    const why = entry.locked ? "refused while a run holds the device (the run lock)" : "";
    return { enabled: !busy, why: busy ? "a write is in flight" : why };
  }

  // ---- a crosshair's look (OVER1:n:, issue 1589): the page shows each arm's radius, half the size the IOC stores
  // (SizeX / SizeY span the whole cross), and one colour for its three bytes
  const radius = (size) => (typeof size === "number" && Number.isFinite(size) ? size / 2 : null);
  // A radius typed → the size written: twice it, whole; empty, junk or negative is null (unsent).
  function sizeOf(raw) {
    const t = String(raw ?? "").trim(), r = Number(t);
    return t !== "" && Number.isFinite(r) && r >= 0 ? Math.round(2 * r) : null;
  }
  function radiusWrites(role, size, centre) {
    if (!Number.isInteger(centre) || !Number.isInteger(size) || size < 0) return [];
    // ADCore keeps the last-written position mode. Anchor Center before Size so
    // a rejected second put cannot leave the reference mark displaced.
    return [[role.replace(/_s([xy])$/, "_$1"), centre], [role, size]];
  }
  // #rrggbb (a colour input's value) → [r, g, b]; anything else null (the inverse of crosshairColour).
  function rgbOf(hex) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(hex ?? "").trim());
    return m ? [0, 2, 4].map((k) => parseInt(m[1].slice(k, k + 2), 16)) : null;
  }

  // The device's errors: every role the module calls `error`, by label.
  const alarms = (view) => (!view || !view.ok ? [] : Object.values(view.roles).filter((e) => e.verdict === "error").map((e) => e.label || e.role));

  // An array's first n values (the waveform's valid length, a role of its own); all of them when n is unread.
  // The roles of a write list the module marks as hazards (its device route's `confirm: "hazard"`, the policy's):
  // the page asks once for the whole list before sending any of it, so a refusal never half-applies it.
  const hazards = (pairs, entries) => pairs.map(([role]) => role).filter((role) => !!entries[role] && entries[role].confirm === "hazard");
  // A plot whose STAT computation is off (its flag read 0) is not drawn: STAT keeps the last array it computed.
  const notComputed = (on, what) => (on === 0 ? `${what} not computed` : null);
  // The histogram plot's series: Raw's own histogram of the frame drawn (counts 0..full, bin i centred on i;
  // STAT's histogram_on is not Raw's), else STAT's histogram over hist_min..hist_max, nothing while not computed.
  // lo is bin 0's low edge, step a bin's width: bin i is centred on lo + (i + 0.5) * step; empty is the word
  // said for a series not drawn (false: drawn).
  function histogramPlot(rawHist, iocHist, histogramOn, histMin, histMax) {
    if (rawHist) return { values: rawHist.values, lo: -0.5, step: 1, empty: false };
    const hist = iocHist || [], off = notComputed(histogramOn, "histogram"), lo = histMin || 0;
    return { values: off ? [] : hist, lo, step: ((histMax || hist.length) - lo) / (hist.length || 1), empty: off || false };
  }
  // A poll's conditional headers: If-None-Match the held ETag, none while nothing is held.
  const ifNoneMatch = (etag) => (etag ? { "If-None-Match": etag } : {});
  // One write list at a time for the whole page (the rail and the image's edits): a call while one runs
  // is refused (resolves null) without starting; busy() says whether one runs.
  const single = (run) => {
    let running = false;
    const call = async (...args) => {
      if (running) return null;
      running = true;
      try { return await run(...args); } finally { running = false; }
    };
    call.busy = () => running;
    return call;
  };
  const valid = (values, n) => (typeof n === "number" && n >= 0 ? (values || []).slice(0, n) : values || []);

  // A pointer gesture commits its edit only when it completes: a cancelled one
  // (the browser or OS took the pointer) discards the preview and writes nothing.
  const gestureEnds = (eventType) => (eventType === "pointerup" ? "commit" : "discard");

  // work(signal) under a deadline covering the whole exchange, the body's read
  // included: past ms the request is aborted and the promise rejects "timed out",
  // so a stalled connection to this service never holds a loop open.
  const within = (ms, work) => {
    const ctl = new AbortController();
    let timer;
    const deadline = new Promise((_, reject) => { timer = setTimeout(() => { ctl.abort(); reject(new Error("timed out")); }, ms); });
    return Promise.race([work(ctl.signal), deadline]).finally(() => clearTimeout(timer));
  };

  // Values through a colour table (lut()'s, three bytes a level) into RGBA pixels; a value past the full scale is drawn as the full scale.
  function paint(values, full, table, px) {
    for (let i = 0, j = 0; i < values.length; i++, j += 4) {
      const v = values[i], k = 3 * (v > full ? full : v);
      px[j] = table[k]; px[j + 1] = table[k + 1]; px[j + 2] = table[k + 2]; px[j + 3] = 255;
    }
    return px;
  }

  // A whole number typed into a field, or null for an empty or non-numeric one (which writes nothing).
  function whole(raw) {
    const s = String(raw).trim(), n = Number(s);
    return s === "" || !Number.isFinite(n) ? null : Math.round(n);
  }
  function number(raw) {
    const s = String(raw).trim(), n = Number(s);
    return s === "" || !Number.isFinite(n) ? null : n;
  }

  // Both viewers draw the RGB stored with the camera crosshair.
  function crosshairColour(r, g, b) {
    const hex2 = v => Math.max(0, Math.min(255, Number(v) | 0)).toString(16).padStart(2, "0");
    return `#${hex2(r)}${hex2(g)}${hex2(b)}`;
  }

  // A full-only camera refuses the default overview. Raw stays an explicit operator choice.
  function relayMessage(reason, status, raw) {
    if (status === 403 && !raw) return (reason || "Overview unavailable") + " · Select Raw to request the full frame.";
    return reason;
  }

  // Use the relay's clock for exposure age and the browser's monotonic clock for elapsed time.
  function relayFrameAge(frame, now) {
    return frame.age + (now - frame.receivedAt) / 1000;
  }

  Object.assign(rules, { overviewGeometry, crosshairColour, relayMessage, relayFrameAge, MAPS, LABVIEW, NI_BINARY, knownMap, radius, sizeOf, radiusWrites, rgbOf, nativeBox, windowFor, FIT_MARGIN, levels, lut, histogram, autoLevels, storedLevels, storeLevels, ASSUMED_FULL, rawAnswer, decodeRaw, paint, transformName, transformFrame, modeWords, toView, toImage, fitScale, fit, zoomAt, roiToImage, imageToRoi, dragRoi, roiHandle, fmt, control, pressed, alarms, hazards, notComputed, histogramPlot, ifNoneMatch, single, valid, whole, number, gestureEnds, within });
})(globalThis.GeecsCameraRules ||= {});
if (typeof module === "object") module.exports = globalThis.GeecsCameraRules;
