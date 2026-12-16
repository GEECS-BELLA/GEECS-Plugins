// The camera page's viewer, DOM only: the frame loop, zoom and pan, this
// viewer's colour map and levels, the crosshairs and analysis ROI drawn and
// dragged over the image (the rail and the readings are device_rail.js's). The PVs and words are the
// module's (window.GeecsDevicePage, from device.js), the values Hare's, every
// write the module's put route.
//
// Mapped cameras open on a 1 Hz peak-binned overview. Full Raw uses the same
// lease. Relay frames
// are rotated/flipped into display coordinates for overlays and editing.
(function () {
  "use strict";
  const P = window.GeecsDevicePage, R = window.GeecsCameraRules, S = window.GeecsScreenRules;
  const box = document.getElementById("camera");
  if (!P || !box) return;
  const $ = (id) => document.getElementById(id);
  const value = (role) => { const f = P.frame(role); return f ? f.value : undefined; };
  const HOLD_MS = 2000, GRAB_PX = 9, EDGE_PX = 6, CLICK_PX = 4; // CLICK_PX: a press that moves less is a click, not a pan
  const storeKey = `geecs-control-room:${P.name}:display`;

  const viewport = $("viewport"), canvas = $("image"), ctx = canvas.getContext("2d");
  const viewer = window.GeecsFrameViewer.create(canvas);
  const cmapSel = $("cmap"), scaleSel = $("scale"), blackIn = $("level-lo"), whiteIn = $("level-hi"), autoLive = $("auto-live"), rawIn = $("raw-mode");
  // lum: the frame's values (16-bit sensor counts); full: the mode's full scale (from the relay)
  let lut = [], lum = null, fw = 0, fh = 0, iw = 0, ih = 0, full = R.ASSUMED_FULL;
  let view = { scale: 1, ox: 0, oy: 0, moved: false }, vw = 0, vh = 0;
  // raw: the full-frame toggle (never remembered)
  let raw = false, rawState = { transform: null }; // the drawn raw frame's transform and full scale (none before the first)
  rawIn.checked = false; // a browser may restore the box on reload; start with the overview
  let geometry = null;
  const mode = () => raw ? "raw" : "overview";
  const transformNow = () => R.transformName(P.frame("transform"), P.meta("transform"));
  const words = () => R.modeWords(rawState);
  const overlaysOn = () => !!lum && words().overlays;

  // ---- this viewer's display, remembered per camera; the levels per mode, as fractions of its full scale
  let stored = {};
  // every viewer's palettes, in their order and labels (frame-viewer.js); the stored choice or the default, set below
  window.GeecsFrameViewer.paletteOptions(cmapSel);
  const buildLut = () => { lut = R.lut(cmapSel.value, scaleSel.value, blackIn.value, whiteIn.value, full); };
  function save(rememberLevels = true) {
    stored = { cmap: cmapSel.value, scale: scaleSel.value, auto: autoLive.checked, levels: rememberLevels ? R.storeLevels(stored, mode(), blackIn.value, whiteIn.value, full) : stored.levels };
    try { localStorage.setItem(storeKey, JSON.stringify(stored)); } catch (_) { /* no storage */ }
  }
  // the mode's stored levels into the inputs, whose range is the mode's full scale
  function showLevels() {
    const l = R.storedLevels(stored, mode(), full);
    blackIn.max = full - 1; whiteIn.max = full;
    blackIn.value = l.black; whiteIn.value = l.white;
    buildLut();
  }
  try {
    const s = JSON.parse(localStorage.getItem(storeKey) || "null");
    if (s) { stored = s; window.GeecsFrameViewer.paletteOptions(cmapSel, s.cmap); scaleSel.value = s.scale || "linear"; autoLive.checked = !!s.auto; }
  } catch (_) { /* nothing remembered */ }
  showLevels();

  function autoLevels() {
    if (!lum) return;
    const l = R.autoLevels(rawHist ? rawHist.values : R.histogram(lum, full), full);
    blackIn.value = l.black; whiteIn.value = l.white;
    buildLut();
  }

  function recolour() {
    if (!lum) return;
    viewer.setFrame({width: fw, height: fh, data: lum, full}, lut);
    draw();
  }

  // The driver's frame, rotated / flipped as TRANS1 would (an unknown transform: as is, the overlays hidden).
  // rawHist: the drawn raw frame's histogram, full + 1 bins of its transformed values (the plot's and auto-levels')
  let heldRaw = null, rawHist = null;
  function takeRaw(f) {
    const first = !heldRaw || heldRaw.full !== f.full;
    heldRaw = f;
    const name = transformNow();
    geometry = f.step > 1 ? R.overviewGeometry(name, f.sw, f.sh, f.step) : null;
    const t = R.transformFrame(name, f.data, f.width, f.height) || { data: f.data, width: f.width, height: f.height };
    rawState = { transform: name, full: f.full, assumed: f.assumed };
    if (f.full !== full) { full = f.full; showLevels(); }
    if (t.width !== fw || t.height !== fh) { fw = t.width; fh = t.height; }
    lum = t.data;
    rawHist = { values: R.histogram(lum, full), full, overview: mode() === "overview" };
    if (autoLive.checked) autoLevels();
    else if (first && mode() === "overview" && !stored.levels?.overview) {
      whiteIn.value = R.autoLevels(rawHist.values, full).white;
      buildLut();
    }
    sized();
    recolour();
    sayMode();
  }

  // Overview pixels cover bins in sensor coordinates; full frames have one value per pixel.
  function sized() {
    if (!lum) return; // between modes: the last frame's geometry holds, so a toggle keeps the view
    const [nw, nh] = geometry ? [geometry.width, geometry.height] : [fw, fh];
    if (nw !== iw || nh !== ih) {
      iw = nw; ih = nh;
      hug();
      if (sizedAt !== null) centredAt(sizedAt); // a held zoom stays centred on the new size
      else if (!view.moved) fit();
    }
  }

  // ---- the box takes the frame's shape: as high as the window allows (camera.css's max-height, the cap), as
  // wide as that makes it, narrower when the pane is; no band of empty box around the image. The resize
  // observer then refits the image; the pane's and the window's resizes size the box again.
  // A sized box (`sizedAt`, a zoom: 1 at 1:1, else the zoom Fit window found) is the image's size at that zoom
  // plus the fit margin, whatever the window (class `native`): the image panel
  // then scrolls sideways and the page down, so every pixel can be seen at 100 %.
  // In the pop-out the box is the window's, never sized: there `sizedAt` only holds the zoom, the image kept
  // centred at it through every resize (Fit window's, the window's corner) and a new frame size, until a pan,
  // a wheel zoom, Fit (or a double click) or Hide controls.
  let sizedAt = null;
  function hug() {
    if (popout || !(iw > 0 && ih > 0)) return;
    viewport.classList.add("hug");
    viewport.classList.toggle("native", sizedAt !== null);
    viewport.style.aspectRatio = `${iw} / ${ih}`;
    if (sizedAt !== null) { viewport.style.width = `${Math.ceil(R.nativeBox(iw * sizedAt, ih * sizedAt)[0])}px`; return; }
    const cap = parseFloat(getComputedStyle(viewport).maxHeight) || 600, room = viewport.closest(".pane").clientWidth - 2;
    viewport.style.width = `${Math.max(120, Math.min(room, cap * iw / ih))}px`;
  }
  window.addEventListener("resize", hug);
  new ResizeObserver(hug).observe(viewport.closest(".pane"));

  // ---- the viewer
  const toView = (x, y) => R.toView(view, x, y), toImage = (x, y) => R.toImage(view, x, y);
  const fit = () => { view = R.fit(vw, vh, iw, ih); draw(); };
  const zoomAt = (cx, cy, factor) => { view = R.zoomAt(view, cx, cy, factor, R.fitScale(vw, vh, iw, ih)); draw(); };
  const layers = [];
  function draw() {
    viewer.draw(view, iw, ih, geometry);
    if (overlaysOn()) for (const layer of layers) layer(ctx);
    $("zoom-level").textContent = Math.round(view.scale * 100) + "%";
  }
  function resize() {
    const dpr = window.devicePixelRatio || 1, r = viewport.getBoundingClientRect();
    vw = r.width; vh = r.height;
    canvas.width = Math.round(vw * dpr); canvas.height = Math.round(vh * dpr);
    if (sizedAt !== null) centredAt(sizedAt); // the box is the image's size at that zoom: kept so, centred
    else if (!view.moved) fit(); else draw();
  }

  // ---- the layer: crosshairs (stored colour) and the analysis ROI (accent), this viewer's edit held until stored
  const token = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
  const held = { xh: {}, roi: null };
  const can = (role) => R.control(P.view(), P.entry(role), write.busy()).enabled;
  // the crosshairs the page drew a group for (the template's: every crosshairN the device serves)
  const CROSSHAIRS = [...document.querySelectorAll("#camera [data-crosshair]")].map((g) => Number(g.dataset.crosshair));
  function crosshair(n) {
    const g = (f) => value(`crosshair${n}_${f}`);
    const shape = (P.meta(`crosshair${n}_shape`).enumChoices || [])[g("shape")]; // the record's own word for its Shape
    const c = { n, use: !!g("use"), x: g("x"), y: g("y"), sx: g("sx") || 0, sy: g("sy") || 0, name: g("name") || String(n), box: shape === "Rectangle" };
    const h = held.xh[n];
    if (h && (h.dragging || (performance.now() < h.until && (h.x !== c.x || h.y !== c.y)))) return { ...c, x: h.x, y: h.y };
    delete held.xh[n];
    return { ...c, colour: R.crosshairColour(g("r"), g("g"), g("b")) };
  }
  function roi() {
    const b = { minx: value("roi_minx"), miny: value("roi_miny"), sizex: value("roi_sizex"), sizey: value("roi_sizey") };
    const h = held.roi, same = h && ["minx", "miny", "sizex", "sizey"].every((k) => h[k] === b[k]);
    if (h && (h.dragging || (performance.now() < h.until && !same))) return h;
    held.roi = null;
    return [b.minx, b.miny, b.sizex, b.sizey].every((v) => typeof v === "number") ? b : null;
  }
  function roiRect() {
    const b = roi();
    if (!b) return null;
    const [l, t] = toView(b.minx, b.miny), [r, bt] = toView(b.minx + b.sizex, b.miny + b.sizey);
    return { l, t, r, b: bt };
  }
  layers.push((c) => {
    const q = $("roi-show").checked && roiRect();
    if (q) {
      c.save(); c.strokeStyle = token("--accent"); c.lineWidth = 1.5; c.setLineDash([6, 4]);
      c.strokeRect(q.l, q.t, q.r - q.l, q.b - q.t); c.restore();
    }
    for (const n of CROSSHAIRS) {
      const x = crosshair(n);
      if (!x.use || typeof x.x !== "number" || typeof x.y !== "number") continue;
      const [vx, vy] = toView(x.x + 0.5, x.y + 0.5);
      const ax = Math.max(12, (x.sx / 2) * view.scale), ay = Math.max(12, (x.sy / 2) * view.scale);
      c.save(); c.lineWidth = 1.5; c.strokeStyle = c.fillStyle = x.colour || token("--accent");
      c.beginPath();
      if (x.box) c.rect(vx - ax, vy - ay, 2 * ax, 2 * ay); // Shape Rectangle: the box the radii span
      else { c.moveTo(vx - ax, vy); c.lineTo(vx + ax, vy); c.moveTo(vx, vy - ay); c.lineTo(vx, vy + ay); }
      c.moveTo(vx + 5, vy); c.arc(vx, vy, 5, 0, 2 * Math.PI); c.stroke();
      c.font = "11px " + (token("--ff-mono") || "monospace"); c.fillText(x.name, vx + 7, vy - 7); c.restore();
    }
  });
  function crosshairAt(cx, cy) {
    if (!overlaysOn() || imageOnlyNow()) return null; // hidden overlays are never dragged, and image-only is for looking
    for (const n of CROSSHAIRS) {
      const x = crosshair(n);
      if (!x.use || typeof x.x !== "number" || !can(`crosshair${n}_x`)) continue;
      const [vx, vy] = toView(x.x + 0.5, x.y + 0.5);
      if (Math.hypot(cx - vx, cy - vy) <= GRAB_PX) return x;
    }
    return null;
  }
  const roiHandleAt = (cx, cy) => { const q = overlaysOn() && !imageOnlyNow() && $("roi-show").checked && can("roi_minx") && roiRect(); return q ? R.roiHandle(q, cx, cy, GRAB_PX, EDGE_PX) : ""; };
  const CURSORS = { n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize" };

  function grab(cx, cy) {
    if (!fw) return null;
    const x = crosshairAt(cx, cy);
    if (x) {
      const h = held.xh[x.n] = { x: x.x, y: x.y, dragging: true, until: 0 };
      return {
        move(ix, iy) { h.x = Math.floor(ix); h.y = Math.floor(iy); draw(); },
        end() { h.dragging = false; h.until = performance.now() + HOLD_MS; W.write([[`crosshair${x.n}_x`, h.x], [`crosshair${x.n}_y`, h.y]]); },
        cancel() { delete held.xh[x.n]; draw(); },
      };
    }
    const handle = roiHandleAt(cx, cy);
    if (!handle) return null;
    const start = roi();
    const h = held.roi = { ...start, dragging: true, until: 0 };
    return {
      move(ix, iy) { Object.assign(h, R.dragRoi(start, handle, ix, iy, iw, ih)); draw(); },
      end() { h.dragging = false; h.until = performance.now() + HOLD_MS; W.write(["minx", "miny", "sizex", "sizey"].filter((k) => h[k] !== start[k]).map((k) => [`roi_${k}`, h[k]])); },
      cancel() { held.roi = null; draw(); },
    };
  }

  // ---- pointer: a layer's edit, else a pan; a short press released in place is a click (after a double-click is ruled out)
  let drag = null, edit = null, clickTimer = null;
  const clicks = [];
  const local = (ev) => { const r = viewport.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  viewport.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const [cx, cy] = local(ev), factor = Math.exp(-ev.deltaY * 0.0015);
    // on the main page zooming out of a sized box puts the box back under the window, fitted; in the pop-out the
    // image zooms inside it, and Fit window then sizes the box (and the window) to the zoom
    if (sizedAt !== null && !popout && factor < 1) { toFit(); return; }
    if (popout) sizedAt = null; // the zoom is the operator's now, about the pointer
    zoomAt(cx, cy, factor);
  }, { passive: false });
  viewport.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    const [cx, cy] = local(ev);
    viewport.setPointerCapture(ev.pointerId);
    edit = grab(cx, cy);
    if (!edit) { drag = { x: ev.clientX, y: ev.clientY, ox: view.ox, oy: view.oy, cx, cy, t: performance.now() }; viewport.classList.add("panning"); }
  });
  viewport.addEventListener("pointermove", (ev) => {
    const [cx, cy] = local(ev);
    showCursor(cx, cy);
    if (edit) return edit.move(...toImage(cx, cy));
    if (!drag) { viewport.style.cursor = crosshairAt(cx, cy) ? "move" : CURSORS[roiHandleAt(cx, cy)] || ""; return; }
    // a pan only once the press has moved CLICK_PX: a click's jitter moves nothing and keeps a fitted or held view
    if (!drag.panned && Math.hypot(ev.clientX - drag.x, ev.clientY - drag.y) < CLICK_PX) return;
    drag.panned = true;
    view = { ...view, ox: drag.ox + ev.clientX - drag.x, oy: drag.oy + ev.clientY - drag.y, moved: true };
    if (popout) sizedAt = null; // panned: a resize keeps the image where it was put
    draw();
  });
  const endDrag = (ev) => {
    if (edit) { (R.gestureEnds(ev.type) === "commit" ? edit.end : edit.cancel)(); edit = null; } // a cancelled gesture writes nothing
    if (drag && overlaysOn() && ev.type === "pointerup" && Math.hypot(ev.clientX - drag.x, ev.clientY - drag.y) < CLICK_PX && performance.now() - drag.t < 400) {
      const [ix, iy] = toImage(drag.cx, drag.cy).map(Math.floor);
      clearTimeout(clickTimer);
      clickTimer = setTimeout(() => clicks.forEach((f) => f(ix, iy)), 500);
    }
    drag = null;
    viewport.classList.remove("panning");
  };
  viewport.addEventListener("pointerup", endDrag);
  viewport.addEventListener("pointercancel", endDrag);
  viewport.addEventListener("pointerleave", () => { $("cursor").textContent = ""; });
  viewport.addEventListener("dblclick", () => { clearTimeout(clickTimer); toFit(); });
  // 1:1 shows the whole image at 100 %: the box grows to the image's size (`sizedAt` 1, hug), the page or the
  // panel scrolling where the window is smaller. Fit, a double click (or, on the main page, zooming out) puts the
  // box back under the window and fits the image. Neither touches the window, in the pop-out either: its size is
  // the operator's (the window's corner) and its Fit window's, on request. There 1:1 holds the image at 100 %,
  // centred, as the window changes (`sizedAt`), so Fit window's larger window shows all of it.
  const popout = document.body.classList.contains("popout");
  function centredAt(scale) { view = { scale, ox: (vw - iw * scale) / 2, oy: (vh - ih * scale) / 2, moved: true }; draw(); }
  function toOne() {
    if (popout) { sizedAt = 1; resize(); return; }
    sizedAt = 1; hug(); resize(); // each reads the box's new size at once (resize), so the zoom is never worked out on the old one
  }
  function toFit() { sizedAt = null; hug(); view.moved = false; resize(); }
  function fitWindow() {
    if (!popout || !iw || !ih) return;
    // A zoomed or panned image is held at its zoom, centred now and in the new window; an untouched one stays
    // fitted, so it still follows the window (its corner, full screen) afterwards.
    if (view.moved) { sizedAt = view.scale; centredAt(sizedAt); }
    const delta = R.windowFor(R.nativeBox(iw * view.scale, ih * view.scale),
      [viewport.clientWidth, viewport.clientHeight], [window.outerWidth, window.outerHeight],
      [screen.availWidth, screen.availHeight]);
    window.resizeBy(...delta);
  }
  function fullscreen() {
    if (document.fullscreenElement === viewport) { document.exitFullscreen(); return; }
    if (viewport.closest("[hidden]")) return; // no image shown (none relayed, or a wavefront map in its place)
    viewport.requestFullscreen().catch(() => {});
  }
  // The pop-out's image-only mode: every control, reading and header out of sight, the image filling the window
  // (the layout changes, the resize observer refits). It lasts until the window closes: a pop-out always opens with
  // its controls. The image's edge then carries its state (camera_rules.js's imageEdge, judged with the frame rate).
  // It is view-only: the overlays stay drawn, a press on one pans, and a drag or a click under way when the
  // mode changes, either way, is dropped (a click is told 500 ms late, so one made while hidden would write after).
  function imageOnly(on) {
    if (!popout) return;
    if (edit) { edit.cancel(); edit = null; }
    clearTimeout(clickTimer); drag = null; viewport.classList.remove("panning");
    document.body.classList.toggle("image-only", on);
    sizedAt = null; view.moved = false;
    resize();
    ($(on ? "show-controls" : "image-only") || {}).focus?.(); // keyboard and screen readers follow the way back
  }
  const imageOnlyNow = () => document.body.classList.contains("image-only");
  $("image-fullscreen").addEventListener("click", fullscreen);
  if ($("image-only")) $("image-only").addEventListener("click", () => imageOnly(true));
  $("show-controls").addEventListener("click", () => imageOnly(false));
  document.addEventListener("keydown", (event) => {
    const typing = event.target instanceof Element && event.target.closest("input,select,textarea,[contenteditable=true]"); // a field's own keys
    if (event.repeat || event.altKey || event.metaKey || event.ctrlKey || typing) return;
    const key = event.key.toLowerCase();
    if (key === "f") fullscreen();
    else if (key === "h") imageOnly(!imageOnlyNow());
    else if (key === "escape" && imageOnlyNow() && !document.fullscreenElement) imageOnly(false); // in full screen Esc leaves that first
  });
  if ($("fit-window")) $("fit-window").addEventListener("click", fitWindow);
  $("zoom-fit").addEventListener("click", toFit);
  $("zoom-one").addEventListener("click", toOne);
  $("zoom-fit").title = "fit the image to the window (or double-click the image)";
  $("zoom-one").title = popout ? "the image at 100 %, kept centred (Fit window then sizes the window to hold it)" : "the image at 100 %, the page scrolling to show all of it";
  new ResizeObserver(resize).observe(viewport);

  function showCursor(cx, cy) {
    if (!lum) return;
    const hit = window.GeecsFrameViewer.sampleAt(view, cx, cy, iw, ih, geometry, lum, fw);
    $("cursor").textContent = hit ? `x ${hit.x}  y ${hit.y}  ${geometry ? "bin peak" : words().value} ${hit.value}` : "";
  }

  // ---- the frame loop: one request in flight, latest wins, paused while hidden
  const shown = [];
  const failed = (e) => { $("image-error-text").textContent = String(e.message || e); $("image-error").hidden = false; };
  // The mode's words: the note beside the toggle, the levels' hint.
  function sayMode() {
    const w = words();
    $("raw-note").textContent = [box.dataset.relayUrl && !raw ? "Overview · up to 1 Hz" : "", w.note].filter(Boolean).join(" · ");
    $("raw-note").dataset.state = w.overlays ? "" : "degraded";
    $("levels-hint").textContent = box.dataset.relayUrl && !raw ? "Peak-binned sensor counts. This browser remembers the display levels for each camera." : w.hint;
  }
  rawIn.addEventListener("change", () => {
    if (lum && mode() !== "overview") save();
    raw = rawIn.checked;
    // nothing of the other mode is drawn again: its lum goes, its last picture stays until this mode's first frame
    lum = null; heldRaw = null; rawHist = null; geometry = null; shown.length = 0;
    rawState = { ...rawState, transform: transformNow() };
    full = rawState.full || R.ASSUMED_FULL;
    showLevels();
    sayMode();
    draw();
    $("image-error").hidden = true;
    modes.forEach((f) => f()); // the plots drawn from this mode's histogram now, not at their next poll
  });
  // the rate ages on its own clock, so a request still waiting reads as frames stopping, not as the last rate
  setInterval(() => {
    while (shown.length && shown[0] < performance.now() - 2000) shown.shift();
    const age = heldRaw?.receivedAt === undefined ? "" : ` · frame age ${R.relayFrameAge(heldRaw, performance.now()).toFixed(1)} s`;
    $("fps").textContent = `${(shown.length / 2).toFixed(1)} new frames/s${age}`;
    if (popout) {
      const alarms = [...document.querySelectorAll("#camera .alarms")].some((el) => el.textContent.trim());
      const chip = $("device-state");
      const edge = R.imageEdge({ error: !$("image-error").hidden, frame: !!heldRaw, age: heldRaw?.receivedAt === undefined ? null : R.relayFrameAge(heldRaw, performance.now()),
        device: chip?.dataset.state, deviceWord: chip?.textContent.trim(), alarms });
      viewport.dataset.edge = edge.state;
      const state = $("image-state"); // the edge's words, a dot and a word, shown while the image is not fine
      state.dataset.state = edge.state; state.hidden = edge.state === "ok";
      if (state.textContent !== edge.why) state.textContent = edge.why; // a live region: read out only when its words change
    }
  }, 500);

  // ---- update overlays on every change (the readings and the device's errors are the rail's)
  let queued = false;
  function refresh() {
    queued = false;
    // the transform changed under a held raw frame: drawn again with the new one (before the first, only said)
    if (heldRaw && transformNow() !== rawState.transform) takeRaw(heldRaw);
    else if (!heldRaw) rawState = { ...rawState, transform: transformNow() };
    sayMode();
    sized();
    draw();
    hooks.forEach((f) => f());
  }
  const hooks = [], modes = [];
  P.on(() => { if (!queued) { queued = true; requestAnimationFrame(refresh); } });

  // ---- wiring; what camera_controls.js uses
  buildLut();
  for (const el of [cmapSel, scaleSel, blackIn, whiteIn]) el.addEventListener("change", () => {
    const editLevels = el === blackIn || el === whiteIn;
    if (editLevels) autoLive.checked = false;
    buildLut(); recolour(); save(editLevels);
  });
  autoLive.addEventListener("change", () => save(!autoLive.checked && !!lum));
  $("auto-once").addEventListener("click", () => { if (lum) { autoLevels(); recolour(); save(); } });
  $("reset-levels").addEventListener("click", () => { blackIn.value = 0; whiteIn.value = full; scaleSel.value = "linear"; autoLive.checked = false; buildLut(); recolour(); save(); });
  $("roi-show").addEventListener("change", draw);

  // ---- writes: device_writes.js (the module's put route, sent once, a hazard asked first); the rail drawn
  // disabled while a list runs, and a refusal drops this viewer's held edits (the image snaps back to the readbacks)
  const write = window.GeecsDeviceWrites.make(P, () => hooks.forEach((f) => f()), () => { held.xh = {}; held.roi = null; draw(); });
  const writeOrSay = write.write, hazardsOf = write.hazardsOf;
  const W = window.GeecsCameraView = { write: writeOrSay, busy: write.busy, hazardsOf, value, hooks, modes, clicks, layers, toView, redraw: draw, displayHistogram: () => rawHist, frameSize: () => (overlaysOn() ? [iw, ih] : [0, 0]) }; // an unknown transform's geometry is not the ROI's
  resize();
  sayMode();
  if (box.dataset.relayUrl) {
    // No form, so no lease, while a view that draws in the image's place has paused the frames: the box carries
    // `data-frames-paused` and a `geecs:frames` event on the document says so (a wavefront sensor's maps, wavefront_maps.js).
    const updateRelay = GeecsFrameRelayClient.deviceView(box, "Camera page", () => box.dataset.framesPaused ? null : raw ? "full" : "overview", f => {
      if (!heldRaw || f.tag !== heldRaw.tag) shown.push(performance.now());
      takeRaw(f);
    }, (reason, status) => {
      const message = R.relayMessage(reason, status, raw);
      if (message) failed(message);
      else $("image-error").hidden = true;
    });
    rawIn.addEventListener("change", updateRelay);
    document.addEventListener("geecs:frames", updateRelay);
  }
})();
