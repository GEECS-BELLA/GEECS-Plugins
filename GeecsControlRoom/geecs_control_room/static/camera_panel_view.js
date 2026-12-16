/* The camera panel viewer's live half: one tile per camera, each drawing its relay's overview through the theme's
 * frame viewer (GeecsFrameViewer.create) at the camera's orientation, with its crosshairs and the reference mark
 * over it; the bar on top selects a camera and holds the selected one's display.
 *
 * Frames: each tile's own GeecsFrameRelayClient stream (the overview, binned as the camera page's), asked only
 * while the window is shown and released when it closes. An enlarged tile asks its full frame (2 Hz) instead and
 * the others ask nothing; a relay that refuses the full frame leaves it on its overview, saying so.
 * Orientation and crosshairs: the camera's roles over Hare (as the camera page reads them), their PVs from the
 * module's device entry. A tile's state and words, its remembered display and mark, the crosshairs' places and
 * the beam's centre are camera_panel_view_rules.js's. Nothing here writes to a camera: the display, the
 * crosshairs hidden and the mark are this browser's alone.
 */
(function () {
  "use strict";
  const V = window.GeecsFrameViewer, CR = window.GeecsCameraRules, R = window.GeecsCameraPanelViewRules;
  const C = JSON.parse(document.getElementById("panel-view-config").textContent);
  const $ = (id) => document.getElementById(id);
  const root = document.body.dataset.root || "";
  const MAPS = V.PALETTES.map((p) => p.id);
  const sel = { camera: $("selected"), cmap: $("cmap"), scale: $("scale"), low: $("low"), lowOut: $("low-out"),
    level: $("level"), levelOut: $("level-out"), auto: $("auto"), enlarge: $("enlarge"), mark: $("mark"), unmark: $("unmark"),
    snapshot: $("snapshot"), snapshotAll: $("snapshot-all"), crosshairs: $("crosshair-list"), panelDisplay: $("panel-display"),
    saveDisplay: $("save-display"), saveStatus: $("save-status") };
  const tilesBox = $("tiles");
  let hare = null, selected = 0, open = true, enlarged = null;
  let CFG = null, call = null, canSave = false, saving = false;  // the configurator, once it answers; a save under way (Save to panel)
  const RAIL_KEY = "geecs-control-room:camera-panel:rail", VERSION_POLL_MS = 15000;
  const token = (name) => (typeof getComputedStyle === "function" ? getComputedStyle(document.body).getPropertyValue(name).trim() : "");

  function load(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; /* a private window: this page only */ }
  }
  function save(key, value) {
    try { if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value); } catch (_) { /* this page only */ }
  }

  // ---- one tile
  // Drawing is three steps, each redoing only what its trigger changes: a new frame or orientation re-orients
  // the frame (and takes its own levels while auto); a colour map, scale or level change repaints the pixels
  // through the map's 256-step table (rebuilt only for a new map or scale: the levels are setFrame's low and high,
  // so a frame's own levels moving with its noise rebuild nothing); a resize, a zoom, a crosshair or the mark only
  // redraws them at the tile's size. The frame's levels count into one reused histogram, and the beam's centre is
  // looked for at most once a second.
  function tile(spec, el, index) {
    const canvas = el.querySelector("canvas"), chip = el.querySelector(".chip"), frameBox = el.querySelector(".frame");
    const ageEl = el.querySelector("footer .age"), readoutEl = el.querySelector("footer .readout");
    const viewer = V.create(canvas);
    // the display: a tile the panel saves one for opens with it, this browser's changes kept for this panel apart
    // (Panel's takes it back); any other tile, as this browser last showed the camera, in every panel
    const saved = R.panelDisplay(spec.display, MAPS), cameraOwn = R.storedDisplay(load(R.displayKey(spec.camera)), MAPS);
    const key = saved ? R.panelDisplayKey(C.name, spec.camera) : R.displayKey(spec.camera), own = saved ? load(key) : null;
    // the crosshairs hidden are always the camera's own (per camera, never tied to a panel's saved display)
    const t = { spec, el, canvas, index, saved, displayKey: key,
      display: !saved ? cameraOwn : { ...(own ? R.storedDisplay(own, MAPS) : saved), hide: cameraOwn.hide },
      mark: R.storedReference(load(R.referenceKey(spec.camera))), raw: null, error: "", note: "", fullRefused: false,
      transform: null, xh: {}, oriented: null, geometry: null, auto: null, levels: null, full: null, lut: null, lutKey: "",
      hist: null, view: null, zoom: null, beam: null, beamAt: -Infinity, resuming: false };
    const known = () => V.knownOrientation(t.transform);
    const drawnAs = () => (known() ? t.transform : "None");  // an unknown orientation: drawn as it comes (as the camera page)
    const size = () => (t.geometry ? [t.geometry.width, t.geometry.height] : t.oriented ? [t.oriented.width, t.oriented.height] : [0, 0]);
    // the mark only at a known orientation, the one it was taken at (an unread one is no orientation at all)
    const markShown = () => (t.mark && known() && t.mark.orientation === t.transform ? t.mark : null);
    const ownLevels = (data) => {
      if (!t.hist || t.hist.length < t.full + 1) t.hist = new Uint32Array(t.full + 1);
      return R.frameLevels(data, t.full, t.hist);
    };

    function prepare() {
      const f = t.raw;
      if (!f) return;
      t.geometry = f.step > 1 ? V.overviewGeometry(drawnAs(), f.sw, f.sh, f.step) : null;
      t.oriented = V.transformFrame(drawnAs(), f.data, f.width, f.height) || f;
      t.full = f.full;
      t.auto = t.display.level ? null : ownLevels(t.oriented.data);
      findBeam(false);
      recolour();
    }

    // the beam's centre, looked for only while a mark is drawn to measure it against, at most once a second
    // (`now`: at once, as when the mark is set)
    function findBeam(now) {
      const o = t.oriented, [iw, ih] = size();
      if (!o || !markShown()) { t.beam = null; return; }
      if (!now && performance.now() - t.beamAt < 1000) return;
      t.beamAt = performance.now();
      const black = R.levelsFor(t.display, t.auto || { black: 0, white: t.full }, t.full).black;
      t.beam = R.beamCentre(o.data, o.width, o.height, black, t.geometry, iw, ih);
    }

    function recolour() {
      const o = t.oriented;
      if (!o) return;
      if (!t.display.level && t.auto === null) t.auto = ownLevels(o.data);  // Auto turned back on
      t.levels = R.levelsFor(t.display, t.auto, t.full);
      const cmap = t.display.cmap || V.DEFAULT_PALETTE, scale = t.display.scale, key = `${cmap}|${scale}`;
      if (key !== t.lutKey) { t.lut = V.lut(cmap, scale, 0, 255, 255); t.lutKey = key; }  // the map's 256 steps, the scale bent in
      const { black: lo, white: hi } = t.levels;
      viewer.setFrame({ width: o.width, height: o.height, data: o.data, full: t.full }, t.lut, lo, hi);
      paint();
    }

    function paint() {
      const box = frameBox.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(box.width * dpr)), h = Math.max(1, Math.round(box.height * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }  // a drag or a zoom keeps the canvas
      const o = t.oriented;
      if (!o) return;
      const [iw, ih] = size();
      const view = t.zoom || V.fit(box.width, box.height, iw, ih);
      t.view = view;
      viewer.draw(view, iw, ih, t.geometry, dpr);
      const ctx = canvas.getContext("2d");
      // the crosshairs in the camera's own geometry (TRANS1's, as the camera page draws them): only at a known orientation
      if (known()) {
        for (const n of Object.keys(t.xh).map(Number).sort((a, b) => a - b)) {
          if (t.display.hide.includes(n)) continue;
          const v = t.xh[n], x = R.crosshair(v, view, iw, ih, n, (v.choices || [])[v.shape] === "Rectangle");
          if (x) drawCrosshair(ctx, x);
        }
      }
      const m = markShown();
      if (m) drawMark(ctx, (m.x + 0.5) * view.scale + view.ox, (m.y + 0.5) * view.scale + view.oy);
      if (index === selected) drawControls();
    }

    function status() {
      const age = t.raw ? CR.relayFrameAge(t.raw, performance.now()) : null;
      // back in the grid, a tile released while another was enlarged resumes: its last frame is not "held"
      const s = t.resuming && !t.error ? { state: "degraded", why: "resuming" } : R.tileState({ problem: spec.problem, relay: spec.relay, error: t.error, frame: !!t.raw, age });
      el.dataset.state = s.state;
      chip.dataset.state = s.state;
      if (chip.textContent !== (s.why || "live")) chip.textContent = s.why || "live";
      const words = t.raw ? [`frame ${t.raw.number} · ${age.toFixed(1)} s`] : [];
      if (t.raw && !known()) words.push("orientation unknown");
      if (t.raw && markShown()) words.push(R.offsetWords(t.beam, t.mark) || "no beam to measure");
      else if (t.raw && t.mark) words.push(known() ? `mark hidden: taken at ${t.mark.orientation}` : "mark hidden until the orientation is read");
      if (t.note) words.push(t.note);
      ageEl.textContent = words.join(" · ");
    }

    // ---- the pointer: the pixel under it read out; on an enlarged tile the wheel zooms and a drag moves it;
    // shift-click marks that pixel
    const at = (e) => { const b = frameBox.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    const hitAt = (cx, cy) => {
      const o = t.oriented, [iw, ih] = size();
      return o && t.view ? V.sampleAt(t.view, cx, cy, iw, ih, t.geometry, o.data, o.width) : null;
    };
    let drag = null;
    frameBox.addEventListener("pointerdown", (e) => {
      if (enlarged !== index || e.button !== 0 || e.shiftKey || !t.view) return;
      drag = { x: e.clientX, y: e.clientY, ox: t.view.ox, oy: t.view.oy, moved: false };
      if (frameBox.setPointerCapture) frameBox.setPointerCapture(e.pointerId);
    });
    frameBox.addEventListener("pointermove", (e) => {
      if (drag && enlarged !== index) drag = null;  // back in the grid mid-drag: the drag is over
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        if (drag.moved) { t.zoom = { ...t.view, ox: drag.ox + dx, oy: drag.oy + dy, moved: true }; paint(); }
        return;
      }
      const [cx, cy] = at(e);
      readoutEl.textContent = R.readoutWords(hitAt(cx, cy), !!t.geometry);
    });
    const endDrag = () => { drag = null; };
    frameBox.addEventListener("pointerup", endDrag);
    frameBox.addEventListener("pointercancel", endDrag);
    frameBox.addEventListener("pointerleave", () => { if (!drag) readoutEl.textContent = ""; });
    frameBox.addEventListener("wheel", (e) => {
      if (enlarged !== index || !t.view) return;
      e.preventDefault();
      const [cx, cy] = at(e), b = frameBox.getBoundingClientRect(), [iw, ih] = size();
      t.zoom = V.zoomAt(t.view, cx, cy, e.deltaY < 0 ? 1.25 : 0.8, V.fitScale(b.width, b.height, iw, ih));
      paint();
    }, { passive: false });
    frameBox.addEventListener("click", (e) => {
      if (!e.shiftKey || !known()) return;  // a mark needs the orientation it is taken at
      const hit = hitAt(...at(e));
      if (hit) setMark({ x: hit.x, y: hit.y, orientation: drawnAs() });
    });

    function setMark(mark) {
      t.mark = mark;
      save(R.referenceKey(spec.camera), mark ? JSON.stringify(mark) : null);
      findBeam(true); paint(); status();
      if (index === selected) drawControls();
    }
    function markBeam() {
      const o = t.oriented;
      if (!o || !t.levels || !known()) return;
      const [iw, ih] = size(), beam = R.beamCentre(o.data, o.width, o.height, t.levels.black, t.geometry, iw, ih);
      if (beam) { setMark({ ...beam, orientation: drawnAs() }); return; }
      const said = "no beam to mark: nothing rises above the levels' low end";
      t.note = said; status();
      setTimeout(() => { if (t.note === said) { t.note = ""; status(); } }, 4000);  // never another note's
    }

    // the form this tile asks: its overview in the grid; enlarged, its full frame (the overview if refused)
    const form = () => (!open || document.hidden ? null : enlarged === null ? "overview" : enlarged !== index ? null : t.fullRefused ? "overview" : "full");
    let stream = null;
    if (spec.relay && !spec.problem) {
      stream = GeecsFrameRelayClient(spec.relay, spec.camera, C.bin, (f) => { t.raw = f; t.error = ""; t.resuming = false; prepare(); status(); },
        (reason, code) => {
          // the full frame refused (held to its overview, not served, over the host's budget): the overview, said
          if ([403, 404, 429].includes(code) && form() === "full") {
            t.fullRefused = true; t.error = ""; t.note = `full frame refused (${reason}): showing the overview`;
            t.update(); status(); return;
          }
          // a refusal's own words (the camera page's Raw hint names a control this window has not)
          const hint = code === 403 && !t.fullRefused ? " · enlarge it, or open its camera page, for the full frame" : "";
          t.error = !reason ? "" : reason + hint;
          status();
        }, "Camera panel");
      watchRoles(t, (role) => {
        // a new orientation: re-oriented, and the beam looked for at once (a mark back in view gives its offset)
        if (role === "transform") { t.beamAt = -Infinity; prepare(); status(); } else { paint(); if (index === selected) drawCrosshairList(); }
      });
    }
    t.update = () => stream && stream(form());
    t.leaveEnlarged = () => { t.zoom = null; if (t.fullRefused) { t.fullRefused = false; t.note = ""; } };
    t.showable = !!spec.relay && !spec.problem;
    t.known = known;
    Object.assign(t, { recolour, status, paint, markBeam, setMark });
    new ResizeObserver(paint).observe(frameBox);
    el.addEventListener("dblclick", (e) => {
      if (e.shiftKey) return;  // a shift-click's mark, not an enlarge
      select(index); setEnlarged(enlarged === index ? null : index);
    });
    return t;
  }

  function drawCrosshair(ctx, x) {
    ctx.save(); ctx.lineWidth = 1.5; ctx.strokeStyle = ctx.fillStyle = x.colour || token("--accent");
    ctx.beginPath();
    if (x.box) ctx.rect(x.cx - x.halfX, x.cy - x.halfY, 2 * x.halfX, 2 * x.halfY);  // Shape Rectangle: the box its spans make
    else { ctx.moveTo(x.cx - x.halfX, x.cy); ctx.lineTo(x.cx + x.halfX, x.cy); ctx.moveTo(x.cx, x.cy - x.halfY); ctx.lineTo(x.cx, x.cy + x.halfY); }
    ctx.stroke();
    ctx.font = "11px " + (token("--ff-mono") || "monospace"); ctx.fillText(x.name, x.cx + 6, x.cy - 6); ctx.restore();
  }
  // the mark: a dashed ring and cross in the accent over a paper halo, so it reads on a bright or a dark frame
  function drawMark(ctx, cx, cy) {
    const shape = () => { ctx.beginPath(); ctx.arc(cx, cy, 9, 0, 2 * Math.PI); ctx.moveTo(cx - 16, cy); ctx.lineTo(cx - 4, cy); ctx.moveTo(cx + 4, cy); ctx.lineTo(cx + 16, cy);
      ctx.moveTo(cx, cy - 16); ctx.lineTo(cx, cy - 4); ctx.moveTo(cx, cy + 4); ctx.lineTo(cx, cy + 16); ctx.stroke(); };
    ctx.save(); ctx.setLineDash([4, 3]);
    ctx.lineWidth = 3.5; ctx.strokeStyle = token("--paper"); shape();
    ctx.lineWidth = 1.5; ctx.strokeStyle = token("--accent"); shape();
    ctx.restore();
  }

  // The camera's orientation and crosshairs, as their roles' PVs stream over Hare (the module's device entry names them).
  async function watchRoles(t, changed) {
    try {
      const r = await fetch(`${root}/api/devices/${encodeURIComponent(t.spec.camera)}`, { signal: AbortSignal.timeout(5000) });
      if (!r.ok) throw new Error(`the module answered ${r.status}`);
      const { roles } = await r.json();
      const entries = (roles || []).filter((e) => e.pv && (e.role === "transform" || R.crosshairRole(e.role)));
      hare ||= window.GeecsHare && window.GeecsHare.fromPage();
      if (!hare) return;
      for (const { role, pv, choices } of entries) {
        const xh = R.crosshairRole(role);
        if (xh) t.xh[xh.n] ||= {};
        hare.watch([pv], (_, frame, meta) => {
          const live = frame && frame.connected && !["INVALID", "MAJOR"].includes(frame.severity);
          if (!xh) {
            const value = live ? CR.transformName(frame, { enumChoices: meta.enumChoices || choices }) : null;
            if (t.transform === value) return;  // a diff that changes nothing redraws nothing
            t.transform = value; changed(role); return;
          }
          const v = t.xh[xh.n], value = live ? frame.value : null;
          if (xh.key === "shape") v.choices = (meta.enumChoices && meta.enumChoices.length ? meta.enumChoices : choices) || v.choices;
          if (v[xh.key] === value) return;
          v[xh.key] = value; changed(role);
        });
      }
    } catch (_) { setTimeout(() => watchRoles(t, changed), 10000); }
  }

  const tiles = Array.from(document.querySelectorAll("#tiles .tile"), (el, i) => tile(C.tiles[i], el, i));

  // ---- selection, and one tile enlarged
  function select(i, focus) {
    selected = i;
    tiles.forEach((t, k) => {
      t.el.classList.toggle("selected", k === i);
      t.el.setAttribute("aria-checked", String(k === i));
      t.el.tabIndex = k === i ? 0 : -1;  // one tab stop for the group: arrows move within it
    });
    if (enlarged !== null && enlarged !== i) setEnlarged(i);  // enlarged follows the selection (or the grid, for one that can't show)
    if (focus) tiles[i].el.focus();  // after: a tile out of sight takes no focus
    sel.camera.value = String(i);
    const spec = tiles[i].spec, page = $("camera-page");
    page.hidden = !!spec.problem;
    page.href = `${root}/device/camera/${encodeURIComponent(spec.camera)}`;
    drawControls(); drawCrosshairList(); drawRail();
  }
  function setEnlarged(i) {
    if (i !== null && !tiles[i].showable) i = null;  // a tile with no frame is never enlarged: the grid
    if (enlarged === i) return;
    if (enlarged !== null) tiles[enlarged].leaveEnlarged();
    if (i === null) tiles.forEach((t, k) => { if (k !== enlarged && t.raw) { t.resuming = true; t.status(); } });  // released ones resume
    enlarged = i;
    if (i === null) delete tilesBox.dataset.enlarged; else tilesBox.dataset.enlarged = String(i);
    tiles.forEach((t, k) => t.el.classList.toggle("enlarged", k === i));
    sel.enlarge.textContent = i === null ? "Enlarge" : "‹ Grid";
    update(); drawControls();
  }
  sel.enlarge.addEventListener("click", () => setEnlarged(enlarged === null ? selected : null));

  // ---- the rail: the selected camera's page in its controls-only mode, framed; loaded only while it is open
  let railOpen = load(RAIL_KEY) === "1";
  function drawRail() {
    const rail = $("rail"), toggle = $("rail-toggle"), frame = $("rail-frame"), none = $("rail-none");
    rail.dataset.open = String(railOpen);
    $("rail-wrap").hidden = !railOpen;
    toggle.setAttribute("aria-expanded", String(railOpen));
    toggle.textContent = railOpen ? "‹ Controls" : "Controls ›";
    const spec = railOpen && tiles[selected] ? tiles[selected].spec : null;
    none.hidden = !(spec && spec.problem); frame.hidden = !spec || !!spec.problem;
    if (spec && spec.problem) none.textContent = `${spec.label}: ${spec.problem}, so it has no controls here.`;
    // a hidden frame still runs: closed, or on a tile with no controls, the page is unloaded (about:blank)
    const src = spec && !spec.problem ? `${root}/device/camera/${encodeURIComponent(spec.camera)}?rail=1` : "about:blank";
    if (frame.getAttribute("src") !== src) frame.setAttribute("src", src);
  }
  function toggleRail() {
    railOpen = !railOpen;
    save(RAIL_KEY, railOpen ? "1" : "0");
    drawRail();
  }
  $("rail-toggle").addEventListener("click", toggleRail);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && enlarged !== null) { setEnlarged(null); return; }  // from a slider, a select or a crosshair too
    const typing = e.target instanceof Element && e.target.closest("input,select,textarea,[contenteditable=true]");
    if (typing || e.repeat || e.altKey || e.metaKey || e.ctrlKey) return;
    const key = e.key.toLowerCase();
    if (key === "c") toggleRail();
    else if (key === "m") tiles[selected].markBeam();
  });
  // the operator the rail's writes are from: the name every page shares (its page follows the storage event)
  const operator = $("operator");
  operator.value = window.GeecsOperator ? window.GeecsOperator.get() : "";
  operator.addEventListener("change", () => window.GeecsOperator && window.GeecsOperator.set(operator.value.trim()));
  // a name set in another tab: shown here too (the rail's page follows it the same way), unless being typed
  window.addEventListener("storage", () => { if (document.activeElement !== operator && window.GeecsOperator) operator.value = window.GeecsOperator.get(); });

  // ---- the selected camera's display
  function drawControls() {
    const t = tiles[selected];
    if (!t) return;
    const live = !!t.raw, showable = !!t.spec.relay && !t.spec.problem;
    sel.cmap.value = t.display.cmap || V.DEFAULT_PALETTE;
    sel.scale.value = t.display.scale;
    sel.auto.checked = !t.display.level;
    sel.level.disabled = sel.low.disabled = !live || sel.auto.checked;
    sel.auto.disabled = !live;
    sel.mark.disabled = !live || !t.known();  // a mark needs the orientation it is taken at
    sel.cmap.disabled = sel.scale.disabled = sel.snapshot.disabled = !showable;
    sel.enlarge.disabled = enlarged === null && !showable;  // ‹ Grid is always there to go back
    sel.unmark.disabled = !t.mark;
    sel.snapshotAll.disabled = enlarged !== null;  // the other tiles are out of sight, so not drawn
    // the panel's display: taken back when this browser's differs; saved from here once the configurator answers
    sel.panelDisplay.hidden = !t.saved;
    sel.panelDisplay.disabled = !t.saved || R.sameShown(t.display, t.saved);
    sel.saveDisplay.hidden = !canSave;
    sel.saveDisplay.disabled = !canSave || !showable || saving || (!!t.saved && R.sameShown(t.display, t.saved));
    if (live && t.levels) {
      const { black: lo, white: hi } = t.levels;
      sel.low.max = String(t.full - 1); sel.low.value = String(lo); sel.lowOut.value = `${lo} counts`;
      sel.level.max = String(t.full); sel.level.value = String(hi); sel.levelOut.value = `${hi} counts`;
    } else { sel.lowOut.value = ""; sel.levelOut.value = ""; }
  }
  function changeDisplay(next) {
    const t = tiles[selected];
    t.display = { ...t.display, ...next };
    storeDisplay(t, Object.keys(next).some((k) => k !== "hide"), "hide" in next);
    t.recolour(); t.paint(); drawControls();
  }
  // A tile's display kept: the crosshairs hidden under the camera's own key; on a tile the panel saves a display
  // for, what it draws (map, scale, levels) under the panel's key: each only when it changed (`shown`, `hidden`), so
  // hiding a crosshair never pins this browser to the panel's display as it was, nor a map choice reach the camera's.
  function storeDisplay(t, shown, hidden) {
    if (!t.saved) { save(t.displayKey, JSON.stringify(t.display)); return; }
    if (hidden) {
      const camera = R.storedDisplay(load(R.displayKey(t.spec.camera)), MAPS);
      save(R.displayKey(t.spec.camera), JSON.stringify({ ...camera, hide: t.display.hide }));
    }
    if (shown) save(t.displayKey, JSON.stringify({ ...t.display, hide: [] }));
  }
  // Panel's: the display the panel saves for the tile, this browser's own for this panel forgotten
  sel.panelDisplay.addEventListener("click", () => {
    const t = tiles[selected];
    if (!t.saved) return;
    save(t.displayKey, null);
    t.display = { ...t.saved, hide: t.display.hide };
    t.recolour(); t.paint(); drawControls();
  });

  // ---- Save to panel: the selected camera's display written into the saved panel, through the configurator's
  // own save flow (embed.js, as the camera panels page saves), from the Operator named on the bar
  const query = "?experiment=" + encodeURIComponent(C.experiment || "");
  const say = (words, state) => {
    const p = document.createElement("p"); p.className = "state-line"; p.dataset.state = state; p.textContent = words;
    sel.saveStatus.replaceChildren(p);
  };
  function connect() {
    if (!C.api) return;
    const s = document.createElement("script"); s.src = `${C.api}/static/embed.js`;
    const gaveUp = setTimeout(() => { s.onload = s.onerror = null; }, 8000);  // no configurator: no Save to panel, nothing else lost
    s.onerror = () => clearTimeout(gaveUp);
    s.onload = () => {
      clearTimeout(gaveUp);
      if (!window.GeecsConfigurator) return;
      CFG = window.GeecsConfigurator; call = CFG.caller(C.api);
      call("GET", "/api/kinds").then((r) => { if (r.status === 200) { canSave = true; drawControls(); } }).catch(() => {});
    };
    document.head.append(s);
  }
  // saveFlow disables its button while it asks and enables it on every answer (a commit, a 409, a refusal, an
  // error): this stand-in for it keeps the bar's button in step through every redraw
  const flowButton = { get disabled() { return saving; }, set disabled(busy) { saving = !!busy; drawControls(); } };
  sel.saveDisplay.addEventListener("click", async () => {
    const t = tiles[selected], camera = t.spec.camera, doc = R.displayDocument(t.display);
    const id = `${C.name}.yaml`, operator = $("operator");
    saving = true; drawControls(); sel.saveStatus.replaceChildren();
    const done = () => { saving = false; drawControls(); };
    try {
      const r = await call("GET", `/api/documents/camera_panel/${encodeURIComponent(id)}${query}`);
      if (r.status !== 200 || !r.body.valid) { say(`The configurator did not open this panel (${r.status}): nothing was saved.`, "failed"); done(); return; }
      if (r.body.read_only) { say("This panel is another box's, or the configurator is read-only: nothing was saved.", "degraded"); done(); return; }
      const current = r.body.document, at = (current.cameras || []).findIndex((c) => c.camera === camera);
      if (at < 0) { say(`${t.spec.label} is no longer in the saved panel: reload the window.`, "degraded"); done(); return; }
      const next = { ...current, cameras: current.cameras.map((c, i) => (i === at ? { ...c, display: doc } : c)) };
      const etag = r.body.etag;
      done();  // the flow's own from here: flowButton follows it
      // a 409 is the flow's banner; pressing again opens the panel as it now is and saves onto that
      CFG.saveFlow({ call, kind: "camera_panel", query: () => query, etag: () => etag, docId: () => id,
        operator: () => { const name = operator.value.trim(); if (name && window.GeecsOperator) window.GeecsOperator.set(name); return name; },
        noOperator: () => operator.focus(), status: sel.saveStatus, button: flowButton, dryRun: () => "none", create: () => false,
        form: () => ({ value: () => next, invalid: () => [], setErrors: (errs) => say(errs.map((e) => e.message || String(e)).join("; "), "failed") }),
        value: () => next,
        saved: (b) => {
          if (b.outcome === "proposed") return;  // a proposal: the panel on main is as it was
          // the panel now opens the tile as saved; this browser's own display for this panel is forgotten, unless
          // it was changed while the save ran (then it is kept, and differs)
          t.spec.display = doc; t.saved = R.panelDisplay(doc, MAPS);
          t.displayKey = R.panelDisplayKey(C.name, camera);
          if (R.sameShown(t.display, t.saved)) save(t.displayKey, null); else storeDisplay(t, true, false);
          drawControls();
        },
      })(false);
    } catch (e) { say(`The configurator did not answer: ${e.message || e}`, "failed"); done(); }
  });
  // the selected camera's crosshairs, each shown or hidden here (its own Use is the camera's, never changed)
  function drawCrosshairList() {
    const t = tiles[selected];
    if (!t) return;
    const numbers = Object.keys(t.xh).map(Number).sort((a, b) => a - b);
    if (!numbers.length) {
      const p = document.createElement("span"); p.className = "dim";
      p.textContent = t.spec.problem || !t.spec.relay ? "no crosshairs: no frame here" : "no crosshairs read yet";
      sel.crosshairs.replaceChildren(p); return;
    }
    sel.crosshairs.replaceChildren(...numbers.map((n) => {
      const v = t.xh[n], label = document.createElement("label"), box = document.createElement("input"), text = document.createElement("span");
      box.type = "checkbox"; box.checked = !t.display.hide.includes(n); box.dataset.crosshair = String(n);
      box.addEventListener("change", () => changeDisplay({ hide: box.checked ? t.display.hide.filter((k) => k !== n) : [...t.display.hide, n].sort((a, b) => a - b) }));
      const name = typeof v.name === "string" && v.name.trim() ? v.name.trim() : `crosshair ${n}`;
      text.textContent = [1, true].includes(v.use) ? name : v.use === undefined || v.use === null ? `${name} (not read yet)` : `${name} (off on the camera)`;
      label.replaceChildren(box, text);
      return label;
    }));
  }
  sel.camera.replaceChildren(...C.tiles.map((s, i) => { const o = document.createElement("option"); o.value = String(i); o.textContent = s.label; return o; }));
  V.paletteOptions(sel.cmap, null);
  sel.camera.addEventListener("change", () => select(Number(sel.camera.value)));
  sel.cmap.addEventListener("change", () => changeDisplay({ cmap: sel.cmap.value }));
  sel.scale.addEventListener("change", () => changeDisplay({ scale: sel.scale.value }));
  sel.auto.addEventListener("change", () => {
    const l = tiles[selected].levels;  // Auto off keeps the levels the frame was drawn at
    changeDisplay(sel.auto.checked || !l ? { level: null, black: null } : { level: l.white, black: l.black });
  });
  sel.low.addEventListener("input", () => changeDisplay({ black: Number(sel.low.value), level: tiles[selected].levels.white }));
  sel.level.addEventListener("input", () => changeDisplay({ level: Number(sel.level.value), black: tiles[selected].levels.black }));
  sel.mark.addEventListener("click", () => tiles[selected].markBeam());
  sel.unmark.addEventListener("click", () => tiles[selected].setMark(null));
  tiles.forEach((t, i) => {
    t.el.addEventListener("click", () => select(i));
    t.el.addEventListener("keydown", (e) => {
      // left and right through the tiles in order; up and down a row, held at the grid's edge
      const row = Math.min(tiles.length, 4), next = { ArrowRight: (i + 1) % tiles.length, ArrowLeft: (i - 1 + tiles.length) % tiles.length,
        ArrowDown: i + row < tiles.length ? i + row : i, ArrowUp: i - row >= 0 ? i - row : i }[e.key];
      if (next !== undefined) { e.preventDefault(); select(next, true); }
      else if (e.key === " ") { e.preventDefault(); select(i); }
      else if (e.key === "Enter") { e.preventDefault(); select(i); setEnlarged(enlarged === i ? null : i); }
    });
  });

  // ---- snapshots: what the tile shows, crosshairs and mark included, with a caption saying what and when
  function download(canvas, name) {
    canvas.toBlob((blob) => {
      if (!blob) return;
      const a = document.createElement("a"), url = URL.createObjectURL(blob);
      a.href = url; a.download = name; a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    }, "image/png");
  }
  function caption(t, date) {
    const l = t.levels || { black: 0, white: 0 };
    return R.snapshotCaption({ label: t.spec.label, camera: t.spec.camera, number: t.raw ? t.raw.number : null, date,
      cmap: t.display.cmap || V.DEFAULT_PALETTE, low: l.black, high: l.white, scale: t.display.scale });
  }
  function compose(list, title, date) {
    const dpr = window.devicePixelRatio || 1, line = Math.round(18 * dpr), columns = Math.min(list.length, 4), rows = Math.ceil(list.length / columns);
    const w = Math.max(...list.map((t) => t.canvas.width)), h = Math.max(...list.map((t) => t.canvas.height));
    const head = title ? line : 0, out = document.createElement("canvas");
    out.width = columns * w; out.height = head + rows * (h + line);
    const c = out.getContext("2d");
    c.fillStyle = token("--surface"); c.fillRect(0, 0, out.width, out.height);
    c.fillStyle = token("--ink"); c.font = `${Math.round(11 * dpr)}px ${token("--ff-mono") || "monospace"}`; c.textBaseline = "middle";
    if (title) c.fillText(title, 6 * dpr, line / 2);
    list.forEach((t, k) => {
      const x = (k % columns) * w, y = head + Math.floor(k / columns) * (h + line);
      c.drawImage(t.canvas, x, y);
      c.fillText(caption(t, date), x + 6 * dpr, y + h + line / 2, w - 12 * dpr);
    });
    return out;
  }
  sel.snapshot.addEventListener("click", () => {
    const t = tiles[selected], date = new Date();
    download(compose([t], "", date), R.snapshotName(t.spec.camera, date));
  });
  sel.snapshotAll.addEventListener("click", () => {
    const date = new Date();
    download(compose(tiles, C.title, date), R.snapshotName(C.title, date));
  });

  // ---- the saved panel changed since this window opened: said, with Reload (never reloaded under the operator)
  async function checkVersion() {
    if (!open || document.hidden) return;
    try {
      const r = await fetch(`${root}/camera-panels/${encodeURIComponent(C.name)}/version`, { signal: AbortSignal.timeout(5000), cache: "no-store" });
      if (!r.ok && r.status !== 404) return;  // the Control Room answering badly: what is said stays, until the next check
      let said = "";
      if (r.status === 404) said = "This panel was deleted on the camera panels page.";
      else {
        const v = await r.json();
        // a change that is this window's own save (the panel as drawn, displays and all): taken as the version
        if (!v.problem && v.version !== C.version && R.panelIsDrawn(v.panel, C.title, tiles.map((t) => t.spec))) C.version = v.version;
        said = v.problem ? `This panel no longer loads: ${v.problem}.` : v.version !== C.version ? "This panel was changed on the camera panels page." : "";
      }
      $("changed").hidden = !said;
      $("changed-text").textContent = said;
      $("reload").hidden = !said.startsWith("This panel was changed");
    } catch (_) { /* the Control Room unreachable: the next check */ }
  }
  $("reload").addEventListener("click", () => window.location.reload());

  // ---- frames only while the window is shown; released when it closes
  function update() { tiles.forEach((t) => t.update()); }
  document.addEventListener("visibilitychange", () => { update(); checkVersion(); });
  window.addEventListener("pagehide", () => { open = false; update(); });
  window.addEventListener("pageshow", () => { open = true; update(); });
  setInterval(() => tiles.forEach((t) => t.status()), 1000);
  setInterval(checkVersion, VERSION_POLL_MS);
  select(0);
  tiles.forEach((t) => t.status());
  update();
  connect();
})();
