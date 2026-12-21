/* The camera panel viewer's live half: one tile per camera, each drawing its relay's overview through the theme's
 * frame viewer (GeecsFrameViewer.create) at the camera's orientation, with crosshair 1 over it; the bar on top
 * selects a camera and holds the selected one's colour map and white level.
 *
 * Frames: each tile's own GeecsFrameRelayClient stream (the overview, binned as the camera page's), asked only
 * while the window is shown and released when it closes. Orientation and crosshair 1: the camera's roles over
 * Hare (as the camera wall reads them), its PVs from the module's device entry. A tile's state and words, its
 * remembered display and the crosshair's place are camera_panel_view_rules.js's; nothing here writes to a camera.
 */
(function () {
  "use strict";
  const V = window.GeecsFrameViewer, CR = window.GeecsCameraRules, R = window.GeecsCameraPanelViewRules;
  const C = JSON.parse(document.getElementById("panel-view-config").textContent);
  const $ = (id) => document.getElementById(id);
  const root = document.body.dataset.root || "";
  const MAPS = V.PALETTES.map((p) => p.id);
  const ROLES = ["transform", ...["use", "x", "y", "sx", "sy", "r", "g", "b"].map((k) => "crosshair1_" + k)];
  const selectSel = $("selected"), cmapSel = $("cmap"), levelIn = $("level"), levelOut = $("level-out"), autoBox = $("auto");
  let hare = null, selected = 0, open = true;
  const RAIL_KEY = "geecs-control-room:camera-panel:rail";

  function stored(camera) {
    let text = null;
    try { text = localStorage.getItem(R.displayKey(camera)); } catch (_) { /* a private window: this page only */ }
    return R.storedDisplay(text, MAPS);
  }
  function store(camera, display) {
    try { localStorage.setItem(R.displayKey(camera), JSON.stringify(display)); } catch (_) { /* this page only */ }
  }

  // ---- one tile
  // Drawing is three steps, each redoing only what its trigger changes: a new frame or orientation re-orients
  // the frame (and takes its own white level while auto); a colour map or level change rebuilds the colour
  // table (cached) and the pixels; a resize or a crosshair change only redraws them at the tile's size.
  function tile(spec, el) {
    const canvas = el.querySelector("canvas"), chip = el.querySelector(".chip"), footer = el.querySelector("footer");
    const viewer = V.create(canvas);
    const t = { spec, el, display: stored(spec.camera), raw: null, error: "", transform: null, values: {},
      oriented: null, geometry: null, auto: null, level: null, full: null, lut: null, lutKey: "" };
    const known = () => V.knownOrientation(t.transform);

    function prepare() {
      const f = t.raw;
      if (!f) return;
      const name = known() ? t.transform : "None";  // an unknown orientation: drawn as it comes, overlays hidden (as the camera page)
      t.geometry = f.step > 1 ? V.overviewGeometry(name, f.sw, f.sh, f.step) : null;
      t.oriented = V.transformFrame(name, f.data, f.width, f.height) || f;
      t.full = f.full;
      t.auto = t.display.level ? null : V.autoLevels(V.histogram(t.oriented.data, f.full), f.full).white;
      recolour();
    }

    function recolour() {
      const o = t.oriented;
      if (!o) return;
      if (!t.display.level && t.auto === null) t.auto = V.autoLevels(V.histogram(o.data, t.full), t.full).white;  // Auto turned back on
      t.level = R.levelFor(t.display, t.auto, t.full);
      const cmap = t.display.cmap || V.DEFAULT_PALETTE, key = `${cmap}|${t.level}|${t.full}`;
      if (key !== t.lutKey) { t.lut = V.lut(cmap, "linear", 0, t.level, t.full); t.lutKey = key; }
      viewer.setFrame({ width: o.width, height: o.height, data: o.data, full: t.full }, t.lut);
      paint();
    }

    function paint() {
      const box = el.querySelector(".frame").getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(box.width * dpr)); canvas.height = Math.max(1, Math.round(box.height * dpr));
      const o = t.oriented;
      if (!o) return;
      const iw = t.geometry ? t.geometry.width : o.width, ih = t.geometry ? t.geometry.height : o.height;
      const view = V.fit(box.width, box.height, iw, ih);
      viewer.draw(view, iw, ih, t.geometry, dpr);
      // crosshair 1 in the camera's own geometry (TRANS1's, as the camera page draws it): only at a known orientation
      const x = known() && R.crosshair(t.values, view, iw, ih);
      if (x) {
        const ctx = canvas.getContext("2d");
        ctx.strokeStyle = x.colour; ctx.lineWidth = 1.5; ctx.beginPath();
        ctx.moveTo(x.cx - x.halfX, x.cy); ctx.lineTo(x.cx + x.halfX, x.cy); ctx.moveTo(x.cx, x.cy - x.halfY); ctx.lineTo(x.cx, x.cy + x.halfY);
        ctx.stroke();
      }
      if (el.dataset.index === String(selected)) drawControls();
    }

    function status() {
      const age = t.raw ? CR.relayFrameAge(t.raw, performance.now()) : null;
      const s = R.tileState({ problem: spec.problem, relay: spec.relay, error: t.error, frame: !!t.raw, age });
      el.dataset.state = s.state;
      chip.dataset.state = s.state;
      if (chip.textContent !== (s.why || "live")) chip.textContent = s.why || "live";
      footer.textContent = t.raw ? `frame ${t.raw.number} · ${age.toFixed(1)} s${known() ? "" : " · orientation unknown"}` : "";
    }

    let stream = null;
    if (spec.relay && !spec.problem) {
      stream = GeecsFrameRelayClient(spec.relay, spec.camera, C.bin, (f) => { t.raw = f; t.error = ""; prepare(); status(); },
        // a refusal's own words (the camera page's Raw hint names a control this window has not)
        (reason, code) => { t.error = !reason ? "" : code === 403 ? `${reason} · its camera page asks for the full frame` : reason; status(); }, "Camera panel");
      watchRoles(t, (role) => { if (role === "transform") { prepare(); status(); } else paint(); });  // the footer says the orientation at once
    }
    t.update = () => stream && stream(open && !document.hidden ? "overview" : null);
    t.recolour = recolour; t.status = status;
    new ResizeObserver(paint).observe(el.querySelector(".frame"));
    return t;
  }

  // The camera's orientation and crosshair 1, as their roles' PVs stream over Hare (the module's device entry names them).
  async function watchRoles(t, changed) {
    try {
      const r = await fetch(`${root}/api/devices/${encodeURIComponent(t.spec.camera)}`, { signal: AbortSignal.timeout(5000) });
      if (!r.ok) throw new Error(`the module answered ${r.status}`);
      const { roles } = await r.json();
      const entries = (roles || []).filter((e) => e.pv && ROLES.includes(e.role));
      hare ||= window.GeecsHare && window.GeecsHare.fromPage();
      if (!hare) return;
      for (const { role, pv, choices } of entries) {
        hare.watch([pv], (_, frame, meta) => {
          const live = frame && frame.connected && !["INVALID", "MAJOR"].includes(frame.severity);
          const value = role === "transform" ? (live ? CR.transformName(frame, { enumChoices: meta.enumChoices || choices }) : null) : live ? frame.value : null;
          const key = role === "transform" ? null : role.replace("crosshair1_", "");
          if ((key === null ? t.transform : t.values[key]) === value) return;  // a diff that changes nothing redraws nothing
          if (key === null) t.transform = value; else t.values[key] = value;
          changed(role);
        });
      }
    } catch (_) { setTimeout(() => watchRoles(t, changed), 10000); }
  }

  const tiles = Array.from(document.querySelectorAll("#tiles .tile"), (el, i) => tile(C.tiles[i], el));

  // ---- selection and the selected camera's display
  function select(i, focus) {
    selected = i;
    tiles.forEach((t, k) => {
      t.el.classList.toggle("selected", k === i);
      t.el.setAttribute("aria-checked", String(k === i));
      t.el.tabIndex = k === i ? 0 : -1;  // one tab stop for the group: arrows move within it
    });
    if (focus) tiles[i].el.focus();
    selectSel.value = String(i);
    const spec = tiles[i].spec, page = $("camera-page");
    page.hidden = !!spec.problem;
    page.href = `${root}/device/camera/${encodeURIComponent(spec.camera)}`;
    drawControls(); drawRail();
  }

  // ---- the rail: the selected camera's page in its controls-only mode, framed; loaded only while it is open
  let railOpen = false;
  try { railOpen = localStorage.getItem(RAIL_KEY) === "1"; } catch (_) { /* this page only */ }
  function drawRail() {
    const rail = $("rail"), toggle = $("rail-toggle"), frame = $("rail-frame"), none = $("rail-none");
    rail.dataset.open = String(railOpen);
    $("rail-wrap").hidden = !railOpen;
    toggle.setAttribute("aria-expanded", String(railOpen));
    toggle.textContent = railOpen ? "‹ Controls" : "Controls ›";
    const spec = railOpen && tiles[selected] ? tiles[selected].spec : null;
    // a hidden frame still runs: closed, or on a tile with no controls, the page is unloaded (about:blank)
    const src = spec && !spec.problem ? `${root}/device/camera/${encodeURIComponent(spec.camera)}?rail=1` : "about:blank";
    if (frame.getAttribute("src") !== src) {
      // another camera's page: hidden until it has loaded, so the previous camera's controls are never there to
      // click while the selection already shows this one (a write to the camera the operator just left)
      railLoading = src !== "about:blank";
      frame.setAttribute("src", src);
    }
    const loading = !!spec && !spec.problem && railLoading;
    none.hidden = !(spec && (spec.problem || loading)); frame.hidden = !spec || !!spec.problem || loading;
    if (spec && spec.problem) none.textContent = `${spec.label}: ${spec.problem}, so it has no controls here.`;
    else if (loading) none.textContent = `Loading ${spec.label}'s controls…`;
  }
  let railLoading = false;
  // the page asked last has loaded (setting src again drops a page still loading, so its load never comes)
  $("rail-frame").addEventListener("load", () => { if (railLoading) { railLoading = false; drawRail(); } });
  function toggleRail() {
    railOpen = !railOpen;
    try { localStorage.setItem(RAIL_KEY, railOpen ? "1" : "0"); } catch (_) { /* this page only */ }
    drawRail();
  }
  $("rail-toggle").addEventListener("click", toggleRail);
  document.addEventListener("keydown", (e) => {
    const typing = e.target instanceof Element && e.target.closest("input,select,textarea,[contenteditable=true]");
    if (!typing && !e.repeat && !e.altKey && !e.metaKey && !e.ctrlKey && e.key.toLowerCase() === "c") toggleRail();
  });
  // the operator the rail's writes are from: the name every page shares (its page follows the storage event)
  const operator = $("operator");
  operator.value = window.GeecsOperator ? window.GeecsOperator.get() : "";
  operator.addEventListener("change", () => window.GeecsOperator && window.GeecsOperator.set(operator.value.trim()));
  // a name set in another tab: shown here too (the rail's page follows it the same way), unless being typed
  window.addEventListener("storage", () => { if (document.activeElement !== operator && window.GeecsOperator) operator.value = window.GeecsOperator.get(); });
  function drawControls() {
    const t = tiles[selected];
    if (!t) return;
    const live = !!t.raw;
    cmapSel.value = t.display.cmap || V.DEFAULT_PALETTE;
    autoBox.checked = !t.display.level;
    levelIn.disabled = !live || autoBox.checked; autoBox.disabled = !live; cmapSel.disabled = !t.spec.relay || !!t.spec.problem;
    if (live) { levelIn.max = String(t.full); levelIn.value = String(t.level); levelOut.value = `${t.level} counts`; } else levelOut.value = "";
  }
  function changeDisplay(next) {
    const t = tiles[selected];
    t.display = { ...t.display, ...next };
    store(t.spec.camera, t.display);
    t.recolour(); drawControls();
  }
  selectSel.replaceChildren(...C.tiles.map((s, i) => { const o = document.createElement("option"); o.value = String(i); o.textContent = s.label; return o; }));
  V.paletteOptions(cmapSel, null);
  selectSel.addEventListener("change", () => select(Number(selectSel.value)));
  cmapSel.addEventListener("change", () => changeDisplay({ cmap: cmapSel.value }));
  autoBox.addEventListener("change", () => changeDisplay({ level: autoBox.checked ? null : tiles[selected].level }));
  levelIn.addEventListener("input", () => changeDisplay({ level: Number(levelIn.value) }));
  tiles.forEach((t, i) => {
    t.el.addEventListener("click", () => select(i));
    t.el.addEventListener("keydown", (e) => {
      // left and right through the tiles in order; up and down a row, held at the grid's edge
      const row = Math.min(tiles.length, 4), next = { ArrowRight: (i + 1) % tiles.length, ArrowLeft: (i - 1 + tiles.length) % tiles.length,
        ArrowDown: i + row < tiles.length ? i + row : i, ArrowUp: i - row >= 0 ? i - row : i }[e.key];
      if (next !== undefined) { e.preventDefault(); select(next, true); }
      else if (e.key === " " || e.key === "Enter") { e.preventDefault(); select(i); }
    });
  });

  // ---- frames only while the window is shown; released when it closes
  const update = () => tiles.forEach((t) => t.update());
  document.addEventListener("visibilitychange", update);
  window.addEventListener("pagehide", () => { open = false; update(); });
  window.addEventListener("pageshow", () => { open = true; update(); });
  setInterval(() => tiles.forEach((t) => t.status()), 1000);
  select(0);
  tiles.forEach((t) => t.status());
  update();
})();
