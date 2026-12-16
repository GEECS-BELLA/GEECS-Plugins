// The HASO page, DOM only (device_haso.html): one sensor served by two IOCs. The page's device is the live
// wavefront (window.GeecsDevicePage); the sensor's camera is another device of the page (GeecsDevicePage.other,
// on the same socket). One rail for both: device_rail.js asks this script whose control an element is (a
// `data-of="camera"` ancestor), as it asks a screen, and each device writes through device_writes.js.
// A map is this server's /api/devices/<name>/map: one array, asked once a second only while it shows and the tab
// is visible, with the tag of the one held (304: nothing to send, nothing to draw). It is drawn by the theme's
// frame viewer in millimetres from the sensor's top left corner, in the theme's colours; a map with no value, a
// refusal and a map not yet confirmed as the IOC's newest are a pane with words, never a picture. The raw spots
// are the camera relay's frames, leased only while they show. The pupil's box and the chosen point are drawn over
// the map; a drag of the box writes its edges once, on release. The rules are haso_rules.js's,
// wavefront_maps_rules.js's (the range, Hold) and camera_rules.js's (the box's edges, levels).
(function () {
  "use strict";
  const P = window.GeecsDevicePage, R = window.GeecsHasoRules, M = window.GeecsWavefrontMapRules, C = window.GeecsCameraRules, D = window.GeecsDeviceRules, V = window.GeecsFrameViewer, G = window.GeecsPlot;
  const box = document.getElementById("camera");
  if (!P || !R || !box) return;
  const $ = (id) => document.getElementById(id);
  const KIT = JSON.parse($("kit-state").textContent);
  // TIMEOUT_MS is past the route's own waits on the IOC, so a silent IOC is the route's words. HOLD_MS: a dropped
  // box stays where it was put until the records read it, at most this long.
  // START_MS: a Compute accepted and not started by then (no frame yet) is no longer waited for.
  const POLL_MS = 1000, TIMEOUT_MS = 10000, HOLD_MS = 2000, START_MS = 5000, GRAB_PX = 9, EDGE_PX = 6, CLICK_PX = 4;
  const cam = box.dataset.camera ? P.other(box.dataset.camera) : null;
  const of = (page, role) => { const f = page.frame(role); return f && f.connected !== false ? f.value : undefined; };
  const value = (role) => of(P, role);
  // an enum's own word for its value
  const label = (page, role) => { const v = of(page, role), words = page.meta(role).enumChoices; return typeof v === "number" && words ? words[v] : v; };

  // ---- the controls: one rail over both devices
  const isCamera = (el) => !!cam && !!el.closest('[data-of="camera"]');
  const writes = window.GeecsDeviceWrites.make(P, refresh, () => { held = null; draw(); });
  // an accepted Compute is this viewer's: LIFT is shown here when it is done
  const W = { ...writes, write: async (pairs, ...rest) => {
    const ok = await writes.write(pairs, ...rest);
    if (ok === true && pairs.some(([r]) => r === "lift_compute")) wantLift = performance.now() + START_MS;
    return ok;
  } };
  // the camera's outcomes have their own line: two devices answer independently
  const camWrites = cam && window.GeecsDeviceWrites.make(cam, refresh);
  const camW = cam && { ...camWrites, write: (pairs, confirmed, opts) => camWrites.write(pairs, confirmed, { ...opts, out: $("camera-out") }) };
  const rail = window.GeecsDeviceRail.make({ ...P, for: (el) => (isCamera(el) ? cam : P), on() {} }, box, { for: (el) => (isCamera(el) ? camW : W) });
  const can = (role) => C.control(P.view(), P.entry(role), W.busy()).enabled;

  // ---- the view: which map, live or LIFT's, and its zoom
  const views = [...$("views").querySelectorAll("[data-view]")], sources = [...$("views").querySelectorAll("[data-source]")];
  const canvas = $("map-canvas"), ctx = canvas.getContext("2d"), viewport = $("viewport"), viewer = V.create(canvas);
  const holdIn = $("map-hold"), fullIn = $("spots-full"), spotsShown = () => view === R.SPOTS;
  holdIn.checked = false; // a browser may restore a box on reload: the scale starts free, the spots binned
  if (fullIn) fullIn.checked = false;
  let view = views[0].dataset.view, source = "live";
  // maps: each role's last answer, kept for its tag; shown: the role whose answer is confirmed as the newest now
  const maps = {}, ranges = {};
  let confirmed = null, why = null, spots = null, spotsWhy = null;
  let at = { map: null, spots: null }; // the chosen point, per unit: mm on a map, px on the spots
  let zoom = { scale: 1, ox: 0, oy: 0, moved: false }, zoomOf = null, vw = 0, vh = 0, held = null, drag = null;

  const role = () => R.roleOf(view, source);
  const size = () => { // the world the view is drawn in: the sensor in mm, or the frame in pixels
    if (spotsShown()) return spots ? [spots.sw, spots.sh] : null;
    const s = [value("width"), value("height")];
    return s.every((v) => v > 0) ? s : null;
  };
  const units = () => views.find((b) => b.dataset.view === view).dataset.units;
  const signed = () => R.rangedAs(view) !== "intensity";

  // ---- colours: the theme's, read when drawn; the scale's stops as a table for the viewer and as the bar
  function table(scale) {
    const c = document.createElement("canvas");
    c.width = 256; c.height = 1;
    const x = c.getContext("2d", { willReadFrequently: true }), g = x.createLinearGradient(0, 0, 256, 0);
    for (const [t, colour] of scale) g.addColorStop(t, colour);
    x.fillStyle = g; x.fillRect(0, 0, 256, 1);
    const px = x.getImageData(0, 0, 256, 1).data, out = [];
    for (let i = 0; i < 256; i++) out.push(px[4 * i], px[4 * i + 1], px[4 * i + 2]);
    return out;
  }
  const GREY = C.lut(V.DEFAULT_PALETTE, "linear", 0, 255, 255);
  const greyStops = () => [[0, C.crosshairColour(...GREY.slice(0, 3))], [1, C.crosshairColour(...GREY.slice(-3))]];

  function say(state, title, detail) {
    $("map-none").hidden = !state;
    viewport.classList.toggle("blank", !!state);
    $("bar").hidden = !!state;
    if (!state) return;
    $("map-none").dataset.state = state;
    $("map-none-title").textContent = title;
    $("map-none-text").textContent = detail || "";
    $("map-point").textContent = "";
    plotLines(null);
  }

  // what the view shows now: {values, nx, ny, …} to draw, or null with the pane saying why
  function current() {
    if (spotsShown()) {
      if (!box.dataset.relayUrl) return say("error", "Image unavailable", `No frame relay is configured for ${box.dataset.camera}.`), null;
      if (spotsWhy) return say("error", "No frame", spotsWhy), null;
      if (!spots) return say("loading", "Waiting for a frame", ""), null;
      return spots;
    }
    if (why) return say("error", "No map", why), null;
    const got = confirmed === role() ? maps[role()] : null;
    if (!got) return say("loading", "Reading the map", ""), null;
    if (got.blank) {
      const w = source === "lift" ? R.noLift(label(P, "lift_state"), value("lift_error")) : R.noWavefront(label(P, "light"), value("last_error"));
      return say("empty", w.title, w.detail), null;
    }
    if (!size()) return say("loading", "Reading the sensor's size", ""), null;
    return got;
  }

  // A new picture: its values through the colours, then the overlays and the lines. Called for a new answer, a
  // change of view or scale and a theme change; a zoom or a drag only draws what is held (`draw`).
  function picture() {
    const got = current();
    showMap(got);
    if (!got) return;
    say(null);
    let range, scale, lut;
    if (spotsShown()) {
      const auto = C.autoLevels(C.histogram(got.values, got.full), got.full);
      range = holdIn.checked && ranges[view] ? ranges[view] : [auto.black, auto.white];
      scale = greyStops(); lut = GREY;
    } else {
      range = M.range(R.rangedAs(view), [got.values], holdIn.checked, ranges[view]);
      scale = G.colourscale(signed(), G.mapColours()); lut = table(scale);
    }
    ranges[view] = range;
    viewer.setFrame({ width: got.nx, height: got.ny, data: got.values, full: range[1] }, lut, range[0], range[1]);
    $("bar-hi").textContent = R.num(range[1], 3); $("bar-lo").textContent = R.num(range[0], 3);
    $("bar-ramp").style.background = R.gradient(scale);
    fitNew();
    draw();
    plotLines(got);
  }
  // the header's words for what is shown: which frame it is of, and the analysis's own word
  function showMap(got) {
    const b = views.find((x) => x.dataset.view === view), chip = $("map-state");
    $("map-title").textContent = `${b.textContent.trim()}, ${units()}`;
    const lift = source === "lift" && !spotsShown();
    let text = "";
    const aged = got && spotsShown() ? C.relayFrameAge(got, performance.now()) : null, agedWords = C.frameAgeWords(aged);
    if (got && spotsShown()) text = `frame ${got.number}, ${aged.toFixed(1)} s old, ` + (got.step > 1 ? `brightest of each ${got.step} × ${got.step} pixels` : `${got.nx} × ${got.ny} pixels`);
    else if (got) {
      text = `${lift ? "LIFT, " : ""}shot ${got.shot}, ${got.nx} × ${got.ny}`;
      text += R.settingsWord(got.revision, value("settings_revision"));
      const rms = value(lift ? "lift_rms" : "rms"), pv = value(lift ? "lift_pv" : "pv");
      if (lift && value("lift_unique_id") === got.shot && value("lift_revision") === got.revision && typeof rms === "number" && typeof pv === "number") text += `, RMS ${R.num(rms, 3)}, peak to valley ${R.num(pv, 3)} um`;
    }
    $("map-of").textContent = text;
    const [who, page, counter] = spotsShown() ? ["camera", cam, "image_counter"] : lift ? ["LIFT", P, null] : ["analysis", P, "analysed"];
    const word = counter ? (page.entry(counter) ? page.word(counter) : "unknown") : (label(P, "lift_state") || "unknown").toString().toLowerCase();
    if (agedWords) { chip.textContent = agedWords; chip.dataset.state = "degraded"; return; } // the relay's frame, whatever the camera counts
    chip.textContent = `${who} ${word}`;
    chip.dataset.state = counter ? KIT[word] || "unknown" : { idle: "ok", computing: "running", failed: "failed" }[word] || "unknown";
  }

  // ---- drawing what is held: the picture at this zoom, the pupil's box, the chosen point
  const token = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
  const fit = () => { const s = size(); if (s) zoom = V.fit(vw, vh, s[0], s[1]); };
  // the maps of one sensor keep one zoom; the spots, in pixels, have their own
  function fitNew() {
    const s = size(), key = s && `${spotsShown()} ${s}`;
    if (!zoom.moved || zoomOf !== key) fit();
    zoomOf = key;
  }
  const records = () => Object.fromEntries(R.EDGES.map((e) => [e, value(`pupil_${e}`)]));
  function pupil() { // the box as drawn: the drag's while one is made or just sent, else the records'
    const now = R.boxOf(records());
    if (held && (held.dragging || (performance.now() < held.until && now && R.boxWrites(now, held.box).length))) return held.box;
    held = null;
    return now;
  }
  const boxShown = () => !spotsShown() && confirmed === role() && value("pupil_enable") === 1 && !viewport.classList.contains("blank");
  function boxRect() {
    const b = boxShown() && pupil();
    if (!b) return null;
    const [l, t] = V.toView(zoom, b.left, b.top), [r, bt] = V.toView(zoom, b.right, b.bottom);
    return { l, t, r, b: bt };
  }
  const point = () => { const s = size(), p = at[spotsShown() ? "spots" : "map"]; return p || (s && [s[0] / 2, s[1] / 2]); };
  function draw() {
    const s = size(), blank = viewport.classList.contains("blank");
    if (blank || !s) { ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, canvas.width, canvas.height); return; }
    const geometry = spotsShown() && spots.step > 1 ? C.overviewGeometry("None", spots.sw, spots.sh, spots.step) : null;
    viewer.draw(zoom, s[0], s[1], geometry);
    // each line over a wider one of the ground's colour, so it shows on any colour of the map
    const stroke = (path, colour, dash = []) => { for (const [c, w] of [[token("--surface"), 3.5], [colour, 1.5]]) { ctx.setLineDash(dash); ctx.strokeStyle = c; ctx.lineWidth = w; ctx.beginPath(); path(); ctx.stroke(); } };
    const [px, py] = V.toView(zoom, ...point()), [ex, ey] = V.toView(zoom, s[0], s[1]);
    ctx.save();
    ctx.strokeStyle = token("--muted"); ctx.lineWidth = 1; ctx.setLineDash([2, 4]);
    ctx.strokeRect(zoom.ox, zoom.oy, ex - zoom.ox, ey - zoom.oy); // the sensor's edge: a map is blank outside the pupil
    ctx.globalAlpha = 0.75;
    stroke(() => { ctx.moveTo(px - 11, py); ctx.lineTo(px + 11, py); ctx.moveTo(px, py - 11); ctx.lineTo(px, py + 11); }, token("--ink"));
    ctx.globalAlpha = 1;
    const q = boxRect();
    if (q) {
      stroke(() => ctx.rect(q.l, q.t, q.r - q.l, q.b - q.t), token("--accent"));
      ctx.fillStyle = token("--surface"); ctx.strokeStyle = token("--accent");
      for (const [x, y] of [[q.l, q.t], [q.r, q.t], [q.l, q.b], [q.r, q.b]]) { ctx.beginPath(); ctx.rect(x - 4, y - 4, 8, 8); ctx.fill(); ctx.stroke(); }
    }
    ctx.restore();
  }

  // ---- the lines through the point, Plotly through the theme's template
  const lineHosts = [$("line-across"), $("line-down")];
  function plotLines(got) {
    const s = got && size(), where = point();
    if (!G || !window.Plotly) return;
    const unit = spotsShown() ? "px" : "mm", lines = s ? R.linesAt(got, s, where) : null;
    if (lines) $("map-point").textContent = R.pointText(where, unit, lines.value, units());
    [["across", lineHosts[0]], ["down", lineHosts[1]]].forEach(([k, host]) => {
      const line = lines ? lines[k] : { at: [], values: [] };
      const data = [{ type: "scatter", mode: "lines", x: line.at, y: line.values, line: { width: 1.5 }, hovertemplate: `%{x:.2f} ${unit}<br>%{y:.4g} ${units()}<extra></extra>` }];
      const yaxis = { title: { text: units() }, ...G.axisFormat(units()), ...(holdIn.checked && lines ? { range: ranges[view], autorange: false } : { autorange: true }) };
      const xaxis = { title: { text: `${k} (${unit})` }, ...(s ? { range: [0, s[k === "across" ? 0 : 1]], autorange: false } : {}) };
      window.Plotly.react(host, data, G.layout({ xaxis, yaxis, hovermode: "closest", showlegend: false, margin: { t: 8, b: 36 } }), G.config({ displayModeBar: false }));
    });
  }
  for (const host of lineHosts) G.watch(host);

  // ---- the map's reads: one in flight, an answer for a view since left (or a tab since hidden) dropped
  let gen = 0, reading = false, timer = null;
  async function read() {
    if (reading || spotsShown() || document.hidden) return;
    reading = true;
    const g = gen, asked = role(), was = maps[asked];
    let answer = null, error = null;
    try {
      answer = await C.within(TIMEOUT_MS, async (signal) => {
        const r = await fetch(`${box.dataset.mapUrl}?of=${asked}`, { cache: "no-store", signal, headers: was ? { "If-None-Match": was.tag } : {} });
        if (r.status === 304) return was;
        if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).detail) || `answered ${r.status}`);
        const got = R.decode(await r.arrayBuffer(), r.headers.get("X-Map-Columns"), r.headers.get("X-Map-Rows"));
        if (!got.ok) throw new Error(got.why);
        return { ...got, tag: r.headers.get("ETag"), shot: Number(r.headers.get("X-Map-Shot")), revision: Number(r.headers.get("X-Map-Revision")) };
      });
    } catch (e) {
      error = e.message === "timed out" ? "the Control Room did not answer in time" : e instanceof TypeError ? "the Control Room did not answer" : e.message;
    } finally { reading = false; }
    if (answer) maps[asked] = answer;
    if (g !== gen) { read(); return; } // the view changed meanwhile: its own map now
    const same = answer && answer === was && confirmed === asked && !why;
    why = error; confirmed = error ? null : asked;
    if (!same) picture();
  }
  function schedule() { // a view shown, or the tab back: nothing held is shown until the IOC is asked again
    clearInterval(timer); timer = null;
    gen++; confirmed = null; why = null;
    if (document.hidden) spots = null;
    if (updateRelay) updateRelay();
    if (spotsShown() || document.hidden) return;
    timer = setInterval(read, POLL_MS);
    read();
  }

  // ---- the raw spots: the camera host relay's frames, its lease taken only while they show
  let updateRelay = null;
  if (box.dataset.relayUrl && window.GeecsFrameRelayClient) {
    updateRelay = window.GeecsFrameRelayClient.deviceView(box, "HASO page", () => (spotsShown() ? (fullIn.checked ? "full" : "overview") : null), (f) => {
      spots = { values: f.data, nx: f.width, ny: f.height, full: f.full, sw: f.sw, sh: f.sh, step: f.step, number: f.number, age: f.age, receivedAt: f.receivedAt };
      spotsWhy = null;
      if (spotsShown()) picture();
    }, (reason, status) => {
      if (!reason && !spotsWhy) return;
      spotsWhy = C.relayMessage(reason, status, fullIn.checked) || null;
      if (spotsShown()) picture();
    });
    fullIn.addEventListener("change", () => { spots = null; updateRelay(); picture(); });
  }

  function show(nextView, nextSource) {
    view = nextView; source = nextSource;
    for (const b of views) b.setAttribute("aria-pressed", String(b.dataset.view === view));
    for (const b of sources) b.setAttribute("aria-pressed", String(b.dataset.source === source));
    if ($("sources")) $("sources").hidden = spotsShown(); // the spots are the camera's: neither map's
    if ($("spots-full-label")) $("spots-full-label").hidden = !spotsShown();
    if (spotsShown()) { spots = null; spotsWhy = null; }
    schedule();
    picture();
  }
  for (const b of views) b.addEventListener("click", () => show(b.dataset.view, source));
  for (const b of sources) b.addEventListener("click", () => { wantLift = null; show(view, b.dataset.source); });
  holdIn.addEventListener("change", picture);
  $("map-fit").addEventListener("click", () => { fit(); draw(); });
  document.addEventListener("visibilitychange", () => { schedule(); picture(); });
  window.addEventListener("geecs:theme", picture);

  // ---- the pointer: the box's edges or the box, else a pan; a press that does not move chooses the point
  const local = (ev) => { const r = viewport.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  const CURSORS = { n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", move: "move" };
  function handleAt(x, y) {
    const q = boxRect();
    if (!q || !R.EDGES.every((e) => can(`pupil_${e}`))) return "";
    const edge = C.roiHandle(q, x, y, GRAB_PX, EDGE_PX);
    return edge || (!zoom.moved && x > q.l && x < q.r && y > q.t && y < q.b ? "move" : ""); // zoomed in, a drag inside the box pans
  }
  viewport.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || !size() || viewport.classList.contains("blank")) return;
    const [x, y] = local(ev), handle = handleAt(x, y);
    viewport.setPointerCapture(ev.pointerId);
    drag = { x, y, ox: zoom.ox, oy: zoom.oy, handle, box: handle && pupil(), edges: handle && R.dragged(handle, records()), from: V.toImage(zoom, x, y), moved: false };
  });
  viewport.addEventListener("pointermove", (ev) => {
    const [x, y] = local(ev);
    if (!drag) { viewport.style.cursor = CURSORS[handleAt(x, y)] || ""; return; }
    if (!drag.moved && Math.hypot(x - drag.x, y - drag.y) < CLICK_PX) return;
    drag.moved = true;
    if (drag.handle) held = { box: R.dragBox(drag.box, drag.handle, drag.from, V.toImage(zoom, x, y), size()), dragging: true };
    else zoom = { ...zoom, ox: drag.ox + x - drag.x, oy: drag.oy + y - drag.y, moved: true };
    draw();
    if (drag.handle) fillBox(held.box);
  });
  // the four fields follow a drag (shown, not written); the records' own values come back on the next fill
  function fillBox(b) { for (const e of R.EDGES) { const el = box.querySelector(`input[data-role="pupil_${e}"]`); if (el && !el.dataset.draft && document.activeElement !== el) el.value = String(b[e]); } }
  function released(ev) {
    const d = drag;
    drag = null;
    if (!d) return;
    if (ev.type !== "pointerup") { held = null; draw(); refresh(); return; } // a cancelled gesture writes nothing
    if (!d.moved) {
      const p = V.toImage(zoom, d.x, d.y);
      if (size() && R.inside(p, size())) { at[spotsShown() ? "spots" : "map"] = p; draw(); plotLines(current()); }
      return;
    }
    if (d.handle) writeBox(R.dropped(held.box, d.edges, records()), d.edges);
  }
  function writeBox(after, edges = R.EDGES) { // against the records, not the box as drawn: a pair typed the wrong way round is put right
    const pairs = R.boxWrites(records(), after, edges);
    if (!pairs.length) { held = null; draw(); return; }
    held = { box: after, dragging: true }; // shown as sent until every edge is answered, then until it reads back
    W.write(pairs).then((ok) => { held = ok === true ? { box: after, until: performance.now() + HOLD_MS } : null; refresh(); setTimeout(refresh, HOLD_MS + 20); });
  }
  viewport.addEventListener("pointerup", released);
  viewport.addEventListener("pointercancel", released);
  viewport.addEventListener("wheel", (ev) => {
    const s = size();
    if (!s || viewport.classList.contains("blank")) return;
    ev.preventDefault();
    const [x, y] = local(ev), whole = V.fitScale(vw, vh, s[0], s[1]);
    zoom = V.zoomAt(zoom, x, y, Math.exp(-ev.deltaY * 0.0015), whole, whole, whole * 40);
    if (zoom.scale <= whole) fit(); // all the way out is the fit again
    draw();
  }, { passive: false });
  viewport.addEventListener("dblclick", () => { fit(); draw(); });
  new ResizeObserver(() => {
    const dpr = window.devicePixelRatio || 1, r = viewport.getBoundingClientRect();
    vw = r.width; vh = r.height;
    canvas.width = Math.round(vw * dpr); canvas.height = Math.round(vh * dpr);
    if (!zoom.moved) fit();
    draw();
  }).observe(viewport);

  // ---- the page's own tools: the same roles, the same writes
  $("pupil-whole").addEventListener("click", () => {
    writeBox(R.wholeSensor([value("width"), value("height")]));
  });
  const removes = [...box.querySelectorAll('[data-title="Remove from the phase"] input[data-role]')].map((el) => el.dataset.role);
  $("remove-none").addEventListener("click", () => W.write(removes.filter((r) => value(r) === 1).map((r) => [r, 0])));

  // ---- LIFT: its line, its choice; a viewer who asked for one is shown it when it is done
  let wantLift = null, run = { state: null, made: null, since: null, done: false };
  function lift() {
    if (!sources.length) return;
    const state = label(P, "lift_state"), now = performance.now();
    run = R.liftStep(run, state, R.liftMade(value("lift_unique_id"), value("lift_revision"), value("lift_analysis_time")), now);
    $("lift-line").textContent = R.liftLine(state, run.since === null ? 0 : (now - run.since) / 1000, value("lift_analysis_time"), value("lift_error"));
    const text = R.liftLabel(value("lift_valid"), value("lift_unique_id"), state), b = sources.find((x) => x.dataset.source === "lift");
    if (b.textContent !== text) b.textContent = text;
    if (wantLift === null) return;
    if (run.done) { wantLift = null; show(spotsShown() ? views[0].dataset.view : view, "lift"); }
    else if (run.state !== "Computing" && now > wantLift) wantLift = null;
  }

  // ---- the words, on every change of a value or a verdict (once a frame) and once a second for what ages
  let shownNotices = "";
  function notices() {
    const list = R.notices({
      cam: cam && cam.view() && cam.view().ok ? { answers: cam.word("state"), detector: label(cam, "state"), frames: cam.word("cam1_counter"), acquire: of(cam, "acquire"), lock: label(cam, "lock"), owner: of(cam, "owner") } : null,
      wave: { answers: P.word("connected"), connected: value("connected"), stream: value("stream_status"), frames: P.word("analysed"), light: label(P, "light"), brightest: value("raw_max"), saturated: value("saturated"), valid: value("valid"), error: value("last_error"), refused: value("settings_error") },
    });
    const key = JSON.stringify(list);
    if (key === shownNotices) return; // a live region: read out only when its words change
    shownNotices = key;
    $("notices").replaceChildren(...list.map(({ state, title, text }) => {
      const n = document.createElement("div"), dot = document.createElement("span"), t = document.createElement("b"), m = document.createElement("span");
      n.className = "notice"; n.dataset.state = state; dot.className = "dot"; dot.dataset.state = state; dot.setAttribute("aria-hidden", "true");
      t.textContent = title; m.textContent = text;
      n.append(dot, t, m);
      return n;
    }));
  }
  let queued = false;
  function refresh() { if (!queued) { queued = true; requestAnimationFrame(update); } }
  function update() {
    queued = false;
    rail.fill();
    if (drag && drag.handle && held) fillBox(held.box);
    notices();
    lift();
    $("pupil-whole").disabled = !can("pupil_left") || !(value("width") > 0);
    $("remove-none").disabled = !removes.some((r) => can(r) && value(r) === 1);
    if ($("camera-alarms")) $("camera-alarms").textContent = D.alarmed(cam.view()).join(" · ");
    const blank = viewport.classList.contains("blank");
    if (blank) picture(); // the pane's words follow the records; a map waiting for the sensor's size is drawn
    else { showMap(spotsShown() ? spots : maps[role()]); draw(); }
  }
  P.on(refresh);
  setInterval(refresh, 1000);
  show(view, source);
  refresh();
})();
