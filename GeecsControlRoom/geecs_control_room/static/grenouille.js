// The GRENOUILLE page, DOM only (device_grenouille.html): one instrument of three devices. The page's device is
// the pulse retrieved live (window.GeecsDevicePage); its two cameras are other devices of the page
// (GeecsDevicePage.other, on the same socket). One rail for both: device_rail.js asks this script whose control an
// element is (its `data-of` ancestor), and each camera writes through its own device_writes.js.
// The curves are asked of /arrays when the analysis has a new frame, at most once a second, one request in flight,
// and only while the tab is visible: one array of one frame, so a phase is never drawn on another shot's
// intensity. The last shots are the sample's values (/sample), asked with them. The picture is the camera host
// relay's overview, leased for the camera that shows alone. The rules are grenouille_rules.js's.
(function () {
  "use strict";
  const P = window.GeecsDevicePage, R = window.GeecsGrenouilleRules, L = window.GeecsLiveAnalysisRules, C = window.GeecsCameraRules, D = window.GeecsDeviceRules, V = window.GeecsFrameViewer, G = window.GeecsPlot;
  const box = document.getElementById("camera");
  if (!P || !R || !box) return;
  const $ = (id) => document.getElementById(id);
  // TIMEOUT_MS is past the routes' own waits on the IOC, so a silent IOC is the route's words.
  const POLL_MS = 1000, TIMEOUT_MS = 10000;
  const of = (page, role) => { const f = page.frame(role); return f && f.connected !== false ? f.value : undefined; };
  const value = (role) => of(P, role);
  const label = (page, role) => { const v = of(page, role), words = page.meta(role).enumChoices; return typeof v === "number" && words ? words[v] : v; };

  // ---- the two cameras: each its own device, its own writes and its own outcome line
  const cams = [...box.querySelectorAll("[data-of][data-camera]")].map((el) => {
    const view = el.dataset.of, page = P.other(el.dataset.camera), writes = window.GeecsDeviceWrites.make(page, refresh);
    return { view, word: view === "temporal" ? "Temporal" : "Spatial", page, writes: { ...writes, write: (pairs, confirmed, opts) => writes.write(pairs, confirmed, { ...opts, out: $(`${view}-out`) }) } };
  });
  const own = window.GeecsDeviceWrites.make(P, refresh), ownWrites = { ...own, write: (pairs, confirmed, opts) => own.write(pairs, confirmed, { ...opts, out: $("pulse-out") }) }; // the retrieval's settings
  const whose = (el) => { const own = el.closest("[data-of]"); return own && cams.find((c) => c.view === own.dataset.of); };
  const rail = window.GeecsDeviceRail.make({ ...P, for: (el) => { const c = whose(el); return c ? c.page : P; }, on() {} }, box, { for: (el) => { const c = whose(el); return c ? c.writes : ownWrites; } });

  // ---- the picture: the chosen camera's newest frame, whole
  const buttons = $("views") ? [...$("views").querySelectorAll("[data-view]")] : [];
  const canvas = $("picture"), viewport = $("viewport"), viewer = V.create(canvas);
  const pictures = {}, leases = [];
  let view = buttons.length ? buttons[0].dataset.view : null, vw = 0, vh = 0;
  // How it is drawn, this browser's alone and kept for each camera apart from that camera's own page: the colour map,
  // the scale, and levels found in every frame (the default) or held, as fractions of the full scale.
  const cmap = $("cmap"), scaling = $("scale"), auto = $("auto-live"), black = $("level-lo"), white = $("level-hi"), OVERVIEW = "overview";
  let display = {}, full = null, shown = null; // the drawn frame's full scale and levels, null while none is drawn
  const looks = {}; // by camera: what this page has when the browser stores nothing
  const displayKey = () => `geecs-control-room:${buttons.find((x) => x.dataset.view === view).dataset.camera}:grenouille`;
  function recall() {
    if (!cmap) return;
    try { display = JSON.parse(localStorage.getItem(displayKey())) || looks[view] || {}; } catch (_) { display = looks[view] || {}; }
    V.paletteOptions(cmap, display.cmap);
    scaling.value = ["linear", "sqrt", "log"].includes(display.scale) ? display.scale : "linear";
    auto.checked = display.auto !== false;
  }
  function keep(levels) { // levels: {black, white} to hold from now on, null for the next frame's own
    display = looks[view] = { cmap: cmap.value, scale: scaling.value, auto: auto.checked, levels: levels ? C.storeLevels(display, OVERVIEW, levels.black, levels.white, full) : levels === null ? undefined : display.levels };
    try { localStorage.setItem(displayKey(), JSON.stringify(display)); } catch (_) { /* this page's alone */ }
  }
  function levelsOf(f) {
    const found = () => C.autoLevels(C.histogram(f.data, f.full), f.full);
    if (auto.checked) return found();
    if (!display.levels) keep(found()); // held before any frame had come: the first one's
    return C.storedLevels(display, OVERVIEW, f.full);
  }
  function showLevels() {
    black.max = full - 1; white.max = full;
    black.disabled = white.disabled = false;
    for (const [el, v] of [[black, shown.black], [white, shown.white]]) if (document.activeElement !== el) el.value = v; // never under a hand that types
  }
  function pane(id, state, title, text) {
    $(id).hidden = !state;
    if (!state) return;
    $(id).dataset.state = state; $(`${id}-title`).textContent = title; $(`${id}-text`).textContent = text || "";
  }
  function picture() {
    const b = buttons.find((x) => x.dataset.view === view), got = pictures[view] || {};
    $("picture-of").textContent = "";
    if (!b || !b.dataset.camera) return blank("error", "No camera", "This device's entry names no camera to show here.");
    if (!b.dataset.relayUrl) return blank("error", "Image unavailable", `No frame relay is configured for ${b.dataset.camera}.`);
    if (got.why) return blank("error", "No frame", got.why);
    if (!got.frame) return blank("loading", "Waiting for a frame", "");
    const f = got.frame, scale = Math.min(vw / f.sw, vh / f.sh);
    pane("picture-none", null);
    full = f.full;
    shown = levelsOf(f);
    showLevels();
    viewer.setFrame({ width: f.width, height: f.height, data: f.data, full }, C.lut(cmap.value, scaling.value, shown.black, shown.white, full)); // a colour a count: log keeps the faint ones apart
    viewer.draw({ scale, ox: (vw - f.sw * scale) / 2, oy: (vh - f.sh * scale) / 2 }, f.sw, f.sh, f.step > 1 ? C.overviewGeometry("None", f.sw, f.sh, f.step) : null);
    words();
  }
  function blank(state, title, text) {
    full = shown = null;
    if (cmap) black.disabled = white.disabled = true; // levels are counts of a frame's full scale
    canvas.getContext("2d").setTransform(1, 0, 0, 1, 0, 0);
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    pane("picture-none", state, title, text);
  }
  function words() { // the frame's own number and age: a held one says so, whatever the camera counts
    const f = (pictures[view] || {}).frame;
    if (!f || !$("picture-none").hidden) return;
    const age = C.relayFrameAge(f, performance.now()), held = C.frameAgeWords(age);
    $("picture-of").textContent = `frame ${f.number}, ${age.toFixed(1)} s old${held ? `, ${held}` : ""}`;
  }
  for (const b of buttons) {
    if (b.dataset.relayUrl && window.GeecsFrameRelayClient) {
      leases.push(window.GeecsFrameRelayClient.deviceView(b, "GRENOUILLE page", () => (view === b.dataset.view ? "overview" : null), (frame) => {
        pictures[b.dataset.view] = { frame };
        if (view === b.dataset.view) picture();
      }, (reason, status) => {
        const was = pictures[b.dataset.view] || {}, why = C.relayMessage(reason, status, true) || null;
        if (!why && !was.why) return;
        pictures[b.dataset.view] = { frame: was.frame, why };
        if (view === b.dataset.view) picture();
      }));
    }
    b.addEventListener("click", () => {
      view = b.dataset.view;
      delete pictures[view]; // nothing from before it was chosen
      for (const x of buttons) x.setAttribute("aria-pressed", String(x === b));
      leases.forEach((update) => update());
      recall();
      picture();
    });
  }
  recall();
  if (cmap) {
    for (const el of [cmap, scaling]) el.addEventListener("change", () => { keep(); picture(); });
    auto.addEventListener("change", () => { keep(auto.checked ? undefined : shown); picture(); }); // turned off, the levels drawn stay
    for (const [el, name] of [[black, "black"], [white, "white"]]) el.addEventListener("change", () => {
      if (!shown) return;
      const n = C.whole(el.value);
      if (n !== null) { auto.checked = false; keep({ ...shown, [name]: n }); picture(); }
      el.value = shown[name]; // as applied; what is no number changes nothing
    });
  }
  new ResizeObserver(() => {
    const dpr = window.devicePixelRatio || 1, r = viewport.getBoundingClientRect();
    vw = r.width; vh = r.height;
    canvas.width = Math.round(vw * dpr); canvas.height = Math.round(vh * dpr);
    picture();
  }).observe(viewport);

  // ---- the pulse: the curves of one frame, through the theme's template
  let pulse = null, why = null, reading = false, kept = null;
  const failed = () => { const flags = value("flags"); return typeof flags === "number" && flags & 1 ? value("last_error") || "The analysis gave no reason." : ""; };
  const state = () => ({ answers: P.word("connected"), connected: value("connected"), stream: value("stream_status"), frames: P.word("analysed"), error: failed(), note: value("note") || "", edited: value("edited") === 1, found: typeof value("pulse_width") === "number", saturated: value("saturated_pixels") });
  function react(host, data, layout) {
    try { // a drawing fault never stops the page
      window.Plotly.react(host, data, G.layout(layout), G.config({ displayModeBar: false }));
      G.watch(host);
    } catch (e) { console.error(e); }
  }
  function line(what, host, unit) {
    const c = pulse.curves, t = R.pulseTraces(c, what), range = R.span(t[0].x, t[0].y);
    react(host, t, {
      uirevision: what, showlegend: true, margin: { l: 48, r: 52, t: 8, b: 40 },
      xaxis: { title: { text: unit }, ...G.axisFormat(unit), ...(range ? { range, autorange: false } : {}) },
      yaxis: { range: [0, 1.05], title: { text: "" } },
      yaxis2: G.merge(G.layout({}).yaxis, { overlaying: "y", side: "right", showgrid: false, zeroline: false, title: { text: "rad" } }),
    });
  }
  function map(name, host) {
    react(host, [{ ...R.traceMap(pulse.curves[name]), type: "heatmap", zmin: 0, zmax: 1, showscale: false, colorscale: G.colourscale(false, G.mapColours()), hovertemplate: "%{x:.1f} nm, %{y:.0f} fs: %{z:.2f}<extra></extra>" }], {
      uirevision: name, hovermode: "closest", margin: { l: 48, r: 8, t: 8, b: 36 }, xaxis: { title: { text: "nm" } }, yaxis: { title: { text: "fs" }, autorange: "reversed" },
    });
  }
  function draw() {
    const none = why || !pulse || R.blank(pulse.curves.temporal_intensity);
    for (const id of ["plot-time", "plot-spectrum", "plot-measured", "plot-retrieved"]) $(id).closest(".plot-panel").hidden = !!none;
    if (none) {
      // the reason is a record of its own, and the next frame may have cleared or changed it: the first words seen
      // since this frame was read are kept with it, and none at all is still "no pulse"
      const now = state();
      if (pulse && !pulse.said && (now.note || now.error)) pulse.said = now;
      const w = R.noPulse(pulse ? pulse.shot : null, (pulse && pulse.said) || now, why);
      pane("pulse-none", w.state, w.title, w.text);
      return;
    }
    pane("pulse-none", null);
    $("pulse-of").textContent = $("fit-of").textContent = `shot ${pulse.shot}`;
    if (!G || !window.Plotly) return;
    line("temporal", $("plot-time"), "fs");
    line("spectral", $("plot-spectrum"), "nm");
    map("measured_trace", $("plot-measured"));
    map("retrieved_trace", $("plot-retrieved"));
  }

  // ---- the retrieval's settings: what differs from the recipe, and saving it there. The save is the configurator's own
  // editor (<configurator>/static/embed.js, its check, its diff, its commit by the operator), opened on the recipe the
  // analysis names with the numbers running filled in (the stored recipe
  // may have changed since the program read it); nothing is written until its Save.
  const save = $("save-recipe");
  let editor = null;
  const script = (src) => new Promise((done, fail) => { const s = document.createElement("script"); s.src = src; s.onload = done; s.onerror = () => fail(new Error(`${src} did not load`)); document.head.append(s); });
  function retrieval() {
    const edits = R.edits(value("measure_edits")), line = $("retrieval-line"), text = R.editWords(value("measure_edits"), value("settings_error"), P.word("connected"));
    if (line && line.textContent !== text) line.textContent = text;
    if (save) save.disabled = !edits || !R.running(value) || !R.recipeStem(value("recipe"));
  }
  if (save) save.addEventListener("click", async () => {
    const edits = R.edits(value("measure_edits")), running = R.running(value), id = R.recipeStem(value("recipe")), out = $("pulse-out");
    if (!edits || !running || !id) return;
    try {
      if (!window.GeecsForm) await script(box.dataset.form);
      editor = editor || script(`${box.dataset.editor}/static/embed.js`).catch((e) => { editor = null; throw e; });
      await editor;
      window.GeecsConfigurator.open({ api: box.dataset.editor, kind: "analysis_recipe", experiment: "", id, fields: ["measure"], edits: { measure: edits }, running: { measure: running }, operator: () => $("operator").value,
        onSaved: (a) => { if (a.outcome === "committed") { out.dataset.state = "ok"; out.textContent = "Saved to the recipe. The program reads it when it next starts; until then it runs these numbers as an edit."; } } });
    } catch (e) { out.dataset.state = "error"; out.textContent = `The recipe's editor did not open: ${e.message}`; }
  });

  // ---- the last shots: the sample's own values, each frame once
  const shots = R.TRENDS.map(([name, words, unit]) => {
    const f = document.createElement("figure"), c = document.createElement("figcaption"), host = document.createElement("div");
    c.textContent = `${words}, ${unit}`;
    host.className = "shot-plot"; host.setAttribute("role", "img"); host.setAttribute("aria-label", `${words} of the last shots, ${unit}`);
    f.append(c, host);
    $("shots").append(f);
    return { name, host, caption: c, words: c.textContent };
  });
  function trend() {
    if (!kept || !G || !window.Plotly) return;
    for (const { name, host, caption, words } of shots) {
      const served = name in kept.points;
      caption.textContent = served ? words : `${words}: not in this analysis's sample`;
      if (served) react(host, [L.trendTrace(kept.points[name] || [], name)], { uirevision: "shots", showlegend: false, margin: { l: 44, r: 8, t: 4, b: 28 }, xaxis: { type: "date", nticks: 3, tickformat: "%H:%M:%S", tickangle: 0 }, yaxis: { title: { text: "" }, nticks: 4 } });
    }
  }

  async function ask(url) {
    return C.within(TIMEOUT_MS, async (signal) => {
      const r = await fetch(url, { cache: "no-store", signal }), body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.detail || `answered ${r.status}`);
      return body;
    });
  }
  async function read() {
    // the arrays are shared and held a moment: until the one here names the newest frame itself, it is asked again
    const layout = value("curves_layout"), newest = R.frameName(value("unique_id"), value("analysed"));
    if (!layout || reading || document.hidden || (pulse && !why && R.frameName(pulse.shot, pulse.count) === newest)) return;
    reading = true;
    ask(box.dataset.sampleUrl).then((values) => {
      const before = kept;
      if (L.isSample(values)) kept = L.record(kept, values, Date.now());
      if (kept !== before) trend();
    }).catch(() => {}); // the last shots' alone: the pulse neither needs it nor waits for it
    try {
      const curves = await ask(box.dataset.arraysUrl), got = R.unpack(layout, (curves.arrays || {}).curves);
      if (!got) throw new Error("the curves came without the layout that explains them");
      pulse = got; why = null;
      draw();
    } catch (e) {
      why = e.message === "timed out" ? "the Control Room did not answer in time" : e instanceof TypeError ? "the Control Room did not answer" : e.message;
      draw();
    } finally { reading = false; }
  }

  // ---- the words, on every change of a value or a verdict (once a frame) and once a second for what ages
  let shownNotices = "", queued = false;
  function notices() {
    const list = R.notices({
      cams: cams.filter((c) => c.page.view() && c.page.view().ok).map(({ view: v, word, page }) => ({ view: v, word, answers: page.word("state"), frames: page.word("cam1_counter"), acquire: of(page, "acquire"), lock: label(page, "lock"), owner: of(page, "owner") })),
      pulse: state(),
    });
    const key = JSON.stringify(list);
    if (key === shownNotices) return; // a live region: read out only when its words change
    shownNotices = key;
    $("notices").replaceChildren(...list.map(({ state: s, title, text }) => {
      const n = document.createElement("div"), dot = document.createElement("span"), t = document.createElement("b"), m = document.createElement("span");
      n.className = "notice"; n.dataset.state = s; dot.className = "dot"; dot.dataset.state = s; dot.setAttribute("aria-hidden", "true");
      t.textContent = title; m.textContent = text;
      n.append(dot, t, m);
      return n;
    }));
  }
  function refresh() { if (!queued) { queued = true; requestAnimationFrame(update); } }
  function update() {
    queued = false;
    rail.fill();
    retrieval();
    notices();
    words();
    if (!$("pulse-none").hidden) draw(); // its words follow the records
    if (!pulse && !why) read(); // the first as soon as its layout is here
  }
  P.on(refresh);
  document.addEventListener("visibilitychange", () => { for (const k in pictures) delete pictures[k]; picture(); read(); });
  window.addEventListener("geecs:theme", () => { picture(); draw(); });
  setInterval(() => { refresh(); read(); }, POLL_MS);
  picture();
  draw();
  refresh();
  read();
})();
