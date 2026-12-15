// A wavefront sensor's map views, DOM only (device_wavefront.html): the choice above the image between the spot
// field (the camera page's image, as the page opens) and the sensor's two per-lenslet arrays, the wavefront and
// the lenslets' light, each drawn as a heatmap by Plotly through the theme's template (window.GeecsPlot). The
// arrays are this server's /api/devices/<name>/arrays (the family's on-request arrays, shared, read at most every
// 0.5 s there), asked once a second only while a map shows and the tab is visible; the grid (lenslets_x,
// lenslets_y) and the pitch are the page's own values from Hare (window.GeecsDevicePage). An array that does not
// fill the grid, and a frame with a value in no cell (no fit, no light), is a state pane with its words, never a
// picture. While a map shows the spot field asks for no frame: the box carries `data-frames-paused` and a
// `geecs:frames` event says so (camera.js, which owns the relay's lease, then asks the relay for no form). The
// colour range and Hold are this viewer's own, written nowhere. The rules are wavefront_maps_rules.js's.
(function () {
  "use strict";
  const P = window.GeecsDevicePage, R = window.GeecsWavefrontMapRules, C = window.GeecsCameraRules, G = window.GeecsPlot;
  const box = document.getElementById("camera"), picker = document.getElementById("map-views");
  if (!P || !R || !C || !box || !picker) return;
  const $ = (id) => document.getElementById(id);
  const KIT = JSON.parse($("kit-state").textContent);
  // TIMEOUT_MS is longer than the route's own wait on the IOC (images.py's CA_TIMEOUT_S, 3 s): a silent IOC is the
  // route's 503 with its words, never this page giving up first. GRID_HOLD_MS bridges one missed poll of the
  // module's device route (asked again 4 s after a failure, then seen at this page's next ask); a second miss ends it.
  const POLL_MS = 1000, TIMEOUT_MS = 5000, GRID_HOLD_MS = 7000;
  const buttons = [...picker.querySelectorAll("[data-view]")];
  const maps = Object.fromEntries(buttons.filter((b) => b.dataset.map).map((b) => [b.dataset.view, { role: b.dataset.map, word: b.textContent.trim(), label: b.dataset.label, units: b.dataset.units }]));
  const panel = $("map-panel"), host = $("map-plot"), holdIn = $("map-hold"), none = $("map-none"), chip = $("map-state");
  // what the spot field is: its panel and its lineouts and histogram, out of sight under a map
  const spots = [box.querySelector(".panel.image"), $("plots")].filter(Boolean);
  const value = (role) => { const f = P.frame(role); return f ? f.value : undefined; };
  // got: the route's last answer while a map shows ({arrays} or {why}); held: the range last drawn, per view;
  // lastGrid: the lenslet counts and pitch as this page last read them (wavefront_maps_rules.js's gridNow);
  // drawnAxes: the grid and axes of the plot on the page (the figure's uirevision)
  let view = "spots", got = null, gen = 0, reading = false, timer = null, lastGrid = null, drawnAxes = null;
  const held = {};
  holdIn.checked = false; // a browser may restore the box on reload: the scale starts free

  // The theme's colours for the two scales, read when drawn (a palette change redraws): two hues no palette makes
  // red about a neutral for the wavefront, the neutral up to a third for the light.
  function colours() {
    const css = getComputedStyle(document.documentElement);
    return {
      below: css.getPropertyValue("--trace-6").trim(), neutral: css.getPropertyValue("--rule").trim(),
      above: css.getPropertyValue("--trace-4").trim(), light: css.getPropertyValue("--trace-5").trim(),
    };
  }

  function say(state, title, detail) {
    none.hidden = !state;
    host.hidden = !!state; // no map: the plot is out of sight, never the last one left up
    if (!state) return;
    none.dataset.state = state;
    $("map-none-title").textContent = title;
    $("map-none-text").textContent = detail || "";
    $("map-range").textContent = "";
    $("map-grid").textContent = "";
  }

  function draw() {
    if (view === "spots") return;
    const m = maps[view];
    $("map-title").textContent = m.word;
    if (!got) return say("loading", "Reading the map", "");
    if (got.why) return say("error", R.NO_MAP, got.why);
    const values = got.arrays[m.role];
    const read = { nx: value("lenslets_x"), ny: value("lenslets_y"), pitch: value("lenslet_pitch") };
    const g = R.gridNow(read, lastGrid, performance.now(), GRID_HOLD_MS, Array.isArray(values) ? values.length : -1);
    if (g.fresh) lastGrid = g;
    const grid = R.reshape(values, g.nx, g.ny);
    if (!grid.ok) return say("empty", grid.title, grid.why);
    // a frame with a value in no cell: said, never drawn, and the range Hold keeps is left as it was
    if (R.blank(view, grid.rows)) { const w = R.blankWords(view, grid.nx, grid.ny); return say("empty", w.title, w.detail); }
    if (!G || !window.Plotly) return say("error", R.NO_MAP, "the plot library did not load");
    say(null);
    const shown = R.range(view, grid.rows, holdIn.checked, held[view]);
    held[view] = shown;
    const fig = R.figure({ view, rows: grid.rows, range: shown, axes: R.axes(grid.nx, grid.ny, g.pitch), label: m.label, units: m.units, colours: colours(), theme: G.layout(), format: G.axisFormat(m.units) });
    // Another grid, pitch or kind of axis is a new plot, never an update of the last: beside an axis held to its
    // domain (the square cells), Plotly keeps the first range the axis was given and goes back to it.
    const plot = fig.layout.uirevision === drawnAxes ? "react" : "newPlot";
    drawnAxes = fig.layout.uirevision;
    window.Plotly[plot](host, fig.data, G.layout(fig.layout), G.config());
    $("map-range").textContent = R.rangeText(view, shown, m.units, holdIn.checked);
    $("map-grid").textContent = `${grid.nx} × ${grid.ny} lenslets` + (g.held ? " · as last read" : "");
  }
  // a fault in the drawing never reaches the rest of the page, and is said where the map would be
  const redraw = () => { try { draw(); } catch (e) { console.error("wavefront maps", e); say("error", R.NO_MAP, String((e && e.message) || e)); } };
  // The plot keeps the host's size. Plotly measures the host once, when it first draws; its own `responsive`
  // listens to the window alone and skips a plot that is out of sight. So it is told whenever the host's size is
  // no longer the plot's: a window resized, or the density changed, while the map was hidden or while it shows.
  if (window.ResizeObserver) {
    new window.ResizeObserver(() => {
      const drawn = host._fullLayout;
      if (host.hidden || !host.clientWidth || !drawn || !window.Plotly) return;
      if (drawn.width === host.clientWidth && drawn.height === host.clientHeight) return;
      window.Plotly.Plots.resize(host).catch(() => { /* out of sight again: measured when it is back */ });
    }).observe(host);
  }

  // ---- the arrays: one request in flight, an answer for a view since left (or a tab since hidden) dropped
  async function read() {
    if (reading || view === "spots" || document.hidden) return;
    reading = true;
    const g = gen;
    let answer;
    try {
      answer = await C.within(TIMEOUT_MS, async (signal) => {
        const r = await fetch(box.dataset.arraysUrl, { cache: "no-store", signal });
        const body = await r.json().catch(() => ({}));
        return r.ok && body.arrays ? { arrays: body.arrays } : { why: body.detail || `answered ${r.status}` };
      });
    } catch (e) {
      answer = { why: e && e.message === "timed out" ? "the Control Room did not answer in time" : "the Control Room did not answer" };
    } finally { reading = false; }
    if (g !== gen) return;
    got = answer;
    redraw();
  }
  // asked while a map shows and the tab is visible; neither: no request, and the answer held is dropped, so
  // the next map shown is the next one read
  function schedule() {
    clearInterval(timer);
    timer = null;
    if (view === "spots" || document.hidden) { gen++; got = null; return; }
    timer = setInterval(read, POLL_MS);
    read();
  }

  function show(next) {
    next = R.viewOf(next, Object.keys(maps));
    if (next === view) return;
    const was = view;
    view = next;
    const map = view !== "spots";
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.view === view));
    for (const el of spots) el.hidden = map;
    panel.hidden = !map;
    if (map) box.dataset.framesPaused = "1"; else delete box.dataset.framesPaused;
    document.dispatchEvent(new Event("geecs:frames"));
    if (map && was !== "spots") { redraw(); return; } // the other map of the arrays already held
    schedule();
    redraw();
    words();
  }
  for (const b of buttons) b.addEventListener("click", () => show(b.dataset.view));
  holdIn.addEventListener("change", redraw);
  document.addEventListener("visibilitychange", () => { schedule(); redraw(); });
  window.addEventListener("geecs:theme", redraw);

  // ---- the analysis's word beside the map (the module's verdict on its frame counter): a held map is said
  let queued = false;
  function words() {
    queued = false;
    if (!chip || view === "spots") return;
    const word = P.entry(chip.dataset.counter) ? P.word(chip.dataset.counter) : "unknown";
    chip.textContent = `analysis ${word}`;
    chip.dataset.state = KIT[word] || "unknown";
  }
  P.on(() => { if (!queued && view !== "spots") { queued = true; requestAnimationFrame(words); } });
})();
