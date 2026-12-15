// A wavefront sensor's map views, DOM only (device_wavefront.html): the choice above the image between the spot
// field (the camera page's image, as the page opens) and the sensor's two per-lenslet arrays, the wavefront and
// the lenslets' light, each drawn as a heatmap by Plotly through the theme's template (window.GeecsPlot). The
// arrays are this server's /api/devices/<name>/arrays (the family's on-request arrays, shared, read at most every
// 0.5 s there), asked once a second only while a map shows and the tab is visible; the grid (lenslets_x,
// lenslets_y) and the pitch are the page's own values from Hare (window.GeecsDevicePage). An array that does not
// fill the grid is an empty state, never a picture. While a map shows the spot field asks for no frame: the box
// carries `data-frames-paused` and a `geecs:frames` event says so (camera.js's loops and the relay's lease wait
// on it). The colour range and Hold are this viewer's own, written nowhere. The rules are wavefront_maps_rules.js's.
(function () {
  "use strict";
  const P = window.GeecsDevicePage, R = window.GeecsWavefrontMapRules, C = window.GeecsCameraRules, G = window.GeecsPlot;
  const box = document.getElementById("camera"), picker = document.getElementById("map-views");
  if (!P || !R || !C || !box || !picker) return;
  const $ = (id) => document.getElementById(id);
  const KIT = JSON.parse($("kit-state").textContent);
  const POLL_MS = 1000, TIMEOUT_MS = 3000;
  const buttons = [...picker.querySelectorAll("[data-view]")];
  const maps = Object.fromEntries(buttons.filter((b) => b.dataset.map).map((b) => [b.dataset.view, { role: b.dataset.map, word: b.textContent.trim(), label: b.dataset.label, units: b.dataset.units }]));
  const panel = $("map-panel"), host = $("map-plot"), holdIn = $("map-hold"), none = $("map-none"), chip = $("map-state");
  // what the spot field is: its panel and its lineouts and histogram, out of sight under a map
  const spots = [box.querySelector(".panel.image"), $("plots")].filter(Boolean);
  const value = (role) => { const f = P.frame(role); return f ? f.value : undefined; };
  // got: the route's last answer while a map shows ({arrays} or {why}); held: the range last drawn, per view
  let view = "spots", got = null, gen = 0, reading = false, timer = null;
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
    if (got.why) return say("error", "No map", got.why);
    const grid = R.reshape(got.arrays[m.role], value("lenslets_x"), value("lenslets_y"));
    if (!grid.ok) return say("empty", R.NO_MAP, grid.why);
    if (!G || !window.Plotly) return say("error", "No map", "the plot library did not load");
    say(null);
    const shown = R.range(view, grid.rows, holdIn.checked, held[view]);
    held[view] = shown;
    const fig = R.figure({ view, rows: grid.rows, range: shown, axes: R.axes(grid.nx, grid.ny, value("lenslet_pitch")), label: m.label, units: m.units, colours: colours(), theme: G.layout(), format: G.axisFormat(m.units) });
    window.Plotly.react(host, fig.data, G.layout(fig.layout), G.config());
    $("map-range").textContent = R.rangeText(view, shown, m.units, holdIn.checked);
    $("map-grid").textContent = `${grid.nx} × ${grid.ny} lenslets`;
  }
  // a fault in the drawing never reaches the rest of the page, and is said where the map would be
  const redraw = () => { try { draw(); } catch (e) { console.error("wavefront maps", e); say("error", "No map", String((e && e.message) || e)); } };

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
