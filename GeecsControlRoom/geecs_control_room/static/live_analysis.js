// The live-analysis page's live half, DOM only: the readings strip through device_rail.js (the family's panel:
// the analysis's health and identity, from Hare), and the values: the sample pulled from
// /api/devices/<name>/sample at 2 Hz while the tab is visible, one request in flight, each element named by the
// IOC's own layout and shown with a trend of the frames this page has seen (Plotly through the theme's template;
// elements 0 and 1, the frame's id and flags, in the header). The source's link and the steps (read only, from
// Hare) beside them. Nothing is written: the page has no control. The rules are live_analysis_rules.js's.
(function () {
  "use strict";
  const P = window.GeecsDevicePage, R = window.GeecsLiveAnalysisRules, box = document.getElementById("live");
  if (!P || !box) return;
  const $ = (id) => document.getElementById(id);
  const KIT = JSON.parse($("kit-state").textContent);
  const POLL_MS = 500, TIMEOUT_MS = 5000;
  const root = document.body.dataset.root || "";

  // ---- the readings strip (device_rail.js, the one copy), the chip, the steps
  let rail = null;
  const writes = window.GeecsDeviceWrites.make(P, () => rail && rail.fill());
  rail = window.GeecsDeviceRail.make(P, box, writes);
  function fill() {
    const word = P.word("analysed"), chip = $("sample-state");
    if (chip) { chip.dataset.state = KIT[word] || "unknown"; chip.textContent = `analysis ${word}`; }
    const steps = P.frame("steps");
    $("steps").textContent = R.stepsText(steps ? steps.value : undefined);
  }
  P.on(fill);
  fill();

  // ---- the values
  const host = $("values"), G = window.GeecsPlot;
  let kept = null, layout = null, tiles = {};
  function build(names) { // one tile per value element: its name, its value, its trend
    host.replaceChildren();
    tiles = {};
    for (const name of names.slice(R.FIRST_VALUE)) {
      const tile = document.createElement("article");
      tile.className = "panel value-tile";
      tile.innerHTML = '<header><span class="k mono"></span><b class="v mono">—</b></header><div class="value-plot"></div>';
      tile.querySelector(".k").textContent = name;
      tile.querySelector(".value-plot").setAttribute("aria-label", `${name} against time`);
      host.append(tile);
      tiles[name] = { tile, value: tile.querySelector(".v"), plot: tile.querySelector(".value-plot"), watched: false };
    }
  }
  function draw(sample, fresh) {
    const all = R.readings(sample.names, sample.values);
    if (layout !== sample.names.join(",")) { layout = sample.names.join(","); build(all.map((r) => r.name)); fresh = true; }
    $("frame-id").textContent = all.length > 0 ? `frame ${R.shown(all[0].value)}` : "";
    $("frame-flags").textContent = all.length > 1 ? `flags ${R.shown(all[1].value)} ${R.flagWords(all[1].value) ? "(" + R.flagWords(all[1].value) + ")" : ""}` : "";
    $("values-note").hidden = all.length > R.FIRST_VALUE;
    for (const r of all.slice(R.FIRST_VALUE)) {
      const t = tiles[r.name];
      if (!t) continue;
      t.value.textContent = R.shown(r.value);
      if (!fresh || !G || !window.Plotly) continue; // a trend is redrawn only when a frame was added
      try { // a drawing fault never stops the values
        window.Plotly.react(t.plot, [R.trendTrace((kept && kept.points[r.name]) || [], r.name)], G.layout({
          uirevision: "value", showlegend: false, margin: { l: 56, r: 12, t: 4, b: 28 },
          xaxis: { type: "date" }, yaxis: { title: { text: "" } },
        }), G.config());
        if (!t.watched) { t.watched = true; G.watch(t.plot); }
      } catch (_) { /* the value above is still shown */ }
    }
  }
  function say(why) {
    $("sample-error").hidden = !why;
    $("sample-error-text").textContent = why || "";
  }
  function source(body) {
    const s = R.sourceLine(body, root), link = $("source-link");
    $("stream").textContent = s.text;
    link.hidden = !s.href;
    if (s.href) { link.href = s.href; link.textContent = `open ${s.name}`; }
    $("source-note").textContent = s.href ? "" : (s.name ? `${s.name}: ${s.note}` : (s.note || ""));
  }

  async function poll() {
    if (document.hidden) return;
    let body = null;
    try {
      await R.within(TIMEOUT_MS, async (signal) => {
        const r = await fetch(box.dataset.sampleUrl, { cache: "no-store", signal });
        const got = await r.json().catch(() => ({}));
        if (!r.ok) { say(got.detail || `answered ${r.status}`); return; }
        if (!R.isSample(got)) { say("the Control Room's answer was not a sample"); return; }
        say(null);
        body = got;
      });
    } catch (e) { say(e && e.message === "timed out" ? "the Control Room did not answer in time: the values held" : "the Control Room did not answer"); }
    if (!body) return;
    const before = kept;
    kept = R.record(kept, body, Date.now());
    source(body);
    draw(body, kept !== before); // outside the request's try: a drawing fault is never reported as the server not answering
  }
  async function loop() { try { await poll(); } finally { setTimeout(loop, POLL_MS); } } // a drawing fault never ends the asking
  loop();
})();
