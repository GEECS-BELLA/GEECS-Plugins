// The loop page's Measurement tab (device_loop.html): the live analysis the loop's panel row names, read
// only. Its readings (health, recipe, core and applied identity) and the steps running are the analysis's own
// device, read as its page reads it: the module's device route and Hare, on this page's socket
// (GeecsDevicePage.other). Its values are this server's sample route for it, named by the IOC's own layout,
// asked at most twice a second while the tab is shown. The recipe's crop (loop_rules.js `roi`, from the steps)
// is handed to the frame (GeecsLoopPage), tab shown or not. Nothing is written: the tab has no control.
// The rules are live_analysis_rules.js's (the analysis page's own) and loop_rules.js's.
(function () {
  "use strict";
  const P = window.GeecsDevicePage, pane = document.getElementById("pane-measure");
  if (!P || !P.other || !pane) return;
  const C = window.GeecsCameraRules, R = window.GeecsLiveAnalysisRules, L = window.GeecsLoopRules, page = window.GeecsLoopPage;
  const $ = (id) => document.getElementById(id);
  const KIT = JSON.parse($("kit-state").textContent);
  const A = P.other(pane.dataset.analysis), POLL_MS = 500, TIMEOUT_MS = 5000;

  function fill() {
    for (const el of pane.querySelectorAll("[data-an]")) {
      const role = el.dataset.an, word = A.word(role), ws = el.parentElement.querySelector(".ws");
      el.textContent = C.fmt(A.frame(role), A.meta(role));
      ws.querySelector(".dot").dataset.state = KIT[word] || "unknown";
      ws.querySelector(".word").textContent = word;
    }
    const word = A.word("analysed"), chip = $("an-state");
    chip.dataset.state = KIT[word] || "unknown"; chip.textContent = `analysis ${word}`;
    const steps = A.frame("steps"), text = steps && steps.connected !== false ? steps.value : undefined;
    if ($("an-steps")) $("an-steps").textContent = R.stepsText(text);
    if (page) page.setCrop(typeof text === "string" ? L.roi(text) : null); // steps not read: no crop is drawn
  }
  P.on(fill);
  fill();

  // ---- the values: a row an element, named by the IOC
  const body = pane.querySelector("#an-values tbody");
  if (!body || !pane.dataset.sampleUrl) return;
  let layout = null, cells = [];
  function say(why) { $("an-error").hidden = !why; $("an-error-text").textContent = why || ""; }
  function draw(sample) {
    const all = R.readings(sample.names, sample.values), values = all.slice(R.FIRST_VALUE);
    $("an-frame").textContent = all.length > 0 ? `frame ${R.shown(all[0].value)}` : "";
    const flags = all.length > 1 ? R.flagWords(all[1].value) : "";
    $("an-flags").textContent = all.length > 1 ? `flags ${R.shown(all[1].value)}${flags ? " (" + flags + ")" : ""}` : "";
    $("an-values-note").hidden = values.length > 0;
    if (layout !== sample.names.join(",") || cells.length !== values.length) { // a new layout: the rows again
      layout = sample.names.join(",");
      body.replaceChildren();
      cells = values.map((r) => {
        const tr = document.createElement("tr"), k = document.createElement("td"), v = document.createElement("td");
        k.className = "mono"; k.textContent = r.name; v.className = "num mono";
        tr.append(k, v); body.append(tr);
        return v;
      });
    }
    values.forEach((r, i) => { cells[i].textContent = R.shown(r.value); });
  }
  async function poll() {
    if (document.hidden || pane.hidden) return;
    let got = null;
    try {
      await R.within(TIMEOUT_MS, async (signal) => {
        const r = await fetch(pane.dataset.sampleUrl, { cache: "no-store", signal });
        const answer = await r.json().catch(() => ({}));
        if (!r.ok) { say(answer.detail || `answered ${r.status}`); return; }
        say(null);
        got = answer;
      });
    } catch (e) { say(e && e.message === "timed out" ? "the Control Room did not answer in time: the values held" : "the Control Room did not answer"); }
    if (got) draw(got); // outside the request's try: a drawing fault is never reported as the server not answering
  }
  async function loop() { await poll(); setTimeout(loop, POLL_MS); }
  loop();
})();
