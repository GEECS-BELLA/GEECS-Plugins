/* The restart of a case's IOC: offered when the case is checked and the server says it can be, followed to its end. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const root = document.body.dataset.root, url = `${root}/api/cases/${encodeURIComponent($("case").dataset.id)}`;
  const SAYS = {
    restarting: ["running", "restarting", "Stopping it, waiting 20 seconds, and starting it again"],
    done: ["ok", "restarted"], no_camera: ["failed", "camera refused"], not_ready: ["degraded", "slow to start"], failed: ["failed", "failed"], refused: ["unknown", "not restarted"], unknown: ["unknown", "no answer"],
  };
  /** Between two reads: while it is restarted, and while the logbook does not have it yet. */
  const FOLLOW_MS = 2000, POSTING_MS = 10000;
  let asked = false, round = 0, timer = 0;

  function line(state, word, text) {
    const li = document.createElement("li"), chip = document.createElement("span"), said = document.createElement("span");
    chip.className = "chip";
    chip.dataset.state = state;
    chip.textContent = word;
    said.className = "text";
    said.textContent = text;
    li.append(chip, said);
    return li;
  }
  const FOUND = { ok: ["ok", "now ok"], problem: ["failed", "still"], unknown: ["unknown", "not checked"] };

  function draw(c) {
    const rows = [];
    for (const r of c.restarts) {
      const [state, word, text] = SAYS[r.state];
      const when = new Date(r.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      rows.push(line(state, word, `${r.service} at ${when} by ${r.by}. ${text || r.text}`));
      if (r.looking) rows.push(line("running", "looking", "Looking whether the fault is gone"));
      if (r.post_problem && !r.entry_id) rows.push(line("unknown", "not posted", `Not in the logbook yet: ${r.post_problem}. ${r.post_refused ? "It is tried for a day after the restart." : "It is tried again every minute."}`));
      for (const f of r.after) rows.push(line(...FOUND[f.state], f.text));
    }
    $("restarts").replaceChildren(...rows);
    if (rows.length) $("restart").hidden = false;
    return c.restarts.some((r) => r.state === "restarting" || r.looking);
  }

  async function offer() {
    $("restart-row").hidden = $("restart-why").hidden = true;
    let o;
    try {
      const got = await fetch(`${url}/restart`);
      if (!got.ok) return;
      o = await got.json();
    } catch (e) { return; }
    if (!o.shown) return;
    $("restart").hidden = false;
    $("restart-why").hidden = o.can;
    $("restart-row").hidden = !o.can;
    if (!o.can) { $("restart-why").textContent = `It is not restarted from here: ${o.why}`; return; }
    $("restart-open").textContent = `Restart ${o.service}`;
    $("restart-note").textContent = "No scan is running.";
    $("restart-title").textContent = `Restart ${o.service} on ${o.host}?`;
    $("restart-stops").textContent = `${o.stops} The logbook gets your name and what came of it.`;
  }

  /** Read on until every restart is over and in the logbook. `was`: one went on at the last read. */
  function next(c, was) {
    const goes = draw(c);
    if (goes) $("restart-row").hidden = $("restart-why").hidden = true;
    else if (was) offer();
    if (goes || c.posting) timer = setTimeout(follow, goes ? FOLLOW_MS : POSTING_MS, goes);
  }

  async function follow(was) {
    clearTimeout(timer);
    const mine = ++round; // a press begins a new round: what the last one still reads is dropped
    let c = null;
    try {
      const got = await fetch(url);
      if (got.ok) c = await got.json();
    } catch (e) { /* asked again */ }
    if (mine !== round) return;
    if (c) next(c, was); else timer = setTimeout(follow, FOLLOW_MS, was);
  }

  function drawn(c) {
    if (asked || !c || c.status !== "checked") return;
    asked = true;
    next(c, true);
  }
  document.addEventListener("case", (ev) => drawn(ev.detail));
  drawn(window.TroubleshootCase);
  $("restart-open").addEventListener("click", () => {
    $("restart-refused").hidden = true;
    $("restart-by").value = window.GeecsOperator ? window.GeecsOperator.get() : "";
    window.GeecsKit.confirm($("restart-ask")).open();
  });
  $("restart-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const by = $("restart-by").value.trim(), go = $("restart-go");
    if (!by || go.disabled) return;
    if (window.GeecsOperator) window.GeecsOperator.set(by);
    go.disabled = true;
    let why = "";
    try {
      const sent = await fetch(`${url}/restart`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ by }) });
      if (!sent.ok) { const said = (await sent.json()).detail; why = typeof said === "string" ? said : "It was refused"; }
    } catch (e) {
      why = "Troubleshoot did not answer. It may have been restarted: reload this page to see.";
    }
    go.disabled = false;
    $("restart-refused").textContent = why;
    $("restart-refused").hidden = !why;
    if (why) return;
    window.GeecsKit.confirm($("restart-ask")).close();
    $("restart-row").hidden = true;
    follow(true);
  });
})();
