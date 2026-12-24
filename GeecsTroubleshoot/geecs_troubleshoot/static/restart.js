/* The restart of a case's IOC: offered when the case is checked and the server says it can be, followed to its end.
   On a page of an IOC with no case (restart.html) it is offered at once, and a press goes to the case it opened. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const root = document.body.dataset.root, of = $("case").dataset, url = `${root}/api/cases/${encodeURIComponent(of.id)}`;
  const press = of.id ? `${url}/restart` : `${root}/api/restart/${encodeURIComponent(of.host)}/${encodeURIComponent(of.service)}`;
  const SAYS = {
    restarting: ["running", "restarting", "Stopping it, waiting 20 seconds, and starting it again"],
    done: ["ok", "restarted"], no_camera: ["failed", "camera refused"], not_ready: ["degraded", "slow to start"], failed: ["failed", "failed"], refused: ["unknown", "not restarted"], unknown: ["unknown", "no answer"],
  };
  /** Between two reads: while it is restarted, and while the logbook does not have it yet. */
  const FOLLOW_MS = 2000, POSTING_MS = 10000;
  /** With no case, a press has an id of its own, kept until its case is seen: sent again, it is the same restart. */
  const TRIES = 5, KEPT = `restart ${of.host}/${of.service}`;
  const store = (does) => { try { return does(sessionStorage); } catch (e) { return null; } };
  const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
  let id = "";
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
    if (!of.id) { // nothing else is on the page meanwhile, and a host may take a while
      $("restart").hidden = $("restart-why").hidden = false;
      $("restart-why").textContent = "Asking its host whether it may be restarted now";
    }
    let o = null;
    try {
      const got = await fetch(press);
      if (got.ok) o = await got.json();
    } catch (e) { /* as no answer */ }
    if (!of.id) o = o ? { ...o, shown: true } : { shown: true, why: "Troubleshoot did not answer; reload this page" }; // nothing else is here to see
    if (!o || !o.shown) return;
    $("restart").hidden = false;
    $("restart-why").hidden = !!o.can;
    $("restart-row").hidden = !o.can;
    if (!o.can) { $("restart-why").textContent = `It is not restarted from here: ${o.why}`; return; }
    $("restart-open").textContent = `Restart ${o.service}`;
    $("restart-note").textContent = "No scan is running.";
    $("restart-title").textContent = `Restart ${o.service} on ${o.host}?`;
    $("restart-stops").textContent = `${o.stops} The logbook gets your name and what came of it.`;
    $("restart-first").textContent = o.first || "";
    $("restart-first").hidden = !o.first;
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

  function goTo(opened) {
    store((s) => s.removeItem(KEPT));
    location.href = `${root}/cases/${encodeURIComponent(opened)}`;
  }

  /** The page with no case: the restart that a press began whose answer was lost, else the offer. */
  async function begin() {
    id = store((s) => s.getItem(KEPT)) || "";
    if (id) {
      try {
        if ((await fetch(`${root}/api/cases/${encodeURIComponent(id)}`)).ok) { goTo(id); return; }
      } catch (e) { /* the offer says so */ }
    }
    offer();
  }

  /** The server's answer to a press; null: there was none. */
  async function send(body) {
    try {
      const sent = await fetch(press, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      return sent.status >= 500 ? null : { ok: sent.ok, said: await sent.json() };
    } catch (e) { return null; }
  }

  function drawn(c) {
    if (asked || !c || c.status !== "checked") return;
    asked = true;
    next(c, true);
  }
  document.addEventListener("case", (ev) => drawn(ev.detail));
  if (of.id) drawn(window.TroubleshootCase); else begin();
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
    const say = (why) => { $("restart-refused").textContent = why; $("restart-refused").hidden = !why; };
    if (!of.id && !id) { id = newId(); store((s) => s.setItem(KEPT, id)); }
    let got = await send(of.id ? { by } : { by, id });
    for (let i = 1; !got && !of.id && i < TRIES; i += 1) {
      say("Troubleshoot did not answer; asking again");
      await new Promise((go_on) => setTimeout(go_on, FOLLOW_MS));
      got = await send({ by, id });
    }
    go.disabled = false;
    const said = got && got.said.detail;
    say(!got ? "Troubleshoot did not answer. It may have been restarted: reload this page to see." : got.ok ? "" : typeof said === "string" ? said : "It was refused");
    if (!got || !got.ok) return;
    if (!of.id) { goTo(got.said.id); return; }
    window.GeecsKit.confirm($("restart-ask")).close();
    $("restart-row").hidden = true;
    follow(true);
  });
})();
