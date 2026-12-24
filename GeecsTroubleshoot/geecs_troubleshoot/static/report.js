/* The form: pick a subject, pick a problem, send. Every text from the server is set as text, never markup. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const root = document.body.dataset.root, form = $("report");
  const KINDS = { device: "Device", ioc: "IOC or service", scanner: "Scanner" };
  const WHICH = { device: "Which device?", ioc: "Which IOC or service?", scanner: "Which scanner?" };
  const pick = { kind: form.dataset.kind, name: form.dataset.name, experiment: new URLSearchParams(location.search).get("of") || "", problem: form.dataset.problem, scan: "" };
  let lists = null, scans = null, sending = false;

  function button(text, on, click, note) {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-pressed", String(on));
    b.textContent = text;
    if (note) {
      const s = document.createElement("span");
      s.className = "sub";
      s.textContent = note;
      b.append(s);
    }
    b.addEventListener("click", click);
    return b;
  }
  const big = (b) => { b.className = "btn"; return b; };
  const row = () => lists && pick.kind ? lists[pick.kind].find((r) => r.name === pick.name && (!pick.experiment || r.experiment === pick.experiment)) : undefined;
  const problems = () => {
    const r = row();
    return r ? lists.problems[pick.kind].filter((p) => !p.cameras || r.camera) : [];
  };
  const problem = () => problems().find((p) => p.id === pick.problem);

  function choose(change) {
    Object.assign(pick, change);
    if (!problem()) { pick.problem = ""; pick.scan = ""; }
    const parts = pick.kind && pick.name ? [pick.kind, ...pick.name.split("/"), pick.problem].filter(Boolean) : [];
    // two experiments may have a device of the same name
    const of = lists.scanner.length > 1 && parts.length && pick.experiment ? `?of=${encodeURIComponent(pick.experiment)}` : "";
    history.replaceState(null, "", `${root}/${parts.map(encodeURIComponent).join("/")}${of}`);
    $("refused").hidden = true;
    const had = document.activeElement && document.activeElement.closest("fieldset");
    draw();
    // the buttons were drawn again: the keyboard stays on the one just pressed
    const now = had && !had.hidden && had.querySelector('[aria-pressed="true"]');
    if (now) now.focus({ preventScroll: true });
  }

  function names() {
    const want = $("find").value.trim().toLowerCase().split(/\s+/);
    const all = lists[pick.kind].filter((r) => want.every((w) => `${r.name} ${r.title || ""} ${r.type || ""}`.toLowerCase().includes(w)));
    const mine = row(), shown = all;
    // the one picked stays in the list whatever the search says
    if (mine && !shown.includes(mine)) shown.unshift(mine);
    $("names").replaceChildren(...shown.map((r) => {
      const note = r.dormant !== undefined && r.dormant !== null ? "off on purpose" : r.labview ? `${r.type} (LabVIEW)` : (r.type || "").replaceAll("_", " ");
      const of = lists.scanner.length > 1 && r.experiment ? `${r.experiment} · ` : "";
      return button(r.title || r.name, r === mine, () => choose({ name: r.name, experiment: r.experiment || "", scan: "" }), of + note);
    }));
    $("none").hidden = shown.length > 0;
  }

  async function readScans() {
    const of = pick.name;
    scans = { of, rows: [], note: "Reading the last scans" };
    try {
      const got = await fetch(`${root}/api/scans/${encodeURIComponent(of)}`);
      const body = await got.json();
      scans = { of, rows: got.ok ? body : [], note: got.ok ? "The scanner lists no finished scan" : body.detail };
    } catch (e) {
      scans = { of, rows: [], note: "The last scans could not be read" };
    }
    draw();
  }

  function draw() {
    $("kinds").replaceChildren(...Object.entries(KINDS).filter(([k]) => !lists || lists[k].length).map(([k, text]) => big(button(text, pick.kind === k, () => {
      if (!lists) return;
      $("find").value = "";
      const only = lists && lists[k].length === 1 ? lists[k][0].name : "";
      choose({ kind: k, name: only, experiment: "", problem: "", scan: "" });
    }))));
    const many = lists && pick.kind && lists[pick.kind];
    $("which").hidden = !many || (many.length === 1 && Boolean(row()));
    if (many) {
      $("which-title").textContent = WHICH[pick.kind];
      $("find").parentElement.hidden = many.length < 8;
      names();
    }
    const r = row(), asleep = Boolean(r) && r.dormant !== undefined && r.dormant !== null;
    $("what").hidden = !r || asleep;
    $("problems").replaceChildren(...problems().map((p) => big(button(p.title, p.id === pick.problem, () => { scans = null; choose({ problem: p.id, scan: "" }); }))));
    const p = problem(), asks = Boolean(p && p.scan);
    $("scans-of").hidden = !asks;
    if (asks) {
      if (!scans || scans.of !== pick.name) { readScans(); }
      const rows = scans.rows.map((s) => button(s.title, s.id === pick.scan, () => choose({ scan: s.id }), `${s.finished_at ? `${new Date(s.finished_at * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })} · ` : ""}${s.note}`));
      if (!rows.length) { const d = document.createElement("div"); d.className = "dim"; d.textContent = scans.note; rows.push(d); }
      $("scans").replaceChildren(...rows);
    }
    let need = "";
    if (!lists) need = "Reading the lists";
    else if (!pick.kind) need = "Pick what has the problem";
    else if (!r) need = pick.name ? `${pick.name} is not in the list` : "Pick which one";
    else if (asleep) need = `Off on purpose: ${r.dormant || "no reason given"}`;
    else if (!p) need = "Pick what is wrong";
    else if (asks && scans.rows.length && !pick.scan) need = "Pick the scan";
    else if (!$("who").value.trim()) need = "Add your name";
    $("need").textContent = need;
    $("go").disabled = Boolean(need) || sending;
  }

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if ($("go").disabled) return;
    const reporter = $("who").value.trim();
    if (window.GeecsOperator) window.GeecsOperator.set(reporter);
    sending = true;
    draw();
    let why = "";
    try {
      const sent = await fetch(`${root}/api/cases`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ subject: { kind: pick.kind, name: pick.name, experiment: pick.experiment }, problem: pick.problem, scan: pick.scan || null, reporter }),
      });
      const body = await sent.json();
      if (sent.ok) { location.assign(`${root}/cases/${body.id}`); return; }
      why = typeof body.detail === "string" ? body.detail : "It was refused";
    } catch (e) {
      why = "Troubleshoot did not answer. Nothing may have been sent; try again.";
    }
    sending = false;
    draw();
    $("refused").textContent = why;
    $("refused").hidden = false;
  });
  $("find").addEventListener("input", names);
  // Enter in the search must not send the report
  $("find").addEventListener("keydown", (ev) => { if (ev.key === "Enter") ev.preventDefault(); });
  $("who").addEventListener("input", draw);
  // Back from the case page may restore this page as it was left
  window.addEventListener("pageshow", (ev) => { sending = false; if (ev.persisted) scans = null; draw(); });

  async function start() {
    $("who").value = window.GeecsOperator ? window.GeecsOperator.get() : "";
    draw();
    try {
      const got = await fetch(`${root}/api/subjects`);
      if (!got.ok) throw new Error(String(got.status));
      lists = await got.json();
    } catch (e) {
      $("need").textContent = "The lists could not be read. Reload the page to try again.";
      return;
    }
    if (lists.old.length) {
      $("old").textContent = `Some lists may be out of date: ${lists.old.join("; ")}`;
      $("old").hidden = false;
    }
    choose({});
    const linked = $("names").querySelector('[aria-pressed="true"]');
    if (linked) $("names").scrollTop = linked.offsetTop - $("names").offsetTop;
  }
  start();
})();
