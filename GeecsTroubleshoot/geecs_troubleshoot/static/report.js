/* The form: pick a subject, pick a problem, send. Every text from the server is set as text, never markup. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const root = document.body.dataset.root, form = $("report");
  const KINDS = { device: "Device", ioc: "IOC or service", scanner: "Scanner", scan: "A scan" };
  const WHICH = { device: "Which device?", ioc: "Which IOC or service?", scanner: "Which scanner?", scan: "Whose scan?" };
  const asked = new URLSearchParams(location.search), linked = asked.get("day") || "";
  /** scan: "2026-12-08/11"; day: the one listed, empty for the last with a scan. */
  const pick = { kind: form.dataset.kind, name: form.dataset.name, experiment: asked.get("of") || "", problem: form.dataset.problem, day: linked, scan: linked && asked.get("scan") ? `${linked}/${asked.get("scan")}` : "" };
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
  /** Scroll a list to the row that is picked in it. */
  const show = (list) => {
    const on = $(list).querySelector('[aria-pressed="true"]');
    if (on) $(list).scrollTop = on.offsetTop - $(list).offsetTop;
  };
  const big = (b) => { b.className = "btn"; return b; };
  const row = () => lists && pick.kind ? lists[pick.kind].find((r) => r.name === pick.name && (!pick.experiment || r.experiment === pick.experiment)) : undefined;
  const problems = () => {
    const r = row();
    return r ? lists.problems[pick.kind].filter((p) => !p.cameras || r.camera) : [];
  };
  const problem = () => problems().find((p) => p.id === pick.problem);

  function choose(change) {
    Object.assign(pick, change);
    if (!problem()) pick.problem = "";
    if (pick.kind !== "scan") { pick.day = ""; pick.scan = ""; }
    const parts = pick.kind && pick.name ? [pick.kind, ...pick.name.split("/"), pick.problem].filter(Boolean) : [];
    // two experiments may have a device of the same name
    const of = lists.scanner.length > 1 && parts.length && pick.experiment ? `?of=${encodeURIComponent(pick.experiment)}` : "";
    const scan = pick.scan ? `?day=${pick.day}&scan=${pick.scan.split("/")[1]}` : "";
    history.replaceState(null, "", `${root}/${parts.map(encodeURIComponent).join("/")}${of || scan}`);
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
      return button(r.title || r.name, r === mine, () => choose({ name: r.name, experiment: r.experiment || "", day: "", scan: "" }), of + note);
    }));
    $("none").hidden = shown.length > 0;
  }

  async function readScans() {
    const of = pick.name, day = pick.day;
    const mine = scans = { of, day, rows: [], note: "Reading the scans" };
    let next;
    try {
      const got = await fetch(`${root}/api/scans/${encodeURIComponent(of)}${day ? `?day=${day}` : ""}`);
      const body = await got.json();
      next = got.ok ? { of, day: body.day, rows: body.scans, note: day ? "No scan on this day" : "No scan in the last days" } : { of, day, rows: [], note: typeof body.detail === "string" ? body.detail : "The scans could not be read" };
    } catch (e) {
      next = { of, day, rows: [], note: "The scans could not be read" };
    }
    if (scans !== mine) return; // another day was picked meanwhile
    scans = next;
    pick.day = scans.day;
    draw();
    show("scans"); // a link's scan may be far down
  }

  function draw() {
    $("kinds").replaceChildren(...Object.entries(KINDS).filter(([k]) => !lists || lists[k].length).map(([k, text]) => big(button(text, pick.kind === k, () => {
      if (!lists) return;
      $("find").value = "";
      const only = lists && lists[k].length === 1 ? lists[k][0].name : "";
      scans = null;
      choose({ kind: k, name: only, experiment: "", problem: "", day: "", scan: "" });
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
    $("problems").replaceChildren(...problems().map((p) => big(button(p.title, p.id === pick.problem, () => choose({ problem: p.id })))));
    const p = problem(), asks = Boolean(r) && pick.kind === "scan";
    $("scans-of").hidden = !asks;
    if (asks) {
      if (!scans || scans.of !== pick.name || scans.day !== pick.day) readScans();
      $("day").value = pick.day;
      const rows = scans.rows.map((s) => button(s.title, s.id === pick.scan, () => choose({ scan: s.id }), s.note));
      if (!rows.length) { const d = document.createElement("div"); d.className = "dim"; d.textContent = scans.note; rows.push(d); }
      $("scans").replaceChildren(...rows);
    }
    let need = "";
    if (!lists) need = "Reading the lists";
    else if (!pick.kind) need = "Pick what has the problem";
    else if (!r) need = pick.name ? `${pick.name} is not in the list` : "Pick which one";
    else if (asleep) need = `Off on purpose: ${r.dormant || "no reason given"}`;
    else if (asks && !scans.rows.some((s) => s.id === pick.scan)) need = "Pick the scan";
    else if (!p) need = "Pick what is wrong";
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
  const listDay = (day) => choose({ day, scan: "" });
  const step = (n) => {
    // noon: no clock change moves it to another day; no day is shown when none could be read
    const d = $("day").value ? new Date(`${$("day").value}T12:00`) : new Date();
    d.setDate(d.getDate() + n);
    listDay([d.getFullYear(), d.getMonth() + 1, d.getDate()].map((v) => String(v).padStart(2, "0")).join("-"));
  };
  $("day").addEventListener("change", () => { if ($("day").value) listDay($("day").value); });
  $("day-before").addEventListener("click", () => step(-1));
  $("day-after").addEventListener("click", () => step(1));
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
    show("names");
  }
  start();
})();
