/* The home: draws /api/state (home.py). Four views by the address's hash:
   #home, #exp/<id>, #devices/<id>[/<room>], #systems. This Control Room's own pages
   (a path without its leading slash) open here, every other surface in a new tab. */
"use strict";
(function () {
  const POLL_MS = 5000, SHOWN = 6;
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const root = document.body.dataset.root || "";
  let state = null, drawn = "", drawnView = "";

  const chip = (kit, word, cls) => `<span class="chip ${cls || ""}" data-state="${esc(kit)}">${esc(word)}</span>`;
  const dot = (kit) => `<span class="dot" data-state="${esc(kit)}" aria-hidden="true"></span>`;
  const own = (url) => !/^(\/|[a-z]+:)/i.test(url);
  const out = (url, inner, cls) => `<a ${cls ? `class="${cls}" ` : ""}${own(url) ? `href="${esc(`${root}/${url}`)}"` : `href="${esc(url)}" target="_blank" rel="noopener"`}>${inner}</a>`;
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const panel = (title, body, right) => `<section class="panel"><header><h2>${title}</h2>${right || ""}</header>${body}</section>`;
  const head = (title, sub, right) => `<div class="head"><div><h1>${esc(title)}</h1><p>${esc(sub)}</p></div><div class="row">${right || ""}</div></div>`;
  const runChip = (e, cls) => (e.run ? chip(e.run.kit, e.run.word, cls) : "");
  const where = (e) => (e.devices.rooms || []).filter((r) => !r.spans && r.id !== "unplaced").map((r) => r.title).join(", ");

  function now(e) {
    const r = e.run;
    if (!r) return '<div class="dim">No scanner for this experiment.</div>';
    if (!r.ok) return '<div class="dim">Its scanner did not answer, so the run state is unknown.</div>';
    if (r.scan_number == null) return '<div class="dim">No scan since the scanner started.</div>';
    const line = `<div><b class="mono">Scan ${esc(String(r.scan_number).padStart(3, "0"))}</b> <span class="dim">${esc(r.plan_name)}</span></div>`;
    if (!r.planned_total) return line;
    const part = Math.min(100, (100 * r.shots_done) / r.planned_total);
    return `${line}<div class="meter"${r.kit === "paused" ? ' data-state="paused"' : ""}><div class="track"><i class="fill" style="width:${part}%"></i></div><div class="lbl"><span>${esc(r.shots_done)} / ${esc(r.planned_total)} shots</span></div></div>`;
  }
  // one that cannot open says why
  const links = (e) => e.links.map((l, i) => (l.url ? out(l.url, esc(l.title), i ? "btn" : "btn primary") : `<button class="btn" type="button" disabled title="${esc(l.note)}">${esc(l.title)}</button>`)).join("");
  function count(e) {
    const d = e.devices;
    if (d.state === "none") return "";
    return d.state === "ok" && !d.silent ? `${d.live} of ${d.total} devices live` : d.state === "reading" ? "reading the devices" : "devices not read";
  }
  const why = (d) => [d.place, d.cause].filter(Boolean).map(esc).join(". ");
  const name = (d) => (d.url ? out(d.url, esc(d.name)) : esc(d.name));

  function attention(rows, clear, more) {
    if (!rows.length) return `<div class="body dim">${esc(clear)}</div>`;
    const items = rows.slice(0, SHOWN).map((d) => `<li>${dotOf(d)}<b>${name(d)}</b><span class="dim">${esc(wordOf(d))}</span><small>${why(d)}</small></li>`);
    const rest = rows.length - SHOWN;
    if (rest > 0) items.push(`<li><a class="more" href="${esc(more)}">${rest} more</a></li>`);
    return `<ul class="att">${items.join("")}</ul>`;
  }
  const wordOf = (d) => (d.word !== "live" ? d.word : d.alarm ? "in alarm" : d.unread ? "alarms not read" : d.word);
  const dotOf = (d) => dot(d.word === "live" && d.unread && !d.alarm ? "unknown" : d.kit);
  const problem = (d) => (d.problem ? `<div class="body dim">${esc(d.problem)}</div>` : "");
  const unsure = (e) => (e.devices.unsure.length ? `<div class="body unsure"><a href="#devices/${e.id}/unsure">${plural(e.devices.unsure.length, "device")} with no value yet or alarms not read</a></div>` : "");
  function attentionOf(e, title) {
    const d = e.devices, name = title || "Needs attention";
    if (d.state === "none") return "";
    if (d.state === "reading") return panel(name, '<div class="body dim">Still reading the devices.</div>', chip("unknown", "reading"));
    if (d.state === "unread" || d.silent) return panel(name, `<div class="body dim">Devices were not read: ${esc(d.silent || d.detail)}. Their pages can still be opened.</div>`, chip("unknown", "unknown"));
    return panel(name, attention(d.attention, d.worst === "ok" ? "Nothing needs attention." : d.total ? "No fault seen, but not every device could be judged." : "No device is counted here.", `#devices/${e.id}/attention`) + unsure(e) + problem(d), chip(d.worst, d.attention.length || (d.worst === "ok" ? "clear" : d.total ? "not all known" : "no devices")));
  }
  function dormant(e) {
    const rows = e.devices.dormant || [];
    if (!rows.length) return "";
    const note = (d) => `${esc(d.why)}. ${d.on ? "It is on now, so it may not be dormant any more." : d.overdue ? `Review was due ${esc(d.review)}.` : `Review by ${esc(d.review)}.`}`;
    return panel("Dormant", `<ul class="att">${rows.map((d) => `<li>${dot(d.on || d.overdue ? "degraded" : "queued")}<b>${esc(d.name)}</b><span></span><small>${note(d)}</small></li>`).join("")}</ul>`);
  }

  const card = (e) => `<article class="panel"><header><h2><a href="#exp/${e.id}">${esc(e.title)}</a></h2>${runChip(e)}</header><div class="body">${now(e)}<div class="row">${links(e)}<span class="spacer"></span><a href="#exp/${e.id}">${esc(count(e))}</a></div>${where(e) ? `<div class="dim">${esc(where(e))}</div>` : ""}</div></article>`;
  function services() {
    if (!state.services.length) return "";
    const rows = state.services.map((s) => out(s.url, `${s.health ? dot(s.health.kit) : ""}${esc(s.title)}${s.health ? `<small>${esc(s.health.word)}</small>` : ""}`));
    return panel("Shared by every experiment", `<div class="body"><div class="svc">${rows.join("")}</div></div>`);
  }
  function home() {
    const all = state.experiments;
    return head(state.facility, plural(all.length, "experiment")) +
      `<div class="two"><div class="col">${all.map(card).join("")}${services()}${systemsLine()}</div><div class="col">${all.map((e) => attentionOf(e, `${esc(e.title)}: needs attention`)).join("")}</div></div>`;
  }
  function rooms(e) {
    const list = e.devices.rooms || [];
    if (!list.length) return "";
    const cell = (r) => `<a class="room${r.spans ? " span" : ""}" href="#devices/${e.id}/${r.id}"><b>${esc(r.title)}</b><span>${dot(r.kit)}${r.bad ? `${r.bad} need${r.bad === 1 ? "s" : ""} attention` : e.devices.silent ? "not read" : r.unsure ? `${r.unsure} not fully known` : r.kit === "ok" ? "all live" : "none seen in fault"}</span><small>${plural(r.total, "device")}</small></a>`;
    return panel("Devices by room", `<div class="rooms">${list.filter((r) => r.spans).concat(list.filter((r) => !r.spans)).map(cell).join("")}</div>`, `<a href="#devices/${e.id}">All devices</a>`);
  }
  const door = (s) => { const inner = `<b>${esc(s.title)}</b><span>${esc(s.note)}</span>`; return s.url ? out(s.url, inner) : `<span class="shut">${inner}</span>`; };
  function experiment(e) {
    const screens = e.screens.length ? panel("Operator screens", `<div class="doors">${e.screens.map(door).join("")}</div>${e.problem ? `<div class="body dim">${esc(e.problem)}</div>` : ""}`, e.edit ? out(e.edit, "Edit the list") : "") : "";
    return head(e.title, where(e) || state.facility, runChip(e, "lg")) +
      `<div class="two"><div class="col"><section class="panel"><div class="body">${now(e)}<div class="row">${links(e)}<span class="spacer"></span><span class="dim">${esc(count(e))}</span></div></div></section>${screens}${rooms(e)}</div><div class="col">${attentionOf(e)}${dormant(e)}</div></div>`;
  }
  function devices(e, room) {
    const d = e.devices, back = `<a class="btn" href="#exp/${e.id}">Back to ${esc(e.title)}</a>`;
    if (d.state !== "ok") return head(`${e.title} devices`, "", back) + `<div class="state" data-state="empty"><div class="t">No devices to show</div><div class="m">${esc(d.detail || "This experiment has no device list.")}</div></div>`;
    const groups = { attention: new Set(d.attention.map((r) => r.name)), unsure: new Set(d.unsure) };
    const inView = d.rows.filter((r) => !room || (groups[room] ? groups[room].has(r.name) : r.room === room));
    const tabs = [["", "All"], ["attention", "Needs attention"], ["unsure", "Not fully known"]].concat(d.rooms.map((r) => [r.id, r.title]));
    const rows = inView.map((r) => `<tr data-find="${esc([r.name, r.word, r.family, r.place, r.cause].join(" ").toLowerCase())}"><td class="id">${name(r)}</td><td>${dotOf(r)}${esc(wordOf(r))}</td><td>${esc(r.family)}</td><td>${esc(r.place)}</td><td class="dim">${esc(r.cause)}</td></tr>`);
    return head(`${e.title} devices`, plural(inView.length, "device"), back) +
      `<div class="row"><span class="seg">${tabs.map(([id, t]) => `<button type="button" data-room="${esc(id)}" aria-pressed="${id === room}">${esc(t)}</button>`).join("")}</span></div>` +
      [d.silent && `Devices were not read: ${d.silent}. Their pages can still be opened.`, d.problem].filter(Boolean).map((t) => `<div class="banner" data-state="stale">${esc(t)}</div>`).join("") +
      '<input id="filter" class="filter" type="search" placeholder="Filter by name, state, type or room" aria-label="Filter devices">' +
      `<section class="panel"><div class="tscroll"><table><thead><tr><th>Device</th><th>State</th><th>Type</th><th>Room</th><th>Why</th></tr></thead><tbody>${rows.join("")}</tbody></table></div></section>`;
  }

  // the day too, when it is not today: an old check must not read as this morning's
  const clock = (iso) => { const t = new Date(iso), at = t.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); return t.toDateString() === new Date().toDateString() ? at : `${t.toLocaleDateString([], { day: "numeric", month: "short" })} ${at}`; };
  const upOf = (s) => `${s.running} of ${s.wanted} services running`;
  const SERVICE = { running: "running", restarting: "keeps restarting", stopped: "should be running, and is not", bench: "running, on the bench", unlisted: "running, but not from its host file", dormant: "off on purpose" };
  // an IOC is named after its device: U_S1H runs as u-s1h
  const pageOf = (ioc) => { const d = state.experiments.flatMap((e) => e.devices.rows || []).find((r) => r.url && r.name.toLowerCase().replaceAll("_", "-") === ioc); return d ? out(d.url, esc(ioc)) : esc(ioc); };
  // Troubleshoot asks before it restarts, and the IOC's host may still refuse
  const restart = (host, s) => (state.troubleshoot && (s.state === "running" || s.state === "restarting") ? `<a class="again" href="${esc(`${state.troubleshoot}/restart/${encodeURIComponent(host)}/${encodeURIComponent(s.name)}`)}" target="_blank" rel="noopener" aria-label="Restart ${esc(s.name)}">Restart</a>` : "");
  const service = (host, s) => `<li data-find="${esc(`${s.name} ${s.state}`.toLowerCase())}" title="${esc(`${s.name}: ${SERVICE[s.state] || s.state}${s.since ? `, since ${clock(s.since)}` : ""}${s.behind ? ". Has changes waiting for a deploy" : ""}`)}">${dot(s.kit)}<span>${pageOf(s.name)}</span>${s.state === "running" ? "" : `<small>${esc(s.state)}</small>`}${restart(host, s)}</li>`;
  function host(h) {
    const body = h.ok ? `<ul class="iocs">${h.services.map((s) => service(h.host, s)).join("")}</ul>` : `<div class="body dim">Not read: ${esc(h.error)}</div>`;
    return `<section class="panel host"><header><h2>${esc(h.host)}</h2>${chip(h.kit, h.ok ? `${h.running} of ${h.wanted}` : "not read")}</header>${body}</section>`;
  }
  function systems() {
    const s = state.systems;
    if (s.state !== "ok") return head("Systems", "") + `<div class="state" data-state="empty"><div class="t">No IOC status to show</div><div class="m">${esc(s.detail || "")}</div></div>`;
    const old = s.stale ? `<div class="banner" data-state="stale" role="status">The check that reads the hosts last ran at ${esc(clock(s.checked))}. This is what it saw then.</div>` : s.wanted_old ? `<div class="banner" data-state="stale" role="status">${s.wanted_at ? `The list of what should run was last fetched at ${esc(clock(s.wanted_at))}` : "When the list of what should run was last fetched is not known"}. Something added since is not checked.</div>` : "";
    const items = s.unread.map((n) => `<li>${dot(s.stale ? "unknown" : "failed")}<b>${esc(n)}</b><span class="dim">not read</span><small>${esc(s.hosts.find((h) => h.host === n).error)}</small></li>`)
      .concat(s.attention.map((a) => `<li>${dot(a.kit)}<b>${pageOf(a.name)}</b><span class="dim">${esc(a.state)}</span><small>${esc(a.host)}: ${esc(SERVICE[a.state] || a.state)}${a.since ? `, since ${esc(clock(a.since))}` : ""} ${restart(a.host, a)}</small></li>`));
    const bad = items.length ? panel("Needs attention", `<ul class="att">${items.join("")}</ul>`, chip(s.worst, items.length)) : "";
    return head("Systems", `${upOf(s)} on ${plural(s.hosts.length, "host")}. Checked at ${clock(s.checked)}.${s.behind ? ` ${s.behind} have changes waiting for a deploy.` : ""}${s.behind_unknown ? ` For ${s.behind_unknown} that is not known.` : ""}`) + old + bad +
      '<input id="filter" class="filter" type="search" placeholder="Filter by service or state" aria-label="Filter services">' +
      `<div class="hosts">${s.hosts.map(host).join("")}</div>`;
  }
  // the home's one line about them
  function systemsLine() {
    const s = state.systems;
    if (s.state === "none") return "";
    const n = s.state === "ok" ? s.unread.length + s.attention.length : 0;
    const word = s.state !== "ok" ? "IOC status not read" : s.stale ? "IOC status is old" : upOf(s);
    return panel("Systems", `<div class="body"><div class="row"><span>${dot(s.state === "ok" ? s.worst : "unknown")} ${esc(word)}</span><span class="spacer"></span><a href="#systems">${n ? `${n} need${n === 1 ? "s" : ""} attention` : "All hosts"}</a></div></div>`);
  }

  function place() {
    const [view, id, room] = location.hash.slice(1).split("/");
    if (view === "systems" && state && state.systems.state !== "none") return { view };
    const e = state && state.experiments.find((x) => x.id === id);
    return e && (view === "exp" || view === "devices") ? { view, e, room: room || "" } : { view: "home" };
  }
  function filter() {
    const box = $("#filter");
    if (!box) return;
    const words = box.value.toLowerCase().split(/\s+/).filter(Boolean);
    document.querySelectorAll("[data-find]").forEach((row) => { row.hidden = !words.every((w) => row.dataset.find.includes(w)); });
    document.querySelectorAll(".host").forEach((h) => { h.hidden = words.length > 0 && !h.querySelector("[data-find]:not([hidden])"); });
  }
  function draw() {
    if (!state) return;
    const at = place(), view = `${at.view} ${at.e ? at.e.id : ""}`;
    const html = at.view === "exp" ? experiment(at.e) : at.view === "devices" ? devices(at.e, at.room) : at.view === "systems" ? systems() : home();
    // unchanged: leave the page alone, so focus and a selection survive the poll
    if (html !== drawn) {
      const page = $("#page"), was = document.activeElement, typed = $("#filter") && $("#filter").value;
      const inPage = page.contains(was);
      const again = inPage && (was.id ? `#${was.id}` : was.matches("[data-room]") ? `[data-room="${was.dataset.room}"]` : was.getAttribute("href") ? `a[href="${CSS.escape(was.getAttribute("href"))}"]` : "");
      page.innerHTML = drawn = html;
      // a filter is its own list's: carried to another it would hide rows unasked
      if (typed && view === drawnView && $("#filter")) $("#filter").value = typed;
      drawnView = view;
      const back = again && page.querySelector(again);
      if (back) back.focus({ preventScroll: true });
    }
    filter();
    const here = at.e == null ? `#${at.view}` : `#exp/${at.e.id}`;
    document.querySelectorAll("#nav a").forEach((a) => { if (a.getAttribute("href") === here) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  }

  function hits() {
    const word = $("#jump").value.trim().toLowerCase(), box = $("#hits");
    if (!word || !state) { box.hidden = true; return; }
    const all = [];
    state.experiments.forEach((e) => {
      all.push([e.title, "experiment", `#exp/${e.id}`]);
      e.links.filter((l) => l.url).forEach((l) => all.push([`${e.title} ${l.title}`, "page", l.url]));
      e.screens.filter((l) => l.url).forEach((l) => all.push([l.title, `${e.title} screen`, l.url]));
      // a device no page draws opens its room's list
      (e.devices.rows || []).forEach((d) => all.push([d.name, `${d.place}, ${wordOf(d)}`, d.url || `#devices/${e.id}/${d.room}`]));
    });
    (state.systems.hosts || []).forEach((h) => { all.push([h.host, "host", "#systems"]); h.services.forEach((s) => all.push([s.name, `service on ${h.host}, ${s.state}`, "#systems"])); });
    state.services.forEach((s) => all.push([s.title, "page", s.url]));
    const seen = new Set();
    const found = all.filter((x) => x[0].toLowerCase().includes(word) && !seen.has(x.join()) && seen.add(x.join())).slice(0, 8);
    box.innerHTML = found.map(([t, sub, url]) => { const inner = `${esc(t)} <span class="sub">${esc(sub)}</span>`; return url[0] === "#" ? `<a href="${esc(url)}">${inner}</a>` : out(url, inner); }).join("") || '<span class="dim">Nothing by that name</span>';
    box.hidden = false;
  }

  async function poll() {
    try {
      const answer = await fetch(`${root}/api/state`, { signal: AbortSignal.timeout(20000) });
      if (!answer.ok) throw new Error(String(answer.status));
      state = await answer.json();
      $("#lost").hidden = true;
      draw();
    } catch (err) {
      $("#lost").hidden = false;
    }
    setTimeout(poll, POLL_MS);
  }
  document.addEventListener("input", (ev) => { if (ev.target.id === "filter") filter(); else if (ev.target.id === "jump") hits(); });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") $("#hits").hidden = true;
    if (ev.key === "Enter" && ev.target.id === "jump") { const first = $("#hits a"); if (first && !$("#hits").hidden) first.click(); }
  });
  document.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-room]");
    if (b) location.hash = `devices/${place().e.id}${b.dataset.room ? `/${b.dataset.room}` : ""}`;
    if (!ev.target.closest("#jump")) $("#hits").hidden = true;
  });
  addEventListener("hashchange", () => { $("#jump").value = ""; draw(); scrollTo(0, 0); });
  poll();
})();
