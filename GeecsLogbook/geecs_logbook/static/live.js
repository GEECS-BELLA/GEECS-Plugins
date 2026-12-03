/* GeecsLogbook live updates — the scan log's day page.
 *
 * Other people's notes, edits and deletions, and new or finishing scans,
 * arrive without a reload. Every POLL_MS (while the tab is visible) the
 * page asks GET /api/day/{day}/stamp whether anything changed, sending the
 * stamp it was rendered with (<main data-stamp>) as If-None-Match; an
 * unchanged day is an empty 304. When the stamp moves, the page fetches
 * itself and merges the fresh copy into this one block by block — every
 * top-level block in <main> carries a key (an id, data-block, or an
 * entries block's data-anchor), every note is keyed by its id.
 *
 * Never in the viewer's way:
 *   - nothing is merged while the viewer is busy: a mouse button held, a
 *     key, wheel or scroll in the last IDLE_MS, focus in a field on the
 *     page, a text selection inside it, an open drawer or dialog, a save
 *     or upload in flight. The merge waits and retries every RETRY_MS;
 *   - the parts that hold the viewer's work are never replaced: composers
 *     (their hosts and affordance rows are always kept), a note being
 *     edited in place, any form with text, a pending upload or an
 *     autosaved entry. A note someone else changed or deleted while you
 *     edit it stays as you have it, marked, and your save meets the
 *     store's version check as before;
 *   - a note that changed comes in with the fold state it had; new notes
 *     and scans come in shut, marked "new", counted in the top bar
 *     ("2 new ↓" goes to the first) — the mark clears when it is opened;
 *   - the variable lookup panel is never touched;
 *   - the reading position is held: the first block in view stays where
 *     it was on screen.
 *
 * When a check fails the top bar says "live updates paused" with the time
 * of the last good check (the kit's paused chip) until one succeeds.
 *
 * After a merge it fires `logbook:inserted` with the new nodes, so
 * editor.js wires any composer that arrived and fold.js relabels Expand
 * all. Your own saves still reload the page (fold.js keeps your folds).
 *
 * Styling is entirely through the page's tokens; this file sets no colours.
 */
(function () {
  "use strict";

  const host = document.getElementById("logbook");
  if (!host || !host.dataset.stamp) return;
  const API = host.dataset.api || "";
  const DAY = host.dataset.day || "";
  const POLL_MS = 10000;
  const IDLE_MS = 1500;
  const RETRY_MS = 1000;
  const newBtn = document.getElementById("live-new");
  const status = document.getElementById("live-status");
  const TAGS = {
    new: "new",
    edited: "edited",
    changed: "changed by someone else while you edit — copy your text before saving",
    deleted: "deleted by someone else",
  };

  let etag = `"${host.dataset.stamp}"`;
  let pending = false;
  let busyWork = false;      // a poll or a merge in flight
  let retry = null;
  let lastInput = 0;
  let pointerDown = false;
  let lastOk = Date.now();

  // ------------------------------------------------------------ busy
  const touched = () => { lastInput = Date.now(); };
  ["keydown", "wheel", "input", "pointerdown"].forEach((ev) =>
    document.addEventListener(ev, touched, { capture: true, passive: true }));
  window.addEventListener("scroll", touched, { passive: true });
  document.addEventListener("pointerdown", () => { pointerDown = true; }, true);
  ["pointerup", "pointercancel"].forEach((ev) =>
    document.addEventListener(ev, () => { pointerDown = false; }, true));

  function busy() {
    if (pointerDown || Date.now() - lastInput < IDLE_MS) return true;
    const a = document.activeElement;
    if (a && host.contains(a) && a.matches("input, textarea, select, [contenteditable]")) return true;
    const sel = window.getSelection ? window.getSelection() : null;
    if (sel && !sel.isCollapsed && sel.anchorNode && host.contains(sel.anchorNode)) return true;
    if (document.querySelector('.drawer[data-open="true"], dialog[open]')) return true;
    return [...document.querySelectorAll("form")].some((f) => f.dataset.saving === "1" || f._uploading);
  }

  /* Holds the viewer's work: never replaced, never removed. */
  function holdsWork(el) {
    if (!el.querySelectorAll) return false;
    if (el.matches("form") ? el.classList.contains("editing") : el.querySelector("form.editing")) return true;
    const forms = el.matches("form") ? [el] : [...el.querySelectorAll("form")];
    return forms.some((f) => f.dataset.entry && !f.classList.contains("copyform")
      || f.dataset.saving === "1" || f._uploading
      || [...f.querySelectorAll("textarea")].some((t) => t.value.trim()));
  }

  // ------------------------------------------------------------ keys
  function keyOf(el) {
    const d = el.dataset || {};
    if (el.id) return "#" + el.id;
    if (d.block) return "b:" + d.block;
    if (d.anchor) return "a:" + d.anchor;
    if (d.composeHost !== undefined) return "h:" + d.composeHost;
    if (d.insert !== undefined) return "i:" + d.insert;
    return "";
  }
  /* Kept as they are, whatever the fresh page says: the lookup panel (its
     table is filled on request), composers and their affordance rows. */
  const kept = (el) => el.id === "lookup" || el.dataset.composeHost !== undefined
    || el.dataset.insert !== undefined;

  // ------------------------------------------------------------ marks
  function mark(el, kind) {
    el.classList.remove("live-new", "live-edited", "live-changed", "live-deleted");
    el.classList.add("live-" + kind);
    const head = el.querySelector(":scope > summary");
    if (!head) return;
    let tag = head.querySelector(".live-tag");
    if (!tag) {
      tag = document.createElement("span");
      tag.className = "live-tag";
      const at = head.querySelector(".stamp, .scantime");
      if (at) at.after(tag); else head.appendChild(tag);
    }
    tag.textContent = TAGS[kind];
  }
  function unmark(el) {
    el.classList.remove("live-new", "live-edited");
    const tag = el.querySelector(":scope > summary > .live-tag");
    if (tag && !el.classList.contains("live-changed") && !el.classList.contains("live-deleted")) tag.remove();
  }

  function counter() {
    if (!newBtn) return;
    const n = host.querySelectorAll(".live-new").length;
    newBtn.hidden = n === 0;
    newBtn.textContent = `${n} new ↓`;
  }

  // ------------------------------------------------------------ merge
  const adopt = (fresh) => document.importNode(fresh, true);

  /* What this page added to a node since it was served — editor.js's
     mounted flag, a live mark — is not a difference from the fresh copy. */
  const plain = (el) => el.outerHTML
    .replace(/ data-mounted="1"/g, "")
    .replace(/<span class="live-tag">[^<]*<\/span>/g, "");
  const liveKind = (el) => ["new", "edited", "changed", "deleted"]
    .find((k) => el.classList && el.classList.contains("live-" + k));

  function carryOpen(from, to) {
    if (!from || !to || !from.querySelectorAll) return;
    const was = new Map([...from.querySelectorAll("details")].map((d, i) => [i, d.open]));
    if (from.matches("details") && to.matches("details")) to.open = from.open;
    [...to.querySelectorAll("details")].forEach((d, i) => { if (was.has(i)) d.open = was.get(i); });
  }

  /* One keyed block: returns the element that belongs in its place. */
  function update(old, fresh, inserted) {
    if (kept(old)) return old;
    if (old.matches("details.entry")) {
      if (old.dataset.version === fresh.dataset.version) return old;
      if (holdsWork(old)) { mark(old, "changed"); return old; }
      const el = adopt(fresh);
      el.open = old.open;
      mark(el, "edited");
      return el;
    }
    children(old, fresh, inserted);
    const kind = liveKind(old);
    if (kind) mark(old, kind);   // its summary may have been replaced
    return old;
  }

  /* Merge `fresh`'s children into `parent`: keyed ones by key, the rest by
     position (kept when unchanged, replaced when not). */
  function children(parent, fresh, inserted) {
    const keyed = new Map();
    const loose = [];
    [...parent.children].forEach((c) => { const k = keyOf(c); if (k) keyed.set(k, c); else loose.push(c); });
    const want = [];
    let li = 0;
    for (const f of [...fresh.children]) {
      const k = keyOf(f);
      if (k) {
        const old = keyed.get(k);
        if (old) { keyed.delete(k); want.push(update(old, f, inserted)); }
        else { const el = adopt(f); inserted.push(el); want.push(el); }
      } else {
        const old = loose[li++];
        if (old && (plain(old) === plain(f) || holdsWork(old))) want.push(old);
        else { const el = adopt(f); carryOpen(old, el); want.push(el); inserted.replaced.push(el); }
      }
    }
    // Gone from the fresh page: removed — unless it holds the viewer's work.
    const held = new Set();
    for (const old of keyed.values()) {
      if (holdsWork(old)) { held.add(old); if (old.matches("details.entry")) mark(old, "deleted"); }
    }
    const wanted = new Set(want);
    let ref = parent.firstElementChild;
    for (const w of want) {
      while (ref && ref !== w && !wanted.has(ref)) ref = ref.nextElementSibling;
      if (ref === w) { ref = ref.nextElementSibling; continue; }
      parent.insertBefore(w, ref);
    }
    [...parent.children].forEach((c) => { if (!wanted.has(c) && !held.has(c)) c.remove(); });
  }

  function anchor() {
    for (const el of host.querySelectorAll("details.scan, details.daysec, [data-block], [data-anchor]")) {
      const r = el.getBoundingClientRect();
      if (r.bottom > 0) return { el, top: r.top };
    }
    return null;
  }

  function merge(doc, fresh) {
    const at = anchor();
    const inserted = [];
    inserted.replaced = [];   // changed in place: wired, but not "new"
    children(host, fresh, inserted);
    /* The rail's scan list: links only, no state of its own — replaced
       whole when it differs. */
    const rail = document.getElementById("rail-scans");
    const railFresh = doc.getElementById("rail-scans");
    if (rail && railFresh && rail.outerHTML !== railFresh.outerHTML) rail.replaceWith(adopt(railFresh));
    else if (!rail && railFresh) {
      const aside = document.querySelector("aside.rail");
      if (aside) aside.appendChild(adopt(railFresh));
    }
    for (const root of inserted) {
      if (root.matches("details.entry, details.scan")) mark(root, "new");
      root.querySelectorAll("details.entry, details.scan").forEach((d) => mark(d, "new"));
    }
    if (at && at.el.isConnected) {
      const drift = at.el.getBoundingClientRect().top - at.top;
      if (Math.abs(drift) > 1) window.scrollBy(0, drift);
    }
    host.dataset.stamp = fresh.dataset.stamp;
    counter();
    document.dispatchEvent(new CustomEvent("logbook:inserted",
      { detail: [...inserted, ...inserted.replaced] }));
  }

  // ------------------------------------------------------------ status
  const hhmm = (t) => new Date(t).toTimeString().slice(0, 5);
  function ok() { lastOk = Date.now(); if (status) status.hidden = true; }
  function paused() {
    if (!status) return;
    status.hidden = false;
    status.textContent = `live updates paused · last checked ${hhmm(lastOk)}`;
    status.title = "The logbook could not be reached, or the data share is not answering. "
      + "This page keeps trying; reload to be sure you see everything.";
  }

  // ------------------------------------------------------------ loop
  async function apply() {
    busyWork = true;
    try {
      const res = await fetch(location.pathname + location.search, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const html = await res.text();
      if (busy()) { schedule(); return; }   // the viewer started something meanwhile
      const doc = new DOMParser().parseFromString(html, "text/html");
      const fresh = doc.getElementById("logbook");
      if (!fresh || !fresh.dataset.stamp) throw new Error("not a day page");
      merge(doc, fresh);
      etag = `"${fresh.dataset.stamp}"`;
      pending = false;
      ok();
    } catch (e) {
      paused();
    } finally {
      busyWork = false;
    }
  }

  function schedule() {
    clearTimeout(retry);
    retry = setTimeout(tryApply, RETRY_MS);
  }

  function tryApply() {
    if (!pending || busyWork) return;
    if (busy()) { schedule(); return; }
    apply();
  }

  async function poll() {
    if (busyWork || document.visibilityState !== "visible") return;
    busyWork = true;
    try {
      const res = await fetch(`${API}/day/${DAY}/stamp`,
        { cache: "no-store", headers: { "If-None-Match": etag } });
      if (res.status === 304) { ok(); return; }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const body = await res.json();
      ok();
      if (`"${body.stamp}"` !== etag) pending = true;
    } catch (e) {
      paused();
    } finally {
      busyWork = false;
    }
    tryApply();
  }

  // ------------------------------------------------------------ wiring
  document.addEventListener("toggle", (ev) => {
    const t = ev.target;
    if (t && t.open && t.classList && t.classList.contains("live-new")) { unmark(t); counter(); }
    else if (t && t.open && t.classList && t.classList.contains("live-edited")) unmark(t);
  }, true);

  if (newBtn) newBtn.addEventListener("click", () => {
    const first = host.querySelector(".live-new");
    if (!first) return;
    for (let n = first.parentElement; n; n = n.parentElement) if (n.tagName === "DETAILS") n.open = true;
    first.scrollIntoView({ block: "start", behavior: "smooth" });
  });

  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") poll(); });
  setInterval(poll, POLL_MS);
})();
