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
 *     key, wheel, scroll or pointer movement in the last IDLE_MS, focus in
 *     a field on the page, a text selection inside it, an open drawer or
 *     dialog, a save or upload in flight. The merge waits and retries;
 *   - the parts that hold the viewer's work are never replaced: composers
 *     (their hosts and affordance rows are always kept), a note being
 *     edited in place, any form with text, a pending upload, an autosaved
 *     entry — and that entry's own rendering is not added beside the
 *     composer that holds it. A note someone else changed or deleted while
 *     you edit it stays as you have it, marked, and is brought up to date
 *     on the first merge after you finish; your save meets the store's
 *     version check as before;
 *   - a note that changed keeps its fold state and is marked "edited"; new
 *     notes and scans come in as the page draws them (shut, but for an
 *     interscan operation, which is drawn open), marked "new", counted in
 *     the top bar ("2 new ↓" goes to the first) — a mark clears when the
 *     viewer opens it, or, on a note already open, when they click in its
 *     body or the counter takes them to it;
 *   - the variable lookup panel is never touched. A page opened before the
 *     day's first scan reloads when it lands (the panel needs its own
 *     script set up), unless the viewer has work on the page — then it
 *     waits;
 *   - a merge that would take scans away is applied only when a second
 *     fetch agrees: a share that briefly hides a folder must not empty
 *     every open page;
 *   - the reading position is held: the first block that starts on screen
 *     stays where it was.
 *
 * Every request has a timeout; when a check fails or hangs the top bar
 * says the page may be out of date, with the time of the last good check
 * (the kit's stale banner), until one succeeds.
 *
 * After a merge it fires `logbook:inserted` with the nodes it added, so
 * editor.js wires any composer that arrived and fold.js relabels Expand
 * all. Your own saves still reload the page (fold.js keeps your folds).
 *
 * `window.GeecsLogbookLive` exposes merge, busy and holdsWork for the
 * tests and for a look from the console; nothing on the page calls it.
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
  const TIMEOUT_MS = 20000;
  const GESTURE_MS = 1000;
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
  let inFlight = false;        // a poll or a merge
  let retry = null;
  let lastInput = 0;
  let lastGesture = -Infinity;
  let pointerDown = false;
  let lastOk = Date.now();
  let removalSeen = null;      // the stamp of a fetch that took scans away

  // ------------------------------------------------------------ busy
  const touched = () => { lastInput = Date.now(); };
  ["keydown", "wheel", "input", "pointerdown", "pointermove"].forEach((ev) =>
    document.addEventListener(ev, touched, { capture: true, passive: true }));
  window.addEventListener("scroll", touched, { passive: true });
  ["pointerdown", "keydown", "click"].forEach((ev) =>
    document.addEventListener(ev, () => { lastGesture = Date.now(); }, true));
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
    const forms = el.matches("form") ? [el] : [...el.querySelectorAll("form")];
    return forms.some((f) => f.classList.contains("editing")
      || (f.dataset.entry && !f.classList.contains("copyform"))
      || f.dataset.saving === "1" || f._uploading
      || [...f.querySelectorAll("textarea")].some((t) => t.value.trim()));
  }

  /* An entry this page already holds as an open composer's autosave. */
  const ownDraft = (key) => key.startsWith("#entry-")
    && !!document.querySelector(`form.composer[data-entry="${key.slice(7)}"]:not(.editing)`);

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
  const hasKeyedChild = (el) => [...el.children].some((c) => keyOf(c));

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
  const liveKind = (el) => ["new", "edited", "changed", "deleted"]
    .find((k) => el.classList && el.classList.contains("live-" + k));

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
    .replace(/ class="([^"]*)"/g, (m, c) => {
      const kept = c.split(" ").filter((x) => x && !x.startsWith("live-")).join(" ");
      return kept ? ` class="${kept}"` : "";
    })
    .replace(/<span class="live-tag">[^<]*<\/span>/g, "")
    .replace(/ open=""/g, "");

  function carryOpen(from, to) {
    if (!from || !to || !from.querySelectorAll) return;
    if (from.matches("details") && to.matches("details")) to.open = from.open;
    const was = [...from.querySelectorAll("details")].map((d) => d.open);
    [...to.querySelectorAll("details")].forEach((d, i) => { if (i < was.length) d.open = was[i]; });
  }

  /* One keyed block: returns the element that belongs in its place. */
  function update(old, fresh, run) {
    if (kept(old)) return old;
    if (old.matches("details.entry")) {
      if (old.dataset.version === fresh.dataset.version) return old;
      if (holdsWork(old)) { mark(old, "changed"); run.held = true; return old; }
      const el = adopt(fresh);
      el.open = old.open;
      mark(el, "edited");
      return el;
    }
    if (!hasKeyedChild(old) && !hasKeyedChild(fresh)) {
      // A leaf block (a count, a message): text may sit directly in it.
      if (plain(old) === plain(fresh)) return old;
      if (holdsWork(old)) { run.held = true; return old; }
      const el = adopt(fresh);
      carryOpen(old, el);
      const kind = liveKind(old);
      if (kind) mark(el, kind);
      run.replaced.push(el);
      return el;
    }
    children(old, fresh, run);
    const kind = liveKind(old);
    if (kind) mark(old, kind);   // its summary may have been replaced
    return old;
  }

  /* Merge `fresh`'s children into `parent`: keyed ones by key, the rest by
     position (kept when unchanged, replaced when not). */
  function children(parent, fresh, run) {
    const keyed = new Map();
    const loose = [];
    [...parent.children].forEach((c) => { const k = keyOf(c); if (k) keyed.set(k, c); else loose.push(c); });
    const want = [];
    let li = 0;
    for (const f of [...fresh.children]) {
      const k = keyOf(f);
      if (k) {
        const old = keyed.get(k);
        if (old) { keyed.delete(k); want.push(update(old, f, run)); }
        else if (k === "#lookup" || ownDraft(k)) continue;   // never added here
        else { const el = adopt(f); run.inserted.push(el); want.push(el); }
      } else {
        const old = loose[li++];
        if (old && (plain(old) === plain(f) || holdsWork(old))) want.push(old);
        else { const el = adopt(f); carryOpen(old, el); want.push(el); run.replaced.push(el); }
      }
    }
    // Gone from the fresh page: removed — unless it holds the viewer's work.
    const held = new Set();
    for (const old of keyed.values()) {
      if (old.id === "lookup" || holdsWork(old)) {
        held.add(old);
        if (old.id !== "lookup") run.held = true;
        if (old.matches("details.entry")) mark(old, "deleted");
      }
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

  /* The first drawn block that starts on screen: an entry inside a long
     open scan rather than the scan, whose top is usually scrolled away. */
  function anchor() {
    const all = host.querySelectorAll("details.entry, details.scan, details.daysec, [data-block], [data-anchor], .insert");
    let fallback = null;
    for (const el of all) {
      const r = el.getBoundingClientRect();
      if (!r.height) continue;   // not drawn (a hidden row, a shut fold's inside): its top is 0
      if (r.top >= 0 && r.top < (window.innerHeight || 1e9)) return { el, top: r.top };
      if (!fallback && r.bottom > 0) fallback = { el, top: r.top };
    }
    return fallback;
  }

  const scanIds = (root) => new Set([...root.querySelectorAll("details.scan")]
    .map((d) => d.id).filter((id) => id && id !== "lookup"));

  /* Merge a fetched day page. Returns what happened: "deferred" (a removal
     not yet confirmed, or a first scan the page must reload for), "held"
     (merged, but something stayed as the viewer has it), or "done". */
  function merge(doc, fresh) {
    const now = scanIds(host);
    const gone = [...now].some((id) => !scanIds(fresh).has(id));
    if (gone && removalSeen !== fresh.dataset.stamp) { removalSeen = fresh.dataset.stamp; return "deferred"; }
    removalSeen = null;
    const run = { inserted: [], replaced: [], held: false };
    if (!document.getElementById("lookup") && fresh.querySelector("#lookup")) {
      // The day's first scan: the lookup panel and its drawer need lookup.js
      // set up from the start, so reload — unless that would lose work. Then
      // merge the rest and count it held, so a later poll reloads.
      if (!holdsWork(host)) { location.reload(); return "deferred"; }
      run.held = true;
    }
    const at = anchor();
    children(host, fresh, run);
    /* The rail's scan list: links only, no state of its own — replaced
       whole when it differs. */
    const rail = document.getElementById("rail-scans");
    const railFresh = doc.getElementById("rail-scans");
    if (rail && railFresh && rail.outerHTML !== railFresh.outerHTML) rail.replaceWith(adopt(railFresh));
    else if (!rail && railFresh) {
      const aside = document.querySelector("aside.rail");
      if (aside) aside.appendChild(adopt(railFresh));
    }
    for (const root of run.inserted) {
      if (root.matches("details.entry, details.scan:not(.lookup)")) mark(root, "new");
      root.querySelectorAll("details.entry, details.scan:not(.lookup)").forEach((d) => mark(d, "new"));
    }
    if (at && at.el.isConnected) {
      const drift = at.el.getBoundingClientRect().top - at.top;
      if (Math.abs(drift) > 1) window.scrollBy(0, drift);
    }
    counter();
    document.dispatchEvent(new CustomEvent("logbook:inserted",
      { detail: [...run.inserted, ...run.replaced] }));
    return run.held ? "held" : "done";
  }

  // ------------------------------------------------------------ status
  const hhmm = (t) => new Date(t).toTimeString().slice(0, 5);
  function ok() { lastOk = Date.now(); if (status) status.hidden = true; }
  function paused() {
    if (!status) return;
    status.hidden = false;
    status.textContent = `may be out of date · live updates paused since ${hhmm(lastOk)}`;
    status.title = "The logbook could not be reached, or the data share is not answering. "
      + "This page keeps trying; reload to be sure you see everything.";
  }

  function timed(url, opts) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), TIMEOUT_MS);
    return fetch(url, { ...opts, signal: ctl.signal }).finally(() => clearTimeout(t));
  }

  // ------------------------------------------------------------ loop
  async function apply() {
    inFlight = true;
    try {
      const res = await timed(location.pathname + location.search, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const html = await res.text();
      if (busy()) { schedule(); return; }   // the viewer started something meanwhile
      const doc = new DOMParser().parseFromString(html, "text/html");
      const fresh = doc.getElementById("logbook");
      if (!fresh || !fresh.dataset.stamp) throw new Error("not a day page");
      const outcome = merge(doc, fresh);
      ok();
      pending = false;
      /* Only a complete merge moves the page's stamp. After a deferred or
         held one the next poll still sees a difference and fetches again —
         which is what brings a held note up to date once you finish. */
      if (outcome === "done") { etag = `"${fresh.dataset.stamp}"`; host.dataset.stamp = fresh.dataset.stamp; }
    } catch (e) {
      paused();
    } finally {
      inFlight = false;
    }
  }

  function schedule() {
    clearTimeout(retry);
    retry = setTimeout(tryApply, RETRY_MS);
  }

  function tryApply() {
    if (!pending || inFlight) return;
    if (busy()) { schedule(); return; }
    apply();
  }

  async function poll() {
    if (inFlight || document.visibilityState !== "visible") return;
    inFlight = true;
    try {
      const res = await timed(`${API}/day/${DAY}/stamp`,
        { cache: "no-store", headers: { "If-None-Match": etag } });
      if (res.status === 304) { ok(); return; }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const body = await res.json();
      ok();
      if (`"${body.stamp}"` !== etag) pending = true;
    } catch (e) {
      paused();
    } finally {
      inFlight = false;
    }
    tryApply();
  }

  // ------------------------------------------------------------ wiring
  /* A mark clears when the viewer opens it — a toggle within a moment of
     their click or key, not the merge setting a replaced note's fold. */
  document.addEventListener("toggle", (ev) => {
    const t = ev.target;
    if (!t || !t.open || !t.classList || Date.now() - lastGesture > GESTURE_MS) return;
    if (t.classList.contains("live-new")) { unmark(t); counter(); }
    else if (t.classList.contains("live-edited")) unmark(t);
  }, true);

  /* A note already open (an interscan operation is drawn open) cannot be
     opened, so its mark clears when the viewer clicks in its body — the
     nearest fold around the click, when that is open and marked. A click
     on a head toggles the fold instead, and the rule above has that. */
  function seen(n) {
    for (; n && n !== host; n = n.parentElement) {
      if (n.tagName === "SUMMARY") return;
      if (n.tagName !== "DETAILS") continue;
      if (n.open && n.classList.contains("live-new")) { unmark(n); counter(); }
      else if (n.open && n.classList.contains("live-edited")) unmark(n);
      return;
    }
  }
  document.addEventListener("click", (ev) => seen(ev.target), true);

  if (newBtn) newBtn.addEventListener("click", () => {
    const first = host.querySelector(".live-new");
    if (!first) return;
    for (let n = first.parentElement; n; n = n.parentElement) if (n.tagName === "DETAILS") n.open = true;
    first.scrollIntoView({ block: "start", behavior: "smooth" });
    if (first.open) { unmark(first); counter(); }   // drawn open: now in view, seen
  });

  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") poll(); });
  setInterval(poll, POLL_MS);

  window.GeecsLogbookLive = { merge, busy, holdsWork };
})();
