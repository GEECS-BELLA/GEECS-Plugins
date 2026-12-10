/* GeecsLogbook fold state — the scan log's day page.
 *
 * Every fold on the day page renders shut: the day's sections, the scans
 * and the notes. A shut note still says what it is (its summary line), so
 * the day reads as a list and a reader opens what they came for. The one
 * exception is an interscan operation (a note between two scans), drawn
 * open so it reads with every scan shut.
 *
 * What a viewer opens is remembered per viewer and per day, in
 * localStorage under `scanlog.open.<day>`: the ids of the folds they
 * opened. A reload — the browser's, or the one after a save — restores
 * exactly that, rather than whatever the template says. It is a per-viewer
 * convenience, never shared and never sent to the server, so a private
 * window (where storage throws) simply starts shut every time.
 *
 * Only the viewer's own toggles count: a toggle within a moment of a click
 * or a key press. What a script opens on arrival — nav.js revealing a
 * permalink's target and the folds around it — is shown, not remembered,
 * so following a cross-reference once does not open that day for good.
 *
 * Expand all / Collapse all opens or shuts every fold on the page — the
 * day's sections, the scans and the notes; not the lookup panel, a scan's
 * device list or an interscan operation — and records the result. The button names whichever of the two would change
 * something.
 *
 * Your own saved notes open after the reload: editor.js leaves their ids
 * in sessionStorage (`scanlog.justSaved`, a JSON list) before reloading,
 * and this file opens them and the folds around them, once, and
 * remembers them.
 *
 * The ops book keeps its own inline Collapse All and its `scanlog.expandAll`
 * key; this page never reads that key, so an ops-book preference cannot
 * reopen the day.
 *
 * Loaded before nav.js, so a permalink's reveal (which opens the folds
 * around its target) runs after the restore and wins.
 *
 * Styling is entirely through the page's tokens; this file sets no colours.
 */
(function () {
  "use strict";

  const host = document.getElementById("logbook");
  const btn = document.getElementById("toggle-all");
  if (!host || !btn) return;
  const KEY = "scanlog.open." + (host.dataset.day || "");
  const JUST = "scanlog.justSaved";
  /* How long after a click or key press a toggle still counts as the
     viewer's: a <summary> click's toggle event follows within a frame. */
  const GESTURE_MS = 1000;
  /* Every fold Expand all reaches. The lookup panel is not one: opening it
     reads the day's s-files, so only a click on it does. Nor is a scan's
     device list: twenty device names in every open scan bury the notes
     Expand all is for, so it keeps its own rule (open with three or fewer)
     and only a click on it changes that. Nor is an interscan operation:
     it is drawn open so it reads between shut scans, and a click that
     shuts one is not remembered. */
  const SELECTOR = "details.daysec, details.scan:not(.lookup), details.entry:not(.entry-interscan)";
  const cards = () => [...document.querySelectorAll(SELECTOR)];
  const remembered = () => cards().filter((c) => c.id);

  function byId(id) {
    const el = document.getElementById(id);
    return el && el.tagName === "DETAILS" ? el : null;
  }

  function load() {
    try {
      const v = JSON.parse(localStorage.getItem(KEY) || "[]");
      return new Set(Array.isArray(v) ? v : []);
    } catch (e) { return new Set(); }
  }

  /* Only ids still on the page are written, so a note deleted since drops
     out. An empty set removes the key. */
  function store() {
    const ids = [...opened].filter((id) => { const el = byId(id); return el && el.matches(SELECTOR); });
    try {
      if (ids.length) localStorage.setItem(KEY, JSON.stringify(ids));
      else localStorage.removeItem(KEY);
    } catch (e) { /* private window */ }
  }

  function label() {
    const all = remembered();
    const allOpen = all.length > 0 && all.every((c) => c.open);
    btn.dataset.expanded = String(allOpen);
    btn.textContent = allOpen ? "Collapse all" : "Expand all";
  }

  /* Only folds Expand all reaches are remembered: an interscan operation
     is drawn open anyway, and nothing would ever forget its id. */
  function openWithAncestors(id) {
    for (let n = byId(id); n; n = n.parentElement) {
      if (n.tagName !== "DETAILS") continue;
      n.open = true;
      if (n.id && n.matches(SELECTOR)) opened.add(n.id);
    }
  }

  // ------------------------------------------------------------ restore
  const opened = load();
  opened.forEach((id) => { const el = byId(id); if (el) el.open = true; });

  let just = null;
  try { just = sessionStorage.getItem(JUST); sessionStorage.removeItem(JUST); }
  catch (e) { /* private window */ }
  if (just) {
    let ids;
    try { ids = JSON.parse(just); } catch (e) { ids = just; }
    (Array.isArray(ids) ? ids : [ids]).forEach((id) => {
      if (typeof id === "string") openWithAncestors(id);
    });
  }
  store();
  label();

  // ------------------------------------------------------------ record
  let gestureAt = -Infinity;
  const gesture = () => { gestureAt = Date.now(); };
  document.addEventListener("pointerdown", gesture, true);
  document.addEventListener("keydown", gesture, true);
  document.addEventListener("click", gesture, true);

  /* `toggle` does not bubble; a capturing listener on the document hears
     every fold. The label follows every toggle; the remembered set only
     the viewer's own. */
  document.addEventListener("toggle", (ev) => {
    const t = ev.target;
    if (!t || !t.matches || !t.matches(SELECTOR)) return;
    if (t.id && Date.now() - gestureAt <= GESTURE_MS) {
      if (t.open) opened.add(t.id); else opened.delete(t.id);
      store();
    }
    label();
  }, true);

  /* live.js merged a refetched page in: relabel, and reopen any arrival
     this viewer had opened before (a scan that came back, say). */
  document.addEventListener("logbook:inserted", () => {
    opened.forEach((id) => { const el = byId(id); if (el && !el.open) el.open = true; });
    label();
  });

  btn.addEventListener("click", () => {
    const expand = btn.dataset.expanded !== "true";
    cards().forEach((c) => {
      c.open = expand;
      if (c.id) { if (expand) opened.add(c.id); else opened.delete(c.id); }
    });
    store();
    label();
  });
})();
