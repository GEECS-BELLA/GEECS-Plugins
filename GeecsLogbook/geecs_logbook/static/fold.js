/* GeecsLogbook fold state — the scan log's day page.
 *
 * Every fold on the day page renders shut: the day's sections, the scans
 * and the notes. A shut note still says what it is (its summary line), so
 * the day reads as a list and a reader opens what they came for.
 *
 * What a viewer opens is remembered per viewer and per day, in
 * localStorage under `scanlog.open.<day>`: the ids of the open folds.
 * A reload — the browser's, or the one after a save — restores exactly
 * that, rather than whatever the template says. It is a per-viewer
 * convenience, never shared and never sent to the server, so a private
 * window (where storage throws) simply starts shut every time.
 *
 * Expand all / Collapse all opens or shuts every fold on the page and
 * records the result. The button names whichever of the two would change
 * something.
 *
 * Your own saved note opens after the reload: editor.js leaves its id in
 * sessionStorage (`scanlog.justSaved`) before reloading, and this file
 * opens it and the folds around it, once.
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
  /* Every fold Expand all reaches. The lookup panel is not one: opening it
     reads the day's s-files, so only a click on it does. A scan's device
     list has no id and is not remembered on its own — it sits inside a
     scan, and keeps its own few-devices-open rule. */
  const SELECTOR = "details.daysec, details.scan:not(.lookup), details.entry, details.devlist";
  const cards = () => [...document.querySelectorAll(SELECTOR)];
  const remembered = () => cards().filter((c) => c.id);

  function load() {
    try {
      const v = JSON.parse(localStorage.getItem(KEY) || "[]");
      return new Set(Array.isArray(v) ? v : []);
    } catch (e) { return new Set(); }
  }

  /* Written from the page, not accumulated: a note deleted since drops
     out on the next toggle. An empty set removes the key. */
  function store() {
    const ids = remembered().filter((c) => c.open).map((c) => c.id);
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

  function byId(id) {
    const el = document.getElementById(id);
    return el && el.tagName === "DETAILS" ? el : null;
  }

  // ------------------------------------------------------------ restore
  load().forEach((id) => { const el = byId(id); if (el) el.open = true; });

  let just = null;
  try { just = sessionStorage.getItem(JUST); sessionStorage.removeItem(JUST); }
  catch (e) { /* private window */ }
  if (just) {
    for (let n = byId(just); n; n = n.parentElement) {
      if (n.tagName === "DETAILS") n.open = true;
    }
  }
  store();
  label();

  // ------------------------------------------------------------ record
  /* `toggle` does not bubble; a capturing listener on the document hears
     every fold, the ones this file opens included. */
  document.addEventListener("toggle", (ev) => {
    const t = ev.target;
    if (t && t.matches && t.matches(SELECTOR)) { store(); label(); }
  }, true);

  btn.addEventListener("click", () => {
    const expand = btn.dataset.expanded !== "true";
    cards().forEach((c) => { c.open = expand; });
    store();
    label();
  });
})();
