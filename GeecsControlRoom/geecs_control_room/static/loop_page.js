// The loop page's tabs and its one trend window (device_loop.html), DOM only. A tab shows its pane and hides
// the others; the choice is this viewer's, kept for the device in sessionStorage. The grid is sized to the window. Each axis's trends are a
// section of their own (trend.js: one axis a section), each with a window choice: the page shows the first
// one's and passes a click on it to the rest, so one choice sets every plot. Nothing here reads or writes a device.
(function () {
  "use strict";
  const box = document.querySelector(".loop-page");
  if (!box) return;
  // What the Measurement tab reads that the frame draws: the recipe's crop (loop_rules.js `roi`), null until read.
  const told = [];
  window.GeecsLoopPage = { crop: null, on: (f) => told.push(f), setCrop(c) { if (JSON.stringify(c) !== JSON.stringify(this.crop)) { this.crop = c; told.forEach((f) => f()); } } };
  const tabs = [...box.querySelectorAll('[role="tab"]')], panes = [...box.querySelectorAll("[data-pane]")];
  const key = "geecs.loop.tab." + (document.querySelector("main.device").dataset.device || "");
  function show(name) {
    if (!panes.some((p) => p.dataset.pane === name)) name = panes[0].dataset.pane;
    for (const t of tabs) { t.setAttribute("aria-selected", String(t.dataset.tab === name)); t.tabIndex = t.dataset.tab === name ? 0 : -1; }
    for (const p of panes) p.hidden = p.dataset.pane !== name;
    try { sessionStorage.setItem(key, name); } catch (_) { /* private mode: the choice is not kept */ }
    window.dispatchEvent(new Event("resize")); // a plot shown for the first time takes its width
  }
  for (const t of tabs) t.addEventListener("click", () => show(t.dataset.tab));
  box.querySelector('[role="tablist"]').addEventListener("keydown", (ev) => { // the arrow keys move between tabs
    const step = ev.key === "ArrowRight" ? 1 : ev.key === "ArrowLeft" ? -1 : 0, at = tabs.indexOf(document.activeElement);
    if (!step || at < 0) return;
    ev.preventDefault();
    const next = tabs[(at + step + tabs.length) % tabs.length];
    show(next.dataset.tab); next.focus();
  });
  let kept = null;
  try { kept = sessionStorage.getItem(key); } catch (_) { /* no storage */ }
  if (kept) show(kept);

  // The grid takes what is left of the window under it (the write line and the role table's summary kept in
  // view), so the page has nothing below the fold; a narrow window stacks the columns and scrolls (loop.css).
  const grid = box.querySelector(".loop-grid"), UNDER = 84, LEAST = 420;
  function fitGrid() {
    if (window.matchMedia("(max-width:1000px)").matches) { grid.style.height = ""; return; }
    const top = grid.getBoundingClientRect().top + window.scrollY;
    grid.style.height = Math.max(LEAST, window.innerHeight - top - UNDER) + "px";
  }
  window.addEventListener("resize", fitGrid);
  // what is above the grid changes height after load (the loop's "why" arriving, an alarm line, the picker's note)
  const above = new ResizeObserver(fitGrid);
  for (const el of [box.querySelector(".loop-top"), document.querySelector("main.device .picker")]) if (el) above.observe(el);
  fitGrid();

  const sections = [...box.querySelectorAll(".trends")];
  for (const lead of sections.filter((s) => !s.classList.contains("follows"))) {
    lead.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-window]");
      if (!b || !ev.isTrusted) return;
      for (const s of sections) if (s !== lead) { const o = s.querySelector(`[data-window="${b.dataset.window}"]`); if (o) o.click(); }
    });
  }
})();
