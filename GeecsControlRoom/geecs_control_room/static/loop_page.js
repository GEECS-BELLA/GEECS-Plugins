// The loop page's tabs and its one trend window (device_loop.html), DOM only. A tab shows its pane and hides
// the others; the choice is this viewer's, kept for the device in sessionStorage. The grid is sized to the window. Each axis's trends are a
// section of their own (trend.js: one axis a section), each with a window choice: the page shows the first
// one's and passes a click on it to the rest, so one choice sets every plot. Nothing here reads or writes a device.
(function () {
  "use strict";
  const box = document.querySelector(".loop-page");
  if (!box) return;
  const tabs = [...box.querySelectorAll('[role="tab"]')], panes = [...box.querySelectorAll("[data-pane]")];
  const key = "geecs.loop.tab." + (document.querySelector("main.device").dataset.device || "");
  function show(name) {
    if (!panes.some((p) => p.dataset.pane === name)) name = panes[0].dataset.pane;
    for (const t of tabs) t.setAttribute("aria-selected", String(t.dataset.tab === name));
    for (const p of panes) p.hidden = p.dataset.pane !== name;
    try { sessionStorage.setItem(key, name); } catch (_) { /* private mode: the choice is not kept */ }
    window.dispatchEvent(new Event("resize")); // a plot shown for the first time takes its width
  }
  for (const t of tabs) t.addEventListener("click", () => show(t.dataset.tab));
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
