/* GeecsLogbook image zoom — both books.
 *
 * render.py wraps every image in a note in <a class="zoom" href=<the file>>.
 * A plain click toggles that image between the page's size and the note's
 * full width (never past the image's own size); in a grid of figures the
 * enlarged one takes a row to itself. A ⌘/Ctrl/Shift/Alt- or middle-click
 * is left to the browser, which opens the file — so does a page without
 * this script. The link is focusable, so Enter toggles too.
 *
 * Delegated from the document, so notes the live merge adds work at once.
 * Not remembered: a reload draws every image at the page's size again.
 * Styling is in scanlog.css, through the page's tokens.
 */
(function () {
  "use strict";
  const BIG = "Click to shrink · ⌘/Ctrl-click opens the original";
  const SMALL = "Click to enlarge · ⌘/Ctrl-click opens the original";

  document.addEventListener("click", (ev) => {
    const link = ev.target && ev.target.closest ? ev.target.closest("a.zoom") : null;
    if (!link || ev.defaultPrevented) return;
    if (ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    ev.preventDefault();
    const on = !link.classList.contains("zoomed");
    link.classList.toggle("zoomed", on);
    const fig = link.closest("figure");
    if (fig) fig.classList.toggle("zoomed", on);
    link.title = on ? BIG : SMALL;
    link.setAttribute("aria-expanded", on ? "true" : "false");
  });
})();
