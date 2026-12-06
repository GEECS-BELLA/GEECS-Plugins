/* GeecsLogbook navigation — the rail's calendar, keyboard stepping, and
 * hover prefetch. One file for both pages: the day page steps by day,
 * the month page by month; the calendar is the same grid on either.
 *
 * The page hands it its facts through <main id="logbook" data-api
 * data-day|data-month data-prev data-next data-today>; nothing is
 * templated into this file. Every URL the calendar builds is derived
 * from data-api, so a mount prefix or a proxy root_path carries through.
 *
 *   - Calendar: a <details class="cal"> in the rail. Opening it fetches
 *     /api/month/{m}/days — the store's per-day counts plus which day
 *     folders exist (one listing of the month folder on the server). The
 *     page itself never asks; only the open calendar does, so a slow
 *     share delays a popup, not a page. Months are cached per page load.
 *   - Keys: ← / → step to the previous / next day (or month), t goes to
 *     today. Ignored while typing in a field, and while any composer
 *     holds unsaved text — a shortcut must never discard a note.
 *   - Reveal: a link that lands on #entry-<id> (or #ScanNNN, or a day
 *     group) opens whatever is folded around it and marks it, so a
 *     cross-reference between notes arrives at something visible.
 *   - Prefetch: resting on a day or month link (250 ms — a pass over the
 *     rail's fifteen links prefetches nothing) adds a <link rel="prefetch">,
 *     so the click that follows is served warm. The browser may reuse a
 *     prefetched page for a few minutes; a reload shows a scan that landed
 *     in between.
 *
 * Styling is entirely through the page's tokens; this file sets no colours.
 */
(function () {
  "use strict";

  const host = document.getElementById("logbook");
  if (!host) return;
  const API = host.dataset.api || "";
  const ROOT = API.replace(/\/api$/, "");
  const PAGE_DAY = host.dataset.day || "";        // day page: YYYY-MM-DD
  const PAGE_MONTH = host.dataset.month || "";    // month page: YYYY-MM
  const OPEN_KEY = "scanlog.calendarOpen";

  const pad = (n) => String(n).padStart(2, "0");
  const iso = (y, m, d) => `${y}-${pad(m)}-${pad(d)}`;
  const todayIso = () => { const t = new Date(); return iso(t.getFullYear(), t.getMonth() + 1, t.getDate()); };

  /** Where a calendar day leads: the day document, or its group on the month page. */
  function dayHref(day) {
    return PAGE_MONTH
      ? `${ROOT}/month/${day.slice(0, 7)}#day-${day}`
      : `${ROOT}/day/${day}`;
  }

  // ------------------------------------------------------------ calendar

  const cal = document.querySelector("details.cal");
  const body = cal && cal.querySelector(".calbody");
  const marks = new Map();  // "YYYY-MM" -> the /days payload (or null: failed)

  async function fetchMarks(month) {
    if (marks.has(month)) return marks.get(month);
    let got = null;
    try {
      const res = await fetch(`${API}/month/${month}/days`);
      if (res.ok) got = await res.json();
    } catch (e) { /* offline: draw the grid without marks */ }
    marks.set(month, got);
    return got;
  }

  function stepMonth(month, by) {
    const [y, m] = month.split("-").map(Number);
    const idx = y * 12 + (m - 1) + by;
    return `${Math.floor(idx / 12)}-${pad((idx % 12) + 1)}`;
  }

  const MONTHS = ["January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December"];

  function title(day, m) {
    const bits = [];
    if (m && m.folder) bits.push("scans on the share");
    if (m && m.notes) bits.push(`${m.notes} scan-log note${m.notes === 1 ? "" : "s"}`);
    if (m && m.ops) bits.push(`${m.ops} ops note${m.ops === 1 ? "" : "s"}`);
    return bits.length ? `${day} — ${bits.join(", ")}` : day;
  }

  async function draw(month) {
    if (!body) return;
    body.dataset.month = month;
    const [y, m] = month.split("-").map(Number);
    const first = new Date(y, m - 1, 1);
    const days = new Date(y, m, 0).getDate();
    const lead = (first.getDay() + 6) % 7;  // Monday first
    const today = todayIso();

    const head = document.createElement("div");
    head.className = "calhead";
    const prev = document.createElement("button");
    prev.type = "button"; prev.className = "stepday"; prev.textContent = "\u2039";
    prev.setAttribute("aria-label", "Previous month");
    const label = document.createElement("b");
    label.textContent = `${MONTHS[m - 1]} ${y}`;
    const next = document.createElement("button");
    next.type = "button"; next.className = "stepday"; next.textContent = "\u203a";
    next.setAttribute("aria-label", "Next month");
    prev.addEventListener("click", () => draw(stepMonth(month, -1)));
    next.addEventListener("click", () => draw(stepMonth(month, 1)));
    head.append(prev, label, next);

    const grid = document.createElement("div");
    grid.className = "calgrid";
    for (const wd of ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]) {
      const el = document.createElement("span"); el.className = "wd"; el.textContent = wd; grid.append(el);
    }
    for (let i = 0; i < lead; i++) {
      const el = document.createElement("span"); el.className = "cell blank"; grid.append(el);
    }
    const cells = new Map();
    for (let d = 1; d <= days; d++) {
      const day = iso(y, m, d);
      const a = document.createElement("a");
      a.className = "cell";
      a.href = dayHref(day);
      a.textContent = String(d);
      a.title = day;
      if (day === today) a.classList.add("is-today");
      if (day > today) a.classList.add("future");
      if (day === PAGE_DAY) a.classList.add("is-active");
      grid.append(a);
      cells.set(day, a);
    }

    const legend = document.createElement("div");
    legend.className = "callegend";
    legend.innerHTML = '<span><i class="k"></i>scans</span><span><i class="kn"></i>notes</span>';
    const note = document.createElement("div");
    note.className = "calnote";
    note.hidden = true;

    body.replaceChildren(head, grid, legend, note);

    const got = await fetchMarks(month);
    if (body.dataset.month !== month) return;  // the viewer moved on
    if (got === null) { note.textContent = "Marks unavailable."; note.hidden = false; return; }
    if (!got.share) { note.textContent = "Share not reachable: scan days unmarked."; note.hidden = false; }
    for (const [day, mk] of Object.entries(got.days || {})) {
      const a = cells.get(day);
      if (!a) continue;
      if (mk.folder) a.classList.add("has-folder");
      if (mk.notes || mk.ops) a.classList.add("has-notes");
      a.title = title(day, mk);
    }
  }

  if (cal && body) {
    const start = PAGE_DAY ? PAGE_DAY.slice(0, 7) : (PAGE_MONTH || todayIso().slice(0, 7));
    cal.addEventListener("toggle", () => {
      try { localStorage.setItem(OPEN_KEY, String(cal.open)); } catch (e) { /* private window */ }
      if (cal.open && !body.dataset.month) draw(start);
    });
    let remembered = null;
    try { remembered = localStorage.getItem(OPEN_KEY); } catch (e) { /* private window */ }
    if (remembered === "true") cal.open = true;  // fires toggle → draw
  }

  // ------------------------------------------------------------ keyboard

  const typing = (el) => !!el && (
    el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable);
  /** Any composer holding text: a keystroke must not throw it away. */
  const drafting = () => [...document.querySelectorAll("textarea")].some((t) => t.value.trim());

  /** A kit drawer is open: its rows are buttons, and ← → t would leave the page under it. */
  const drawerOpen = () => !!document.querySelector('.drawer[data-open="true"]');

  document.addEventListener("keydown", (ev) => {
    if (ev.defaultPrevented || ev.metaKey || ev.ctrlKey || ev.altKey || typing(ev.target) || drawerOpen()) return;
    let url = "";
    if (ev.key === "ArrowLeft") url = host.dataset.prev;
    else if (ev.key === "ArrowRight") url = host.dataset.next;
    else if (ev.key === "t" || ev.key === "T") url = host.dataset.today;
    else if (ev.key === "c" || ev.key === "C") { if (cal) { cal.open = !cal.open; ev.preventDefault(); } return; }
    if (!url || drafting()) return;  // an unsaved note outranks a shortcut
    ev.preventDefault();
    window.location.href = url;
  });

  // -------------------------------------------------------------- reveal

  /* Land on what a fragment names.
   *
   * Everything on these pages folds: an entry is a <details>, so is a scan
   * block, and the scan log renders every fold shut — so a permalink to a
   * note routinely points INTO something shut, where the browser scrolls
   * to nothing and the reader sees the top of a day. Opening the ancestors
   * first is the whole job; `:target` does the marking in CSS.
   *
   * This must run after the page's fold restore, or the restore could shut
   * what it opened: on the day page that is fold.js, deferred like this
   * file and loaded BEFORE it (deferred scripts run in document order —
   * keep the tags in that order); on the ops book it is an inline script,
   * which always runs first. fold.js does not remember what this opens:
   * an arrival is shown, not recorded as the viewer's choice.
   */
  function reveal() {
    const id = window.location.hash.slice(1);
    if (!id) return;
    let el;
    try { el = document.getElementById(decodeURIComponent(id)); } catch (e) { el = null; }
    if (!el) return missingEntry(id);
    for (let n = el; n; n = n.parentElement) {
      if (n.tagName === "DETAILS") n.open = true;
    }
    /* Top-aligned, under the sticky topbar — measured rather than guessed,
       because the bar wraps to two rows on a narrow window. `center` put
       the MIDDLE of the target at the middle of the viewport, which reads
       fine for a one-line note and pushes the heading off the top of the
       screen for anything taller than the viewport: an open scan block
       with its facts table, a note carrying a figure grid, a day group of
       five. The reader landed mid-content with no idea what they were
       looking at.

       Measured inline, and that was checked rather than assumed. The
       review of #890 argued it must be deferred: the theme and density
       pickers ship as empty divs that kit.js and theme.js fill on
       DOMContentLoaded, so measuring during a deferred script reads a bar
       missing controls. The reasoning is right about the ordering and
       wrong about the consequence — those controls are not the bar's
       tallest element, so its height is the same with and without them.
       Cold-loaded straight at a fragment, at 1380px and at 560px where the
       bar wraps to two rows, the inline measure and a
       DOMContentLoaded-plus-frame measure put the target in the same place
       (at 560px the inline one reads 2px LARGER, not smaller). So the
       deferral bought nothing and is not here. If a future control does
       change the bar's height, this is the line to revisit. */
    const bar = document.querySelector(".topbar");
    el.style.scrollMarginTop =
      ((bar ? bar.getBoundingClientRect().height : 0) + 8) + "px";
    // The ancestors only just opened, so the layout the browser scrolled
    // to on load is stale; scroll again now that the target has a place.
    el.scrollIntoView({ block: "start" });
  }

  /* Say so when a permalink names a note this page does not draw.
   *
   * The scans book renders entries from the SHARE's scan folders, so a
   * note anchored to a scan whose folder is not there is stored, counted
   * in "Notes N", and never drawn — the day page has no block to hang it
   * on. Returning silently left the reader at the top of an apparently
   * ordinary day with no hint that the link had landed and missed, which
   * is the kind of small lie this package refuses elsewhere (a chip must
   * not contradict its card).
   *
   * Which is why the REASON is only given on the book it is true of. The
   * ops book never touches the share, so "there is no folder for its
   * scan" is false there — and a page explaining a miss with a cause that
   * cannot apply is the same small lie, just better dressed. A stale or
   * hand-edited fragment reaches the month page too.
   *
   * Only `entry-…` is claimed: another fragment's absence is somebody
   * else's story to tell.
   */
  function missingEntry(id) {
    if (!/^entry-/.test(id) || document.querySelector(".revealmiss")) return;
    const main = document.getElementById("logbook");
    if (!main) return;
    const note = document.createElement("p");
    note.className = "empty revealmiss";
    note.textContent = "That note is not on this page."
      + (main.dataset.book === "scans"
        ? " It exists, but this view draws the scan folders on the share"
          + " and there is none for the scan it is anchored to."
        : "");
    main.insertBefore(note, main.firstElementChild && main.firstElementChild.nextSibling);
  }

  reveal();
  window.addEventListener("hashchange", reveal);

  // ------------------------------------------------------------ prefetch

  const warmed = new Set();
  const PAGES = new RegExp(`^${ROOT.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}/(day|month)/`);

  function warm(a) {
    let url;
    try { url = new URL(a.href, window.location.href); } catch (e) { return; }
    if (url.origin !== window.location.origin || !PAGES.test(url.pathname)) return;
    const key = url.pathname;  // the page, not its fragment
    if (warmed.has(key) || key === window.location.pathname) return;
    warmed.add(key);
    const link = document.createElement("link");
    link.rel = "prefetch";
    link.href = key;
    document.head.append(link);
  }

  let timer = 0;
  document.addEventListener("mouseover", (ev) => {
    const a = ev.target && ev.target.closest && ev.target.closest("a[href]");
    if (!a) return;
    clearTimeout(timer);
    timer = setTimeout(() => warm(a), 250);  // a real rest, not a pass-through
  });
  document.addEventListener("mouseout", () => clearTimeout(timer));
  document.addEventListener("focusin", (ev) => {
    const a = ev.target && ev.target.closest && ev.target.closest("a[href]");
    if (a) warm(a);
  });
})();
