/* A small fake DOM and the cases tests/test_live_js.py drives live.js through.
 *
 * Plain JavaScript, no node APIs, so the same file runs under node (CI) and
 * under any other engine: `runCase(liveSource, name)` loads live.js against a
 * fresh page, plays one scenario and returns what it observed. The DOM is
 * only what live.js touches — elements with attributes, a dataset, a
 * classList, `open`, a textarea's value, tree moves, outerHTML in the
 * browser's attribute form, and a selector engine for the compound
 * selectors live.js writes (tag, #id, .class, [attr], [attr="v"], :not(),
 * :scope, descendant and child combinators, comma lists).
 */
"use strict";

// ------------------------------------------------------------ selectors
function parseCompound(s) {
  const c = { tag: null, id: null, cls: [], attrs: [], not: [], scope: false };
  let i = 0;
  const ident = () => { const m = /^[\w-]+/.exec(s.slice(i)); i += m ? m[0].length : 0; return m ? m[0] : ""; };
  if (s[i] === "*") i++;
  else if (/[a-z]/i.test(s[i] || "")) c.tag = ident().toUpperCase();
  while (i < s.length) {
    const ch = s[i];
    if (ch === "#") { i++; c.id = ident(); }
    else if (ch === ".") { i++; c.cls.push(ident()); }
    else if (ch === "[") {
      const end = s.indexOf("]", i);
      const m = /^\[([\w-]+)(?:="([^"]*)")?\]$/.exec(s.slice(i, end + 1));
      c.attrs.push([m[1], m[2]]);
      i = end + 1;
    } else if (s.startsWith(":not(", i)) {
      let depth = 0, j = i + 4;
      for (; j < s.length; j++) { if (s[j] === "(") depth++; else if (s[j] === ")" && --depth === 0) break; }
      c.not.push(parseSelector(s.slice(i + 5, j)));
      i = j + 1;
    } else if (s.startsWith(":scope", i)) { c.scope = true; i += 6; }
    else throw new Error("unsupported selector: " + s);
  }
  return c;
}
function splitTop(s, sep) {
  const out = []; let depth = 0, cur = "", q = false;
  for (const ch of s) {
    if (ch === '"') q = !q;
    if (!q && (ch === "(" || ch === "[")) depth++;
    if (!q && (ch === ")" || ch === "]")) depth--;
    if (!q && depth === 0 && ch === sep) { out.push(cur); cur = ""; } else cur += ch;
  }
  out.push(cur);
  return out;
}
/* A selector list: each a chain of [combinator, compound], right to left. */
function parseSelector(s) {
  return splitTop(s, ",").map((one) => {
    const toks = one.trim().replace(/\s*>\s*/g, " > ").split(/\s+/);
    const chain = []; let comb = " ";
    for (const t of toks) {
      if (t === ">") { comb = ">"; continue; }
      chain.push([comb, parseCompound(t)]); comb = " ";
    }
    return chain;
  });
}
function matchCompound(el, c, scope) {
  if (c.scope && el !== scope) return false;
  if (c.tag && el.tagName !== c.tag) return false;
  if (c.id !== null && el.id !== c.id) return false;
  for (const k of c.cls) if (!el.classList.contains(k)) return false;
  for (const [a, v] of c.attrs) {
    if (!el.attrs.has(a)) return false;
    if (v !== undefined && el.attrs.get(a) !== v) return false;
  }
  for (const n of c.not) if (matchList(el, n, scope)) return false;
  return true;
}
function matchChain(el, chain, k, scope) {
  if (!el || !matchCompound(el, chain[k][1], scope)) return false;
  if (k === 0) return true;
  if (chain[k][0] === ">") return matchChain(el.parentElement, chain, k - 1, scope);
  for (let p = el.parentElement; p; p = p.parentElement) if (matchChain(p, chain, k - 1, scope)) return true;
  return false;
}
function matchList(el, list, scope) {
  return list.some((chain) => matchChain(el, chain, chain.length - 1, scope));
}

// ------------------------------------------------------------ elements
const LAYOUT = { on: false, y: 0 };
const camel = (k) => k.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
const kebab = (k) => k.replace(/[A-Z]/g, (c) => "-" + c.toLowerCase());

class El {
  constructor(tag, attrs, kids) {
    this.tagName = tag.toUpperCase();
    this.attrs = new Map();
    this.children = [];
    this.parentElement = null;
    this.text = "";
    this.value = "";
    this.listeners = {};
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "value") this.value = v;
      else if (v !== false && v !== undefined) this.attrs.set(k, v === true ? "" : String(v));
    }
    for (const kid of kids || []) {
      if (typeof kid === "string") this.text += kid; else this.appendChild(kid);
    }
  }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  getAttribute(k) { return this.attrs.has(k) ? this.attrs.get(k) : null; }
  removeAttribute(k) { this.attrs.delete(k); }
  get id() { return this.attrs.get("id") || ""; }
  get className() { return this.attrs.get("class") || ""; }
  set className(v) { this.attrs.set("class", v); }
  get classList() {
    const el = this;
    const list = () => el.className.split(/\s+/).filter(Boolean);
    return {
      contains: (c) => list().includes(c),
      add: (...cs) => { const l = list(); cs.forEach((c) => { if (!l.includes(c)) l.push(c); }); el.className = l.join(" "); },
      remove: (...cs) => {
        if (!el.attrs.has("class")) return;
        el.className = list().filter((c) => !cs.includes(c)).join(" ");
      },
    };
  }
  get dataset() {
    const el = this;
    return new Proxy({}, {
      get: (_, k) => { const a = "data-" + kebab(String(k)); return el.attrs.has(a) ? el.attrs.get(a) : undefined; },
      set: (_, k, v) => { el.attrs.set("data-" + kebab(String(k)), String(v)); return true; },
      has: (_, k) => el.attrs.has("data-" + kebab(String(k))),
    });
  }
  get open() { return this.attrs.has("open"); }
  set open(v) { if (v) this.attrs.set("open", ""); else this.attrs.delete("open"); }
  get hidden() { return this.attrs.has("hidden"); }
  set hidden(v) { if (v) this.attrs.set("hidden", ""); else this.attrs.delete("hidden"); }
  get textContent() { return this.text + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this.text = String(v); this.children.forEach((c) => { c.parentElement = null; }); this.children = []; }
  get firstElementChild() { return this.children[0] || null; }
  get nextElementSibling() {
    const p = this.parentElement; if (!p) return null;
    return p.children[p.children.indexOf(this) + 1] || null;
  }
  get isConnected() { let n = this; while (n.parentElement) n = n.parentElement; return n.isRoot === true; }
  get outerHTML() {
    const attrs = [...this.attrs].map(([k, v]) => ` ${k}="${v}"`).join("");
    const t = this.tagName.toLowerCase();
    return `<${t}${attrs}>${this.text}${this.children.map((c) => c.outerHTML).join("")}</${t}>`;
  }
  _detach() { const p = this.parentElement; if (p) { p.children.splice(p.children.indexOf(this), 1); this.parentElement = null; } }
  appendChild(n) { n._detach(); n.parentElement = this; this.children.push(n); return n; }
  insertBefore(n, ref) {
    if (!ref) return this.appendChild(n);
    n._detach();
    n.parentElement = this;
    this.children.splice(this.children.indexOf(ref), 0, n);
    return n;
  }
  remove() { this._detach(); }
  scrollIntoView() {}
  replaceWith(n) { const p = this.parentElement; p.insertBefore(n, this); this._detach(); }
  after(n) { const p = this.parentElement; p.insertBefore(n, this.nextElementSibling); }
  contains(n) { for (let x = n; x; x = x.parentElement) if (x === this) return true; return false; }
  descendants() { const out = []; const walk = (e) => e.children.forEach((c) => { out.push(c); walk(c); }); walk(this); return out; }
  matches(sel) { return matchList(this, parseSelector(sel), null); }
  querySelectorAll(sel) { const l = parseSelector(sel); return this.descendants().filter((e) => matchList(e, l, this)); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  getElementById(id) { return this.descendants().find((e) => e.id === id) || null; }
  /* Off screen unless a case turns LAYOUT on: then every drawn element is
     a 50px row in document order, scrolled by LAYOUT.y, and an element that
     is hidden or inside one reports the zero rect a browser gives it. */
  getBoundingClientRect() {
    if (!LAYOUT.on) return { top: -10, bottom: -5, height: 5 };
    for (let n = this; n; n = n.parentElement) if (n.hidden) return { top: 0, bottom: 0, height: 0 };
    let root = this; while (root.parentElement) root = root.parentElement;
    // The top bar is sticky: out of the flow, so its "2 new" button moves nothing.
    const drawn = root.descendants().filter((e) => {
      for (let n = e; n; n = n.parentElement) if (n.hidden || n.classList.contains("topbar")) return false;
      return true;
    });
    const top = 50 * drawn.indexOf(this) - LAYOUT.y;
    return { top, bottom: top + 50, height: 50 };
  }
  clone() {
    const c = new El(this.tagName, {}, []);
    c.attrs = new Map(this.attrs);
    c.text = this.text;
    c.value = this.value;
    this.children.forEach((k) => c.appendChild(k.clone()));
    return c;
  }
}
const h = (tag, attrs, ...kids) => new El(tag, attrs, kids);

// ------------------------------------------------------------ pages
/* A day page. `o` says what it holds; every option has a plain default. */
function dayPage(o) {
  o = Object.assign({ stamp: "s1", head: "1 scan", scans: ["Scan001"], notes: { day: [["a", 1, "first"]] },
    lookup: true, rail: ["Scan001"], host: null }, o || {});
  const note = ([id, v, body, extra, attrs]) => h("details",
    Object.assign({ class: "entry", id: "entry-" + id, "data-version": v }, attrs || {}),
    h("summary", {}, h("span", { class: "stamp" }, "09:00"), " " + body),
    h("div", { class: "body" }, body), ...(extra || []));
  const entries = (anchor) => h("div", { class: "entries", "data-anchor": anchor },
    ...((o.notes[anchor] || []).map(note)),
    (o.host && o.host[anchor]) || h("div", { "data-compose-host": anchor, hidden: true },
      h("form", { class: "composer" }, h("textarea", {}))),
    h("div", { class: "insert", "data-insert": anchor }, h("button", {}, "+ note")),
    ...((o.loose && o.loose[anchor]) || []));
  const main = h("main", { id: "logbook", "data-stamp": o.stamp, "data-api": "/api", "data-day": "2026-09-11" },
    h("header", { "data-block": "dayhead" }, o.head),
    h("details", { class: "daysec", id: "section-day" }, h("summary", {}, "Day"), entries("day")),
    ...(o.lookup ? [h("details", { class: "panel scan lookup", id: "lookup" }, h("summary", {}, "Look up"),
      h("table", {}, o.lookupText || ""))] : []),
    ...o.scans.map((s) => h("details", { class: "scan", id: s },
      h("summary", {}, h("span", { class: "scantime" }, "10:00"), " " + s,
        ...(o.concl && o.concl[s] ? [h("span", { class: "scanconclusion" }, o.concl[s])] : [])),
      entries("scan-" + s.slice(4)))),
    h("footer", { "data-block": "foot" }, "end"));
  const body = h("body", {},
    h("div", { class: "topbar" }, h("button", { id: "live-new", hidden: true }), h("span", { id: "live-status", hidden: true })),
    h("div", { class: "shell" },
      h("aside", { class: "rail" }, h("section", { id: "rail-scans" }, ...o.rail.map((s) => h("a", {}, s)))),
      main),
    ...(o.dialog ? [h("dialog", { open: true })] : []));
  const root = h("html", {}, body);
  root.isRoot = true;
  return root;
}

// ------------------------------------------------------------ the load
function load(src, page) {
  const listeners = {};
  const on = (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); };
  const events = [];
  const reloads = { n: 0 };
  const document = {
    isRoot: true,
    activeElement: null,
    visibilityState: "visible",
    getElementById: (id) => page.getElementById(id),
    querySelector: (s) => page.querySelector(s),
    querySelectorAll: (s) => page.querySelectorAll(s),
    addEventListener: on,
    dispatchEvent: (ev) => { events.push(ev); (listeners[ev.type] || []).forEach((fn) => fn(ev)); return true; },
    importNode: (n) => n.clone(),
    createElement: (t) => new El(t, {}, []),
  };
  const window = {
    innerHeight: 800,
    addEventListener: on,
    getSelection: () => ({ isCollapsed: true, anchorNode: null }),
    scrollBy: (x, dy) => { LAYOUT.y += dy; },
  };
  const location = { pathname: "/day/2026-09-11", search: "", reload: () => { reloads.n += 1; } };
  class CustomEvent { constructor(type, init) { this.type = type; this.detail = (init || {}).detail; } }
  const noop = () => 0;
  new Function("document", "window", "location", "CustomEvent", "setInterval", "setTimeout", "clearTimeout", src)(
    document, window, location, CustomEvent, noop, noop, noop);
  const fire = (type, target) => (listeners[type] || []).forEach((fn) => fn({ type, target }));
  return { live: window.GeecsLogbookLive, document, events, reloads, fire };
}

/* A fresh copy as live.js gets it from DOMParser: the document and its main. */
const fetched = (o) => { const doc = dayPage(o); return [doc, doc.getElementById("logbook")]; };

// ------------------------------------------------------------ cases
const ids = (page, sel) => page.querySelectorAll(sel).map((e) => e.id);
const tag = (el) => { const t = el && el.querySelector(":scope > summary > .live-tag"); return t ? t.textContent : null; };

const CASES = {
  inserts_shut_and_marked(src) {
    const page = dayPage();
    const t = load(src, page);
    const [doc, fresh] = fetched({ stamp: "s2", scans: ["Scan001", "Scan002"], rail: ["Scan001", "Scan002"],
      notes: { day: [["a", 1, "first"], ["b", 1, "second"]] } });
    const outcome = t.live.merge(doc, fresh);
    const b = page.getElementById("entry-b"), s2 = page.getElementById("Scan002");
    const btn = page.getElementById("live-new");
    const ev = t.events.find((e) => e.type === "logbook:inserted");
    return { outcome, b_open: b.open, b_tag: tag(b), s2_open: s2.open, s2_tag: tag(s2),
      a_tag: tag(page.getElementById("entry-a")), counter: btn.hidden ? null : btn.textContent,
      announced: ev.detail.map((e) => e.id), rail: page.getElementById("rail-scans").children.length,
      order: page.getElementById("logbook").children.map((e) => e.id || e.dataset.block) };
  },

  an_edit_is_swapped_in_and_keeps_its_fold(src) {
    const page = dayPage();
    page.getElementById("entry-a").open = true;
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", notes: { day: [["a", 2, "rewritten"]] } }));
    const a = page.getElementById("entry-a");
    return { outcome, open: a.open, tag: tag(a), body: a.querySelector(".body").textContent };
  },

  a_note_being_edited_is_held_and_marked(src) {
    const page = dayPage({ notes: { day: [["a", 1, "first", [h("form", { class: "editing" }, h("textarea", { value: "my edit" }))]]] } });
    const before = page.getElementById("entry-a");
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", notes: { day: [["a", 2, "theirs"]] } }));
    const a = page.getElementById("entry-a");
    return { outcome, same: a === before, kept_text: a.querySelector("textarea").value, tag: tag(a),
      cls: a.className };
  },

  a_note_deleted_while_edited_stays(src) {
    const page = dayPage({ notes: { day: [["a", 1, "first", [h("form", { class: "editing" }, h("textarea", { value: "mine" }))]], ["z", 1, "other"]] } });
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", notes: { day: [] } }));
    return { outcome, a: !!page.getElementById("entry-a"), a_tag: tag(page.getElementById("entry-a")),
      z: !!page.getElementById("entry-z") };
  },

  the_composer_is_never_replaced(src) {
    const host = h("div", { "data-compose-host": "day" }, h("form", { class: "composer" }, h("textarea", { value: "half a note" })));
    const page = dayPage({ host: { day: host } });
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", head: "2 scans" }));
    const now = page.querySelector('[data-compose-host="day"]');
    return { outcome, same: now === host, text: now.querySelector("textarea").value, hidden: now.hidden };
  },

  an_autosaved_draft_is_not_added_twice(src) {
    const host = h("div", { "data-compose-host": "day" }, h("form", { class: "composer", "data-entry": "c" }, h("textarea", { value: "draft" })));
    const page = dayPage({ host: { day: host } });
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", notes: { day: [["a", 1, "first"], ["c", 1, "draft"]] } }));
    return { outcome, c: !!page.getElementById("entry-c"), counter: page.getElementById("live-new").hidden };
  },

  a_leaf_block_takes_the_new_text(src) {
    const page = dayPage();
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", head: "2 scans · 1 failed" }));
    return { outcome, head: page.querySelector('[data-block="dayhead"]').textContent };
  },

  a_scan_head_takes_a_new_conclusion(src) {
    const page = dayPage({ concl: { Scan001: "old" } });
    const scan = page.getElementById("Scan001");
    scan.open = true;
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", concl: { Scan001: "2.1 mm is best" } }));
    const now = page.getElementById("Scan001");
    return { outcome, same: now === scan, open: now.open,
      text: now.querySelector(":scope > summary > .scanconclusion").textContent };
  },

  what_this_page_added_is_not_a_change(src) {
    const mounted = h("form", { class: "copyform", "data-mounted": "1" }, "copy");
    const page = dayPage({ loose: { day: [mounted] } });
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", loose: { day: [h("form", { class: "copyform" }, "copy")] } }));
    return { outcome, same: page.querySelector(".copyform") === mounted };
  },

  the_lookup_panel_is_never_touched(src) {
    const page = dayPage({ lookupText: "filled by lookup.js" });
    const before = page.getElementById("lookup");
    const t = load(src, page);
    const outcome = t.live.merge(...fetched({ stamp: "s2", lookupText: "" }));
    const now = page.getElementById("lookup");
    return { outcome, same: now === before, text: now.textContent, reloads: t.reloads.n };
  },

  the_first_scan_reloads_unless_work_is_held(src) {
    const out = {};
    for (const work of [false, true]) {
      const host = h("div", { "data-compose-host": "day" }, h("form", { class: "composer" }, h("textarea", { value: work ? "typing" : "" })));
      const page = dayPage({ scans: [], lookup: false, rail: [], host: { day: host } });
      const t = load(src, page);
      const outcome = t.live.merge(...fetched({ stamp: "s2" }));
      out[work ? "with_work" : "idle"] = { outcome, reloads: t.reloads.n, lookup: !!page.getElementById("lookup"),
        scan: !!page.getElementById("Scan001") };
    }
    return out;
  },

  a_scan_goes_only_when_two_fetches_agree(src) {
    const page = dayPage({ scans: ["Scan001", "Scan002"] });
    const t = load(src, page);
    const gone = { stamp: "s2", scans: ["Scan002"] };
    const first = t.live.merge(...fetched(gone));
    const after_first = !!page.getElementById("Scan001");
    const other = t.live.merge(...fetched(Object.assign({}, gone, { stamp: "s3" })));
    const after_other = !!page.getElementById("Scan001");
    const agree = t.live.merge(...fetched(Object.assign({}, gone, { stamp: "s3" })));
    return { first, after_first, other, after_other, agree, after_agree: !!page.getElementById("Scan001") };
  },

  the_reading_position_holds(src) {
    // A composer open in the Day intro hides its affordance row; the viewer
    // has scrolled down to Scan003. A note lands above them, in Scan001.
    const page = dayPage({ scans: ["Scan001", "Scan002", "Scan003"], rail: ["Scan001", "Scan002", "Scan003"] });
    page.querySelector('[data-insert="day"]').hidden = true;
    const t = load(src, page);
    LAYOUT.on = true;
    const reading = page.getElementById("Scan003");
    LAYOUT.y = reading.getBoundingClientRect().top - 200;   // Scan003 sits 200px down the window
    const before = reading.getBoundingClientRect().top;
    const outcome = t.live.merge(...fetched({ stamp: "s2", scans: ["Scan001", "Scan002", "Scan003"],
      rail: ["Scan001", "Scan002", "Scan003"], notes: { day: [["a", 1, "first"]], "scan-001": [["n", 1, "above you"]] } }));
    const after = page.getElementById("Scan003").getBoundingClientRect().top;
    LAYOUT.on = false;
    return { outcome, before, after, inserted: !!page.getElementById("entry-n") };
  },

  busy_states(src) {
    const out = {};
    let page = dayPage(), t = load(src, page);
    out.idle = t.live.busy();
    t.fire("keydown"); out.key = t.live.busy();
    t = load(src, page = dayPage());
    t.fire("pointerdown"); t.fire("pointerup");
    out.pointer_moments_ago = t.live.busy();
    t = load(src, page = dayPage());
    t.document.activeElement = page.querySelector("textarea"); out.focus_in_field = t.live.busy();
    t = load(src, page = dayPage({ dialog: true })); out.dialog = t.live.busy();
    t = load(src, page = dayPage());
    page.querySelector("form").dataset.saving = "1"; out.saving = t.live.busy();
    t = load(src, page = dayPage());
    page.querySelector("form")._uploading = true; out.uploading = t.live.busy();
    return out;
  },

  a_mark_clears_only_on_the_viewers_open(src) {
    const page = dayPage();
    const t = load(src, page);
    t.live.merge(...fetched({ stamp: "s2", notes: { day: [["a", 2, "rewritten"], ["b", 1, "new one"]] } }));
    const a = () => page.getElementById("entry-a"), b = () => page.getElementById("entry-b");
    a().open = true; b().open = true;
    t.fire("toggle", a()); t.fire("toggle", b());   // no gesture: a script's open
    const by_script = { a: tag(a()), b: tag(b()) };
    t.fire("click");
    t.fire("toggle", a()); t.fire("toggle", b());
    return { by_script, by_viewer: { a: tag(a()), b: tag(b()) }, counter: page.getElementById("live-new").hidden };
  },

  an_open_arrival_clears_when_seen(src) {
    const out = {};
    const gap = ["g", 1, "realigned", [], { class: "entry entry-interscan", open: true }];
    let page = dayPage(), t = load(src, page);
    t.live.merge(...fetched({ stamp: "s2", notes: { day: [["a", 1, "first"], gap] } }));
    let g = page.getElementById("entry-g");
    out.arrived = { open: g.open, tag: tag(g), counter: page.getElementById("live-new").textContent };
    t.fire("click", g.querySelector("summary"));       // a head click toggles: not a reading
    out.head_click = tag(g);
    t.fire("click", g.querySelector(".body"));
    out.body_click = { tag: tag(g), hidden: page.getElementById("live-new").hidden };
    page = dayPage(); t = load(src, page);
    t.live.merge(...fetched({ stamp: "s2", notes: { day: [["a", 1, "first"], gap] } }));
    g = page.getElementById("entry-g");
    page.getElementById("live-new").listeners.click.forEach((fn) => fn({}));
    out.counter_jump = { tag: tag(g), hidden: page.getElementById("live-new").hidden };
    return out;
  },
};

function runCase(src, name) {
  if (!CASES[name]) throw new Error("no case " + name);
  return CASES[name](src);
}
const CASE_NAMES = Object.keys(CASES);
