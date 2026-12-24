/* restart.js over a page of plain objects and the cases the server would answer, one per read; prints each step. */
const fs = require("fs");
const { cases, press, ioc, answer, lost = 0, kept, began } = JSON.parse(fs.readFileSync(0, "utf8"));
class El {
  constructor() { this.kids = []; this.on = {}; this.dataset = {}; this.hidden = true; this.value = ""; this.textContent = ""; }
  addEventListener(k, f) { this.on[k] = f; }
  append(...k) { this.kids.push(...k); }
  replaceChildren(...k) { this.kids = k; }
}
const els = {}, steps = [], asked = [];
const get = (id) => els[id] || (els[id] = new El());
get("case").dataset = ioc || { id: "x" };
global.location = { href: "" };
let timers = [], offers = 0, n = 0, silent = lost;
const store = kept ? { "restart h/cam": kept } : {}, ids = [];
global.sessionStorage = { getItem: (k) => store[k] || null, setItem: (k, v) => { store[k] = v; }, removeItem: (k) => { delete store[k]; } };
global.setTimeout = (f, ms, ...with_) => { timers.push({ f: () => f(...with_), ms }); return timers.length; };
global.clearTimeout = (t) => { if (timers[t - 1]) timers[t - 1].f = null; };
global.document = { getElementById: get, createElement: () => new El(), addEventListener() {}, body: { dataset: { root: "" } } };
global.window = { TroubleshootCase: cases[0], GeecsKit: { confirm: () => ({ open() {}, close() {} }) } };
global.fetch = async (url, init) => {
  asked.push(`${init ? "POST" : "GET"} ${url}`);
  if (init) {
    ids.push(JSON.parse(init.body).id);
    if (silent > 0) { silent -= 1; throw new Error("no answer"); }
  }
  if (kept && url === `/api/cases/${kept}`) return { ok: !!began, status: began ? 200 : 404, json: async () => ({}) };
  if (init) return { ok: true, json: async () => ({ id: "new" }) };
  if (url.startsWith("/api/restart/") && answer) return { ok: true, json: async () => answer };
  if (url.endsWith("/restart")) { offers += 1; return { ok: true, json: async () => ({ shown: true, can: true, service: "cam", host: "h", stops: "" }) }; }
  n = Math.min(n + 1, cases.length - 1);
  return { ok: true, json: async () => cases[n] };
};
const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((r) => setImmediate(r)); };
const step = () => {
  const live = timers.filter((t) => t.f);
  steps.push({ ids: [...ids], store: { ...store }, busy: !!get("restart-go").disabled, refused: get("restart-refused").hidden ? "" : get("restart-refused").textContent, rows: get("restarts").kids.map((li) => li.kids.map((k) => k.textContent).join(": ")), button: !get("restart-row").hidden, offers, waits: live.map((t) => t.ms), asked: [...asked], href: location.href, why: get("restart-why").hidden ? "" : get("restart-why").textContent, first: get("restart-first").hidden ? "" : get("restart-first").textContent });
  return live;
};
require(process.argv[2]);
(async () => {
  await settle();
  if (press) { step(); get("restart-by").value = "Ada"; get("restart-form").on.submit({ preventDefault() {} }); await settle(); }
  for (let live = step(), i = 0; live.length && i < 10; live = step(), i += 1) { timers = []; live[0].f(); await settle(); }
  console.log(JSON.stringify(steps));
})().catch((e) => { console.error(e); process.exit(1); });
