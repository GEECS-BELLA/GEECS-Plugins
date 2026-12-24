/* restart.js over a page of plain objects and the cases the server would answer, one per read; prints each step. */
const fs = require("fs");
const { cases, press } = JSON.parse(fs.readFileSync(0, "utf8"));
class El {
  constructor() { this.kids = []; this.on = {}; this.dataset = {}; this.hidden = true; this.value = ""; this.textContent = ""; }
  addEventListener(k, f) { this.on[k] = f; }
  append(...k) { this.kids.push(...k); }
  replaceChildren(...k) { this.kids = k; }
}
const els = {}, steps = [];
const get = (id) => els[id] || (els[id] = new El());
get("case").dataset = { id: "x" };
let timers = [], offers = 0, n = 0;
global.setTimeout = (f, ms, ...with_) => { timers.push({ f: () => f(...with_), ms }); return timers.length; };
global.clearTimeout = (t) => { if (timers[t - 1]) timers[t - 1].f = null; };
global.document = { getElementById: get, createElement: () => new El(), addEventListener() {}, body: { dataset: { root: "" } } };
global.window = { TroubleshootCase: cases[0], GeecsKit: { confirm: () => ({ open() {}, close() {} }) } };
global.fetch = async (url, init) => {
  if (init) return { ok: true };
  if (url.endsWith("/restart")) { offers += 1; return { ok: true, json: async () => ({ shown: true, can: true, service: "cam", host: "h", stops: "" }) }; }
  n = Math.min(n + 1, cases.length - 1);
  return { ok: true, json: async () => cases[n] };
};
const settle = async () => { for (let i = 0; i < 20; i += 1) await new Promise((r) => setImmediate(r)); };
const step = () => {
  const live = timers.filter((t) => t.f);
  steps.push({ rows: get("restarts").kids.map((li) => li.kids.map((k) => k.textContent).join(": ")), button: !get("restart-row").hidden, offers, waits: live.map((t) => t.ms) });
  return live;
};
require(process.argv[2]);
(async () => {
  await settle();
  if (press) { step(); get("restart-by").value = "Ada"; await get("restart-form").on.submit({ preventDefault() {} }); await settle(); }
  for (let live = step(), i = 0; live.length && i < 10; live = step(), i += 1) { timers = []; live[0].f(); await settle(); }
  console.log(JSON.stringify(steps));
})().catch((e) => { console.error(e); process.exit(1); });
