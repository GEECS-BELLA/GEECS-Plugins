/* report.js over a page of plain objects: press a kind, a name and a problem, send; prints what was sent. */
const fs = require("fs");
const { lists, scans, want, at, search } = JSON.parse(fs.readFileSync(0, "utf8"));
class El {
  constructor() { this.kids = []; this.on = {}; this.attrs = {}; this.dataset = {}; this.hidden = false; this.value = ""; this.textContent = ""; this.disabled = false; this.offsetTop = 0; }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(k, f) { this.on[k] = f; }
  append(...k) { this.kids.push(...k); }
  replaceChildren(...k) { this.kids = k; }
  querySelector() { return this.kids.find((k) => k.attrs["aria-pressed"] === "true") || null; }
  closest() { return null; }
  get parentElement() { return this.up || (this.up = new El()); }
}
const els = {};
const get = (id) => els[id] || (els[id] = new El());
get("report").dataset = { kind: "", name: "", problem: "", ...at };
let sent = null, address = "";
global.document = { getElementById: get, createElement: () => new El(), body: { dataset: { root: "" } }, activeElement: null };
global.window = { addEventListener() {}, GeecsOperator: { get: () => "Ada", set() {} } };
global.location = { search: search || "", assign() {} };
global.history = { replaceState: (a, b, url) => { address = url; } };
global.fetch = async (url, init) => {
  if (init) { sent = JSON.parse(init.body); return { ok: true, status: 201, json: async () => ({ id: "x" }) }; }
  return { ok: true, status: 200, json: async () => (url.includes("/api/scans/") ? scans : lists) };
};
const settle = () => new Promise((r) => setTimeout(r, 5));
const press = (id, text) => {
  const b = get(id).kids.find((k) => k.textContent === text);
  if (!b) throw new Error(`no ${text} in ${id}: ${get(id).kids.map((k) => k.textContent)}`);
  b.on.click();
};
require(process.argv[2]);
(async () => {
  await settle();
  for (const [id, text] of want) { press(id, text); await settle(); }
  const need = get("need").textContent;
  if (!get("go").disabled) await get("report").on.submit({ preventDefault() {} });
  console.log(JSON.stringify({ need, address, sent }));
})().catch((e) => { console.error(e); process.exit(1); });
