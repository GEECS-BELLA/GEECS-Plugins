/* case.js over a page of plain objects: each answer in turn, the post pressed once it is offered; prints the page after each. */
const fs = require("fs");
const says = JSON.parse(fs.readFileSync(0, "utf8"));
class El {
  constructor() { this.dataset = {}; this.on = {}; this.hidden = false; this.value = ""; this.textContent = ""; this.firstChild = {}; }
  addEventListener(k, f) { this.on[k] = f; }
  append() {}
  replaceChildren() {}
}
const els = {}, steps = [];
const get = (id) => els[id] || (els[id] = new El());
get("case").dataset.id = "x";
get("post").hidden = true;
let sent = null, next = null;
global.document = { getElementById: get, createElement: () => new El(), body: { dataset: { root: "" } }, dispatchEvent() {} };
global.window = { GeecsOperator: { get: () => "Ada", set() {} } };
global.CustomEvent = class {};
global.fetch = async (url, init) => { if (init) sent = JSON.parse(init.body); return { ok: true, json: async () => says.shift() }; };
const real = setTimeout, settle = () => new Promise((r) => real(r, 5));
global.setTimeout = (f) => { next = f; };
require(process.argv[2]);
(async () => {
  while (true) {
    await settle();
    steps.push({ form: !get("post").hidden, waits: next !== null, sent, text: get("posted").textContent });
    const go = next;
    next = null;
    if (go) go();
    else if (!get("post").hidden && !sent) get("post").on.submit({ preventDefault() {} });
    else break;
  }
  console.log(JSON.stringify(steps));
})().catch((e) => { console.error(e); process.exit(1); });
