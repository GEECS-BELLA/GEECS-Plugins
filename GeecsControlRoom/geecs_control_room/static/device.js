// A device page's live half, DOM only. The picker's states from /api/device/<kind>
// (the module's roster, polled); a chosen device opens its page. On a device
// page, each role row's PV and verdict from the module's device route (polled)
// and its value from Hare; the header's state and heartbeat are the module's.
// On a stale page (the module silent) the device route is polled until it
// answers, and the page reloads to show what it says. The rules are
// device_rules.js's and screen_rules.js's (tested under node), the polling poller.js's.
(function () {
  "use strict";
  const POLL_MS = 2000, ROSTER_MS = 5000;
  const root = document.body.dataset.root || "";
  const main = document.querySelector("main.device");
  const kind = main.dataset.kind, name = main.dataset.device;
  const KIT = JSON.parse(document.getElementById("kit-state").textContent);
  const D = window.GeecsDeviceRules, S = window.GeecsScreenRules;
  const open = (device) => { window.location.href = `${root}/device/${kind}/${encodeURIComponent(device)}`; };

  // ---- the picker (and the device page's switcher)
  const pick = document.getElementById("pick");
  if (pick) {
    pick.addEventListener("change", () => { if (pick.value) open(pick.value); });
    const roster = async () => {
      try {
        const r = await fetch(`${root}/api/device/${kind}`);
        const body = await r.json();
        const options = D.pickerOptions(body.devices || [], pick.dataset.current, kind);
        const same = options.length === pick.options.length && options.every((o, i) => o.value === pick.options[i].value);
        if (same) options.forEach((o, i) => { pick.options[i].text = o.text; }); // the words only: focus and choice survive
        else if (document.activeElement !== pick) pick.replaceChildren(...options.map((o) => new Option(o.text, o.value, o.selected, o.selected)));
        document.getElementById("roster-note").textContent = D.pickerNote(body);
        for (const d of body.devices || []) { // the picker page's table: the module's word beside each
          const tr = document.querySelector(`#roster tr[data-name="${CSS.escape(d.name)}"]`);
          if (!tr) continue;
          tr.querySelector(".dot").dataset.state = d.kit;
          tr.querySelector(".word").textContent = d.state;
        }
      } catch (_) { document.getElementById("roster-note").textContent = "the Control Room did not answer"; }
    };
    roster();
    setInterval(roster, ROSTER_MS);
  }
  if (!name) return;

  // a 5xx is the module silent (back off); any other answer is the module's word
  async function readDevice(device, signal) {
    const r = await fetch(`${root}/api/devices/${encodeURIComponent(device)}`, { signal });
    if (r.status >= 500) throw new Error(`answered ${r.status}`);
    return D.deviceView(r.ok, await r.json());
  }

  if (main.dataset.recover) { // stale: ask until the module answers, then show its word
    const status = async (device, signal) => (await fetch(`${root}/api/devices/${encodeURIComponent(device)}`, { signal })).status;
    const poller = window.GeecsPoller.makePoller({ fetch: status, pollMs: POLL_MS, onView: (_, got) => { if (got.ok && D.recovered(got.value)) window.location.reload(); } });
    poller.tick([name]);
    setInterval(() => poller.tick([name]), POLL_MS);
    return;
  }
  const rows = [...document.querySelectorAll("tr[data-role]")];
  if (!rows.length) return;

  const hare = window.GeecsHare.fromPage();
  const wire = {}, users = {};
  let view = null, hareState = "connecting";
  const entryOf = (tr) => view && view.roles[S.key(tr.dataset.role, tr.dataset.axis)];

  // What a kind's component reads (camera.js): the module's view, and per role its entry, Hare's frame
  // and meta, and its word; on(f) calls f after every change. Assigned before the component's deferred scripts run.
  const listeners = [];
  const changed = () => listeners.forEach((f) => f());
  const source = window.GeecsDeviceSource.make({ name, root, hare, view: () => view, hareUp: () => hareState === "open", wire, changed, read: (pv) => wire[pv] });  // the rows watch every role
  // Another device read on this page (the loop page's analysis): its own poll of the module's device route and
  // its roles watched on this page's socket at the first ask; on(f) is called for its changes too. Read only.
  function other(device) {
    let seenOf = null;
    const its = window.GeecsDeviceSource.make({ name: device, root, hare, view: () => seenOf, hareUp: () => hareState === "open", wire: {}, changed });
    const poll = window.GeecsPoller.makePoller({ fetch: readDevice, pollMs: POLL_MS, onView: (_, got) => { seenOf = got.ok ? got.value : { ok: false, roles: {} }; changed(); } });
    poll.tick([device]);
    setInterval(() => poll.tick([device]), POLL_MS);
    return its;
  }
  window.GeecsDevicePage = { ...source, on: (f) => listeners.push(f), other };

  function draw(tr) {
    const entry = entryOf(tr), pv = D.watched(entry) ? entry.pv : null;
    const word = D.rowWord({ hareUp: hareState === "open", frame: pv && wire[pv], view, entry });
    tr.querySelector(".ws .dot").dataset.state = KIT[word] || "unknown";
    tr.querySelector(".ws .word").textContent = word;
    tr.querySelector(".pv").textContent = (entry && entry.pv) || "—";
    const meta = pv ? hare.meta(pv) : {};
    tr.querySelector(".v").textContent = S.show(pv && wire[pv], meta, null);
    tr.querySelector(".u").textContent = D.units(tr.dataset.type, tr.dataset.units, meta);
  }

  function use(pv, tr) {
    if (!pv || (users[pv] && users[pv].has(tr))) return;
    (users[pv] = users[pv] || new Set()).add(tr);
    hare.watch([pv], (pvName, frame) => { wire[pvName] = frame; users[pvName].forEach(draw); changed(); });
  }

  function seen(_, got) {
    view = got.ok ? got.value : { ok: false, roles: {} }; // silent: every word is unknown
    const h = D.header(view), chip = document.getElementById("device-state");
    chip.textContent = h.state;
    chip.dataset.state = KIT[h.state] || "unknown";
    document.getElementById("heartbeat").textContent = h.heartbeat;
    for (const tr of rows) {
      const entry = entryOf(tr);
      if (D.watched(entry)) use(entry.pv, tr);
      draw(tr);
    }
    changed();
  }

  hare.onStatus((s) => {
    hareState = s;
    const line = S.sourceLine(s, []), host = document.getElementById("hare-state");
    host.textContent = line.text;
    document.querySelector(".hare .dot").dataset.state = line.kit;
    rows.forEach(draw);
    changed();
  });
  const poller = window.GeecsPoller.makePoller({ fetch: readDevice, pollMs: POLL_MS, onView: seen });
  poller.tick([name]);
  setInterval(() => poller.tick([name]), POLL_MS);
})();
