/* The camera panels page's live half: the panel list (or New), the camera picker, order and labels, the
 * tiles' arrangement, and Save and Delete through the configurator's own flows (embed.js: saveFlow and
 * deleteFlow, so a save here asks, sends and answers exactly as one on the configurator's page does).
 *
 * The page draws from the server's list at once; embed.js is loaded after, from the configurator, and saving
 * is offered only once it has loaded and the configurator has answered (its /api/kinds), so a configurator
 * that is down, unreachable or not allowing this origin never freezes the page or invites an edit that cannot
 * be saved. A saved panel opens from the configurator's API, for its etag and whether this box may write it;
 * otherwise the page shows it as its configs checkout has it.
 *
 * Every answer is the press's it was asked for: each Save or Delete makes its own flow with the panel it was
 * pressed for, open() bumps `opened`, and an answer that arrives after another panel was chosen updates the
 * list only, never the panel now shown (a second press on the same panel is the server's: its etag 409s).
 * The rules (the document, what keeps a draft from saving, the picker's cap, the order) are
 * camera_panels_rules.js's.
 */
(function () {
  "use strict";
  const R = window.GeecsCameraPanelRules;
  const C = JSON.parse(document.getElementById("camera-panels-config").textContent);
  const $ = (id) => document.getElementById(id);
  const NEW = "", EMBED_MS = 8000;
  const root = document.body.dataset.root || "";
  const panelSel = $("panel"), nameIn = $("name"), titleIn = $("title"), saveBtn = $("save"), deleteBtn = $("delete");
  const operator = $("operator"), result = $("result"), errorsOut = $("errors");
  const query = "?experiment=" + encodeURIComponent(C.experiment);

  let CFG = null, call = null, canSave = false;  // the configurator's flows, once loaded and answering
  // The open panel: its draft, the etag it was served with, whether it is still to be created, whether this box may write it.
  let draft = R.blankDraft(), etag = "", isNew = true, writable = false, opened = 0;
  const saved = new Map(C.panels.map((p) => [p.name, p]));

  operator.value = window.GeecsOperator ? window.GeecsOperator.get() : "";
  operator.addEventListener("change", () => window.GeecsOperator && window.GeecsOperator.set(operator.value));

  function el(tag, attrs = {}, text) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function note(text, state) { result.replaceChildren(el("p", { class: "state-line", "data-state": state || "unknown" }, text)); }
  function errors(list) {
    // the save's 422 errors (the gate's refusal among them), apart from the save's own status, which it redraws
    errorsOut.replaceChildren(...list.map((e) => el("p", { class: "state-line", "data-state": "error" }, ((e.loc || []).length ? (e.loc || []).join(".") + ": " : "") + e.msg)));
  }

  // ---- the list of panels
  function fillList(chosen) {
    const opts = [el("option", { value: NEW }, "New panel…")];
    for (const p of saved.values()) opts.push(el("option", { value: p.name }, p.problem ? `${p.name} (does not load)` : `${p.title} (${p.name})`));
    panelSel.replaceChildren(...opts);
    panelSel.value = saved.has(chosen) ? chosen : NEW;
  }

  function open(name) {
    const mine = ++opened;
    result.replaceChildren(); errors([]);
    etag = ""; isNew = name === NEW;
    if (isNew) { draft = R.blankDraft(); writable = canSave; draw(); return; }
    const local = saved.get(name);
    draft = local && !local.problem ? R.draftOf(name, local) : { ...R.blankDraft(), name };
    writable = false; draw();  // until the configurator says whether this box may write it
    if (!canSave) return;
    call("GET", `/api/documents/camera_panel/${encodeURIComponent(name)}.yaml${query}`).then((r) => {
      if (mine !== opened) return;  // another panel was chosen meanwhile
      if (r.status !== 200) { note(`The configurator did not open ${name} (${r.status}): it is shown as this Control Room's configs have it, and cannot be saved from here.`, "degraded"); return; }
      const b = r.body;
      if (!b.valid) { note(`${name} does not validate in the configurator: open it there to repair it.`, "error"); return; }
      draft = R.draftOf(name, b.document); etag = b.etag; writable = !b.read_only;
      if (b.read_only) note(`${name} is another box's (or the configurator is read-only): it is shown, not saved.`, "degraded");
      draw();
    }).catch((e) => { if (mine === opened) note(`The configurator did not answer: ${e.message || e}`, "degraded"); });
  }

  // ---- the picker, the order and labels, the tiles
  // A redraw rebuilds the lists: the control that had focus (by its data-focus key) gets it back.
  function keepingFocus(fn) {
    const key = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.focus : null;
    fn();
    const again = key && document.querySelector(`[data-focus="${CSS.escape(key)}"]`);
    if (again && !again.disabled) again.focus();
    else if (key) (document.querySelector(`#chosen [data-focus^="label:"]`) || $("cameras")).focus?.();
  }

  function drawCameras() {
    const chosen = new Set(draft.cameras.map((t) => t.camera)), full = draft.cameras.length >= C.max;
    const known = new Set(C.cameras.map((c) => c.name));
    const rows = C.cameras.map((c) => {
      const on = chosen.has(c.name);
      const box = el("input", { type: "checkbox", value: c.name, "data-focus": "pick:" + c.name });
      box.checked = on; box.disabled = !writable || (!on && full);
      box.addEventListener("change", () => { draft.cameras = R.toggle(draft.cameras, c.name, C.max); keepingFocus(draw); });
      const label = el("label", { class: "camera" }); label.append(box, " ", el("span", { class: "mono" }, c.name));
      if (!c.relay) label.append(" ", el("span", { class: "chip", "data-state": "degraded", title: "no frame relay is mapped for this camera: its tile will show unavailable" }, "no relay"));
      const li = el("li"); li.append(label); return li;
    });
    // a camera the panel names that the registry no longer has: shown, so it can be taken out
    for (const t of draft.cameras.filter((t) => !known.has(t.camera))) {
      const li = el("li"); li.append(el("span", { class: "mono" }, t.camera), " ", el("span", { class: "chip", "data-state": "failed" }, "not a camera of this experiment"));
      rows.push(li);
    }
    $("cameras").replaceChildren(...rows);
    $("count").textContent = `${draft.cameras.length} of ${C.max}`;
  }

  function drawChosen() {
    const rows = draft.cameras.map((t, i) => {
      const li = el("li");
      const label = el("input", { "aria-label": `${t.camera}'s tile label`, placeholder: t.camera, size: "16", "data-focus": "label:" + t.camera });
      label.value = t.label; label.disabled = !writable;
      label.addEventListener("input", () => { t.label = label.value; drawTiles(); drawWhyNot(); });  // the tiles alone: typing keeps its focus
      const btn = (text, what, key, fn, off) => {
        const b = el("button", { class: "btn sm ghost", type: "button", title: what, "aria-label": what, "data-focus": key }, text);
        b.disabled = !writable || off; b.addEventListener("click", fn); return b;
      };
      li.append(el("span", { class: "mono name" }, t.camera), label,
        btn("↑", `move ${t.camera} earlier`, "up:" + t.camera, () => { draft.cameras = R.move(draft.cameras, i, -1); keepingFocus(draw); }, i === 0),
        btn("↓", `move ${t.camera} later`, "down:" + t.camera, () => { draft.cameras = R.move(draft.cameras, i, 1); keepingFocus(draw); }, i === draft.cameras.length - 1),
        btn("✕", `take ${t.camera} out of the panel`, "out:" + t.camera, () => { draft.cameras = R.toggle(draft.cameras, t.camera, C.max); keepingFocus(draw); }, false));
      return li;
    });
    $("chosen").replaceChildren(...rows);
    $("none-chosen").hidden = draft.cameras.length > 0;
  }

  function drawTiles() {
    const g = R.grid(draft.cameras.length, C.columns), tiles = $("tiles");
    tiles.style.gridTemplateColumns = g.columns ? `repeat(${g.columns}, minmax(0, 1fr))` : "";
    tiles.replaceChildren(...draft.cameras.map((t) => el("div", { class: "tile" }, t.label.trim() || t.camera)));
  }

  function drawWhyNot() {
    const why = R.problems(draft, { max: C.max, isNew, taken: [...saved.keys()] });
    saveBtn.disabled = !writable || why.length > 0;
    $("why-not").textContent = writable ? why.join("; ") : "";
  }

  function draw() {
    $("name-field").hidden = !isNew;
    nameIn.value = draft.name; nameIn.disabled = !writable;
    titleIn.value = draft.title; titleIn.disabled = !writable;
    deleteBtn.hidden = isNew || !writable;
    // Open shows the panel as saved: a new panel, or one that does not load, has nothing to show yet
    const stored = saved.get(draft.name);
    $("open").disabled = isNew || !stored || !!stored.problem;
    drawCameras(); drawChosen(); drawTiles(); drawWhyNot();
  }

  nameIn.addEventListener("input", () => { draft.name = nameIn.value.trim(); drawWhyNot(); });
  titleIn.addEventListener("input", () => { draft.title = titleIn.value; drawWhyNot(); });
  panelSel.addEventListener("change", () => open(panelSel.value));
  // the viewer, one window per panel (a second Open brings that window back), sized for two rows of four
  $("open").addEventListener("click", () => {
    const w = window.open(`${root}/camera-panels/${encodeURIComponent(draft.name)}`, `camera-panel-${draft.name}`, "popup,width=1400,height=820");
    if (w) w.focus();
  });

  // ---- Save and Delete: the configurator's flows, wired once embed.js has loaded and the configurator answers
  function wire() {
    const who = () => { const name = operator.value.trim(); if (name && window.GeecsOperator) window.GeecsOperator.set(name); return name; };
    const base = { call, kind: "camera_panel", query: () => query, etag: () => etag, operator: who, noOperator: () => operator.focus(), status: result };
    const form = { value: () => R.documentOf(draft), invalid: () => [], setErrors: errors };
    // Each press makes its own flow, its answer bound to the panel it was pressed for (`asked`): an answer that
    // arrives after another panel was chosen, or after another press, updates the list only.
    saveBtn.addEventListener("click", () => {
      const asked = { opened, name: draft.name, wasNew: isNew }, mine = () => asked.opened === opened;
      errors([]);
      CFG.saveFlow(Object.assign({}, base, {
        docId: () => `${asked.name}.yaml`, form: () => form, value: () => R.documentOf(draft), dryRun: () => "none", button: saveBtn, create: () => asked.wasNew,
        saved: (b, doc) => {
          // a commit, or nothing to do (the stored document already says this): on main as `doc`; a proposal leaves main as it was
          if (b.outcome !== "proposed") saved.set(asked.name, { name: asked.name, ...doc });
          if (!mine()) { fillList(panelSel.value); return; }
          etag = b.etag || etag;
          if (asked.wasNew && b.outcome !== "proposed") isNew = false;
          fillList(asked.name); draw();
        },
        reload: (current) => {
          if (!mine()) return;
          // a moved base, or a new name another console created first: the panel as it is now, no longer new
          draft = R.draftOf(asked.name, current.document); etag = current.etag;
          if (isNew) { isNew = false; saved.set(asked.name, { name: asked.name, ...current.document }); fillList(asked.name); }
          draw();
        },
      }))(false);
    });
    deleteBtn.addEventListener("click", () => {
      const asked = { opened, name: draft.name };
      const going = CFG.deleteFlow(Object.assign({}, base, {
        docId: () => `${asked.name}.yaml`, host: document.body,
        deleted: (b) => {
          if (b.outcome === "proposed") return;  // the file is still on main
          saved.delete(asked.name);
          if (asked.opened === opened) { fillList(NEW); open(NEW); } else fillList(panelSel.value);
        },
      }))();
      if (going && going.catch) going.catch((e) => note(`The delete's check did not answer: ${e.message || e}`, "error"));
    });
  }

  // embed.js from the configurator, then one question to see that it answers this page (CORS, up): only then may a panel be saved
  function connect() {
    if (!C.api) return;
    const s = el("script", { src: `${C.api}/static/embed.js` });
    const gaveUp = setTimeout(() => { s.onload = s.onerror = null; note("The configurator did not answer in time, so panels cannot be saved from here; reload to try again.", "degraded"); }, EMBED_MS);
    s.onerror = () => { clearTimeout(gaveUp); note("The configurator's script did not load, so panels cannot be saved from here.", "degraded"); };
    s.onload = () => {
      clearTimeout(gaveUp);
      if (!window.GeecsConfigurator) { note("The configurator's script loaded without its save flow, so panels cannot be saved from here.", "degraded"); return; }
      CFG = window.GeecsConfigurator; call = CFG.caller(C.api);
      call("GET", "/api/kinds").then((r) => {
        if (r.status !== 200) throw new Error(`it answered ${r.status}`);
        canSave = true; wire(); open(panelSel.value);
      }).catch((e) => note(`The configurator did not answer this page (${e.message || e}), so panels cannot be saved from here.`, "degraded"));
    };
    document.head.append(s);
  }

  fillList(C.panels.length ? C.panels[0].name : NEW);
  open(panelSel.value);
  connect();
})();
