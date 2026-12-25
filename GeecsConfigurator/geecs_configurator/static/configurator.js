/* The configurator's home: the open document drawn by the theme's form.js, with its tier,
 * its readers, validate / diff / YAML on the unsaved edit, and Save when the commit path is on:
 * the edit goes with the etag it was made on and the operator's name; a 409 shows the document
 * as it now is and what the edit would change in it, and the edit is kept in the page on every
 * refusal. */
(function () {
  "use strict";
  var body = document.body, root = body.dataset.root || "", kind = body.dataset.kind, id = body.dataset.id;
  var query = "?experiment=" + encodeURIComponent(body.dataset.experiment || "");
  var operator = document.getElementById("operator");
  // The operator, typed once and remembered in this browser under the name every surface shares
  // (theme-boot.js's GeecsOperator); a host passes its own (data-operator).
  if (operator) {
    operator.value = body.dataset.operator || window.GeecsOperator.get();
    operator.addEventListener("change", function () { window.GeecsOperator.set(operator.value); });
  }
  //: What the setups surface (setups.js) asks of this page: the operator, and whether the form holds an unsaved edit or a write is under way (Apply's link warns on one, and the page is not left).
  window.GeecsConfiguratorPage = { operator: function () { return operator ? operator.value.trim() : ""; }, dirty: function () { return false; } };
  // The rail and the open file's strip scroll inside themselves: the chosen kind and file are in view when the page opens.
  var here = document.querySelector(".rail [aria-current]");
  if (here) { var rail = here.closest(".rail"); rail.scrollTop = here.offsetTop + here.offsetHeight + 40 - rail.clientHeight; }
  var open = document.querySelector(".docs.beside [aria-current]");
  if (open) { var strip = open.closest(".docs"); strip.scrollTop = open.offsetTop - open.offsetHeight; }
  // Find over a kind's files: it hides rows, nothing else.
  var findDoc = document.getElementById("find-doc");
  if (findDoc) {
    var sift = function () {
      var q = findDoc.value.trim().toLowerCase(), rows = Array.from(document.querySelectorAll(".docs a")), shown = 0;
      rows.forEach(function (a) { a.hidden = a.textContent.toLowerCase().indexOf(q) < 0; if (!a.hidden) shown++; });
      document.getElementById("find-doc-count").textContent = q ? shown + " of " + rows.length + " shown" : "";
    };
    findDoc.addEventListener("input", sift); sift();  // a reload may put the words back
  }
  // ---- New (a kind that starts blank): the embed's start form in its drawer; a created document opens here.
  var newDoc = document.getElementById("new-doc");
  if (newDoc) newDoc.addEventListener("click", function () {
    GeecsConfigurator.create({ api: root, kind: kind, experiment: body.dataset.experiment || "", operator: function () { return window.GeecsConfiguratorPage.operator(); },
      // the created document opens here, unless the open one holds an unsaved edit (the drawer shows the new one)
      onSaved: function (b, docId, how) { if (b.outcome === "committed" && docId && !(how && how.unsaved) && !window.GeecsConfiguratorPage.dirty()) location.href = root + "/" + query + "&kind=" + encodeURIComponent(kind) + "&id=" + encodeURIComponent(docId); } });
  });
  if (!kind || !id) return;
  //: What saving a change of each tier will do (the commit path arrives in a later slice).
  var ACTION = {
    operator: "commits to the configs repo's main",
    maintainer: "opens a pull request for the maintainer's review",
    parameter: "commits to the IOC instances' repo (a later arc)",
    sudo: "hands the maintainer a command to run",
    code: "nothing here: it changes by a pull request to GEECS-Plugins",
  };
  var $ = function (sel) { return document.querySelector(sel); };
  var form, schema, stored, info, etag, readOnly, devices = null;
  window.GeecsConfiguratorPage.dirty = function () { return !!form && (GeecsConfigurator.writing($("#result")) || form.invalid().length > 0 || GeecsForm.diff(stored, form.value(), schema).changes.length > 0); };

  function el(tag, attrs, text) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function fill(host, kids) { host.textContent = ""; kids.forEach(function (k) { if (k) host.appendChild(k); }); }
  function tierMark(t) { return t ? el("span", { class: "tier", "data-tier": t }, t) : el("span", { class: "dim" }, "none"); }
  function line(label, value) { var p = el("p"); p.appendChild(el("span", { class: "dim" }, label + " ")); p.appendChild(value); return p; }
  function api(path, payload) {
    var init = payload === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) };
    return fetch(root + path, init).then(function (r) {
      if (!r.ok) return r.text().then(function (t) { throw new Error(r.status + " " + t); });
      return (r.headers.get("content-type") || "").indexOf("json") >= 0 ? r.json() : r.text();
    });
  }
  function editedSince(sent) { return GeecsConfigurator.editedSince(form, form.value(), sent); }
  // The result panel, whose answers are the latest action's (embed.js): `ask`'s is dropped once another has the panel.
  function show(kids) { GeecsConfigurator.say($("#result"), kids); }
  function answer(ask, draw) {
    var current = GeecsConfigurator.turn($("#result"));
    return ask.then(function (r) { if (current()) draw(r); }, function (err) { if (current()) fail(err); }).catch(fail);
  }
  function fail(err) { show([el("div", { class: "banner", "data-state": "error" }, String(err.message || err))]); }

  // The tier panel: the document's tier, its stricter fields, and what saving the edit as it stands would do.
  function drawTier() {
    var stricter = [];
    (function walk(n) { if (n.tier && n.path.length) stricter.push(n); (n.children || []).concat(n.items || []).forEach(walk); })(GeecsForm.tree(schema, form.value()));
    var d = GeecsForm.diff(stored, form.value(), schema), kids = [line("Document", tierMark(schema.tier))];
    if (stricter.length) {
      var ul = el("ul", { class: "dim" });
      stricter.forEach(function (n) { var li = el("li", {}, n.path.join(".") + " "); li.appendChild(tierMark(n.tier)); ul.appendChild(li); });
      kids.push(el("p", { class: "dim" }, "Stricter fields:"), ul);
    }
    kids.push(line(d.changes.length + " field" + (d.changes.length === 1 ? "" : "s") + " edited; strictest", tierMark(d.tier)));
    if (d.tier) kids.push(el("p", {}, "Saving would: " + ACTION[d.tier] + "."));
    fill($("#tier"), kids);
  }
  // The YAML of the document as edited, beside the form: asked a moment after the last edit, and only the
  // latest ask is shown (an older answer arriving late is dropped).
  var yamlAsks = 0, yamlTimer = null;
  function yamlSoon() {
    var box = $("#live-yaml");
    if (!box || !form) return;
    clearTimeout(yamlTimer);
    var no = GeecsConfigurator.unread(form);
    if (no) { yamlAsks++; box.textContent = no.textContent; return; }  // a late answer is not this form's
    yamlTimer = setTimeout(function () {
      var mine = ++yamlAsks;
      api("/api/yaml", { document: form.value() }).then(function (text) { if (mine === yamlAsks) box.textContent = text; })
        .catch(function (err) { if (mine === yamlAsks) box.textContent = String(err.message || err); });
    }, 250);
  }
  function edited() { drawTier(); yamlSoon(); }
  // The kinds helped and judged by the scanner's device list: what a Validate says of each.
  var BY_DEVICES = {
    setup: {
      bad: "the Control Room would refuse or fail it", after: "A save is not refused over them.",
      good: function (n) { return "Schema-valid, and the Control Room accepts its own " + n + " set and check step(s), by the scanner's device list."; },
      none: "Schema-valid. It has no set or check step of its own to judge.",
      at: function (loc) { return "#" + (loc[1] + 1) + " " + loc[2]; },  // a step as the form numbers it
    },
    trigger_profile: {
      bad: "not every write fits the scanner's device list", after: "Save asks the scanner's own check, which refuses only what the worker cannot load.",
      good: function (n) { return "Schema-valid, and its " + n + " write(s) are ones the scan worker can make, by the scanner's device list. Save asks the scanner's own check too."; },
      none: "Schema-valid. It has no write to judge.",
      at: function (loc) { return loc[1] + " #" + (loc[2] + 1) + " " + loc[3]; },
    },
    scan_variables: {
      bad: "not every name points at something that can be scanned", after: "A save is not refused over them.",
      good: function (n) { return "Schema-valid, and each of the " + n + " scan variable(s) points at a setting that can be scanned, by the scanner's device list."; },
      none: "Schema-valid. It names no scan variable to judge.",
      at: function (loc) { return loc[1] + ", " + loc[2]; },
    },
  }, judged = BY_DEVICES[kind];
  // Draw the form on `value`. A setup's steps, a trigger profile's writes and a scan variable's target are helped by the scanner's device list (setup-devices.js), once it is here.
  function mount(value, ro, onChange) {
    form = GeecsForm.mount($("#form"), { help: $("#help"), schema: schema, value: value, readOnly: ro, onChange: onChange,
      suggest: judged ? function (path, doc) { return GeecsSetupDevices.suggest(devices, path, doc); } : undefined });
  }
  if (judged) GeecsSetupDevices.read(GeecsConfigurator.caller(root), query, kind).then(function (got) {
    devices = got.list;
    $("#devices-note").textContent = got.note; $("#devices-note").hidden = !got.note;
    if (form) form.refresh();
  });
  // Whether every field holds a value; the ones that do not are named in the result panel.
  function readable() { var no = GeecsConfigurator.unread(form); if (no) show([no]); return !no; }
  function drawChanges(d) {
    var list = el("div", { class: "changes" });
    d.changes.forEach(function (c) {
      var row = el("div", {}, c.path.join(".") + " ");
      if (c.op !== "add") row.appendChild(el("span", { class: "was" }, JSON.stringify(c.before)));
      row.appendChild(document.createTextNode(c.op === "remove" ? " (removed) " : " → " + JSON.stringify(c.after) + " "));
      row.appendChild(tierMark(c.tier));
      list.appendChild(row);
    });
    show([el("p", {}, d.changes.length ? "Changes against the stored document (the service's diff):" : "No changes against the stored document."), list,
      d.tier ? line("Strictest tier", tierMark(d.tier)) : null]);
  }

  var docPath = "/api/documents/" + kind + "/" + id.split("/").map(encodeURIComponent).join("/") + query;
  // The document with its etag, and the service's word when it is serving an older main (X-Configs-Stale).
  function load() {
    return fetch(root + docPath).then(function (r) {
      if (!r.ok) return r.text().then(function (t) { throw new Error(r.status + " " + t); });
      var stale = r.headers.get("X-Configs-Stale"), box = $("#stale");
      box.hidden = !stale;
      if (stale) fill(box, [el("div", { class: "banner", "data-state": "stale" }, "Showing the last accepted main: " + stale + ". A save checks the base again.")]);
      return r.json();
    });
  }
  Promise.all([api("/api/schema/" + kind), load(), api("/api/kinds")])
    .then(function (got) {
      schema = got[0]; stored = got[1].document; etag = got[1].etag; readOnly = got[1].read_only;
      // a read-only kind, or a document another facility's box owns: no save row
      var saveRow = $(".save-row"); if (saveRow && readOnly) saveRow.hidden = true;
      $("#doc-path").textContent = got[1].path;
      mount(stored, got[1].read_only, edited); yamlSoon();
      if (got[1].errors.length) form.setErrors(got[1].errors);
      info = got[2].filter(function (k) { return k.kind === kind; })[0];
      var copyDelete = $("#copy-delete"); if (copyDelete) copyDelete.hidden = !!readOnly || !GeecsConfigurator.named(info);  // a folder of named files only
      fill($("#consumers"), info.consumers.map(function (c) { return line(c.name + ":", el("span", {}, "reads " + c.reads + "; apply: " + c.apply)); })
        .concat([line("Dry run:", el("span", {}, info.dry_run))]));
      drawTier();
    }).catch(function (err) { fill($("#form"), [el("div", { class: "state", "data-state": "error" }, String(err.message || err))]); });

  function listed(found, at) {
    var list = el("ul");
    found.forEach(function (e) { list.appendChild(el("li", {}, (at || String)(Array.isArray(e.loc) ? e.loc.join(".") : e.loc, e) + ": " + e.msg)); });
    return list;
  }
  function atItem(_, e) { return judged.at(e.loc); }
  // A valid document of these kinds against the devices (the answer's `devices`): its problems, drawn at their fields too, then its warnings.
  function deviceLines(d) {
    if (!d.checked) return [el("div", { class: "banner", "data-state": "stale" }, "Schema-valid. The devices were not checked: " + d.detail + ".")];
    var bad = d.problems.length, warn = d.warnings.length, other = d.applied.length;
    return [
      bad ? el("div", { class: "banner", "data-state": "error" }, "Schema-valid, but " + judged.bad + ": " + bad + " problem(s) with the devices. " + judged.after) : null, bad ? listed(d.problems, atItem) : null,
      warn ? el("div", { class: "banner", "data-state": "stale" }, warn + " warning(s):") : null, warn ? listed(d.warnings, atItem) : null,
      bad || warn ? null : el("div", { class: "banner" }, d.judged ? judged.good(d.judged) : judged.none),
      other ? el("div", { class: "banner", "data-state": "stale" }, "Not checked here: the " + other + " setup(s) it applies (" + d.applied.join(", ") + "). Validate each on its own page.") : null,
      d.detail ? el("p", { class: "dim" }, "The device list is incomplete: " + d.detail) : null,
    ];
  }
  $("#validate").addEventListener("click", function () {
    if (!readable()) return;
    var button = $("#validate"), sent = form.value();
    button.disabled = true;
    if (judged) show([el("p", { class: "dim" }, "Checking against the devices…")]);
    answer(api("/api/validate/" + kind + query, { document: sent, id: id }), function (r) {
      if (editedSince(sent)) { show([el("div", { class: "banner", "data-state": "stale" }, "The form was edited while it was checked: Validate again.")]); return; }
      var placed = form.setErrors(r.devices ? r.devices.problems : r.errors);
      if (r.devices) { show(deviceLines(r.devices)); return; }
      show([el("div", r.ok ? { class: "banner" } : { class: "banner", "data-state": "error" }, r.ok ? (info.dry_run === "none" ? "Schema-valid (this kind has no consumer check)." : "Schema-valid (the consumer's check: " + info.dry_run + ", not run yet).") : r.errors.length + " error(s); " + Object.keys(placed).length + " drawn at their fields."), r.ok ? null : listed(r.errors),
        judged ? el("p", { class: "dim" }, "The devices are checked once these are fixed.") : null]);
    }).then(function () { button.disabled = GeecsConfigurator.writing($("#result")); });
  });
  $("#diff").addEventListener("click", function () {
    if (!readable()) return;
    answer(api("/api/diff/" + kind + "/" + id.split("/").map(encodeURIComponent).join("/") + query, { document: form.value() }), drawChanges);
  });
  $("#yaml").addEventListener("click", function () {
    if (!readable()) return;
    answer(api("/api/yaml", { document: form.value() }), function (text) { show([el("pre", { class: "well" }, text)]); });
  });
  $("#reset").addEventListener("click", function () { form.reset(); drawTier(); yamlSoon(); show([el("p", { class: "dim" }, "Edits discarded.")]); });

  // ---- Save (the commit path on): the embed's one save flow (embed.js), into this page's result panel.
  var saveBtn = $("#save");
  if (!saveBtn) return;
  function remount(doc) {
    stored = doc.document; etag = doc.etag;
    mount(stored, doc.read_only, edited); yamlSoon();
    drawTier();
  }
  function who() {
    var name = operator.value.trim();
    if (name) window.GeecsOperator.set(name);
    return name;
  }
  var ctx = {
    call: GeecsConfigurator.caller(root), kind: kind, query: function () { return query; }, docId: function () { return id; },
    form: function () { return form; }, value: function () { return form.value(); }, etag: function () { return etag; }, operator: who,
    noOperator: function () { operator.focus(); }, status: $("#result"),
    // Discard too: a save under way answers for the edit it was pressed on, never beside "Edits discarded"
    busy: function (on) { ["#validate", "#diff", "#yaml", "#reset", "#save", "#copy", "#delete"].forEach(function (b) { $(b).disabled = on; }); },
  };
  var save = GeecsConfigurator.saveFlow(Object.assign({}, ctx, {
    dryRun: function () { return info.dry_run; }, button: saveBtn,
    // a proposal leaves main, and so the baseline, as it was
    saved: function (b, doc) { etag = b.etag; if (b.outcome === "committed") stored = doc; drawTier(); },
    reload: remount,
  }));
  saveBtn.addEventListener("click", function () { save(false); });
  // ---- Copy and delete: the embed's flows too, so the drawer and this page ask and send the same.
  var page = function (docId) { return root + "/" + query + "&kind=" + encodeURIComponent(kind) + (docId ? "&id=" + encodeURIComponent(docId) : ""); };
  // A copy or delete never takes an edit made after it was asked: the page stays on it, and says it is unsaved.
  var copySent = null, deleteSent = null;
  var copy = GeecsConfigurator.copyFlow(Object.assign({}, ctx, { copied: function (newId) {
    // checked again when it goes: an edit typed while the note shows is kept too
    if (!editedSince(copySent)) { setTimeout(function () { if (!editedSince(copySent) && !GeecsConfigurator.writing($("#result"))) location.href = page(newId); }, 1200); return; }
    var p = el("p", {}, "You edited this document while the copy saved: those edits are still in the form, unsaved. The copy: ");
    p.appendChild(el("a", { href: page(newId) }, newId)); $("#result").appendChild(p);
  } }));
  var remove = GeecsConfigurator.deleteFlow(Object.assign({}, ctx, { host: document.body, deleted: function (b) {
    if (b.outcome === "proposed") return;  // the file is still on main
    saveBtn.disabled = true; $("#copy-delete").hidden = true;
    // the file is gone; a form edited since stays as it is (YAML exports it): drawn again, it would lose an emptied field
    if (!editedSince(deleteSent)) mount(stored, true);
    else $("#result").appendChild(el("div", { class: "banner", "data-state": "stale" }, "You edited the form while it was deleted: those edits are still shown, unsaved (YAML exports them)."));
  } }));
  $("#copy").addEventListener("click", function () { copySent = form.value(); copy($("#copy-name").value); });
  $("#delete").addEventListener("click", function () { deleteSent = form.value(); remove(); });
})();
