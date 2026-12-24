/* The embedded editor: one configs-repo document edited in a kit drawer on another surface's page,
 * and the one save flow every page of the configurator saves through.
 *
 * The mount contract. A host page loads, in order, its own /theme/kit.css, /theme/kit.js and
 * /theme/form.js and this script from the configurator (<configurator>/static/embed.js; the host
 * never imports the package), and the configurator lists the host's origin in
 * GEECS_CONFIGURATOR_CORS_ORIGINS. Then:
 *
 *   GeecsConfigurator.open({
 *     api,         // the configurator's URL as the browser reaches it (a site value of the host)
 *     kind,        // a file kind, e.g. "preset", "analysis_recipe"
 *     experiment,  // the experiment folder ("" for a kind outside the experiment tree)
 *     id,          // the document id ("name.yaml", or "HTU/name.yaml" in a nested tree); a bare name is
 *                  //   the kind's one document with that stem, in any folder (two: refused, named)
 *     fields,      // optional: the top-level fields drawn; every other field is kept exactly as stored
 *     edits,       // optional: {field: {name: value}}, filled into the stored document's fields before the form is
 *                  //   drawn, unsaved and listed above it: what a host runs with and offers to keep
 *     running,     // optional, beside edits and of its shape: everything the host runs with. Filled in only where
 *                  //   the stored document says another value (it changed since the host read it)
 *     operator,    // the operator's name, or a function returning it: the host's own identity, required to save
 *     preview,     // optional: function (document) — the host's Preview button. Returning a promise of an
 *                  //   Element (or text) shows it in the drawer under the buttons; a rejection shows its message.
 *                  //   Joined to it a "live" toggle (off until pressed, remembered per browser): each edit redraws
 *     toolbar,     // optional: an Element of the host's, drawn beside the buttons (a shot number, a name field)
 *     onSaved,     // optional: function (answer, id, {unsaved}) — after a save, copy or delete the configurator
 *                  //   accepted; `unsaved` when the form was edited after it was sent (a host must not navigate
 *                  //   away then: those edits are only in the form)
 *     draft,       // optional: a new document's draft (from GeecsConfigurator.create): nothing is read at `id`, and
 *                  //   the first Save is the save route's create there
 *   })  ->  { close(), value() }
 *
 *   GeecsConfigurator.create({ api, kind, experiment, operator, preview, toolbar, onSaved })
 *     A new document of a kind the catalogue says starts blank (/api/kinds `blank`): the drawer asks its name,
 *     the folder (this box's, /api/folders/<kind>) and, for a recipe, its data folder and frame kind (the
 *     schema's input kinds, and what each requires beyond its kind), then opens the configurator's draft
 *     (/api/blank/<kind>/<folder>/<name>.yaml: the portal's, which already binds) with open({..., draft}).
 *     A kind kept per experiment (an optimizer config) has one place, `experiment`'s own folder for it
 *     (/api/folders answers [""]): no folder is asked, and the draft is /api/blank/<kind>/<name>.yaml?experiment=.
 *
 * What a save does is the configurator's, exactly as on its own page (saveFlow below is that page's save
 * too): the kind's dry run first (a refusal stops it there, its errors drawn at their fields), then
 * PUT /api/documents/<kind>/<id> with the etag the document was served with and the operator, who is the
 * git author; the tier decides commit or proposal; a moved base is a 409 that keeps the edit; a document
 * this box does not own, or a read-only service, is drawn read-only. No identity is stored here: the
 * operator is the host's, asked for on every save. On a page that is not on the kit (no `kit` class on
 * <body>), the drawer is drawn inside a `.kit` wrapper of its own, with its own scrim.
 *
 * window.GeecsConfigurator in a page, module.exports under node (tests/test_embed_js.py).
 */
(function (out) {
  "use strict";
  var drawerEl = null, titleEl = null, keptEl = null, bodyEl = null, current = null;  // current: {key, handle, what, status}, the document in the drawer
  //: A new document's name: its file's stem (a copy's and a new document's; the service's blank.NAME).
  var NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]*$/;

  function el(tag, attrs, text) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function fill(host, kids) { host.textContent = ""; kids.forEach(function (k) { if (k) host.appendChild(k); }); }
  // A result panel is the latest action's. `turn(host)` is taken by an action that only reads as it asks, and answers
  // whether the panel is still its own; `say` draws, and takes the turn. So an older read's answer is dropped. A write
  // (save, copy, delete) runs to its outcome, or to what it asks, and always says it: `hold` marks its panel while it
  // is under way, and `o.busy` disables whatever else would draw there.
  // `asks` marks a panel that waits for the operator's answer to a save.
  function turn(host) { host.geecsAsks = false; var mine = host.geecsTurn = (host.geecsTurn || 0) + 1; return function () { return host.geecsTurn === mine; }; }
  function say(host, kids) { turn(host); fill(host, kids); }
  function writing(host) { return !!host.geecsWriting; }
  function hold(o, on) { o.status.geecsWriting = on; if (o.button) o.button.disabled = on; if (o.busy) o.busy(on); }
  function banner(text, state) { var b = el("div", state ? { class: "banner", "data-state": state } : { class: "banner" }, text); b.style && (b.style.overflowWrap = "anywhere"); return b; }
  function button(text, cls, onclick) { var b = el("button", { class: "btn " + (cls || ""), type: "button" }, text); b.addEventListener("click", onclick); return b; }
  function why(b) {
    var d = b && b.detail;
    if (d && d.reason) return d.reason;
    return typeof d === "string" ? d : JSON.stringify(d);
  }
  //: Live preview: how long the form is still before a redraw, and where the toggle is remembered.
  var LIVE_MS = 600, LIVE_KEY = "geecs-configurator-live-preview";
  function liveRemembered() { try { return localStorage.getItem(LIVE_KEY) === "1"; } catch (e) { return false; } }
  function liveRemember(on) { try { localStorage.setItem(LIVE_KEY, on ? "1" : "0"); } catch (e) { /* a private window: this page only */ } }
  function tierMark(t) { return t ? el("span", { class: "tier", "data-tier": t }, t) : el("span", { class: "dim" }, "none"); }

  // One request to the configurator: {status, body}, the body parsed when it is JSON.
  function caller(base) {
    return function (method, path, payload) {
      var init = { method: method, headers: { "Content-Type": "application/json" } };
      if (payload !== undefined) init.body = JSON.stringify(payload);
      return fetch(base + path, init).then(function (r) {
        return r.text().then(function (t) { var b = {}; try { b = t ? JSON.parse(t) : {}; } catch (e) { b = { detail: t }; } return { status: r.status, body: b }; });
      });
    };
  }

  // The form's fields that hold no value (unparsed text, an emptied entry), as a banner, or null: the document keeps
  // their last good value, so it is not what the form shows and is never saved, checked or copied.
  function unread(form) { var bad = form.invalid(); return bad.length ? banner("No value to use in " + bad.join(", ") + ": fix what is marked there first.", "error") : null; }
  // Whether *form*, whose document is now *value*, holds an edit made after *sent* went. A field that holds no value
  // is one: the document keeps its last value, and nothing is sent while a field is marked.
  function editedSince(form, value, sent) { return form.invalid().length > 0 || JSON.stringify(value) !== JSON.stringify(sent); }

  // ---- the one save flow -------------------------------------------------------------------------
  //
  // saveFlow(o) -> save(checked). The configurator's page and the embedded drawer both save
  // through it; each passes its own elements and keeps its own document state:
  //   o.call(method, path, payload)  the configurator's API (caller() above)
  //   o.kind, o.query()              the kind, and "?experiment=…" (the dry run adds &id=)
  //   o.docId()                      the document id the PUT and the dry run name
  //   o.form()                       the mounted GeecsForm (value, invalid, setErrors)
  //   o.value()                      the whole document to save
  //   o.etag()                       the etag it was served with
  //   o.operator()                   the git author (the host's), "" when not given
  //   o.dryRun()                     the kind's dry-run word from /api/kinds ("none": no consumer check)
  //   o.button, o.status             the Save button (disabled while asking) and where the answers go
  // One press of Save saves when the dry run ran and has nothing to confirm (every check passed, no question,
  // no output); one that did not run, skipped a check, asks something or prints a plan is shown first, with
  // a Save of its own.
  //   o.saved(answer, doc)           a 200: the page takes the new etag (and, committed, the new baseline:
  //                                  `doc`, what was sent — never the form's later edits, which stay in it)
  //   o.noOperator()                 optional: the page points at its operator field
  //   o.reload(current)              optional: a 409's "Load the current document" (drops the edit)
  //   o.busy(on)                     optional (copyFlow and deleteFlow too): a write is under way, or no longer: the
  //                                  page disables its other buttons on this panel
  //   o.create()                     optional: true while the document is not yet a file (the PUT creates it)
  function saveFlow(o) {
    function show(kids) { say(o.status, kids); }
    function outcomes(d) {
      if (!d.outcomes || !d.outcomes.length) return null;
      var ul = el("ul", { class: "dim" });
      d.outcomes.forEach(function (x) { ul.appendChild(el("li", {}, (x.check || "") + ": " + (x.result || "") + (x.detail ? " (" + x.detail + ")" : ""))); });
      return ul;
    }
    // A dry run with nothing to confirm: it ran, every check in it passed (a skipped one is a check that did
    // not run), it asks nothing and prints nothing.
    function nothingToConfirm(d) {
      return !!d.ran && !(d.questions || []).length && !d.output && (d.outcomes || []).every(function (x) { return x.result === "passed"; });
    }
    function errorsAt(errors) { if (errors && errors.length) o.form().setErrors(errors); }
    function changeList(changes) {
      var list = el("div", { class: "changes" });
      (changes || []).forEach(function (c) {
        var row = el("div", {}, (c.path.join(".") || "(the whole file)") + " " + c.op + " ");
        if (c.op === "change") { row.appendChild(el("span", { class: "was" }, JSON.stringify(c.before))); row.appendChild(document.createTextNode(" → " + JSON.stringify(c.after) + " ")); }
        row.appendChild(tierMark(c.tier)); list.appendChild(row);
      });
      return list;
    }
    function refused(d) {
      errorsAt(d.errors);
      show([banner("The " + d.by + "'s dry run refused your edit: " + d.refusal + ". Nothing was saved; your edit is still in the form.", "error"), outcomes(d)]);
    }
    // A dry run answers for the draft it was asked about: an answer to an older ask is dropped, and its
    // Save goes on only while the form still holds that draft (an edit since asks again).
    var asks = 0;
    function dryRunFirst() {
      hold(o, true);
      var path = "/api/dry-run/" + o.kind + o.query() + "&id=" + encodeURIComponent(o.docId());
      var mine = ++asks, asked = JSON.stringify(o.value());
      o.call("POST", path, { document: JSON.parse(asked) }).then(function (r) {
        if (mine !== asks) return;  // a later ask is the one shown
        hold(o, false);
        var d = r.body || {};
        if (JSON.stringify(o.value()) !== asked) { dryRunFirst(); return; }  // edited while it ran
        if (r.status !== 200) { show([banner("The dry run did not answer: " + why(d), "error")]); return; }
        if (d.refusal) { refused(d); return; }
        if (d.by === "none") { save(true); return; }  // no consumer check here: nothing to show
        var said = [banner(d.ran ? "The " + d.by + "'s dry run of your edit: " + (d.detail || "no objection") + "." : "The " + d.by + "'s dry run did not run: " + d.detail + ".", d.ran ? null : "stale"), outcomes(d)];
        // a check that ran, asks nothing and prints nothing has nothing to confirm: the one press saves, its line kept above the save's
        if (nothingToConfirm(d)) { save(true, said); return; }
        var kids = said.slice();
        (d.questions || []).forEach(function (q) { kids.push(el("p", { class: "dim" }, "It asks: " + (q.title || q.check) + (q.message ? " (" + q.message + ")" : ""))); });
        if (d.output) { var det = el("details", { class: "disc" }); det.appendChild(el("summary", {}, "Its output")); det.appendChild(el("pre", { class: "well" }, d.output)); kids.push(det); }
        kids.push(button(d.ran ? "Save" : "Save without it", "primary", function () {
          if (JSON.stringify(o.value()) !== asked) { dryRunFirst(); return; }  // this answer is for an earlier draft
          save(true);
        }));
        show(kids);
        o.status.geecsAsks = true;
      }).catch(function (e) { if (mine === asks) { hold(o, false); show([banner(String(e.message || e), "error")]); } });
    }
    function save(checked, said) {
      var who = o.operator(), lead = (said || []).filter(Boolean);
      if (!who) { show([banner("Type your name first (the operator field): it is the git author.", "error")]); if (o.noOperator) o.noOperator(); return; }
      var no = unread(o.form());
      if (no) { show([no]); return; }
      if (!checked && o.dryRun() !== "none") { dryRunFirst(); return; }
      hold(o, true);
      show(lead.concat([el("p", { class: "dim" }, "Saving…")]));
      var doc = o.value();
      o.call("PUT", "/api/documents/" + o.kind + "/" + o.docId().split("/").map(encodeURIComponent).join("/") + o.query(),
        { document: doc, etag: o.etag(), operator: who, create: !!(o.create && o.create()) }).then(function (r) {
        hold(o, false);
        var b = r.body || {}, d = b.detail;
        if (r.status === 200) {
          var later = editedSince(o.form(), o.value(), doc);  // edited while it was on its way
          o.saved(b, doc);
          var head = b.outcome === "committed" ? "Committed " + (b.commit || "").slice(0, 10) + " to main as " + b.author + "."
            : b.outcome === "proposed" ? "Proposed for the maintainer's review on " + b.branch + "." : "Nothing to do: the stored document already says this.";
          var kids = lead.concat([banner(head)]);
          if (b.pull_request) { var p = el("p", {}, "Pull request: "); p.appendChild(el("a", { href: b.pull_request, target: "_blank", rel: "noopener" }, b.pull_request)); kids.push(p); }
          (b.notes || []).forEach(function (n) { kids.push(el("p", { class: "dim" }, n)); });
          kids.push(el("p", { class: "dim" }, "Whether it took effect: the configurator's log."));
          if (later) kids.push(banner("You edited the form while it saved: those edits are still in it, unsaved.", "stale"));
          show(kids);
        } else if (r.status === 409) {
          var kids409 = [banner("Changed since it was opened: " + why(b) + ". Nothing was saved; your edit is still in the form.", "error")];
          if (d && d.diff) kids409.push(el("p", {}, "What your edit would change in the document as it is now:"), changeList(d.diff));
          if (o.reload && d && d.current) kids409.push(button("Load the current document (drops your edit)", "", function () { o.reload(d.current); show([el("p", { class: "dim" }, "Loaded the current document: re-apply your edit.")]); }));
          show(kids409);
        } else if (r.status === 422 && d && d.dry_run && d.dry_run.refusal) {
          refused(d.dry_run);
        } else if (r.status === 422 && d && d.errors) {
          errorsAt(d.errors);
          show([banner(d.errors.length + " error(s); nothing was saved.", "error")]);
        } else {
          show([banner("Not saved (" + r.status + "): " + why(b) + ". Your edit is still in the form.", "error")]);
        }
      }).catch(function (e) { hold(o, false); show([banner(String(e.message || e), "error")]); });
    }
    return save;
  }

  // ---- delete and copy: the save's mechanics, the same callers --------------------------------------
  //
  // deleteFlow(o) -> start(). Asks the delete's dry run (/api/delete-check: the file and every document
  // that names it; a named document is refused, its referrers listed, and no dialog opens), then the kit's
  // <dialog> (rung 3), whose Delete waits for the document's name typed, and says the file stays in git's
  // history; then DELETE with the etag served and the operator, as its tier says (a commit or a proposal).
  // o: call, kind, query(), docId(), etag(), operator(), noOperator?, status, host (the element the dialog
  // is drawn in: a .kit one), deleted(answer).
  function deleteFlow(o) {
    function show(kids) { say(o.status, kids); }
    function refusedBy(names, reason) {
      var ul = el("ul", { class: "mono", style: "margin:0;padding-left:1.2em;overflow-wrap:anywhere" });
      names.forEach(function (n) { ul.appendChild(el("li", {}, n)); });
      show([banner("Not deleted: " + reason, "error"), names.length ? el("p", {}, "Named by:") : null, names.length ? ul : null]);
    }
    function ask(check) {
      var name = o.docId().split("/").pop().replace(/\.ya?ml$/i, "");
      var d = el("dialog", { "aria-labelledby": "geecs-configurator-delete-title" }), body = d.appendChild(el("div", { class: "body" }));
      body.appendChild(el("h4", { id: "geecs-configurator-delete-title" }, "Delete " + name + "?"));
      body.appendChild(el("p", {}, check.path + " is removed from main as " + o.operator() + ", as its tier says. Nothing names it. The file stays in git's history; a commit can bring it back."));
      var label = body.appendChild(el("label", { class: "field" }));
      label.appendChild(el("span", { class: "lbl" }, "Type " + name + " to confirm"));
      var typed = label.appendChild(el("input", { class: "btn", autocomplete: "off", "aria-label": "the document's name" }));
      var row = body.appendChild(el("div", { class: "row end" }));
      var keep = row.appendChild(button("Keep it", "", function () { close(); }));
      var go = row.appendChild(button("Delete " + name, "danger", function () { if (typed.value.trim() === name) { close(); send(); } }));
      keep.setAttribute("autofocus", "");
      go.disabled = true;
      typed.addEventListener("input", function () { go.disabled = typed.value.trim() !== name; });
      function close() { if (d.close) d.close(); if (d.parentNode) d.parentNode.removeChild(d); }
      d.addEventListener("close", function () { if (d.parentNode) d.parentNode.removeChild(d); });  // Esc too: never a second dialog behind this one
      o.host.appendChild(d);
      var kit = typeof window !== "undefined" && window.GeecsKit;
      if (kit && kit.confirm) kit.confirm(d).open(); else if (d.showModal) d.showModal(); else d.setAttribute("open", "");
      return d;
    }
    function send() {
      show([el("p", { class: "dim" }, "Deleting…")]);
      hold(o, true);
      o.call("DELETE", "/api/documents/" + o.kind + "/" + o.docId().split("/").map(encodeURIComponent).join("/") + o.query(), { etag: o.etag(), operator: o.operator() }).then(function (r) {
        hold(o, false);
        var b = r.body || {}, d = b.detail;
        if (r.status === 200) {
          show([banner(b.outcome === "committed" ? "Deleted " + b.path + " from main as " + b.author + " (" + (b.commit || "").slice(0, 10) + "). It stays in git's history." : b.outcome === "proposed" ? "The delete is proposed for the maintainer's review on " + b.branch + "." : "Nothing to do: " + ((b.notes || [])[0] || "the file was already gone"))]);
          if (o.deleted) o.deleted(b);
        } else if (r.status === 422 && d && d.referrers) {
          refusedBy(d.referrers, d.reason);
        } else {
          show([banner("Not deleted (" + r.status + "): " + why(b), "error")]);
        }
      }).catch(function (e) { hold(o, false); show([banner(String(e.message || e), "error")]); });
    }
    return function start() {
      if (!o.operator()) { show([banner("Type your name first (the operator field): it is the git author.", "error")]); if (o.noOperator) o.noOperator(); return null; }
      show([el("p", { class: "dim" }, "Checking what names it…")]);
      hold(o, true);
      return o.call("POST", "/api/delete-check/" + o.kind + "/" + o.docId().split("/").map(encodeURIComponent).join("/") + o.query()).then(function (r) {
        hold(o, false);
        var c = r.body || {};
        if (r.status !== 200) { show([banner("The delete's check did not answer (" + r.status + "): " + why(c), "error")]); return null; }
        if (!c.deletable) { refusedBy(c.referrers || [], c.reason); return null; }
        show([]);
        return ask(c);
      }).catch(function (e) { hold(o, false); show([banner(String(e.message || e), "error")]); return null; });
    };
  }

  // copyFlow(o) -> copy(name). Saves the document as it stands in the form under a new name in the same
  // folder: a new file, never over one (the save route's create: its dry run, its tier, its stem rule). A
  // document whose `name` is its stem gets the new one; a recipe gets the new name as its `output_name` too,
  // so the copy writes its own columns and folders. o: call, kind, query(), docId(), form(), value(), operator(),
  // noOperator?, status, copied(newId, answer).
  function copyFlow(o) {
    function show(kids) { say(o.status, kids); }
    return function copy(name) {
      name = String(name || "").trim().replace(/\.ya?ml$/i, "");
      var who = o.operator();
      if (!who) { show([banner("Type your name first (the operator field): it is the git author.", "error")]); if (o.noOperator) o.noOperator(); return null; }
      if (!NAME.test(name)) { show([banner("A new name is letters, digits, _ . -", "error")]); return null; }
      var no = unread(o.form());
      if (no) { show([no]); return null; }
      var parts = o.docId().split("/"), stem = parts.pop().replace(/\.ya?ml$/i, ""), newId = parts.concat([name + ".yaml"]).join("/");
      var doc = JSON.parse(JSON.stringify(o.value()));
      if (doc.name === stem) doc.name = name;
      if (o.kind === "analysis_recipe" || o.kind === "himg_job" || o.kind === "scalar_job") doc.output_name = name;  // its own columns and folders (a job: its label)
      show([el("p", { class: "dim" }, "Saving a copy as " + newId + "…")]);
      hold(o, true);
      return o.call("PUT", "/api/documents/" + o.kind + "/" + newId.split("/").map(encodeURIComponent).join("/") + o.query(), { document: doc, etag: "", operator: who, create: true }).then(function (r) {
        hold(o, false);
        var b = r.body || {}, d = b.detail;
        if (r.status === 200) {
          show([banner(b.outcome === "committed" ? "Saved a copy as " + newId + " (" + b.author + ")." : "The copy is proposed for the maintainer's review on " + b.branch + ".")]);
          if (o.copied) o.copied(newId, b);
        } else if (r.status === 422 && d && d.dry_run && d.dry_run.refusal) {
          show([banner("Not copied: the " + d.dry_run.by + "'s dry run refused it: " + d.dry_run.refusal, "error")]);
        } else if (r.status === 422 && d && d.errors) {
          show([banner("Not copied: " + d.errors.map(function (e) { return e.msg; }).join("; "), "error")]);
        } else {
          show([banner("Not copied (" + r.status + "): " + why(b), "error")]);
        }
      }).catch(function (e) { hold(o, false); show([banner(String(e.message || e), "error")]); });
    };
  }
  //: Whether a kind's documents can be copied and deleted here: the service's word (/api/kinds `deletable`).
  function named(info) { return !!(info && info.deletable); }

  // ---- the drawer --------------------------------------------------------------------------------

  // The drawer, made once and kept: closing it (Esc, the scrim) never loses the edit in it.
  function drawer() {
    if (drawerEl) return drawerEl;
    var body = document.body, onKit = !(body.classList && !body.classList.contains("kit"));
    var host = body;
    drawerEl = el("aside", { class: "drawer", id: "geecs-configurator-drawer", role: "dialog", "aria-modal": "false", "aria-labelledby": "geecs-configurator-title", "aria-hidden": "true", "data-open": "false" });
    if (!onKit) {  // a host page not on the kit: the kit's rules reach the drawer through a .kit wrapper of its own
      host = body.appendChild(el("div", { class: "kit", id: "geecs-configurator-kit" }));
      host.appendChild(el("div", { class: "scrim", id: "geecs-configurator-scrim", "data-open": "false" }));
      drawerEl.setAttribute("data-scrim", "geecs-configurator-scrim");
    }
    var head = el("header");
    titleEl = head.appendChild(el("span", { class: "eyebrow", id: "geecs-configurator-title" }, "configurator"));
    head.appendChild(el("button", { class: "btn sm ghost", type: "button", "data-drawer-close": "" }, "Close"));
    drawerEl.appendChild(head);
    keptEl = drawerEl.appendChild(el("div", { class: "kept", style: "padding:0 var(--pad)" }));
    bodyEl = drawerEl.appendChild(el("div", { class: "body" }));
    host.appendChild(drawerEl);
    return drawerEl;
  }
  function show(d) {
    var kit = typeof window !== "undefined" && window.GeecsKit;
    if (kit) kit.drawer(d).open(); else { d.setAttribute("data-open", "true"); d.setAttribute("aria-hidden", "false"); }
  }

  // The drawer moves on while a write in it is under way: that write's panel is kept above the next document, so how
  // it ended, or what it asks, is seen there; one that has ended goes at the next move, and
  // one still asking says there that nothing was saved.
  function carry() {
    Array.prototype.slice.call(keptEl.children).forEach(function (g) {
      if (writing(g.panel)) return;
      if (g.panel.geecsAsks) say(g.panel, [banner("Not saved: its dry run was not answered.", "stale")]);
      else keptEl.removeChild(g);
    });
    if (!current || !current.status || !writing(current.status)) return;
    var g = el("div", { class: "group" });
    g.appendChild(el("p", { class: "dim" }, current.what + ":"));
    g.panel = g.appendChild(current.status);
    keptEl.appendChild(g);
  }

  // The fields drawn: the schema's own, limited to `fields`; the stored document keeps the rest.
  function limit(schema, fields) {
    if (!fields || !fields.length) return schema;
    var props = {}, s = JSON.parse(JSON.stringify(schema));
    fields.forEach(function (f) { if (s.properties && f in s.properties) props[f] = s.properties[f]; });
    s.properties = props;
    s.required = (s.required || []).filter(function (f) { return f in props; });
    return s;
  }
  function pick(doc, fields) {
    if (!fields || !fields.length) return doc;
    var o = {};
    fields.forEach(function (f) { if (f in doc) o[f] = doc[f]; });
    return o;
  }
  // The whole document to save: the stored one, each drawn field as edited (a cleared optional one removed).
  function merge(stored, edited, fields) {
    if (!fields || !fields.length) return edited;
    var o = JSON.parse(JSON.stringify(stored));
    fields.forEach(function (f) { if (f in edited) o[f] = edited[f]; else delete o[f]; });
    return o;
  }
  // A document with a host's edits filled in ({field: {name: value}}), and each that differs in words; of
  // `running`, only what the document says otherwise.
  function filled(doc, edits, running) {
    var o = JSON.parse(JSON.stringify(doc)), said = [], all = Object.assign({}, running);
    Object.keys(edits || {}).forEach(function (f) { all[f] = Object.assign({}, all[f], edits[f]); });
    Object.keys(all).forEach(function (f) {
      Object.keys(all[f]).forEach(function (k) {
        var was = (o[f] || {})[k], now = all[f][k];
        if (JSON.stringify(was) === JSON.stringify(now) || (was === undefined && !(k in ((edits || {})[f] || {})))) return;
        o[f] = Object.assign({}, o[f]); o[f][k] = now;
        said.push(f + "." + k + " " + (was === undefined ? "(not set)" : JSON.stringify(was)) + " → " + JSON.stringify(now));
      });
    });
    return { document: o, said: said };
  }
  // A bare name's document among the kind's ids: the one whose file stem it is, in any folder.
  function byStem(ids, name) {
    var hits = ids.filter(function (i) { var leaf = i.split("/").pop(); return leaf === name + ".yaml" || leaf === name + ".yml"; });
    if (hits.length > 1) throw new Error("two documents are named " + name + ": " + hits.join(", ") + " (stems must be unique)");
    return hits[0];
  }

  function open(opts) {
    if (!opts || opts.api == null || !opts.kind || !opts.id) throw new Error("GeecsConfigurator.open needs api, kind and id");
    var base = String(opts.api).replace(/\/$/, ""), query = "?experiment=" + encodeURIComponent(opts.experiment || "");
    var d = drawer(), host = bodyEl, key = JSON.stringify([base, opts.kind, opts.experiment || "", opts.id, opts.fields || null, opts.draft ? "new" : "", opts.edits || null, opts.running || null]);
    // the same document again: the drawer as it was left, the edit in it kept
    if (current && current.key === key) { show(d); return current.handle; }
    carry();
    var call = caller(base);
    // This opening of the drawer. Every answer that arrives later (the load, a copy, a delete) touches the
    // drawer only while it is still the one open: the drawer is shared, and another document may be in it now.
    var self = null;
    function open_() { return current !== null && current === self; }
    var form = null, schema = null, stored = null, etag = "", info = null, docId = opts.id, fields = opts.fields || null;
    var isNew = !!opts.draft, fresh = null;  // not yet a file: the first save creates it (`fresh` says so)
    var status = el("div"), previewBox = el("div", { class: "group" });
    // a host that previews wants room for the picture beside the form
    d.style && (d.style.width = opts.preview ? "min(980px, 96vw)" : "");

    function docPath() { return "/api/documents/" + opts.kind + "/" + docId.split("/").map(encodeURIComponent).join("/") + query; }
    function operator() { var o = typeof opts.operator === "function" ? opts.operator() : opts.operator; return String(o || "").trim(); }
    function value() { return form ? merge(stored, form.value(), fields) : null; }
    // Whether the form holds an edit made after `sent` (a write's document) went: a write's answer never replaces it.
    function edited_since(sent) { return !!form && editedSince(form, value(), sent); }
    // A preview shows the draft it was drawn from, or says it does not: an older request's answer is
    // dropped (the latest Preview wins, whatever order they resolve in), and an edit after it marks it stale.
    var previews = 0, drawn = null;  // drawn: the draft the shown preview is of
    var pictured = false, staleNote = null;  // pictured: a preview's picture is in the box (kept while the next renders)
    function note(text) {
      if (staleNote && previewBox.children && Array.prototype.indexOf.call(previewBox.children, staleNote) >= 0) {
        if (staleNote.textContent === text) return;  // said already: never redrawn at each keystroke
        previewBox.removeChild(staleNote);
      }
      staleNote = banner(text, "stale");
      previewBox.setAttribute("data-stale", "true");
      previewBox.insertBefore(staleNote, previewBox.firstChild);
    }
    var STALE = "This preview is of an earlier edit: ";
    function markStale() {
      if (drawn === null) return;
      note(STALE + (live ? "redrawing…" : "press Preview again."));
    }
    function upToDate() {  // the form is back at the draft shown: the picture is of it
      if (staleNote && Array.prototype.indexOf.call(previewBox.children || [], staleNote) >= 0) previewBox.removeChild(staleNote);
      staleNote = null;
      previewBox.setAttribute("data-stale", "false");
    }
    // Live: each edit redraws the preview once the form has been still for LIVE_MS (the toggle joined to Preview,
    // remembered in this browser); off, an edit only marks the shown preview stale.
    // One live draw at a time: an edit made while one renders waits for it (the host's renders are never
    // stacked), and a closed drawer draws nothing.
    var live = !!opts.preview && liveRemembered(), liveTimer = null, rendering = false, waiting = false;
    function liveSoon() {
      if (liveTimer) clearTimeout(liveTimer);
      liveTimer = setTimeout(function () {
        liveTimer = null;
        if (!live || !open_() || !form) return;
        if (drawn !== null && JSON.stringify(value()) === drawn) return;  // back at the draft shown while it waited
        if (d.getAttribute("data-open") !== "true") { if (pictured && drawn !== null) note(STALE + "press Preview again."); return; }
        if (held()) return;
        if (rendering) { waiting = true; return; }
        preview();
      }, LIVE_MS);
    }
    function settled() {  // the latest preview answered: an edit that waited for it is drawn now
      rendering = false;
      if (waiting) { waiting = false; if (live) liveSoon(); }
    }
    // A field holds no value: the document is not what the form shows, so nothing is drawn and the picture says so.
    function held() {
      if (!form.invalid().length) return false;
      if (pictured) note(STALE + "a field holds no value.");
      return true;
    }
    function edited() {
      if (held()) return;
      var changed = JSON.stringify(value()) !== drawn;  // never a redraw of the draft already shown
      if (drawn !== null && changed) markStale();
      if (drawn !== null && !changed) { upToDate(); if (liveTimer) { clearTimeout(liveTimer); liveTimer = null; } }
      if (live && changed) liveSoon();
    }
    function preview() {
      if (held()) return;
      var draft = value(), of = JSON.stringify(draft);
      var got = opts.preview(draft);
      if (!got || typeof got.then !== "function") return;  // a host that draws by itself: nothing to wait for or drop
      var mine = ++previews;
      rendering = true;
      drawn = null;
      // the picture shown stays while the next renders (the form below it never jumps); the first has none to keep
      if (pictured) note("Redrawing the preview…");
      else { previewBox.setAttribute("data-stale", "false"); fill(previewBox, [el("div", { class: "state", "data-state": "loading" }, "Rendering the preview…")]); }
      got.then(function (node) {
        if (mine !== previews) return;  // a later Preview is the one shown
        drawn = of; pictured = true;
        previewBox.setAttribute("data-stale", "false");
        fill(previewBox, [typeof node === "string" ? el("p", {}, node) : node]);
        edited();  // edited while it rendered
        settled();
      }, function (e) {
        if (mine !== previews) return;
        settled();
        pictured = false;
        previewBox.setAttribute("data-stale", "false");
        fill(previewBox, [banner("No preview: " + (e && e.message || e), "error")]);
      });
    }

    titleEl.textContent = opts.kind + " · " + opts.id + (isNew ? " (new)" : "");
    fill(host, [el("div", { class: "state", "data-state": "loading" }, "Loading " + opts.id + "…")]);
    show(d);
    // a new document: its draft as the stored one, no etag; nothing is read at its id
    var served = isNew ? function () { return Promise.resolve({ status: 200, body: { document: opts.draft, etag: "", read_only: false } }); } : function () { return call("GET", docPath()); };

    // a bare name: the kind's document whose stem it is
    var found = (isNew || /\.ya?ml$/i.test(docId)) ? Promise.resolve(docId) : call("GET", "/api/documents/" + opts.kind + query).then(function (r) {
      var hit = byStem((Array.isArray(r.body) ? r.body : []).map(function (e) { return e.id; }), docId);
      if (!hit) throw new Error("no " + opts.kind + " named " + docId + " in " + (opts.experiment || "the configs repo"));
      return hit;
    });
    found.then(function (id) {
      docId = id;
      return Promise.all([call("GET", "/api/schema/" + opts.kind), served(), call("GET", "/api/kinds")]);
    }).then(function (got) {
      if (!open_()) return;  // another document was opened meanwhile: the drawer is its
      if (got[1].status !== 200) throw new Error(got[1].status + " " + why(got[1].body));
      schema = got[0].body; stored = got[1].body.document; etag = got[1].body.etag;
      info = (got[2].body || []).filter(function (k) { return k.kind === opts.kind; })[0] || { dry_run: "none" };
      titleEl.textContent = opts.kind + " · " + docId + (isNew ? " (new)" : "");
      // the descriptions: the focused field's alone, in a strip at the drawer's foot
      var helpFoot = el("div", { class: "form-help foot", role: "region", "aria-label": "help for the focused field", tabindex: "0" });
      var formHost = el("div", { class: "group" }), readOnly = !!got[1].body.read_only, start = filled(stored, opts.edits, opts.running);
      var filledIn = start.said.length ? banner("Filled in, not saved yet: " + start.said.join("; ") + ".") : opts.edits ? banner("The stored document already says this.") : null;
      form = GeecsForm.mount(formHost, { schema: limit(schema, fields), value: pick(start.document, fields), readOnly: readOnly, onChange: edited, help: helpFoot });
      var tools = el("div", { class: "row end" }), saveBtn = null, writers = [];
      function busy(on) { writers.forEach(function (b) { b.disabled = on; }); }
      if (opts.toolbar) tools.appendChild(opts.toolbar);
      if (!isNew) tools.appendChild(el("a", { class: "btn ghost", href: base + "/" + query + "&kind=" + encodeURIComponent(opts.kind) + "&id=" + encodeURIComponent(docId), target: "_blank", rel: "noopener" }, "Open in the configurator"));
      if (opts.preview) {
        // one control: Preview draws now, "live" (pressed or not) keeps it drawn after each edit
        var seg = el("span", { class: "seg", role: "group", "aria-label": "preview" });
        var drawNow = el("button", { type: "button", title: "draw the unsaved document now" }, "Preview");
        var liveBtn = el("button", { type: "button", "aria-label": "live preview", "aria-pressed": String(live), title: "redraw the preview after each edit (remembered in this browser)" }, "live");
        drawNow.addEventListener("click", function () { var no = unread(form); if (no && !writing(status)) say(status, [no]); preview(); });
        liveBtn.addEventListener("click", function () {
          live = !live; liveRemember(live);
          liveBtn.setAttribute("aria-pressed", String(live));
          if (!live) {
            if (liveTimer) { clearTimeout(liveTimer); liveTimer = null; }
            waiting = false;
            if (previewBox.getAttribute("data-stale") === "true" && drawn !== null) note(STALE + "press Preview again.");
          }
          if (live && (drawn === null || JSON.stringify(value()) !== drawn)) { if (rendering) waiting = true; else preview(); }
        });
        seg.appendChild(drawNow); seg.appendChild(liveBtn);
        tools.appendChild(seg);
        // live left on: the drawer draws as it opens, unless it was closed while the document loaded
        if (live && d.getAttribute("data-open") === "true") preview();
      }
      if (!readOnly) {
        saveBtn = button("Save", "primary", function () { save(false); });
        writers.push(tools.appendChild(saveBtn));
        var save = saveFlow({
          call: call, kind: opts.kind, query: function () { return query; }, docId: function () { return docId; },
          form: function () { return form; }, value: value, etag: function () { return etag; }, operator: operator,
          dryRun: function () { return info.dry_run; }, button: saveBtn, status: status, busy: busy, create: function () { return isNew; },
          saved: function (b, doc) {
            etag = b.etag;
            if (b.outcome === "committed") stored = doc;
            if (filledIn && b.outcome === "committed") {  // saved: said no more, and opened again it is read again
              if (filledIn.parentNode) filledIn.parentNode.removeChild(filledIn);
              if (!edited_since(doc)) self.key = null;
            }
            // ("nothing to do" on a create: main already holds these bytes, so the file is there too)
            var created = isNew && b.outcome !== "proposed", later = edited_since(doc);
            if (created) { isNew = false; stored = doc; }
            if (opts.onSaved) opts.onSaved(b, docId, { unsaved: later });
            if (!created || !open_()) return;
            // created: the drawer opens the file as stored (its copy and delete) unless the form was edited
            // since; then this form becomes the file's, its later edits kept and unsaved
            if (!later) { open(Object.assign({}, opts, { draft: null, note: "Created " + docId + " as " + b.author + "." })); return; }
            titleEl.textContent = opts.kind + " · " + docId;
            if (fresh && fresh.parentNode) fresh.parentNode.removeChild(fresh);
          },
        });
      }
      var more = null;
      if (!readOnly && !isNew && named(info)) {  // new, copy or delete: rung 0, closed until asked
        more = el("details", { class: "disc" });
        more.appendChild(el("summary", {}, info.blank ? "New, copy or delete" : "Copy or delete"));
        var row = more.appendChild(el("div", { class: "row" })), newName = el("input", { class: "btn sm", placeholder: "new name", "aria-label": "the copy's name" });
        var ctx = { call: call, kind: opts.kind, query: function () { return query; }, docId: function () { return docId; }, form: function () { return form; }, value: value, etag: function () { return etag; }, operator: operator, status: status, busy: busy };  // prettier-ignore
        // the host hears of every accepted copy and delete; the drawer follows only while it still shows this
        // document, and never over an edit made after the copy or the delete was asked (it stays, unsaved)
        var copySent = null, deleteSent = null;
        var copy = copyFlow(Object.assign({}, ctx, { copied: function (newId, b) {
          var later = edited_since(copySent);
          if (opts.onSaved) opts.onSaved(b, newId, { unsaved: later });
          if (!open_() || b.outcome !== "committed") return;  // a proposed copy is not on main yet: nothing to open
          if (!later) { open(Object.assign({}, opts, { id: newId, note: "Saved as a copy of " + docId + " by " + b.author + "." })); return; }
          status.appendChild(banner("You edited " + docId + " while the copy saved: those edits are still in this form, unsaved; the copy is " + newId + ".", "stale"));
        } }));
        var remove = deleteFlow(Object.assign({}, ctx, { host: d.parentNode || document.body, deleted: function (b) {
          var later = edited_since(deleteSent);
          if (opts.onSaved) opts.onSaved(b, docId, { unsaved: later });
          if (!open_()) return;
          var gone = b.outcome !== "proposed";  // committed, or "nothing to do": the file is not on main
          if (later && gone) {
            // the file is gone, the edit is not: the form becomes a new document at the same id (Save creates it again)
            isNew = true; etag = ""; titleEl.textContent = opts.kind + " · " + docId + " (new)";
            if (more && more.parentNode) more.parentNode.removeChild(more);
            status.appendChild(banner("You edited the form while it was deleted: those edits are still in it, unsaved; Save creates " + docId + " again with them.", "stale"));
            return;
          }
          if (!gone) return;  // a proposal: the file is still on main, the form as it is
          current = null; form = null;  // the document is gone: opened again, it asks again
          fill(host, [status]);
        } }));
        row.appendChild(newName);
        writers.push(row.appendChild(button("Save as a copy", "", function () { copySent = value(); copy(newName.value); })));
        row.appendChild(el("span", { class: "spacer" }));
        writers.push(row.appendChild(button("Delete…", "danger", function () { deleteSent = value(); remove(); })));
        if (info.blank) more.appendChild(el("div", { class: "row" })).appendChild(button(newLabel(opts.kind), "", function () { create(Object.assign({}, opts, { id: null, draft: null, note: null, fields: null })); }));
      }
      fresh = isNew ? banner("New: nothing is written until Save, which creates " + docId + " (its dry run, its tier, its name unique)." + (opts.source && opts.source !== "portal" ? " Drafted from " + opts.source + "." : ""), opts.source && opts.source !== "portal" ? "stale" : null) : null;
      fill(host, [fresh, readOnly ? banner("Read-only here: " + (got[1].body.path || docId) + " is not saved from this configurator.", "denied") : null,
        fields ? el("p", { class: "dim" }, "Showing " + fields.join(", ") + "; the rest of the document is kept as it is.") : null,
        filledIn, tools, more, status, previewBox, formHost, helpFoot]);
      if (opts.note) fill(status, [banner(opts.note)]);
    }).catch(function (e) {
      if (!open_()) return;  // another document was opened meanwhile
      current = null;  // opened again, it asks again
      fill(host, [el("div", { class: "state", "data-state": "error" }, "The configurator did not serve " + opts.id + ": " + (e.message || e))]);
    });

    var handle = { close: function () { var kit = typeof window !== "undefined" && window.GeecsKit; if (kit) kit.closeDrawer(); }, value: value };
    current = self = { key: key, handle: handle, what: opts.kind + " · " + opts.id, status: status };
    return handle;
  }

  // ---- a new document --------------------------------------------------------------------------
  function newLabel(kind) { return "New " + kind.replace(/^analysis_/, "").replace(/_/g, " ") + "…"; }

  // What a recipe's start form asks beyond its name, read off the kind's schema: each input kind (the
  // discriminator's mapping), for each the enumerated fields it requires beyond `kind` (a trace's
  // loading.data_type), then its own optional enumerated fields, unset unless chosen (a frame stack's
  // `format`, which one trace format requires). [{kind, fields: [{path, label, options, optional, description}]}]
  function startChoices(schema) {
    var input = ((schema || {}).properties || {}).input || {}, map = (input.discriminator || {}).mapping || {}, defs = (schema || {}).$defs || {};
    function def(ref) { return ref ? defs[String(ref).split("/").pop()] || null : null; }
    function enumOf(p) {
      var e = def(p.$ref) || p;
      if (e.enum) return e.enum;
      var alt = (p.anyOf || []).map(function (a) { return def(a.$ref) || a; }).filter(function (a) { return a.enum; })[0];
      return alt ? alt.enum : null;
    }
    return Object.keys(map).map(function (k) {
      var d = def(map[k]) || {}, props = d.properties || {}, required = d.required || [], fields = [];
      required.forEach(function (f) {
        if (f === "kind") return;
        var sub = def((props[f] || {}).$ref);
        (sub && sub.required || []).forEach(function (g) {
          var q = (sub.properties || {})[g] || {}, e = enumOf(q);
          if (e) fields.push({ path: [f, g], label: f + "." + g, options: e, optional: false, description: q.description || "" });
        });
      });
      Object.keys(props).forEach(function (f) {
        if (f === "kind" || required.indexOf(f) >= 0) return;
        var e = enumOf(props[f]);
        if (e) fields.push({ path: [f], label: f, options: [""].concat(e), optional: true, description: props[f].description || "" });
      });
      return { kind: k, fields: fields };
    });
  }
  function nest(path, value, into) { var o = into; path.slice(0, -1).forEach(function (p) { o = o[p] = o[p] || {}; }); o[path[path.length - 1]] = value; return into; }

  function create(opts) {
    if (!opts || opts.api == null || !opts.kind) throw new Error("GeecsConfigurator.create needs api and kind");
    var base = String(opts.api).replace(/\/$/, ""), call = caller(base), d = drawer(), host = bodyEl;
    var self = { key: JSON.stringify(["new", base, opts.kind, opts.experiment || ""]), handle: { close: function () { var kit = typeof window !== "undefined" && window.GeecsKit; if (kit) kit.closeDrawer(); }, value: function () { return null; } } };
    function open_() { return current === self; }
    carry();
    current = self;
    titleEl.textContent = opts.kind + " · new";
    fill(host, [el("div", { class: "state", "data-state": "loading" }, "Asking where a new " + opts.kind + " may go…")]);
    show(d);
    function field(label, input, hint) {
      var f = el("label", { class: "field" });
      f.appendChild(el("span", { class: "lbl" }, label)); f.appendChild(input);
      if (hint) f.appendChild(el("span", { class: "hint" }, hint));
      return f;
    }
    function select(options, aria) {
      var s = el("select", { class: "btn sm", "aria-label": aria });
      options.forEach(function (o, i) { var opt = el("option", i === 0 ? { value: o, selected: "" } : { value: o }, o === "" ? "(not set)" : o); s.appendChild(opt); });
      if (options.length) s.value = options[0];
      return s;
    }
    var exp = opts.experiment ? "experiment=" + encodeURIComponent(opts.experiment) : "";
    Promise.all([call("GET", "/api/folders/" + opts.kind + (exp ? "?" + exp : "")), call("GET", "/api/schema/" + opts.kind)]).then(function (got) {
      if (!open_()) return;
      if (got[0].status !== 200) throw new Error(got[0].status + " " + why(got[0].body));
      if (got[1].status !== 200) throw new Error("the schema did not answer: " + got[1].status + " " + why(got[1].body));
      var folders = Array.isArray(got[0].body) ? got[0].body : [], status = el("div");
      // [""]: a kind kept per experiment, whose one place is the experiment's own folder for it
      var perExperiment = folders.length === 1 && folders[0] === "";
      if (!folders.length) { fill(host, [el("div", { class: "state", "data-state": "denied" }, "Nothing new is saved here: this configurator owns no place for a new " + opts.kind + (opts.experiment ? " in " + opts.experiment : "") + " (or its commit path is off).")]); return; }
      var name = el("input", { class: "btn sm", autocomplete: "off", placeholder: perExperiment ? "Name" : "UC_Name", "aria-label": "the new document's name" });
      var folder = select(folders, "the folder");
      var kids = [el("p", { class: "dim" }, perExperiment
        ? "A new " + opts.kind.replace(/_/g, " ") + " in " + opts.experiment + ": its name is its file's stem. It opens on a placeholder to edit; nothing is written until you save the draft."
        : "A new " + opts.kind.replace(/^analysis_/, "") + ": its name is its file's stem, unique across the tree a run loads it from. Nothing is written until you save the draft."),
        field("name", name, "letters, digits, _ . -")];
      if (!perExperiment) kids.push(field("folder", folder, "this box's folders"));
      var device = null, input = null, extra = el("div", { class: "group" }), extras = [], choices = [];
      if (opts.kind === "analysis_recipe") {
        choices = startChoices(got[1].body);
        device = el("input", { class: "btn sm", autocomplete: "off", placeholder: "the name", "aria-label": "the data folder" });
        input = select(choices.map(function (c) { return c.kind; }), "the frame kind");
        var drawExtra = function () {
          var c = choices.filter(function (x) { return x.kind === input.value; })[0] || { fields: [] };
          extras = c.fields.map(function (f) { return { path: f.path, el: select(f.options, f.label) }; });
          fill(extra, extras.map(function (x, i) { return field(c.fields[i].label, x.el, c.fields[i].description); }));
        };
        input.addEventListener("change", drawExtra);
        drawExtra();
        kids.push(field("device", device, "the data folder its frames are read from (the name when empty); analysis:<folder> reads an earlier analysis's per-shot files"), field("frames", input, "what the input reads: the default measure for those frames is chosen"), extra);
      }
      var go = button("Open the draft", "primary", function () {
        var stem = String(name.value || "").trim().replace(/\.ya?ml$/i, "");
        if (!NAME.test(stem)) { fill(status, [banner("A new name is letters, digits, _ . -", "error")]); return; }
        var id = (perExperiment ? "" : folder.value + "/") + stem + ".yaml", q = exp ? [exp] : [];
        if (input) {
          var fields = {};
          extras.forEach(function (x) { if (x.el.value !== "") nest(x.path, x.el.value, fields); });
          q.push("input=" + encodeURIComponent(input.value), "device=" + encodeURIComponent(String(device.value || "").trim()));
          if (extras.length) q.push("fields=" + encodeURIComponent(JSON.stringify(fields)));
        }
        go.disabled = true;
        fill(status, [el("p", { class: "dim" }, "Drafting " + id + "…")]);
        call("GET", "/api/blank/" + opts.kind + "/" + id.split("/").map(encodeURIComponent).join("/") + (q.length ? "?" + q.join("&") : "")).then(function (r) {
          go.disabled = false;
          if (!open_()) return;  // the drawer moved on while it was drafted
          if (r.status !== 200) { fill(status, [banner("No draft (" + r.status + "): " + why(r.body), "error")]); return; }
          open(Object.assign({}, opts, { id: id, draft: r.body.document, source: r.body.source }));
        }).catch(function (e) { go.disabled = false; if (open_()) fill(status, [banner(String(e.message || e), "error")]); });
      });
      kids.push(el("div", { class: "row end" }).appendChild(go).parentNode, status);
      fill(host, kids);
    }).catch(function (e) {
      if (!open_()) return;
      current = null;
      fill(host, [el("div", { class: "state", "data-state": "error" }, "The configurator did not answer: " + (e.message || e))]);
    });
    return self.handle;
  }

  out.open = open;
  out.create = create;
  out.startChoices = startChoices;
  out.saveFlow = saveFlow;
  out.deleteFlow = deleteFlow;
  out.copyFlow = copyFlow;
  out.unread = unread;
  out.editedSince = editedSince;
  out.named = named;
  out.caller = caller;
  out.turn = turn;
  out.say = say;
  out.writing = writing;
  out.limit = limit;
  out.merge = merge;
  out.byStem = byStem;
  out.filled = filled;
})(typeof module === "object" && module.exports ? module.exports : (window.GeecsConfigurator = {}));
