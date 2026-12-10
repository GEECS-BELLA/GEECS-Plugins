/* Sweep editor. Builds typed inputs; all trajectory expansion stays in Python. */
(function () {
  "use strict";
  function node(tag, attrs, text) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (text != null) n.textContent = text;
    return n;
  }
  /* Decimal fields and list entries take an SI prefix ("3m" = 0.003):
     si-number.js. Whole-number fields stay plain. */
  var parseNumber = window.GeecsNumber.parse;
  function numeric(value, label, integer) {
    var n = integer ? (String(value).trim() === "" ? NaN : Number(value)) : parseNumber(value);
    if (!Number.isFinite(n)) throw new Error(label + ": enter a finite number" + (integer ? "." : ", e.g. 2.5, 1e-3 or 3m."));
    if (integer && (!Number.isInteger(n) || n < 1)) throw new Error(label + ": enter a positive whole number.");
    return n;
  }
  function parseList(text) {
    text = String(text).trim();
    if (!text || /(^,|,$|,\s*,)/.test(text)) throw new Error("Positions: supply numbers separated by commas, tabs, spaces or newlines; no empty entries.");
    return text.split(/[,\s]+/).map(function (token) {
      var n = parseNumber(token);
      if (!Number.isFinite(n)) {
        throw new Error("Invalid position: “" + token.slice(0, 40) + "”. Use numbers (SI prefixes allowed, e.g. 3m), not expressions.");
      }
      return n;
    });
  }
  /* A range axis submits start, stop and a point count; the step is the
     operator's other way to say the count, never sent. points = round(|stop −
     start| / |step|) + 1, so a step that does not divide the span snaps to the
     nearest even division, (stop − start) / (points − 1), shown back. Start =
     stop puts every point at start: the step reads 0 and a typed one means one
     point. One point has no step. Whichever of points and step was typed last
     is kept when start or stop changes; the other follows. Display only: the
     server's preview stays the authority on positions. */
  function num_(x) { return parseNumber(x); }
  function int_(x) { return String(x == null ? "" : x).trim() === "" ? NaN : Number(x); }
  function pointsToStep(start, stop, num) {
    start = num_(start); stop = num_(stop); num = int_(num);
    if (!Number.isFinite(start) || !Number.isFinite(stop) || !Number.isInteger(num) || num < 2) return null;
    return (stop - start) / (num - 1);
  }
  function stepToPoints(start, stop, step) {
    start = num_(start); stop = num_(stop); step = Math.abs(num_(step));
    if (!Number.isFinite(start) || !Number.isFinite(stop) || !Number.isFinite(step) || step === 0) return null;
    var num = Math.round(Math.abs(stop - start) / step) + 1;
    return {num: num, step: num < 2 ? null : pointsToStep(start, stop, num)};
  }
  /* Which field a newly picked variable's reading seeds: a range axis's start,
     or a pattern's center on that axis when the pattern has one. Nothing for
     a relative axis (offsets), a list, a log axis or x2x. */
  function seedKey(a, isPattern, index, patternFields) {
    if (!a || a.relative) return null;
    if (!isPattern) return a.kind === "range" ? "start" : null;
    var key = index ? "y_center" : "x_center";
    return patternFields.some(function (p) { return p[0] === key; }) ? key : null;
  }
  function stepText(step) { return step == null ? "" : String(Number(step.toPrecision(10))); }
  /* readback(name) → Promise of {ok, value, units, age_s, detail} for one
     variable's live reading, or null when it has no single one (a pseudo). */
  function create(root, api, changed, readback) {
    var axes = [{axis: "", kind: "range", relative: false, start: 0, stop: 1, num: 11}],
        tab = "axes", combine = "zip", snake = false, kind = "spiral", order = "authored", seed = "", seedBad = false,
        center = "", centerAuto = false,
        pair = [{axis: "", relative: false}, {axis: "", relative: false}],
        params = {}, result = null, current = null, generation = 0, timer, controller,
        now = {}, nowTimer = null;
    var $ = function (id) { return root.querySelector("#" + id); };
    var patterns = {
      spiral: [["x_center", "X center", 0], ["y_center", "Y center", 0], ["x_range", "X width", 10], ["y_range", "Y width", 10], ["dr", "Radial step", 1], ["nth", "First-ring points", 16, true], ["dr_y", "Y radial step (optional)", ""], ["tilt", "Tilt (radians)", 0]],
      spiral_fermat: [["x_center", "X center", 0], ["y_center", "Y center", 0], ["x_range", "X width", 10], ["y_range", "Y width", 10], ["dr", "Radial step", 1], ["factor", "Angular factor", 1], ["dr_y", "Y radial step (optional)", ""], ["tilt", "Tilt (radians)", 0]],
      spiral_square: [["x_center", "X center", 0], ["y_center", "Y center", 0], ["x_range", "X width", 10], ["y_range", "Y width", 10], ["x_num", "X points", 5, true], ["y_num", "Y points", 5, true]],
      x2x: [["start", "X start offset", -1], ["stop", "X stop offset", 1], ["num", "Points", 11, true]]
    };
    function field(label, key, value, type) {
      var wrap = node("label", {class: "field"}); wrap.appendChild(node("span", {}, label));
      var input = node(type === "textarea" ? "textarea" : "input", {"data-field": key});
      if (type === "integer") { input.type = "number"; input.step = "1"; input.min = "1"; }
      else if (type === "text") input.type = "text";
      else if (type !== "textarea") { input.type = "text"; input.setAttribute("inputmode", "decimal"); input.setAttribute("autocomplete", "off"); }
      input.value = value == null ? "" : value;
      wrap.appendChild(input); return wrap;
    }
    function select(label, key, value, choices) {
      var wrap = node("label", {class: "field"}); wrap.appendChild(node("span", {}, label));
      var sel = node("select", {"data-field": key});
      choices.forEach(function (c) { sel.appendChild(node("option", {value: c[0]}, c[1])); });
      sel.value = value; wrap.appendChild(sel); return wrap;
    }
    function axisRow(a, i, pattern) {
      var row = node("div", {class: "sweep-axis group", "data-axis": i, "data-pattern": String(!!pattern)});
      var head = node("div", {class: "row"}); head.appendChild(node("span", {class: "eyebrow"}, pattern ? (i ? "Y axis" : "X axis") : "Axis " + (i + 1)));
      head.appendChild(node("span", {class: "spacer"}));
      var label = node("label", {class: "note"}), rel = node("input", {type: "checkbox", "data-field": "relative"});
      rel.checked = pattern && kind === "x2x" ? true : !!a.relative; rel.disabled = pattern && kind === "x2x";
      label.appendChild(rel); label.appendChild(document.createTextNode(" Relative · return to start")); head.appendChild(label);
      if (!pattern) { var rm = node("button", {class: "btn sm ghost", type: "button", "data-remove": i, "aria-label": "Remove axis " + (i + 1)}, "Remove"); rm.disabled = axes.length === 1; head.appendChild(rm); }
      row.appendChild(head);
      var fields = node("div", {class: "sweep-axis-fields"}), variable = field("Variable", "axis", a.axis, "text");
      variable.querySelector("input").setAttribute("list", "sweep-variables"); variable.querySelector("input").placeholder = "Choose or type Device:Variable";
      variable.appendChild(node("span", {class: "hint", "data-now": "true"}));
      fields.appendChild(variable);
      if (!pattern) {
        fields.appendChild(select("Spacing", "kind", a.kind, [["range", "Linear range"], ["list", "Position list"], ["log", "Logarithmic"]]));
        if (a.kind === "list") {
          fields.appendChild(field("Positions · comma, tab, space or newline", "positions", Array.isArray(a.positions) ? a.positions.join(", ") : a.positions || "", "textarea"));
        } else {
          fields.appendChild(field(a.kind === "log" ? "Start exponent (10ⁿ)" : "Start", a.kind === "log" ? "start_exp" : "start", a.kind === "log" ? a.start_exp : a.start));
          fields.appendChild(field(a.kind === "log" ? "Stop exponent (10ⁿ)" : "Stop", a.kind === "log" ? "stop_exp" : "stop", a.kind === "log" ? a.stop_exp : a.stop));
          fields.appendChild(field("Points", "num", a.num, "integer"));
          if (a.kind === "range") fields.appendChild(field("Step", "step", stepText(pointsToStep(a.start, a.stop, a.num))));
        }
      }
      row.appendChild(fields);
      if (!pattern && a.kind === "range") row.appendChild(node("span", {class: "hint", "data-step-hint": "true"}));
      if (!pattern && a.kind === "list") { var count = node("span", {class: "hint", "data-list-count": "true"}); row.appendChild(count); listCount(row, a.positions); }
      return row;
    }
    /* The variable's live value, beside its field: read when it is picked and
       every NOW_S while the composer shows; never sent. */
    var NOW_S = 2000;
    function fmtNow(x) {
      var m = Math.abs(x);
      return m !== 0 && (m >= 1e5 || m < 1e-3) ? x.toExponential(3) : String(Number(x.toPrecision(6)));
    }
    function nowText(name) {
      var r = now[name];
      if (!name) return "";
      if (r === undefined) return "Now: reading…";
      if (r === null) return "Now: no single readback";
      if (!r.ok || r.value == null) return "Now: — " + (r.detail || "no reading");
      return "Now: " + fmtNow(r.value) + (r.units ? " " + r.units : "") + (r.age_s != null && r.age_s >= 10 ? " · " + Math.round(r.age_s) + " s old" : "");
    }
    function showNow() {
      root.querySelectorAll("[data-axis]").forEach(function (row) {
        var input = row.querySelector('[data-field="axis"]'), hint = row.querySelector("[data-now]");
        if (input && hint) hint.textContent = nowText(input.value.trim());
      });
    }
    function readNow(name) {
      if (!readback || !name) return Promise.resolve(null);
      var asked = readback(name);
      if (!asked) { now[name] = null; showNow(); return Promise.resolve(null); }
      return asked.then(function (r) { now[name] = r; showNow(); return r; })
        .catch(function (e) { now[name] = {ok: false, detail: e.message}; showNow(); return null; });
    }
    function pollNow() {
      if (root.hidden || document.hidden) return;
      var names = {};
      (tab === "axes" ? axes : pair).forEach(function (a) { var n = String(a.axis || "").trim(); if (n) names[n] = true; });
      Object.keys(names).forEach(readNow);
    }
    /* A newly picked absolute variable starts the scan where it is now
       (seedKey). The seed lands only if the field still holds what it held at
       the pick: a value typed while the read was out is kept. Only that one
       field is rewritten, so focus elsewhere is not lost. */
    function seedStart(row, name) {
      var isPattern = row.dataset.pattern === "true", i = Number(row.dataset.axis);
      var a = (isPattern ? pair : axes)[i], key = seedKey(a, isPattern, i, patterns[kind]);
      if (!key) { readNow(name).then(function () { if (!isPattern && i === 0 && String(a.axis).trim() === name) { seedCenter(); update(); } }); return; }
      var holder = isPattern ? params : a, before = holder[key];
      readNow(name).then(function (r) {
        if (!isPattern && i === 0 && String(a.axis).trim() === name) { seedCenter(); update(); }
        if (!r || !r.ok || r.value == null) return;
        a.seededFor = name;
        // A pattern change while the read was out replaces params: no seed.
        if (isPattern && holder !== params) return;
        if (String(a.axis).trim() !== name || seedKey(a, isPattern, i, patterns[kind]) !== key || holder[key] !== before) return;
        var value = Number(r.value.toPrecision(6));
        holder[key] = value; a.seeded = {key: key, value: value};
        var field = (isPattern ? $("sweep-pattern-fields") : row).querySelector('[data-field="' + key + '"]');
        if (!field || !root.contains(field)) { render(); update(); return; }
        field.value = value;
        if (!isPattern && a.kind === "range") linkStep(row, a, "start");
        update();
      });
    }
    /* Ticking Relative turns a seeded reading into an offset that large: put
       back the default (0) if the seed is still untouched. */
    function unseedOnRelative(a, isPattern) {
      if (!a.relative || !a.seeded) return false;
      var holder = isPattern ? params : a, seeded = a.seeded;
      a.seeded = null;
      if (num_(holder[seeded.key]) !== seeded.value) return false;
      holder[seeded.key] = 0;
      return true;
    }
    function badStep(a) {
      return Number.isFinite(num_(a.start)) && Number.isFinite(num_(a.stop)) ? "Step: enter a non-zero number; points unchanged." : "Enter start and stop first; points unchanged.";
    }
    function linkStep(row, a, key) {
      var num = row.querySelector('[data-field="num"]'), step = row.querySelector('[data-field="step"]'),
          hint = row.querySelector("[data-step-hint]");
      hint.textContent = "";
      if (key === "step" || key === "num") a.keep = key;
      if (key !== "step" && a.keep === "step" && !stepToPoints(a.start, a.stop, a.step)) {
        /* The typed step stays as typed until start and stop read as numbers. */
        hint.textContent = badStep(a); return;
      }
      if (key !== "step" && a.keep !== "step") {
        step.value = stepText(pointsToStep(a.start, a.stop, a.num));
        if (Number(a.num) === 1) hint.textContent = "One point: start only, no step.";
        return;
      }
      var r = stepToPoints(a.start, a.stop, a.step);
      if (!r) { hint.textContent = badStep(a); return; }
      a.num = r.num; num.value = r.num;
      if (r.step == null) hint.textContent = num_(a.start) === num_(a.stop) ? "Start = stop: one point." : "Step exceeds the range: one point, start only.";
      else if (Math.abs(Math.abs(r.step) - Math.abs(num_(a.step))) > 1e-9 * Math.abs(r.step)) hint.textContent = "Snapped to " + stepText(r.step) + " so " + r.num + " points land on start and stop.";
    }
    function listCount(row, positions) {
      var hint = row.querySelector("[data-list-count]"); if (!hint) return;
      try { hint.textContent = parseList(positions || "").length + " positions"; }
      catch (e) { hint.textContent = e.message; }
    }
    var SEED_ERROR = "Seed: a whole number from 0 to 4294967295, or blank to draw one per run.";
    function render() {
      $("sweep-axis-editor").hidden = tab !== "axes"; $("sweep-pattern-editor").hidden = tab === "axes";
      root.querySelectorAll("[data-sweep-tab]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.sweepTab === tab)); });
      $("sweep-combine").value = combine; $("sweep-snake").checked = snake; $("sweep-snake").disabled = combine !== "product" || order !== "authored";
      $("sweep-random").checked = order === "random"; if (!seedBad) $("sweep-seed").value = seed; $("sweep-seed").disabled = order !== "random";
      $("sweep-center-out").checked = order === "center_out"; $("sweep-center-out").disabled = order !== "center_out" && !centerOutAllowed();
      $("sweep-center").value = center; $("sweep-center").disabled = order !== "center_out";
      $("sweep-axes").replaceChildren(); axes.forEach(function (a, i) { $("sweep-axes").appendChild(axisRow(a, i, false)); });
      $("sweep-pattern").value = kind; $("sweep-pattern-fields").replaceChildren();
      pair.forEach(function (a, i) { $("sweep-pattern-fields").appendChild(axisRow(a, i, true)); });
      var group = node("div", {class: "fields", "data-params": "true"});
      patterns[kind].forEach(function (p) { group.appendChild(field(p[1], p[0], params[p[0]] == null ? p[2] : params[p[0]], p[3] ? "integer" : null)); });
      $("sweep-pattern-fields").appendChild(group);
      showNow();
    }
    function axisRef(a, i, relative) {
      if (!a.axis.trim()) throw new Error("Choose a variable for axis " + (i + 1) + ".");
      return {axis: a.axis.trim(), relative: relative == null ? !!a.relative : relative};
    }
    function build() {
      var t;
      if (tab === "axes") {
        t = {kind: "axes", combine: combine, snake: snake, axes: axes.map(function (a, i) {
          var v = axisRef(a, i); v.kind = a.kind;
          if (a.kind === "list") v.positions = parseList(a.positions || "");
          else { var start = a.kind === "log" ? "start_exp" : "start", stop = a.kind === "log" ? "stop_exp" : "stop";
            v[start] = numeric(a[start], "Axis " + (i + 1) + " start"); v[stop] = numeric(a[stop], "Axis " + (i + 1) + " stop"); v.num = numeric(a.num, "Points", true); }
          return v;
        })};
      } else {
        t = {kind: kind, x: axisRef(pair[0], 0, kind === "x2x" ? true : null), y: axisRef(pair[1], 1, kind === "x2x" ? true : null)};
        patterns[kind].forEach(function (p) { var v = params[p[0]] == null ? p[2] : params[p[0]]; if (p[0] === "dr_y" && v === "") return; t[p[0]] = numeric(v, p[1], p[3]); });
      }
      var payload = {trajectory: t};
      if (order === "random") {
        payload.order = "random";
        // A number field reads "" for text it cannot parse ("1e"): refused,
        // never sent as a blank that draws a fresh order.
        if (seedBad) throw new Error(SEED_ERROR);
        if (String(seed).trim() !== "") {
          var n = Number(seed);
          if (!Number.isInteger(n) || n < 0 || n >= 4294967296) throw new Error(SEED_ERROR);
          payload.seed = n;
        }
      }
      if (order === "center_out") {
        if (!centerOutAllowed()) throw new Error("Centre-out is for one axis or axes moving together; untick it for a grid or a pattern.");
        payload.order = "center_out"; payload.center = numeric(center, "Centre");
      }
      return payload;
    }
    /* Centre-out is for one axis or axes moving together, ordered by axis 1. */
    function centerOutAllowed() { return tab === "axes" && (combine === "zip" || axes.length === 1); }
    /* The centre defaults to axis 1's reading (0 for a relative axis, whose
       positions are offsets); a centre typed by the operator is never replaced. */
    function seedCenter() {
      if (order !== "center_out" || (String(center).trim() !== "" && !centerAuto)) return;
      var a = axes[0], name = String(a.axis || "").trim(), r = now[name];
      if (a.relative) center = 0;
      else if (r && r.ok && r.value != null) center = Number(r.value.toPrecision(6));
      else {
        // No reading for this variable: never keep another variable's.
        if (centerAuto) { center = ""; $("sweep-center").value = ""; }
        return;
      }
      centerAuto = true; $("sweep-center").value = center;
    }
    function invalidate() {
      ++generation; clearTimeout(timer); if (controller) controller.abort(); result = null; current = null;
      $("sweep-plots").replaceChildren(); $("sweep-table").replaceChildren();
      $("sweep-table").closest("details").ontoggle = null;
      $("sweep-payload").textContent = "";
    }
    function reset() {
      invalidate(); tab = "axes"; combine = "zip"; snake = false; kind = "spiral"; params = {}; order = "authored"; seed = ""; seedBad = false; center = ""; centerAuto = false;
      axes = [{axis: "", kind: "range", relative: false, start: 0, stop: 1, num: 11}];
      pair = [{axis: "", relative: false}, {axis: "", relative: false}]; render();
      $("sweep-message").textContent = "Choose a variable to compose a trajectory.";
      $("sweep-preview-note").textContent = "No preview available.";
    }
    function update() {
      invalidate(); var request = generation, retries = 0;
      $("sweep-preview-note").textContent = "Preview is out of date.";
      try { current = build(); $("sweep-payload").textContent = JSON.stringify(current, null, 2); }
      catch (e) { $("sweep-message").textContent = e.message; changed(); return; }
      $("sweep-message").textContent = "Calculating trajectory…"; changed();
      var sent = current;
      function requestPreview() {
        if (request !== generation) return;
        controller = new AbortController();
        api(sent, controller.signal).then(function (data) {
          if (request !== generation) return;
          result = data; $("sweep-message").textContent = data.total_steps + " positions · " + data.axes.length + (data.axes.length === 1 ? " axis" : " axes");
          $("sweep-preview-note").textContent = (data.sampled ? "Sampled preview: " + data.indices.length + " of " + data.total_steps + " positions. " : "All positions shown. ") + "Relative axes show offsets; the starting readback is captured when the run begins." + (sent.order === "random" ? (sent.seed == null ? " Random order: this is one example; the run draws its own order and records its seed." : " Random order: seed " + sent.seed + ", the order the run will use.") + " Each position keeps its bin from the authored order." : sent.order === "center_out" ? " Centre-out from " + sent.center + ": the order the run will use. Each position keeps its bin from the authored order." : "");
          window.GEECS_TRAJECTORY.render($("sweep-plots"), $("sweep-table"), data);
          changed();
        }).catch(function (e) {
          if (request !== generation || e.name === "AbortError") return;
          if (e.status === 409 && retries < 2) {
            retries++; $("sweep-message").textContent = "Preview queue busy; retrying (" + retries + "/2)…";
            timer = setTimeout(requestPreview, 500); return;
          }
          $("sweep-message").textContent = e.status === 409 ? "Preview queue busy. Use Refresh preview to try again." : e.message;
          $("sweep-preview-note").textContent = "Preview unavailable. Start still runs the normal preflight validation."; changed();
        });
      }
      timer = setTimeout(requestPreview, 300);
    }
    function edit(e) {
      var input = e.target, key = input.dataset.field;
      if (!key) return;
      var row = input.closest("[data-axis]"), a = row ? (row.dataset.pattern === "true" ? pair : axes)[Number(row.dataset.axis)] : params;
      a[key] = input.type === "checkbox" ? input.checked : input.value;
      if (key === "positions") listCount(row, a.positions);
      if (row && a.kind === "range" && ["start", "stop", "num", "step"].indexOf(key) >= 0) linkStep(row, a, key);
      if (key === "kind") { if (a.num == null) a.num = 11; render(); }
      if (key === "axis") { var hint = row.querySelector("[data-now]"); if (hint) hint.textContent = nowText(String(a.axis).trim()); }
      if (row && a.seeded && key === a.seeded.key) a.seeded = null;
      if (key === "relative" && row && row.dataset.pattern !== "true" && Number(row.dataset.axis) === 0 && centerAuto) { centerAuto = false; center = ""; seedCenter(); }
      if (key === "relative" && unseedOnRelative(a, row && row.dataset.pattern === "true")) { render(); update(); return; }
      update();
    }
    root.addEventListener("input", function (e) { if (e.target.tagName !== "SELECT" && e.target.type !== "checkbox") edit(e); });
    root.addEventListener("change", function (e) {
      if (e.target.tagName === "SELECT" || e.target.type === "checkbox") edit(e);
      else if (e.target.dataset.field === "axis") {
        var picked = e.target.value.trim(), row = e.target.closest("[data-axis]"),
            item = (row.dataset.pattern === "true" ? pair : axes)[Number(row.dataset.axis)];
        if (picked && picked !== item.seededFor) seedStart(row, picked);
      }
      else if (e.target.dataset.field === "step") {
        /* Typing is left alone; leaving the field shows the step that will run. */
        var row = e.target.closest("[data-axis]"), a = axes[Number(row.dataset.axis)], r = stepToPoints(a.start, a.stop, a.step);
        if (r) e.target.value = stepText(r.step == null ? pointsToStep(a.start, a.stop, a.num) : r.step);
      }
    });
    root.addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      if (b.dataset.sweepTab) tab = b.dataset.sweepTab;
      else if (b.hasAttribute("data-remove")) axes.splice(Number(b.dataset.remove), 1);
      else if (b.id === "sweep-refresh") { update(); return; }
      else if (b.id === "sweep-add-axis") axes.push({axis: "", kind: "range", relative: false, start: 0, stop: 1, num: 11});
      else return;
      render(); update();
    });
    $("sweep-combine").addEventListener("change", function () { combine = this.value; if (combine !== "product") snake = false; render(); update(); });
    $("sweep-snake").addEventListener("change", function () { snake = this.checked; update(); });
    $("sweep-random").addEventListener("change", function () { order = this.checked ? "random" : "authored"; if (this.checked) snake = false; render(); update(); });
    $("sweep-center-out").addEventListener("change", function () {
      order = this.checked ? "center_out" : "authored";
      if (this.checked) { snake = false; seedCenter(); var name = String(axes[0].axis || "").trim(); if (name && !now[name]) readNow(name).then(function () { seedCenter(); update(); }); }
      render(); update();
    });
    $("sweep-center").addEventListener("input", function () { center = this.value; centerAuto = false; update(); });
    $("sweep-seed").addEventListener("input", function () { seed = this.value; seedBad = !!(this.validity && this.validity.badInput); update(); });
    $("sweep-pattern").addEventListener("change", function () { kind = this.value; params = {}; render(); update(); });
    render();
    if (readback) {
      nowTimer = setInterval(pollNow, NOW_S);
      document.addEventListener("visibilitychange", pollNow);
    }
    return {
      value: build,
      result: function () { return result; },
      refresh: update,
      reset: reset,
      variables: function (items) { var list = $("sweep-variables"); list.replaceChildren(); items.forEach(function (v) { list.appendChild(node("option", {value: v.name}, v.alias || v.target || "")); }); },
      load: function (payload) {
        reset();
        try {
          if (!payload || !payload.trajectory) throw new Error("Missing Sweep trajectory.");
          var t = JSON.parse(JSON.stringify(payload.trajectory));
          function reference(a) { return a && typeof a.axis === "string"; }
          if (t.kind === "axes") {
            if (!Array.isArray(t.axes) || !t.axes.length || !t.axes.every(function (a) { return reference(a) && ["range", "list", "log"].indexOf(a.kind) >= 0 && (a.kind !== "list" || Array.isArray(a.positions)); })) throw new Error("Invalid Sweep axes or position list.");
            axes = t.axes; axes.forEach(function (a) { if (a.kind === "list") a.positions = a.positions.join(", "); }); combine = t.combine || "zip"; snake = !!t.snake;
          } else {
            if (!Object.prototype.hasOwnProperty.call(patterns, t.kind) || !reference(t.x) || !reference(t.y)) throw new Error("Unsupported or incomplete Sweep pattern.");
            tab = "patterns"; kind = t.kind; pair = [t.x, t.y]; params = t;
          }
          order = payload.order === "random" || payload.order === "center_out" ? payload.order : "authored"; center = payload.center == null ? "" : String(payload.center); seed = payload.seed == null ? "" : String(payload.seed); seedBad = false;
          render(); update();
        } catch (e) { reset(); throw e; }
      }
    };
  }
  window.GEECS_SWEEP = {create: create, seedKey: seedKey, parseList: parseList, pointsToStep: pointsToStep, stepToPoints: stepToPoints, stepText: stepText};
}());
