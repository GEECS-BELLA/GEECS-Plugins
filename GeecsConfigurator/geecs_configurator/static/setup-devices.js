/* The scanner's device list as the setup and trigger profile editors offer it: a step's or a write's device, its
 * variable and value, and the capture's picker. The list is GET /api/device-list (relayed by this service), read once per page.
 *
 * Suggestions only: any text may be typed, and Validate judges it. A `set` is offered what a set may name, a
 * settable whose readback stands for it by the readback's name alone (`current`, never `current_sp` beside it), with
 * the values, units and limits of what it writes; a `check` what can be read, with the words it reads as (a bit is
 * set as 0 or 1, and may read as its state's name). A trigger profile's `write` is offered what the scan worker can
 * write (the list's `trigger`), by that one name, a bit by its state's name. An alias is only ever part of a label.
 *
 * window.GeecsSetupDevices in a page, module.exports under node (tests/test_setup_devices_js.py). `takes` and `refused` are the All devices page's too.
 */
(function (out) {
  "use strict";
  function words(parts) { return parts.filter(Boolean).join(" · "); }
  function named(list, name) { return list.filter(function (x) { return x.name === name; })[0]; }
  // A variable by any of its listed spellings (another case is judged by Validate, not offered help here).
  function variable(d, name) { return d.variables.filter(function (v) { return v.name === name || v.spellings.indexOf(name) >= 0; })[0]; }
  // What a step may name on a device: a set's writables, each once; a check's readables; what a profile's write takes.
  function offered(d, does) {
    if (does === "write") return d.variables.filter(function (v) { return v.writable && v.trigger; });
    if (does === "check") return d.variables.filter(function (v) { return v.readback_pv; });
    var stoodFor = d.variables.map(function (v) { return v.set_as; });
    return d.variables.filter(function (v) { return v.set_as || (v.writable && stoodFor.indexOf(v.name) < 0); });
  }
  // The variable whose value a step gives: what a set by a readback's name writes, else the one named.
  function valued(d, name, does) {
    var v = variable(d, name);
    return (v && does === "set" && !v.writable && v.set_as && named(d.variables, v.set_as)) || v;
  }
  function about(d, v, units) { return words([v.alias, v.label !== v.name && v.label, units && valued(d, v.name, "set").units]); }
  // The words a step gives: a choice's, or those a bit reads as (null: not known).
  function states(v, does) { return v.kind !== "number" || does === "set" || (does === "write" && v.trigger !== "word") ? v.options : v.reads; }
  // What a variable takes in a set, or reads as in a check, in words.
  function takes(v, does) {
    var said = states(v, does);
    if (!said) return does === "write" ? "its state's name, not known now" : "its state's name, or 0 or 1: which it reads as is not known now";
    if (said.length) return "one of: " + said.join(", ");
    if (v.kind === "choice") return "one of its states, by name";
    if (v.kind === "text") return "text";
    var low = v.min !== null, high = v.max !== null, kind = v.integer ? "a whole number" : "a number";
    var span = low && high ? v.min + " to " + v.max : low ? "at least " + v.min : high ? "at most " + v.max : "";
    return words([kind, (does === "check" ? [v.units] : [span, v.units]).filter(Boolean).join(" ")]);
  }

  // The item a field of the form is in, a setup's step or a profile's write (states.SCAN.0), and what it does.
  function itemAt(path, doc) {
    var rows = path.length === 3 && path[0] === "steps" ? doc.steps : path.length === 4 && path[0] === "states" ? (doc.states || {})[path[1]] : null;
    var item = (rows || [])[path[path.length - 2]];
    return { item: item, does: item && (path[0] === "states" ? "write" : item.do) };
  }
  // The form's `suggest` (form.js): the device, variable and value fields of a set or check step, or of a profile's write.
  function suggest(list, path, doc) {
    var at = itemAt(path, doc || {}), step = at.item, does = at.does, field = path[path.length - 1];
    if (!list || ["set", "check", "write"].indexOf(does) < 0) return null;
    if (field === "device") {
      return { options: list.devices.filter(function (d) { return offered(d, does).length; }).map(function (d) { return { value: d.name, label: words([d.description, d.family, d.connected === false && "disconnected"]) }; }) };
    }
    var d = named(list.devices, step.device), v = d && variable(d, step.variable);
    if (field === "variable" && d) {
      return { options: offered(d, does).map(function (x) { return { value: x.name, label: about(d, x, true) }; }), hint: v && about(d, v, false) };
    }
    if (field !== (does === "check" ? "expected" : "value") || !v || (does === "write" && !v.trigger)) return null;
    v = valued(d, step.variable, does);
    return { options: (states(v, does) || []).map(function (o) { return { value: o }; }), hint: takes(v, does) };
  }

  // The capture's picker: every Device:Variable a set may name that can be read now.
  function capturable(list) {
    return [].concat.apply([], list.devices.map(function (d) {
      return offered(d, "set").filter(function (v) { return v.readback_pv; }).map(function (v) { return { value: d.name + ":" + v.name, label: about(d, v, true) }; });
    }));
  }

  // Why an answer is no list: the scanner's message, or this service's.
  function refused(r) { var b = r.body || {}; return (b.error && b.error.message) || (typeof b.detail === "string" && b.detail) || "it answered " + r.status; }

  // The list, asked once per page (again only after it failed): {list, note}, the list null and the note saying why.
  // `call(method, path)` answers {status, body}. A trigger profile needs a list that says what one may write.
  var asked = null;
  function read(call, query, kind) {
    function failed(why) { asked = null; return { list: null, note: "The device list did not load (" + why + "): names are typed by hand." }; }
    asked = asked || call("GET", "/api/device-list" + query).then(function (r) {
      if (r.status !== 200) return failed(refused(r));
      var older = kind === "trigger_profile" && r.body.devices.some(function (d) { return d.variables.some(function (v) { return !("trigger" in v); }); });
      if (older) return { list: null, note: "The scanner is an older version, whose device list does not say what a trigger profile may write: names are typed by hand." };
      return { list: r.body, note: r.body.complete ? "" : "The device list is incomplete: " + r.body.detail };
    }).catch(function (e) { return failed(String(e.message || e)); });
    return asked;
  }

  out.takes = takes;
  out.refused = refused;
  out.suggest = suggest;
  out.capturable = capturable;
  out.read = read;
})(typeof module === "object" && module.exports ? module.exports : (window.GeecsSetupDevices = {}));
