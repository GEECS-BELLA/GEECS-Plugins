/* The All devices page: every device of the experiment, on EPICS or LabVIEW, from the scanner's device list
 * (GET /api/device-list, relayed by this service). It reads once as it opens and again on Read again; it writes
 * nothing. A device's variables are drawn when its row is first opened.
 *
 * window.GeecsAllDevices in a page, module.exports under node (tests/test_all_devices.py).
 */
(function (out) {
  "use strict";
  // Who serves a device, in the page's words.
  var SERVED = { native: "EPICS", gateway: "LabVIEW" };
  function text(d) { return [d.name, d.family, d.description, SERVED[d.source]].join(" ").toLowerCase(); }
  // The devices holding every word of `find`, served by `only` ("" for both).
  function sift(devices, find, only) {
    var words = find.toLowerCase().split(/\s+/).filter(Boolean);
    return devices.filter(function (d) { var t = text(d); return (!only || d.source === only) && words.every(function (w) { return t.indexOf(w) >= 0; }); });
  }
  function state(d) { return d.connected === true ? ["ok", "connected"] : d.connected === false ? ["degraded", "disconnected"] : ["unknown", "not known"]; }
  // The words are the setup editor's own (setup-devices.js), so a value read here is one a step there accepts.
  var words = typeof module === "object" && module.exports ? require("./setup-devices.js") : window.GeecsSetupDevices;
  function reads(v) { return v.readback_pv ? words.takes(v, "check") : "not read"; }
  function sets(v) { return v.writable ? words.takes(v, "set") : v.set_as ? "through " + v.set_as : "not set"; }
  // Whether a scan can use it, and by what name when that is not this one (a supply's setpoint is scanned by its readback's name).
  function scans(d, v) {
    if (v.scan_as === undefined) return "not known";  // an older scanner's list
    if (d.trigger_by_gateway) return "by its LabVIEW name";  // not in the registry yet
    if (v.scan_as && v.scan_as !== v.name) return "as " + v.scan_as;
    return d.variables.some(function (x) { return x.scan_as === v.name; }) ? "yes" : "no";
  }

  // What a partial list gets wrong (the scanner's DeviceListOut.complete).
  var INCOMPLETE = "The list is incomplete: a device may be missing, and where one runs or what can be set may be wrong.";

  out.start = function (host, call, query, only) {
    var $ = function (id) { return document.getElementById(id); }, find = $("dev-find"), count = $("dev-count"), note = $("dev-note"), again = $("dev-again");
    var picks = Array.from(document.querySelectorAll("[data-only]")), devices = null, partial = false, opened = {};
    function el(tag, attrs, said, kids) {
      var n = document.createElement(tag);
      Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
      if (said) n.textContent = said;
      (kids || []).forEach(function (k) { n.appendChild(k); });
      return n;
    }
    function table(cls, heads, rows) {
      return el("div", { class: "tscroll" }, "", [el("table", { class: cls }, "", [el("thead", {}, "", [el("tr", {}, "", heads.map(function (h) { return el("th", {}, h); }))]), el("tbody", {}, "", rows)])]);
    }
    function variables(d) {
      if (!d.variables.length) return el("p", { class: "dim" }, "No variables listed.");
      return table("vars", ["Variable", "Label", "Reads as", "Set to", "Scan"], d.variables.map(function (v) {
        return el("tr", {}, "", [el("td", { class: "mono" }, v.name), el("td", {}, [v.label !== v.name && v.label, v.alias].filter(Boolean).join(" · ")), el("td", {}, reads(v)), el("td", {}, sets(v)), el("td", {}, scans(d, v))]);
      }));
    }
    function row(d) {
      var s = state(d), open = el("button", { type: "button", class: "btn sm ghost", "aria-expanded": "false", title: "show or hide its variables" }, "▸ " + d.variables.length);
      open.setAttribute("aria-label", d.name + ", " + d.variables.length + " variables");
      var tr = el("tr", {}, "", [el("td", { class: "mono name" }, d.name), el("td", {}, SERVED[d.source]), el("td", {}, d.family), el("td", {}, d.description), el("td", { class: "st" }, "", [el("span", { class: "chip", "data-state": s[0] }, s[1])]), el("td", { class: "st" }, "", [open])]);
      var under = el("tr", { hidden: "" }, "", [el("td", { colspan: "6" })]), drawn = false;
      function show(on) {
        opened[d.name] = on; open.textContent = (on ? "▾ " : "▸ ") + d.variables.length; open.setAttribute("aria-expanded", String(on));
        if (on && !drawn) { drawn = true; under.children[0].appendChild(variables(d)); }
        if (on) under.removeAttribute("hidden"); else under.setAttribute("hidden", "");
      }
      open.addEventListener("click", function () { show(!opened[d.name]); });
      if (opened[d.name]) show(true);
      return [tr, under];
    }
    function draw(kids) { while (host.firstChild) host.removeChild(host.firstChild); kids.forEach(function (k) { host.appendChild(k); }); }
    function says(state, title, why) { return el("div", { class: "state", "data-state": state }, "", [el("span", { class: "t" }, title), el("span", { class: "m" }, why)]); }
    function list() {
      picks.forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.only === only)); });
      if (!devices) return;
      picks.forEach(function (b) {
        b.textContent = b.dataset.label + " " + sift(devices, "", b.dataset.only).length;
      });
      var shown = sift(devices, find.value, only);
      count.textContent = shown.length === devices.length ? "" : shown.length + " of " + devices.length + " shown";
      if (!devices.length) return draw([partial ? says("stale", "No devices read yet", "The list is incomplete: see the note above.") : says("empty", "No devices", "The scanner lists none for this experiment.")]);
      if (!shown.length) return draw([says("empty", "No device matches", "Change the words, or choose All.")]);
      draw([table("devices", ["Device", "Runs on", "Type", "Description", "Now", "Variables"], [].concat.apply([], shown.map(row)))]);
    }
    function read() {
      again.disabled = true; again.textContent = "Reading…";
      function done() { again.disabled = false; again.textContent = "Read again"; }
      // An older list stays, marked: a scanner that restarts does not empty the page.
      function failed(why) {
        if (devices) { note.textContent = ["Could not read the devices again (" + why + "): this is the list as last read.", partial && INCOMPLETE].filter(Boolean).join(" "); note.hidden = false; }
        else draw([says("error", "The devices could not be read", why)]);
      }
      return call("GET", "/api/device-list" + query).then(function (r) {
        var b = r.body || {};
        if (r.status !== 200 || !Array.isArray(b.devices)) return failed(words.refused(r));
        devices = b.devices; partial = !b.complete;
        note.textContent = [partial && INCOMPLETE, b.detail].filter(Boolean).join(" ");
        note.hidden = !note.textContent;
        list();
      }).catch(function (e) { failed(String(e.message || e)); }).then(done);
    }
    find.addEventListener("input", list);
    picks.forEach(function (b) { b.addEventListener("click", function () { only = b.dataset.only; list(); }); });
    again.addEventListener("click", read);
    return read();
  };
  if (typeof document !== "undefined" && document.getElementById("devices")) {
    var host = document.getElementById("devices"), data = document.body.dataset;
    out.start(host, window.GeecsConfigurator.caller(data.root), "?experiment=" + encodeURIComponent(data.experiment), host.dataset.start);
  }
})(typeof module === "object" && module.exports ? module.exports : (window.GeecsAllDevices = {}));
