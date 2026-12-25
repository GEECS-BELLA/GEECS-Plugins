/* What the scan-variable and move pickers offer, from the scannable view of the device list
 * (GET /api/device-list?scannable=true): each setting by the name a scan or a move sends,
 * Device:<scan_as>. Pure; no request made here.
 *
 * window.GeecsScannables in the page, module.exports under node (tests/test_scannables_js.py).
 */
(function (out) {
  "use strict";
  // One row per setting, {name, alias, units}: the aliased first by alias, then the rest by name, case aside.
  function rows(list) {
    var all = [];
    (list.devices || []).forEach(function (d) {
      d.variables.forEach(function (v) { if (v.scan_as) all.push({ name: d.name + ":" + v.scan_as, alias: v.alias || "", units: v.units || "" }); });
    });
    function key(r) { return [r.alias ? 0 : 1, r.alias.toLowerCase(), r.name.toLowerCase()]; }
    return all.sort(function (a, b) {
      var x = key(a), y = key(b), i = 0;
      while (i < 2 && x[i] === y[i]) i++;
      return x[i] < y[i] ? -1 : x[i] > y[i] ? 1 : 0;
    });
  }
  function named(rows, name) { return rows.filter(function (r) { return r.name === name; })[0] || null; }
  // The one row typed text means: its name, in any case, else its alias when one row alone has it.
  function match(rows, text) {
    var typed = (text || "").trim(), lower = typed.toLowerCase();
    if (!typed) return null;
    var byName = named(rows, typed) || rows.filter(function (r) { return r.name.toLowerCase() === lower; })[0];
    if (byName) return byName;
    var byAlias = rows.filter(function (r) { return r.alias.toLowerCase() === lower; });
    return byAlias.length === 1 ? byAlias[0] : null;
  }
  out.rows = rows;
  out.named = named;
  out.match = match;
})(typeof module === "object" && module.exports ? module.exports : (window.GeecsScannables = {}));
