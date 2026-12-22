/* Numbers as an operator types them, and a duration as one reads it.
 *
 * parse(text) → a finite number, or NaN. A decimal or exponent number may
 * end in one SI prefix, case-sensitive: f p n u µ m (1e-15 … 1e-3) and
 * k M G T (1e3 … 1e12), so "3m" is 0.003 and "3M" is 3e6. A space before
 * the prefix is allowed; units are not ("3 ms" is refused, never guessed).
 * The prefix shifts the decimal exponent, so "1.1m" is exactly 0.0011.
 *
 * duration(seconds) → "1 h 02 min 05 s", "4 min 10 s", "12 s", or "< 1 s".
 */
(function () {
  "use strict";
  var PREFIX = {f: -15, p: -12, n: -9, u: -6, "µ": -6, "μ": -6, m: -3, k: 3, M: 6, G: 9, T: 12};
  var GRAMMAR = /^([+-]?(?:\d+\.?\d*|\.\d+))(?:[eE]([+-]?\d+))?\s*([fpnuµμmkMGT]?)$/;
  function parse(text) {
    var m = GRAMMAR.exec(String(text == null ? "" : text).trim());
    if (!m) return NaN;
    var exp = (m[2] ? parseInt(m[2], 10) : 0) + (m[3] ? PREFIX[m[3]] : 0);
    var n = Number(m[1] + "e" + exp);
    return Number.isFinite(n) ? n : NaN;
  }
  function pad(n) { return n < 10 ? "0" + n : String(n); }
  function duration(secs) {
    if (!Number.isFinite(secs) || secs < 0) return "—";
    if (secs < 1) return "< 1 s";
    var t = Math.round(secs), h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = t % 60;
    if (h) return h + " h " + pad(m) + " min " + pad(s) + " s";
    return (m ? m + " min " + pad(s) : s) + " s";
  }
  window.GeecsNumber = {parse: parse, duration: duration};
})();
