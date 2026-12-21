/* A scan's type (scan_type.py): the picker's two verbs.
 *
 * "+ type" on a scan's insert row: choose a type → one POST that writes the
 * note claiming it (in your name) and asks the portal to post its plots.
 * "post" / "post again" on the scan's head: ask for the post again.
 * Either way the page reloads, as after any of your own saves; how the post
 * goes arrives through the day's live check (the head is redrawn).
 *
 * Both listeners are delegated: the head is replaced by the live merge,
 * and a button inside a <summary> must not also toggle the scan.
 */
(function () {
  "use strict";

  const host = document.getElementById("logbook");
  if (!host) return;
  const API = host.dataset.api;
  const DAY = host.dataset.day;

  /** Your name: the one every surface remembers, asked once when unknown. */
  function author() {
    let name = (window.GeecsOperator && window.GeecsOperator.get()) || "";
    if (!name) {
      name = (window.prompt("Your name, for the logbook:") || "").trim();
      if (name && window.GeecsOperator) window.GeecsOperator.set(name);
    }
    return name;
  }

  function say(text) {
    if (window.GeecsKit && window.GeecsKit.toast) window.GeecsKit.toast(text, 6000);
    else window.alert(text);
  }

  async function send(path, body) {
    let res;
    try {
      res = await fetch(`${API}/day/${DAY}/scans/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (e) {
      say("The logbook did not answer: " + e);
      return;
    }
    if (!res.ok) {
      let why = res.statusText;
      try { why = (await res.json()).detail || why; } catch (e) { /* not JSON */ }
      say("Not posted: " + (typeof why === "string" ? why : JSON.stringify(why)));
      return;
    }
    window.location.reload();
  }

  document.addEventListener("submit", (ev) => {
    const form = ev.target.closest && ev.target.closest("form[data-type-choose]");
    if (!form) return;
    ev.preventDefault();
    const name = author();
    if (!name) return;
    const scan = form.dataset.typeChoose;
    form.querySelector("button[type=submit]").disabled = true;
    send(`${scan}/type`, { scan_type: form.elements.scan_type.value, author: name })
      .finally(() => { form.querySelector("button[type=submit]").disabled = false; });
  });

  document.addEventListener("click", (ev) => {
    const btn = ev.target.closest && ev.target.closest("[data-type-post]");
    if (!btn) return;
    ev.preventDefault();  // inside the scan's <summary>: no toggle
    ev.stopPropagation();
    const name = author();
    if (!name) return;
    btn.disabled = true;
    send(`${btn.dataset.typePost}/type-plots`, { author: name })
      .finally(() => { btn.disabled = false; });
  });
})();
