/* One case, read again until it is checked and, once somebody pressed to post it, until it is posted. Every text from the server is set as text, never markup. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const root = document.body.dataset.root, id = $("case").dataset.id;
  const WORDS = { ok: ["ok", "ok"], problem: ["failed", "problem"], unknown: ["unknown", "not checked"] };
  /** Seconds between reads: while it is checked, and while the logbook is tried again. */
  const CHECKING_S = 1, POSTING_S = 10;

  function finding(f) {
    const li = document.createElement("li"), chip = document.createElement("span"), text = document.createElement("span");
    const [state, word] = WORDS[f.state];
    chip.className = "chip";
    chip.dataset.state = state;
    chip.textContent = word;
    text.className = "text";
    text.textContent = f.text + (f.as_of ? ` (as of ${new Date(f.as_of).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })})` : "");
    li.append(chip, text);
    return li;
  }

  function draw(c) {
    $("title").textContent = c.title;
    const reported = c.problem !== "restart"; // else a restart pressed on its own: restart.js draws it
    $("who").textContent = `${reported ? "Reported" : "Restarted"} by ${c.reporter}, ${new Date(c.created_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}`;
    $("picked").textContent = reported ? `Picked: ${c.problem_title}` : "";
    $("scan-page").hidden = !c.scan_url;
    if (c.scan_url) $("scan-page").firstChild.href = c.scan_url;
    $("state").hidden = !reported;
    const done = c.status === "checked", has = (s) => c.findings.some((f) => f.state === s);
    const [state, word] = !done ? ["running", "checking"] : has("problem") ? ["failed", "problem found"]
      : !has("ok") ? ["unknown", "could not be checked"] : has("unknown") ? ["unknown", "no fault found, not all checked"] : ["ok", "no fault found"];
    $("state").dataset.state = state;
    $("state").textContent = word;
    $("findings").replaceChildren(...c.findings.map(finding));
    window.TroubleshootCase = c; // for a script that loads after this was drawn
    document.dispatchEvent(new CustomEvent("case", { detail: c }));
    const posted = $("posted");
    if (!reported) return 0;
    const ask = done && !c.entry_id && !c.post_by; // nobody has pressed: there is nothing to wait for
    $("post").hidden = !ask;
    posted.hidden = ask;
    if (ask) return 0;
    if (!done) posted.textContent = "Checking now. This can take up to half a minute.";
    else if (c.entry_id && c.entry_url) {
      const a = document.createElement("a");
      a.href = c.entry_url;
      a.textContent = "Open the logbook post";
      posted.replaceChildren(a);
    } else if (c.entry_id) posted.textContent = "Posted to the operations logbook.";
    else posted.textContent = c.post_problem ? `Not in the logbook yet: ${c.post_problem}. ${c.refused ? "It is tried for a day." : "It is tried again every minute."}` : "Posting to the logbook";
    return done ? (c.entry_id ? 0 : c.post_problem ? POSTING_S : CHECKING_S) : CHECKING_S;
  }

  async function follow() {
    let again = POSTING_S;
    try {
      const got = await fetch(`${root}/api/cases/${encodeURIComponent(id)}`);
      if (got.ok) again = draw(await got.json());
    } catch (e) {
      $("posted").hidden = false;
      $("posted").textContent = "Troubleshoot is not answering; trying again.";
    }
    if (again) setTimeout(follow, again * 1000);
  }
  $("post-by").value = window.GeecsOperator ? window.GeecsOperator.get() : "";
  $("post").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const by = $("post-by").value.trim(), go = $("post-go");
    if (!by || go.disabled) return;
    if (window.GeecsOperator) window.GeecsOperator.set(by);
    go.disabled = true;
    let why = "";
    try {
      const sent = await fetch(`${root}/api/cases/${encodeURIComponent(id)}/post`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ by }) });
      const said = await sent.json();
      if (sent.ok) {
        const again = draw(said);
        if (again) setTimeout(follow, again * 1000);
      } else why = typeof said.detail === "string" ? said.detail : "It was refused";
    } catch (e) {
      why = "Troubleshoot did not answer. Press again: it is posted once.";
    }
    go.disabled = false;
    $("post-refused").textContent = why;
    $("post-refused").hidden = !why;
  });
  follow();
})();
