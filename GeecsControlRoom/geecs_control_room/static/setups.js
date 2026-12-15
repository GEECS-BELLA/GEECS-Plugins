// The setups page's live half: one list of the module's setups
// (setup_runs.js), the chosen one's description, step count and hazard
// steps, Apply and the run step by step. Apply always asks once (a list
// makes the wrong choice one click away): the setup's description, its step
// count and its hazard steps, then the run is sent once with the header's
// operator (the name every surface shares) and the list's digest of the
// setup the dialog showed: its steps and its hazard steps. The module
// recomputes it before any write and refuses a setup or a hazard changed
// since (409 setup_changed), so a confirm never covers a step it did not
// show; `confirm` is sent only when hazard steps were shown. While the
// module cannot say which steps are hazards, Apply waits. The run is the module's,
// polled until it ends, with Stop while it runs; the page never retries. The
// chosen setup is kept in the URL's #fragment, so a reload or a shared link
// opens on it. The rules are screen_rules.js's (tested under node).
(function () {
  "use strict";
  const POLL_MS = 2000;
  const root = document.body.dataset.root || "";
  const R = window.GeecsScreenRules;
  const page = document.querySelector("main.setups");
  const $ = (id) => document.getElementById(id);
  const pick = $("setup"), apply = $("apply"), stop = $("stop"), edit = $("edit");
  const opInput = $("operator"); // remembered under the name every surface shares (theme-boot.js)
  opInput.value = window.GeecsOperator.get();
  opInput.addEventListener("change", () => window.GeecsOperator.set(opInput.value));
  const setups = window.GeecsSetupRuns.make({ root, pollMs: POLL_MS, onChange: draw });
  let busy = false;

  const chosen = () => pick.value || "";

  function outcome(word, code, detail) {
    const out = $("out");
    out.dataset.state = R.outcomeState(word);
    out.textContent = code ? `${word} · ${code}` : word;
    out.title = detail || "";
  }

  function fillList() {
    const want = chosen() || decodeURIComponent(location.hash.slice(1));
    const names = setups.names;
    const have = [...pick.options].map((o) => o.value);
    if (names.length && have.join("\n") !== ["", ...names].join("\n")) {
      pick.replaceChildren(new Option("choose a setup", ""), ...names.map((n) => new Option(n, n)));
      if (names.includes(want)) pick.value = want;
    } else if (!names.length) {
      pick.replaceChildren(new Option(setups.error ? "the module did not answer" : "no setups in setups/", ""));
    }
    pick.disabled = !names.length;
  }

  function drawSteps(run) {
    const panel = $("run-panel");
    panel.hidden = !run;
    if (!run) return;
    $("run-who").textContent = run.operator ? `by ${run.operator}` : "";
    const rows = (run.steps || []).map((s) => {
      const tr = document.createElement("tr");
      const word = R.stepWord(s);
      for (const text of [s.index, s.do, s.device || "", s.role || "", word, s.detail || ""]) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.append(td);
      }
      tr.dataset.state = s.state || "queued";
      return tr;
    });
    $("steps").replaceChildren(...rows);
  }

  function draw() {
    fillList();
    const name = chosen(), plan = setups.plans[name], run = name ? setups.run(name) : null;
    const live = !!run && !R.runEnded(run);
    const template = page.dataset.editTemplate;
    edit.hidden = !(plan && template);
    if (plan && template) edit.href = template.replace(encodeURIComponent(page.dataset.nameSlot), encodeURIComponent(name));
    $("about").textContent = plan ? `${plan.description || "no description"} · ${plan.steps} step${plan.steps === 1 ? "" : "s"}` : name ? "" : setups.error || "";
    const hazards = plan ? R.hazardLines(plan) : [];
    const unknown = !!plan && !plan.problem && R.hazardsUnknown(plan); // a setup that cannot run says its problem alone
    $("hazards").hidden = !hazards.length && !unknown;
    $("hazards").textContent = unknown ? "Hazard steps unknown: the module could not read its devices; Apply waits until it can" : hazards.length ? `Hazard ${hazards.join("; ")}` : "";
    $("problem").hidden = !(plan && plan.problem);
    $("problem").textContent = (plan && plan.problem) || "";
    $("word").textContent = run ? R.runWord(run) : plan ? (plan.problem ? "cannot run" : unknown ? "hazards unknown" : "ready") : name ? "no such setup" : "choose a setup";
    document.querySelector(".ws .dot").dataset.state = run ? R.runState(run) : plan && !plan.problem && !unknown ? "ok" : "unknown";
    apply.disabled = !plan || !!plan.problem || unknown || live || busy;
    stop.hidden = !live;
    drawSteps(run);
  }

  function ask(plan) {
    const dialog = $("confirm");
    const hazards = R.hazardLines(plan);
    $("confirm-title").textContent = `Apply ${plan.name}?`;
    $("confirm-what").textContent = `${plan.description || plan.name} · ${plan.steps} step${plan.steps === 1 ? "" : "s"}`;
    $("confirm-note").textContent = hazards.length ? `Hazard ${hazards.join("; ")}` : "";
    return new Promise((done) => {
      dialog.onclick = (ev) => { if (ev.target.value) { dialog.close(); done(ev.target.value === "write"); } };
      dialog.oncancel = () => done(false);
      dialog.showModal();
    });
  }

  async function run() {
    const operator = opInput.value.trim();
    if (!operator) { opInput.focus(); return outcome("unsent", "", "name yourself in the header first"); }
    await setups.readPlans(); // the hazard steps as the module sees them now
    const plan = setups.plans[chosen()];
    if (!plan) return outcome("unsent", "", setups.error || "not in the module's library");
    if (R.hazardsUnknown(plan)) { draw(); return outcome("unsent", "", "the module could not say which steps are hazards"); }
    if (!(await ask(plan))) return outcome("unsent", "", "not confirmed");
    outcome("sending");
    busy = true;
    draw();
    try {
      // the hazard confirm only for the hazards shown: a hazard the module finds since asks again (428)
      const { status, body } = await setups.start(plan.name, operator, R.hazardLines(plan).length > 0, plan.digest);
      if (status === 202) outcome("");
      else outcome(R.refusalWord(status), body.code, body.detail);
      if (body.code === "setup_changed") await setups.readPlans(); // show what changed before the next Apply
    } catch (err) {
      outcome("unknown", "no_answer", "read the run before running it again");
    }
    busy = false;
    draw();
  }

  pick.addEventListener("change", () => {
    history.replaceState(null, "", chosen() ? `#${encodeURIComponent(chosen())}` : location.pathname);
    outcome("");
    draw();
  });
  apply.addEventListener("click", run);
  stop.addEventListener("click", () => setups.stop(chosen()));
  setups.begin();
})();
