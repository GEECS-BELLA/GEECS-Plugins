// One page's client of the module's setups (the /api/actions pass-throughs):
// the library as the module lists it (re-read every 10 s: a module back up, a
// setup committed, a run started elsewhere), each setup's latest run polled
// until it ends, a run started once with the operator's name, and a stop. The
// screen's action buttons (screen.js) and the setups page (setups.js) both
// draw from it; each page keeps its own drawing, its dialog and its outcome
// words. (The home's preset restores follow their runs with a copy of the
// run half, keyed by preset: home.js.) A run the module no longer holds
// (a 404: it restarted, or the run fell past the last 100) is "lost", never
// still running. window.GeecsSetupRuns in the page, module.exports under node
// (where the harness gives it window's rules and poller, and a fetch).
(function (exports) {
  "use strict";

  function make({ root, pollMs, onChange }) {
    const R = window.GeecsScreenRules;
    const plans = {}, runs = {}, runOf = {}, watching = new Set();
    const self = { plans, runs, runOf, names: [], error: "not read yet" };
    const changed = () => onChange && onChange();

    function track(plan, run) {
      runs[run.id] = run;
      runOf[plan] = run.id;
      if (!R.runEnded(run)) watching.add(run.id);
      changed();
    }

    // The library: every setup the module lists, in its order; a setup's run
    // started elsewhere is followed too.
    async function readPlans() {
      try {
        const r = await fetch(`${root}/api/actions`);
        const body = await r.json();
        if (!r.ok) throw new Error(body.detail || `answered ${r.status}`);
        self.error = null;
        self.names = body.plans.map((p) => p.name);
        for (const p of body.plans) plans[p.name] = p;
        for (const p of body.plans) if (p.running && !runs[p.running]) track(p.name, { id: p.running, plan: p.name, state: "running", steps: [] });
      } catch (err) {
        self.error = `the module's actions: ${err.message}`;
      }
      changed();
    }

    // Sent once: the module's status and answer (202 and the run, or its refusal); a lost answer throws.
    // `digest`: the list's for the setup as the operator was shown it. The module
    // refuses a confirm without one (428 confirm_unbound) and a run whose setup or
    // hazard steps changed since (409 setup_changed), before any write.
    async function start(plan, operator, confirm, digest) {
      const r = await fetch(`${root}/api/actions/${encodeURIComponent(plan)}/run`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(digest ? { operator, confirm, digest } : { operator, confirm }),
      });
      const body = await r.json();
      if (r.status === 202) track(plan, body);
      return { status: r.status, body };
    }

    function stop(plan) {
      const id = runOf[plan];
      if (id) fetch(`${root}/api/actions/runs/${encodeURIComponent(id)}/stop`, { method: "POST" }).catch(() => {});
    }

    async function readRun(id, signal) {
      const r = await fetch(`${root}/api/actions/runs/${encodeURIComponent(id)}`, { signal });
      if (r.status === 404) return { ...runs[id], state: "lost" };
      if (!r.ok) throw new Error(`answered ${r.status}`);
      return r.json();
    }

    function seenRun(id, got) {
      if (!got.ok) return;
      if (R.runEnded(got.value)) watching.delete(id);
      const plan = got.value.plan || Object.keys(runOf).find((p) => runOf[p] === id);
      if (plan) track(plan, got.value);
    }

    // Reads the library now and keeps both reads going.
    function begin() {
      readPlans();
      const runPoller = window.GeecsPoller.makePoller({ fetch: readRun, pollMs: pollMs / 2, onView: seenRun });
      setInterval(() => runPoller.tick([...watching]), pollMs / 2);
      setInterval(readPlans, 5 * pollMs);
    }

    const run = (plan) => runs[runOf[plan]] || null;
    return Object.assign(self, { readPlans, start, stop, begin, run });
  }

  exports.make = make;
})(typeof module === "object" ? module.exports : (window.GeecsSetupRuns = {}));
