---
name: land
description: >
  Land a change as a PR the GEECS-Plugins way: branch off the right base,
  scope check, release bump only when deploying/tagging, tests run the way
  CI runs them,
  commit.sh, PR body with the hardware-verification section, review by a
  fresh-context subagent at the risk's tier (adversarial: correctness +
  redundancy + placement; or one correctness round) with dispositioned
  findings, CI watch — then hand
  master-targeted merges to the maintainer (personal-branch PRs merge
  directly).
  Use when the user says "land this", "open a PR",
  "commit and push this", "prep this branch for review", or when a change
  in the working tree is finished and needs to become a merged PR.
---

# /land — land a change as a PR, the GEECS-Plugins way

Guides a change from working tree to merged PR following this repo's
conventions. The ritual below is permanent; anything tied to the current
branch layout lives in `CONTRIBUTING.md` and is read at run time.

## Arguments

`$ARGUMENTS` — optional: a short description of the change, and/or an
explicit target base branch. If empty, infer both from the working tree
and the topology in `CONTRIBUTING.md`.

## Pick the base branch

The branch topology lives in **CONTRIBUTING.md § "Branch topology"** —
that is the single canonical copy; read it now. Post-M6 the default base
for everything is `master` (personal-branch developers target their
`users/<name>` instead).

**Personal-branch exception:** if the developer works on a personal
integration branch (`users/<name>`, per that CONTRIBUTING section or
session memory), feature PRs target the personal branch instead of a
mainline base — and never merge `users/<name>` into a mainline branch
yourself; that promotion PR is merged by a human maintainer.

**Master merges are maintainer-only** — the rule (and any future
amendments) lives in CONTRIBUTING.md § "Branch topology"; step 8 below
carries the mechanics.

## Steps

1. **Branch**: create `<area>/<short-name>` off the correct base (per
   CONTRIBUTING.md) in a worktree under `.claude/worktrees/<feature-name>/`.
   Never commit to the base branches or master directly.
2. **Scope check**: one concern per PR. If the diff mixes concerns, split
   it. Flag judgment-call additions explicitly in the PR body so they are
   cheap to veto (owner preference). Also a **facility-literal check**
   (root CLAUDE.md § "Facility values have one home"): if the diff adds a
   lab literal — `192.168.`, an experiment name such as `Undulator`, a
   service home path, a timezone — anywhere but a docstring/example
   block, `deploy/site.env.example`, or an `analyzers/<Experiment>/`
   package, flag it in the PR body with where the value should live
   (`site.env` or `config.ini`). Instruction, not a hook.
   Also an **agent-surface check**: if the diff renames, removes or
   changes the meaning of a scanner, portal, plotter or logbook route, a
   preset field or a native device's PVs, say in the PR body what an
   agent loses (GEECS-MCP's tools; htu-assistant's skills, which a daily
   check compares against the live services) and fix GEECS-MCP in the
   same PR. A changed *meaning* is the case no test catches.
3. **Version + CHANGELOG: bump only if this PR is the one being
   deployed or tagged; otherwise none** (root CLAUDE.md § "Release &
   Versioning"). A release PR runs `poetry version patch|minor` in each
   package it releases and pastes the entry `scripts/release_notes.py
   <Package> --version <new>` drafts from the merged PR titles. An
   ordinary PR leaves `pyproject.toml`'s version and `CHANGELOG.md`
   alone — its title becomes the changelog bullet, so make it read as one.
4. **Tests**: `./scripts/check.sh` runs the affected suites the way CI
   does (`--all` before opening the PR; see `/check` for tiers and
   `/env-doctor` for env fixes). New behavior gets a pinning test;
   report exact counts, never "tests pass".
5. **Commit** with `./scripts/commit.sh -m "..."` after `git add` (plain
   `git commit` fights the auto-fixing pre-commit hooks). Subject shape:
   `Package: what changed (#issue)` (a release PR: `Package X.Y.Z: release`).
6. **PR**: base per CONTRIBUTING.md. Body must include: what + why, a
   per-concern LOC breakdown when bundling, test counts, and — for
   anything touching scan execution or devices — a **hardware
   verification** section: either the live results or an explicit
   "OWED: <what to verify, expected numbers>" so the code-complete vs
   hardware-verified distinction is never implicit — and the template's
   **Overrides of maintainer rulings** section, "None" stated explicitly.
7. **Review** (runs during the CI wait; see the section below). The
   tier is CONTRIBUTING step 4's: adversarial for code touching scan
   execution, devices, writes or contracts (on any base) and by default;
   one correctness-only round (the brief's first lens alone) for docs,
   screenshots, `Planning/`-only changes and personal-branch
   constituents that touch none of those. Spawn a fresh-context
   reviewer subagent on the PR's diff,
   post its report as a PR comment **either way** — a "no surviving
   findings" report is itself the audit record distinguishing
   "reviewed, clean" from "review skipped" — and disposition every
   finding — fix it, or waive it with a stated reason — before merging.
   No PR merges with an undispositioned finding. The one skip: a bulk
   promotion whose constituent PRs were each reviewed spawns no reviewer
   and says so in the PR body, with a pointer to each review record.
8. **Merge**: wait for CI (`gh pr checks <n> --watch`). If the base is
   `master`, STOP here and hand the merge to the maintainer (rule above)
   — report the PR as ready-to-merge; after they merge, delete the
   feature branch **unless a stacked child PR is based on it** (deleting
   the base auto-closes the child, unreopenable). If the base is a
   `users/<name>` personal branch, merge with `--merge --delete-branch`
   yourself. Remove the worktree after merge unless it hosts an open
   stacked branch — and always confirm with the user before removing any
   worktree.
9. **Stacked PRs**: base on the parent PR's branch and say "merge #N
   first" in the body — but beware: GitHub auto-closes (unreopenable) a
   PR whose base branch is deleted, and under the hand-off flow the
   maintainer may merge the parent at any moment. Retarget the child to
   the parent's base BEFORE reporting the parent ready-to-merge, and
   flag any stacked child in the parent's ready-to-merge report.
   For a `users/<name>`-based parent you control the timing, so merging
   the parent first works too; otherwise re-file (precedent: #538 → #539).

## The review step (adversarial, or its first lens alone)

The author must not be the only reader of a diff before it lands. The
reviewer is a **separate subagent with fresh context**: give it the PR
number (or the diff), the branch, and the brief below — never your own
rationale, summaries, or the PR body's framing beyond what any outside
reviewer would see. Its job is to refute the change, not to appreciate
it.

The reviewer brief (pass verbatim, plus the PR/diff reference; for a
correctness round, lens 1 alone):

> Review this diff adversarially through three lenses, using the whole
> repository as context (root and package `CLAUDE.md` files, the
> dependency graph, existing modules and tests):
>
> 1. **Correctness** — try to construct concrete failure scenarios
>    (inputs/state → wrong behavior). Check edge cases the tests skip,
>    invariant violations (scan-folder creation, public-repo hygiene,
>    contract files traveling with behavior), and whether new tests
>    would actually fail if the code were wrong. For a diff with no
>    runtime surface (docs, process, tooling), correctness means:
>    internal contradictions, conflicts with other repo policy
>    documents, broken cross-references, and instructions that are
>    ambiguous or unexecutable as written.
> 2. **Redundancy** — does some or all of this already exist? Search
>    the repo for existing implementations, helpers, or patterns that
>    overlap what the diff adds (the repo has grown duplicate config
>    readers, worker classes, and prompt dialogs before — assume
>    duplication until a search says otherwise, and cite the files you
>    checked).
> 3. **Placement** — is there a more natural home for each new piece,
>    given the package dependency graph and each package's stated
>    boundaries (e.g. pure logic belongs below GUI packages; schema
>    knowledge in its one module; browser/console kit boundaries)?
>    Flag code that a future feature would have to move.
>
> Report only findings that survive your own attempt to refute them,
> ranked by severity, each with the concrete scenario or the existing
> file it duplicates / the better home. Say "no surviving findings"
> if that is the honest result — do not pad.

For a **cleanup PR** (a merge of duplicates, a deletion, a tidy, or any
PR from a cleanup batch), append these probes to the brief. Each one
found a defect in the 2026-11 integration-map batches (#1413), where
every constituent PR had at least one finding:

> This diff claims to change no behaviour beyond what its body
> declares. Also check:
>
> - **Lost coverage.** For each deleted test, name the live code it
>   exercised and the test that still covers it. Deleting a duplicate
>   often deletes the only test of a shared path.
> - **Behaviour hidden in the merge.** Where two copies become one,
>   compare each old caller's answers with its new ones, branch by
>   branch. Report every case that differs, including a new refusal, a
>   new default or a field now filled in, even if it looks intended.
> - **Every caller.** List who calls the changed function or route,
>   across all packages, GEECS-MCP's contract tests included, and what
>   each now gets.
> - **Import weight.** Check what the changed module newly imports at
>   load, and whether a light package now loads a heavy one.
> - **The PR body.** Check each factual sentence against the code and
>   report any that is false or overstated.

Disposition, in a PR comment before merge: each finding is either
**fixed** (commit referenced) or **waived** with a one-line reason.
A fix must go back to the **same reviewer** (continue the subagent)
for a confirm/deny before it is dispositioned as fixed — otherwise the
author is back to assessing their own work.  If that reviewer becomes
unreachable (repeated API errors after backoff — long transcripts make
resumes heavy), a **fresh-context verifier** given only the finding text
and the fix commit preserves the independence; note the substitution in
the disposition. Waivers are cheap-to-veto
flags for the owner, same as judgment-call additions. If a finding
invalidates the approach, stop and surface it instead of merging.

## Hard rules (violations have shipped incidents)

- Analysis-side code never creates `scans/ScanNNN/` folders (root
  CLAUDE.md invariant — read it before touching anything path-shaped).
- Public repo: no lab account names, hostnames, or user home paths in
  committed files; internal `192.168.6.x` IPs are accepted practice.
- Behavior changes touching the gateway's externally observable surface
  update `PV_CONTRACT.md` + its pinned test in the same PR; event-schema
  changes update `EVENT_SCHEMA.md` (additive column conventions do not
  bump the schema version; field/semantics changes do).
