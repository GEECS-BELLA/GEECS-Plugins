# Skills

A **skill** in this repository is a markdown instruction file at
`.claude/skills/<name>/SKILL.md`, invoked as a slash command from a
[Claude Code](https://claude.ai/code) session. Each `SKILL.md` starts with
YAML frontmatter declaring the skill's name and a trigger description —
that description is what tells the agent when to reach for the skill even
if you don't type the slash command yourself.

Skills come in two shapes. The first wraps a deterministic tool: a Python
CLI or shell script does the structured, reproducible work — parsing logs,
running the test suites, probing the network — and the agent handles the
parts that benefit from language understanding: summarizing findings,
locating relevant source code, drafting GitHub issues, asking clarifying
questions. Each layer is independently testable and independently useful.
The CLI can be run by a script or a human without an agent; the agent can
be swapped out without changing the CLI. The same separation that makes the
scan engine's typed event stream robust applies here: a well-defined
contract between a deterministic core and a flexible consumer. The second
shape is instruction-only: a workflow ritual or diagnostic playbook (how to
land a PR, how to repair a Poetry environment) where the value is the
codified procedure itself rather than a wrapped tool.

## Shipped skills

| Skill | What it does |
|---|---|
| `/land` | Land a change as a PR the GEECS-Plugins way: branch off the right base, scope check, release bump only when deploying/tagging, tests the way CI runs them, review sized to the risk, CI watch, then the merge handed to the maintainer for `master` |
| `/check` | Run repo lint + unit tests the way CI does, scoped to what changed; wraps `scripts/check.sh` |
| `/env-doctor` | Diagnose and fix a package's Poetry environment when poetry, pytest, or an import fails for setup-shaped reasons |
| `/lab-status` | Probe lab-network and hardware reachability with bounded timeouts before doing anything that needs them; wraps `scripts/lab_status.sh` |
| `/fleet-status` | Observed picture of the deployed fleet — which host runs which service from which checkout, branch, commit and package version, and whether the running process matches the code on disk; wraps `scripts/fleet_status.sh` (gated on `/lab-status`) |
| `/scan-issue` | Find out what happened with a scan: it failed, stopped, ran slowly, missed shots or lacks data; wraps `geecs-scan-report` |
| `/get-started` | Onboard a new developer in guide mode: environment check, orientation, a small first win, with the repo's guardrails applied on the user's behalf |
| `/package-tidy` | Tidy one package without changing behaviour: read the repo-wide cross-package duplication map, then layout moves, duplicate removal and a prose trim as reviewed PRs |

`/land`, `/check`, `/env-doctor`, `/get-started`, and `/package-tidy` are
development workflow skills — they operate on the repository itself. `/lab-status`,
`/fleet-status`, and `/scan-issue` are lab operations skills —
they operate on the experiment: the network, the deployed services, the
hardware, and the data a scan left behind. `/scan-issue` is the reference implementation of the CLI-backed
pattern and is documented below;
[Writing a Skill](writing_a_skill.md) uses it as the template for new
skills.

### /scan-issue: what happened with a scan

Ask in plain words ("why was scan 8 slow?", "what went wrong with today's
scans?") or type `/scan-issue`. The agent reads the scan's report, compares it
with the scans around it, goes to the log and the code where that is not
enough, and says what happened and what to do.

The report is a command of its own, with no agent. The data share must be
mounted:

```bash
cd GEECS-Data-Utils
poetry run geecs-scan-report --date 2026-12-08 --scan 8   # one scan
poetry run geecs-scan-report --date 2026-12-08            # a line for each scan of the day
poetry run geecs-scan-report /path/to/scans/Scan008       # by folder
```

It gives how the scan ended, the shots taken, the time
between fires by what it waited for, the last device to deliver, the devices
that missed shots, and the log's warnings and errors grouped. `--json` prints
the same for a program.

## Installation

The skill files ship with the repository under `.claude/skills/`. If Claude Code is configured to read project-level skills (the default when you open the monorepo root), every skill above is available immediately after cloning. No extra installation step is needed for the slash commands themselves.

`geecs-scan-report` comes with GEECS-Data-Utils: run `poetry install` there once.
