---
name: env-doctor
description: >
  Diagnose and fix a package's Poetry environment in this monorepo. Use
  whenever poetry, pytest, or an import fails for setup-shaped reasons —
  symptoms include "Current Python version (3.10.x) is not allowed", a test
  layer collecting as "1 skipped" (missing ca/tiled extras), "Command not
  found: pytest" inside a package dir, ModuleNotFoundError for an intra-repo
  package, pre-commit aborting a commit with "files were modified by this
  hook", a fresh worktree failing imports, or a missing/incomplete
  ~/.config/geecs_python_api/config.ini (GeecsPathsConfig errors,
  "config.ini not found"). Also consult before running any package's
  test suite to pick the right env (root vs package).
---

# /env-doctor — diagnose and fix a package's Poetry environment

Every package in this monorepo is an independent Poetry project, and the
recurring failure modes are all environment-shaped. Run this when a
package's tests/imports fail for reasons that smell like setup rather
than code.

## Arguments

`$ARGUMENTS` — the package directory (e.g. `GeecsBluesky`). If empty,
diagnose the package the current task is about.

## Checks, in order

1. **Python version.** All packages need `>=3.11,<3.12` (except
   `LogMaker4GoogleDocs`, `>=3.9`). Symptom: any poetry command prints
   "Current Python version (3.10.x) is not allowed". Fix — a stale env
   must be *removed*, not just re-pointed:

   ```bash
   cd <Package>
   poetry env list                      # find the stale one
   poetry env remove <stale-env-name>
   poetry env use /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11
   poetry install
   ```

2. **Extras.** Plain `poetry install` does NOT install extras, and the
   hardware/Tiled test layers skip or fail without them:

   | Package | Install for full test suite |
   |---|---|
   | `GeecsBluesky` | `poetry install --extras "ca tiled qserver qs-client optimize"` |
   | `GeecsCAGateway` | `poetry install` (path-deps geecs-core) |
   | `GEECS-Core` | `poetry install` (self-contained) |
   | `GEECS-LogTriage` | `poetry install` |
   | `GEECS-DataPortal` | `poetry install --with dev,contract --extras "analysis render"` |
   | `GeecsControlRoom` | `poetry install --with dev,contract` |
   | `GeecsScanner` | `poetry install --with dev,contract` |
   | `GeecsConfigurator` | `poetry install` (dev group: the scanner and portal for its contract tests) |
   | `GeecsScreens` | not Poetry: Node + `pnpm install` (see its `AUTHORING.md`) |

   Symptom of missing `ca`: the whole GeecsBluesky mock-device test layer
   collects as "1 skipped" (`pytest.importorskip("aioca")`).
   Symptom of a missing `contract` group: the portal's, the Control
   Room's or the scanner's `test_*_contract.py` skips with "the contract group is not
   installed", which `scripts/check.sh` turns into a failure.

3. **Which env runs which tests.** `scripts/check.sh` is the canonical
   mapping (it mirrors `.github/workflows/unit-tests.yml`) — run
   `./scripts/check.sh --dry-run` to see which suites a diff needs, or
   read the script's runner table; do not re-derive or restate the
   mapping here. Symptom worth knowing: the root-env packages
   (`GEECS-Analysis`, `ScanAnalysis`, `GEECS-Data-Utils`, `GEECS-Schemas`)
   have no dev env of their own, so `pytest` inside them fails with
   "Command not found" — run them from the repo root env (the script
   does this for you).

4. **Worktrees have their own envs.** A fresh worktree needs its own
   `poetry install` per package you touch there; envs do not follow
   branches. Watch for poetry creating a *root-level* venv when invoked
   from the worktree root by accident — always `cd` into the package.

5. **Network-dependent tests.** `integration` markers (lab DB at
   192.168.6.14) are deselected by default — leave them that way off-site;
   a MySQL attempt off-network blocks ~75 s before timing out. Never run
   `GeecsBluesky/tests/test_scan_request_hardware.py` (the hardware
   integration test) without lab access and operator awareness.

6. **Pre-commit.** `pre-commit` runs from the root env. Committing with
   plain `git commit` gets aborted by the auto-fixers ("files were
   modified by this hook") — use `./scripts/commit.sh -m "..."`.

7. **GEECS config file.** Anything touching scan data or the GEECS DB
   needs `~/.config/geecs_python_api/config.ini` with at least
   `[Paths] geecs_data` and `[Experiment] expt`. Symptoms:
   `GeecsPathsConfig` errors, "config.ini not found", or path
   resolution failing with a perfectly healthy poetry env. Fix: create
   it from the reference in `docs/tutorials/getting_started.md` —
   values come from a teammate; never invent data paths.

Report what was wrong and what you fixed; if everything checks out, say
so and move the diagnosis back to the code.
