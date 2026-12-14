# GEECS-Plugins — Developer Context for Claude

This is the monorepo for BELLA beamline data acquisition, analysis, and logging
tooling. Python packages use **Poetry**. The GeecsScreens frontend uses pnpm.

## Repository Map

| Package | Description |
|---|---|
| `GEECS-Analysis/` | The pure analysis core: coordinate-aware steps and numpy-free specs; every consumer (ScanAnalysis, the portal, the optimizer) runs recipes through it |
| `ScanAnalysis/` | Post-scan analysis framework: task queue, YAML config system, scan analyzers, and the analysis worker's job runner (`scan_analysis.worker`: a job is one analysis group over a day's scans, run task by task through the task queue). No web code |
| `GeecsAnalysisWorker/` | The analysis worker's HTTP service (`scan-analysis-worker`, port 8900): the API and the command over ScanAnalysis' job runner, and its unit template. The Data Portal's day page reaches it over HTTP alone and never starts it; nothing imports it at runtime; the portal's contract tests mount its app. It starts idle: a watch for a day's new scans runs only once an operator starts one |
| `GEECS-Data-Utils/` | Scan path navigation, scalar loading, binning, Parquet database |
| `GEECS-Schemas/` | Lightweight Pydantic/GEST config vocabulary: versioned schemas for every scanner config kind (scan request, save set, scan variables, trigger profile, setups, derived channels) and for the analysis configs (`geecs_schemas.analysis`: the `AnalysisRecipe` v3 document — the analysis core's native shape: input, ordered steps, a measure, the per-frame `figure`, the summary kinds — the `HimgJob` document for the `.himg` data-management jobs, `AnalysisGroup`, and `load_analysis_document` reading a top-level `kind` as a job, else a recipe; the v2 `AnalysisDiagnostic` was deleted in #1039) + the docgen Markdown reference generator. Depends on Pydantic, gest-api (VOCS) and jsonschema (Canopy Screen IR) — importable without Xopt or analysis |
| `GeecsBluesky/` | Bluesky RunEngine backend, rebuilt as a native Bluesky application (#807): the queueserver worker (`qserver/` — RE Manager profile exporting the device namespace and the registered plans: `count`, `sweep`, `optimize`, `mv`, `apply_setup`, the shot-offset calibration), `GeecsNamespace` (every DB device as an ophyd-async noun; acquirers are `GeecsDetector`, a stock `StandardDetector`), `ShotControl` (the trigger box as a Movable/Pausable), the strict `take_reading` (the fire between trigger and wait), the `qs_client` manager client, Tiled integration |
| `GEECS-Core/` | The GEECS access **library**: UDP/TCP wire protocol (`transport/`), experiment DB (`db/GeecsDb`), PV naming contract, the shot gate's frame (`shot_gate`: GEECS-Interlocks renders it, GeecsBluesky reads it), the one `GeecsError` tree, and the `FakeGeecsServer` test double — extracted from GeecsCAGateway 2026-08-20; see its `DESIGN.md` for the layering rules — plus the thin synchronous `GeecsDevice` client (`client/`), the successor to GEECS-PythonAPI's device objects |
| `GeecsArchiver/` | The EPICS Archiver Appliance for GEECS: the deploy recipe for upstream's appliance (its official container under a systemd unit; a stock CA client of the CA gateway — continuous, between-scan history, the niche Tiled's per-run record does not cover) and `geecs-archiver`, the tool that derives the archive set from the GEECS DB (served readbacks, `:SP` setpoints, `connected` status, derived channels; never paths or timestamps) — and, for devices on native EPICS IOCs, from the configs repo's registry and the family files' archive roles — and reconciles the appliance with it idempotently. One appliance per facility; every site value in `site.env`. `PLAN.md` is the arc's plan until `DEPLOYMENT.md` carries the record |
| `GeecsCanopy/` | SLAC's Canopy as the GEECS display backend (adopted 2026-10-26): the deploy recipe (upstream's image pinned by digest in `geecs_canopy/pin.py`, a derived image adding GEECS-Core, GEECS-Schemas and the DB driver; api, two arq workers, its own Postgres 16 and Redis 7 under the `geecs-canopy` unit; the `/canopy` prefix; the upgrade/rollback runbook) and the Raccoon directory adapter (`geecs_canopy.directory:GeecsDirectoryAdapter`): native devices from `native_devices.yaml` + `panel_devices.yaml` joined by device name with the family files' roles, and the **transitional** GEECS DB source for the gateway's devices. Canopy is the host process, never a dependency. Rules: no operator key carries Canopy `write`; the GEECS device name is the one identity |
| `GeecsCAGateway/` | The caproto CA gateway serving GEECS devices as PVs (readback + `:SP`) for Phoebus/Archiver/ophyd-async, built on GEECS-Core — see its `PV_CONTRACT.md` (client API contract), `DEPLOYMENT.md`, and `DESIGN.md` |
| `GeecsLiveAnalysis/` | A live analysis: the GEECS-Analysis recipe a scan's analysis runs, run on every frame of a device's raw PVA stream and served as PVs by a pythonSoftIOC (`geecs-live-analysis <instance.yaml>`; one process per analysis, on the device's host) — the recipe's scalars, a per-frame loop sample (append-only; flags reported, never judged), the recipe's identity, analysis time and dropped frames. Its names are `PV_CONTRACT.md`; the facility rule is the private repo's decision 25. Consumed as PVs: nothing imports it |
| `GeecsFrameRelay/` | The frame relay (#1592): one process on each camera host serving that host's cameras to viewers on the lab network directly — it subscribes to a camera's raw `PVA:OUTPUT` only while watched, renders each allowed form (full, region, binned overview) at most once per display period for every viewer, compresses there, caps streams per camera (refusing one more with the holders named) and display rate, and refuses to start when the host's worst-case scan writes, viewers and MJPEG do not fit its lab link (`geecs-frame-relay check`). What it serves is `FRAME_CONTRACT.md`; per-camera settings are a YAML file per host in the private repo. Imports nothing in the repo; nothing imports it |
| `GeecsPvaGateway/` | The PVA peer of GeecsCAGateway: distributed pvAccess server on each Windows camera server, exposing that host's GEECS camera images and device array variables (lineouts, scope traces) as NTNDArray PVs (gated subscriptions, latest-wins; per-devicetype exclusions from `geecs_core.db.device_streams`; arrays at native length). Non-scalars stay off the central CA gateway by design |
| `GEECS-MCP/` | The GEECS facility MCP server for AI agents (OSPREY's htu-assistant): **the entry point for an agent's writes where it is deployed, a thin HTTP client** of the web scanner (:8300), the Data Portal (:8200) and the logbook (:8400) — its `DESIGN.md` (#1099) is the plan. One server, bound to the main experiment's scanner: an agent at an experiment instance (the bench's scanner on :8310) speaks that scanner's HTTP API directly — the same routes this server calls, `docs/web_services/scanner.md` § "From a script or an agent" — and never a device. The scans domain speaks GeecsScanner's HTTP API (`submit_preset` with the scanner's preflight questions relayed verbatim and never acknowledged by the server, `move`, `wait_for_scan`, the reads, the halt family); the analysis domain speaks the portal's (`run_analysis` / `wait_for_analysis` on its Analysis-tab route, `get_scan_analysis`, `get_analysis_artifact` and `get_scan_scalars` for the numbers, `get_scan_figure` for a reference); the logbook domain writes `post_logbook_entry` — an agent draft in the scans book, figures attached by the portal from artifact references. Every write carries `agent, admin supervision (<operator>)`. It imports nothing in the repo at runtime (the `mcp-is-a-client` import contract) and re-implements no preflight, limit or check. Osprey integrates via `profile.yml` — central HTTP (the multi-machine mode) or stdio; see its `deploy/DEPLOYMENT.md` |
| `GEECS-Interlocks/` | The software interlock server: watches device values (`geecs_core.client.GeecsDevice` subscriptions) and UDP status packets from programs outside GEECS against one of the experiment's named configurations (`<experiment>/interlocks/<name>.yaml`, GEECS-Schemas' `InterlockSet`: OR groups of threshold, alignment, stale, external and settings-held checks), and **reports** the verdict to Master Control on a length-prefixed TCP stream that holds a single `SAFE` or `WARNING` per frame, and optionally, on a second port, as the shot gate's JSON frame (`geecs_core.shot_gate`), on which the scan worker holds each fire of a trigger profile naming it — the server itself never pauses a scan or acts on a device. Runs headless (`geecs-interlocks serve`) and serves a read-only web page on the kit (port 8600); its configurations are edited in the configurator (tier `operator`). Fail-safe throughout: nothing heard yet, disconnected, silent, unarmed or unreadable is unsafe |
| `GEECS-LogTriage/` | Scan-log triage, stage 1 of an auto-debugger pipeline: walks a day's `scan.log` files, fingerprints and classifies the errors (bug candidate / config / hardware / operator) into a `TriageReport` JSON document; deterministic, no LLM, no GitHub writes — the `/triage` skill runs it |
| `GeecsScanner/` | The web scanner console (FastAPI, port 8300 on the worker host): submit, watch and stop scans from a browser over `geecs_bluesky.qs_client` — the third surface on the GEECS surface kit and the operator front end (it replaced the PySide6 GEECS-Console, deleted 2026-09-14). A service layer (`geecs_scanner.service`: pure Python, every answer a Pydantic model) under a JSON API + an SSE stream that reduces the worker's pickled document stream to JSON; a `--demo` manager for development (#869) |
| `GEECS-DataPortal/` | Scan-browsing web service (FastAPI, port 8200 on the worker host), read-only except explicit ScanAnalysis runs from its Analysis tab, the logbook send and the Plot tab's settings sets: day → scan → metadata/scalar plots/images in any browser, over the `ScanCatalog` layer in GEECS-Data-Utils. Its Plot and Images tabs are GEECSplotter's pages (`geecs_portal/plotter/`, mounted at `/plot`; GeecsPlotter folded in and was deleted, 2026-10-29), opening a browser tab at start (`--browser`, `none` in the service unit) |
| `GeecsWebTheme/` | The shared look of every GEECS web surface, in two layers. `theme.css` settles **colour**: three themes (`bella` red/black, `laser` 532 nm green, `plasma` hydrogen Balmer), each light and dark, plus the picker. `kit.css` settles **everything else** — page shell, the three containers by role, one status vocabulary (`queued/running/ok/degraded/failed/unknown` + `agent`), controls, tables, the five pane states (incl. `stale` and `denied`), and the **overlay ladder** (`details` → inspector → drawer → `<dialog>` → route; take the lowest rung that fits). `kit.html` is its reference page, static beside the stylesheets so any host mounting it serves it at `<mount>/kit.html`. **Line plots** on every surface are Plotly through its `plot.js` template (tokens read at run time) and the one vendored `plotly-cartesian-<version>.min.js` beside it; images stay each surface's own. No runtime dependencies. Two rules it exists to enforce: surfaces style **through tokens, never with a literal colour**, and every kit rule is scoped to `.kit` so a surface adopts page by page — both pinned by its own tests, which walk every surface's templates too. **Read its `CLAUDE.md` before building a new web surface** |
| `GeecsLogbook/` | The logbook (successor to LogMaker4GoogleDocs): two books in one store — the **scans** book, a day-document view over scan folders, and the **ops** book, routine operations read by month — its own web service (`geecs-logbook`, port 8400, unit + `StateDirectory` of its own; the Data Portal links to it and no longer mounts it). A day is a **query**, not a document — no daily job, no template stamping. Derived scan facts are rendered per request and stored nowhere; human commentary lives in the unit's state directory and is mirrored as markdown into `{experiment}/logbook/`, a tree of its own outside the data tree. Notes cite each other by permalink (`/entry/{id}`), stored relative in the body so no mount prefix ever reaches the record |
| `GeecsScreens/` | Canopy Screen IR viewer and offline authoring preview. Canopy serves the live bundle. Both modes use the pinned runtime, facility widgets and GeecsWebTheme. |
| `GeecsControlRoom/` | The operator surfaces over Canopy (`Planning/operator_surfaces.md`): the experiment's home, the **Control Room**, and the **screens renderer** — a control GUI is a screen file in the configs repo (`<experiment>/screens/`) drawn by one renderer, never code per screen (`geecs-control-room`, port 8700). FastAPI + Jinja on the kit, plain JS, no build step. A client of Canopy, never part of it: live values from Hare's WebSocket with a display **read** key, verdicts from the GEECS module's device route, every write through the module's put route with the operator's name, sent once. A screen binds, groups, confirms and calls; it never computes. The device pages (`/device/<kind>/<name>`, one page per kind) are drawn the same way; a configured camera's raw display frames come directly from its host relay. Unmapped raw frames, camera lineout arrays, and a trace page's array over its axis (one page for every such device, its rail from the family's `panel`), and a live analysis's sample (its values named by the IOC, never the registry), which Hare does not carry, are read over Channel Access by this server (aioca), read only, at the PVs the module's device route names |
| `GeecsConfigurator/` | One editor over every GEECS-Schemas document in the configs repo (`geecs-configurator`, port 8800; the arc's record is #1307): every file kind drawn from its schema by the theme's `form.js`, validated, diffed, and saved as its **tier** says (operator: a commit to main as the operator; maintainer: a pull request) through a GitHub App, over a bare repository whose live checkout (accepted main only, behind a validation gate) is the Linux services' configs root and which fast-forwards the share's clone; the consumers' own dry runs before a save and applies after (the worker's reopen, the archiver's onboard); copy, delete and create from blank; setups captured, diffed and applied through the scanner; the embedded editor (`embed.js`) the scanner, the portal and the Control Room open. One box owns its experiments. A thin HTTP client of the other services, imported by nothing |
| `LogMaker4GoogleDocs/` | Google Docs/Drive API wrapper for automated experiment logs — being replaced by `GeecsLogbook/` |

Each subpackage has its own `CLAUDE.md` with deep architectural detail.

The native EPICS IOCs GEECS drives directly — their instances, the
decisions they follow, the device catalogue, the simulators and the
hardware-test runbooks — live in the private repo `GEECS-BELLA/geecs-epics`;
its `CLAUDE.md` is the entry point. This repo holds the GEECS side: the
registry schema (`geecs_schemas.epics`), GeecsBluesky's `NativeCamera` and
its design note `NATIVE_DEVICES.md`, GeecsControlRoom's device pages, and
the gateway and archiver tooling a migration runs. Cite that repo by name and path; copy no host
names, accounts or device addresses from it (an IOC host's CA address is a
facility value like any other: § "Facility values have one home").

The published mkdocs site lives under `docs/` and also has its own
`CLAUDE.md` covering documentation conventions — content organisation,
build commands, the headless-screenshot workflow for GUI pages, and
notebook hygiene constraints. Read it whenever you touch anything under
`docs/`.

## Where a fact goes

Each fact has one home. Before writing one down, find its row. A fact
found wrong is corrected in its home by a PR, in the same session
(`CONTRIBUTING.md` § "Rules with incident history").

| What | Home |
|---|---|
| A rule for this repo's code or workflow | this file (cross-package) or the owning package's `CLAUDE.md` |
| A working norm: review, PRs, GitHub conduct, what to delete | `CONTRIBUTING.md`, the one copy for every GEECS-BELLA repo, imported below |
| A general GEECS, EPICS or Bluesky fact: DB semantics, PV naming, the data layout, the scan-mode protocol | the owning package's `CLAUDE.md`, its contract file, or `docs/` |
| A facility fact: the current value of a host, address or account, a device's behaviour at a site, a site runbook, an incident on a host | the private `geecs-epics` repo: its `CLAUDE.md` is the entry point and its `docs/index.md` maps each fact to its page. This repo keeps the reference deployment's picture and examples (`docs/platform/fleet_map.md`, `deploy/site.env.example`; § "Facility values have one home") and the incidents behind its own rules (`CONTRIBUTING.md` § "Rules with incident history"), and corrects them when the fleet moves |
| A facility value a program reads | `config.ini` or `site.env` (same section) |
| The derivation of a rule, the "why" | the PR body and git history; the invariant itself in the docstring (`CONTRIBUTING.md` § "Planning/") |
| The state of an arc: what moved, what is owed, which PR is open | the arc's tracking issue (`CONTRIBUTING.md` § "GitHub conduct") — not a doc, not agent memory |

Agent memory holds pointers and the "why" behind a correction, never the
only copy of a fact. The admission test for writing a fact anywhere: a
second session would need it **and** it will still be true in a month;
otherwise it is state and belongs on the issue.

How a session here loads the private repo's map, and how to verify what
loaded: `CONTRIBUTING.md` § "Setup".

The working norms, imported so every session loads them:

@CONTRIBUTING.md

## Agent & Worktree Policy

`CLAUDE.md` files are the canonical agent/developer instructions for this
repository. `AGENTS.md` exists only as a Codex compatibility shim that points
Codex to the root and package-level `CLAUDE.md` files. Do not duplicate policy
between `AGENTS.md` and `CLAUDE.md`; update the relevant `CLAUDE.md` instead.
`CONTRIBUTING.md` holds the working norms (review, PRs, GitHub conduct,
what to delete) for every GEECS-BELLA repo and is imported into this file
(§ "Where a fact goes"), so a session loads one copy; this file keeps to
this repo's rules and pointers, and a norm is edited there, never
restated here.

Recurring workflows are encoded as repo-checked skills under
`.claude/skills/<name>/SKILL.md`: `/land` (the PR ritual), `/check`
(lint + tests the way CI runs them, via `scripts/check.sh`), `/triage`
(scan-log error triage), `/scan-audit` (scan timing/cadence analysis),
`/env-doctor` (per-package Poetry env fixups), `/lab-status` (bounded
reachability probes), `/fleet-status` (observed deployed-fleet picture:
host → service → checkout/branch/commit/version), `/package-tidy` (tidy
one package's layout and prose, behaviour unchanged). Each skill's frontmatter
`description` carries its trigger symptoms so sessions pull the skill in
on their own — keep those descriptions current when a skill changes.
Prefer invoking/updating a skill over re-deriving its workflow in a
session. Facts owned elsewhere (e.g. the branch topology, which lives in
`CONTRIBUTING.md`) are referenced from skills, never copied into them.

Worktrees should live **inside** the main checkout at `.claude/worktrees/`,
under stable names that describe the intended feature or fix — for example
`.claude/worktrees/pulse-duration-jitter/`,
`.claude/worktrees/interlock-suggestions/`, or
`.claude/worktrees/docs-apps-tab/`. The `.claude/worktrees/` path is
`.gitignore`d so worktree contents never pollute the main clone's git status
or staging area.

This is a deliberate reversal of an earlier policy that put worktrees as
siblings of the main clone (`GEECS-Plugins-feature-name/`). In practice the
sibling layout required agents to `cd` outside the project root constantly,
which triggers permission prompts on macOS and Linux sandboxes for every
command — enough friction to be a real drag on iteration. Living under
`.claude/worktrees/` keeps every command rooted inside the project tree the
agent already has permission to operate on.

Do not create worktrees in the repository root itself, inside subpackages
(e.g. `ScanAnalysis/.claude/worktrees/`), or in random tmp locations. The
canonical location is `<repo-root>/.claude/worktrees/<feature-name>/`.

**Always start Claude sessions with the repo root as the working directory.**
When Claude Code is configured to spawn a session worktree, it places the
worktree relative to wherever the session was launched from. Launching from
`<repo-root>/ScanAnalysis/` produces a worktree at
`ScanAnalysis/.claude/worktrees/<id>/`, not at `<repo-root>/.claude/worktrees/`.
The `**/.claude/worktrees/` pattern in `.gitignore` is a safety net for this
case, but the right fix is to launch from the repo root.

Remove worktrees after their PR is merged unless they are intentionally
long-lived for a distinct development stream.

**Lock files carry no checkout paths.** Poetry serializes the
geecs-bluesky extras as absolute `file://` URLs resolved from wherever
`poetry lock` runs — the maintainer's home path on a normal relock (a
public-repo hygiene breach, #753), a dangling path when locked from a
session worktree. The auto-fixing pre-commit hook `scrub-lock-paths`
(`scripts/scrub_lock_paths.py`) normalizes every such URL to
`file:///GEECS-Plugins/<Package>` — inert at install time, because the
locked package carries its own lock-relative source url — and
`scripts/commit.sh` re-stages the fix, so relocking from any checkout,
worktrees included, commits clean; `poetry-lock-no-worktree-paths` is the
backstop that rejects a surviving `.claude/worktrees/`, `file:///Users/`
or `file:///home/`. Never hand-edit those URLs to a bare name or a
relative `file:../` form: `file:../` silently installs nothing, and while
a hand-substituted bare name installed fine in the #753 experiments, the
bare form is what Poetry's PEP 621 extras emit — and there a consumer
activating the extra resolved the name to **PyPI** (`geecs-data-utils` is
a live PyPI name). The hook keeps the one form verified in both
experiments.

## Python & Tooling

- **Python:** `>=3.11, <3.12` across all packages — the integrated monorepo
  environment is Python 3.11 (the root project requires it). The exceptions:
  `LogMaker4GoogleDocs`, a standalone Google API wrapper with no GEECS deps,
  which keeps a looser `>=3.9` floor, and `GeecsCanopy`, `GEECS-Core` and
  `GEECS-Schemas`, which allow `<3.13` because GeecsCanopy installs into
  Canopy's Python 3.12 image (CI still runs 3.11)
- **Package manager:** Poetry — `poetry install` at the repo root installs the
  main dev environment. Each subpackage can also be installed standalone.
- **Linting:** `ruff` (replaces flake8/isort) + `pydocstyle` (numpy convention)
- **Type checking:** `pyright` (basic) over the leaf packages in `[tool.pyright]`
  (GEECS-Core, GEECS-Schemas, both gateways); `scripts/check.sh` and the
  pre-commit workflow's `pyright` job run it on every PR
  + `import-linter` (`.importlinter` holds the dependency graph below as
  contracts; `python scripts/lint_imports.py` checks every package's imports
  against it from sources alone, and runs as the `import-contracts`
  pre-commit hook)
- **Quality ratchet:** `scripts/quality_scoreboard.py` prints the debt
  scoreboard (complexity-baseline `noqa` stamps, other `noqa` lines, `Any`
  annotations, functions over 80 lines, pyright coverage); the stamp and
  `noqa` counts only go down — `--check` (in `scripts/check.sh` and CI's
  `doc-audit` workflow) fails when either exceeds
  `scripts/quality_baseline.json`, and a PR that lowers them re-strikes the
  baseline with `--update`
- **Pre-commit hooks:** ruff, ruff-format, pydocstyle, check-yaml, check-json,
  check-ast, import-contracts — run automatically on commit. The auto-fixing hooks rewrite files
  during the commit, which aborts that commit ("files were modified by this
  hook") so you re-stage and retry — and on *merge* commits triggers a
  stash/restore conflict that can silently abort. Use **`scripts/commit.sh -m
  "..."`** (after `git add`): it applies the auto-fixes first, re-stages them,
  then commits, so the commit succeeds on the first try. Any `git commit` args
  pass through.
- **Docs:** MkDocs (root `pyproject.toml`) — `mkdocs serve` from repo root

## Code Style Conventions

- **Docstrings:** NumPy convention (see `pydocstyle convention = "numpy"` in
  root `pyproject.toml`)
- **Type hints:** Required on all public methods/functions
- **Imports:** `ruff` enforces ordering — don't fight it, let the hook fix it
- **No `Any` without comment** — free-form dicts should be Pydantic models
  wherever feasible
- **Pydantic v2** throughout — use `model_validate()`, `model_dump()`,
  `model_fields`; avoid v1 patterns like `.dict()` or `.parse_obj()`

## Package Dependency Graph

Arrows read **"depends on / imports"** — `X → Y` means X imports Y. Verified
against each package's `[tool.poetry.dependencies]` (intra-repo path deps).

```
GEECS-Data-Utils     →  (no intra-repo deps — foundational data layer)
LogMaker4GoogleDocs  →  (no intra-repo deps — pure Google API wrapper)
GEECS-Schemas        →  (no intra-repo deps — Pydantic/GEST config vocabulary)

GEECS-Analysis       →  GEECS-Data-Utils (Frame/Axis, no input readers in the core),
                        GEECS-Schemas (the v3 recipe document it binds to its
                        registry, the FigureStyle its FigureSpec extends, the
                        summary kinds' option models)
GEECS-Core           →  (no intra-repo deps — the GEECS access library:
                        transport, DB, PV naming, exceptions, fake server)
GeecsArchiver        →  GEECS-Core (GeecsDb, pv_naming, the variable-type
                        rule — the archive set is derived with the gateway's
                        own three DB queries; native_device_prefix),
                        GEECS-Schemas (ArchivePolicy, DerivedChannels, and
                        for the registry pass NativeDevices, PanelDevices,
                        the family files). Never the gateway's code: the
                        appliance is a CA client of it, and the never-
                        connected check is the drift alarm between the two
GeecsCanopy          →  GEECS-Core (pv_naming, configs_repo; GeecsDb in
                        the transitional gateway source alone), GEECS-Schemas
                        (NativeDevices, PanelDevices, the family files) —
                        Canopy itself is the host process, imported lazily,
                        never a dependency. Never GeecsBluesky or the portal
GeecsCAGateway       →  GEECS-Core (the access library it serves over CA),
                        GEECS-Schemas (schema-only vocabulary for optional
                        derived-channel overlays)
GEECS-Interlocks     →  GEECS-Core (client.GeecsDevice for the device
                        subscriptions, configs_repo for the configurations,
                        shot_gate for the gate port's frame),
                        GEECS-Schemas (InterlockSet and its condition
                        kinds), GeecsWebTheme (web extra — the read-only
                        page's kit and glue). Imports nothing else: it
                        reports, never acts (the `interlocks-edges`
                        import contract) — Master Control decides what a
                        trip stops, and the scan worker holds its own fires
                        on the gate port (GeecsBluesky reads the same
                        geecs_core.shot_gate frame; neither imports the
                        other)
GEECS-LogTriage      →  GEECS-Data-Utils (ScanPaths and the scan_log_loader
                        it fingerprints) — the /triage skill's engine
GeecsPvaGateway      →  GEECS-Core (transport, DB, pv_naming, the DB
                        variable-type rule), GEECS-Data-Utils (IMAQ decode)
                        — the distributed PVA image server on the camera
                        servers
GeecsLiveAnalysis    →  GEECS-Analysis (compile_document, analyze_compiled:
                        the scan's own call on each live frame),
                        GEECS-Schemas (load_analysis_document),
                        GEECS-Data-Utils (ShotMeta) — never ScanAnalysis,
                        Core or a surface (`live-analysis-edges`);
                        consumed as PVs, nothing imports it
GeecsFrameRelay      →  (no intra-repo deps — the `frame-relay-edges`
                        import contract: its image builds from its own
                        folder; consumed over HTTP by FRAME_CONTRACT.md)
GeecsBluesky         →  GEECS-Data-Utils, GEECS-Core, GEECS-Schemas
                        (+ GEECS-Analysis/xopt, optional via the
                        `optimize` extra — the native ask/tell and live measurement
                        stack in geecs_bluesky.optimization;
                        + bluesky-queueserver-api, optional via the
                        `qs-client` extra — geecs_bluesky.qs_client, the
                        RE Manager client every queue client uses)
GEECS-DataPortal     →  GEECS-Data-Utils (tiled extra — the ScanCatalog
                        seam + the shared browser helpers; the scan
                        browser of the suite — never imports the scanner
                        or tiled directly),
                        GEECS-Analysis (the plot pages' numerics: the
                        curve fits, the image clean-ups and the
                        background step; and the core that processes
                        and previews recipes), GEECS-Schemas (the
                        analysis documents' schema and validate the
                        configurator asks over HTTP; the logbook's
                        EntryCreate body the plot send builds)
                        (+ ScanAnalysis, optional via the `analysis`
                        extra — the recipe preview and the Analysis
                        tab's direct ScanAnalyzer runs),
                        GeecsWebTheme (the shared palette; the portal
                        mounts it at /theme, and the run page's embedded
                        configurator editor loads kit.js and form.js
                        from it). Never imports GeecsLogbook
                        — the logbook is a peer service reached over HTTP
                        alone (--logbook-url): the run page links to it,
                        and the Plot tab POSTs a rendered plot into the
                        scan's entry through its public API.
                        GeecsAnalysisWorker and GeecsLogbook are path
                        deps in the optional `contract` group (never
                        installed on a service host): the contract tests
                        mount their FastAPI apps in process, so a route
                        change there fails the portal's suite in the
                        same PR
GeecsWebTheme        →  (no intra-repo deps — stylesheets, small
                        scripts (plot.js, the one Plotly template),
                        the vendored Plotly bundle and a path helper; fastapi + jinja2 only
                        via the `web` extra, for geecs_web_theme.web, the
                        one copy of the forwarded-prefix middleware, the
                        /theme mount and the `root` templates factory
                        every FastAPI surface shares. Everything
                        web-facing depends on it; it depends on nothing
                        in the repo, which is why it is its own package
                        rather than living inside the portal. Carries
                        BOTH the colour tokens and the layout kit, so a
                        new surface inherits the shell, the status words
                        and the overlay ladder instead of inventing a
                        fourth set)
GeecsLogbook         →  GEECS-Data-Utils (ScanPaths only — it reads scan
                        folders and nothing else), GEECS-Schemas (the
                        LogEntry document and its payload union, the
                        EntryCreate body its create route validates),
                        GeecsWebTheme (web extra — the theme it mounts at
                        /theme itself and the shared FastAPI glue:
                        forwarded-prefix middleware, the `root` templates
                        factory) — its own service (geecs-logbook, :8400),
                        a peer VIEW LAYER of GEECS-DataPortal. Never
                        imports the portal, ScanAnalysis, or anything
                        Bluesky
GeecsScreens         →  GeecsWebTheme (shell colours), GEECS-Schemas (Screen IR profile), Canopy (live HTTP and WebSocket APIs)
GeecsControlRoom     →  GEECS-Schemas (the screen document, the family
                        files, PanelDevices), GeecsWebTheme (web extra) —
                        an HTTP and WebSocket client of Canopy (Hare) and
                        of the GEECS module (/geecs), consumed as
                        SERVICES; and a CA client (aioca) of the IOCs for a
                        camera's frame URL and arrays, read only, at the
                        PVs the module names (the host reaches the IOCs'
                        CA and MJPEG ports; EPICS_CA_* from site.env).
                        Never imports GeecsCanopy, GEECS-Core,
                        GeecsBluesky, the scanner, the portal or the
                        logbook. GeecsCanopy is a DEV-ONLY
                        path dep: the contract test drives the module's
                        own routes in process (geecs_canopy.testing).
                        GeecsScanner is a path dep in the optional
                        `contract` group (never installed on a service
                        host): the strip's contract test mounts its app
                        in process
GeecsConfigurator    →  GEECS-Schemas (the registry, the models, the tiers,
                        the storage table), GEECS-Core (configs_repo for
                        the root; never GeecsDb), GeecsWebTheme (web extra:
                        the kit, form.js, the glue). Every other service it
                        asks over HTTP; nothing imports it
ScanAnalysis         →  GEECS-Data-Utils, GEECS-Analysis, GEECS-Schemas
                        (no web code: the analysis documents are edited
                        in the configurator, checked and previewed by
                        the portal, and the analysis worker's HTTP API
                        is GeecsAnalysisWorker's)
GeecsAnalysisWorker  →  ScanAnalysis (the job runner, the group loader
                        and the task queue: scan_analysis.worker) — the
                        HTTP API and the scan-analysis-worker command
                        over it, fastapi + uvicorn. Its clients (the
                        portal's day page) reach it over HTTP alone;
                        nothing imports it at runtime; the portal's
                        contract tests mount its app
GEECS-MCP            →  (NO runtime intra-repo edge — the
                        `mcp-is-a-client` import contract: an httpx
                        client of GeecsScanner's, GEECS-DataPortal's and
                        GeecsLogbook's HTTP APIs, consumed as SERVICES.)
                        GeecsScanner, GEECS-DataPortal and GeecsLogbook
                        are DEV-ONLY path deps: the contract
                        tests mount their FastAPI apps in process, so a
                        route change there fails the MCP leg in the same
                        PR.  Never imports engine internals; gates no
                        merge until it is the deployed entry point
GeecsScanner         →  GeecsBluesky (qs-client + ca extras — the queue
                        client, expand_preset, the preflight, the configs
                        resolver, plan_names), GEECS-Schemas (Preset,
                        ScanVariables, SubmissionRecord), GEECS-Core
                        (GeecsDb for the settables list, pv_naming for
                        the readback PV — declared directly, not ridden
                        as a transitive of GeecsBluesky), GeecsWebTheme
                        (the kit, served at /theme by this process) — a
                        peer CLIENT of the queueserver, same standing as
                        the console it replaced; never imports the portal,
                        the logbook, GEECS-MCP, or engine internals
                        (scan execution is remote: the scanner submits to
                        GeecsBluesky's queueserver worker through
                        geecs_bluesky.qs_client — the `qs-client` extra;
                        the optimization stack's heavy deps install
                        worker-side via GeecsBluesky's `optimize` extra —
                        the scanner ships none)
```

`GEECS-Core` is the GEECS access library: the UDP/TCP wire protocol, the
experiment DB, the PV naming contract, and the exception tree. The gateways
build their servers on it; GeecsBluesky and GeecsScanner import its library
parts (`GeecsDb`, `pv_naming`, wire-level exceptions) and consume the CA
gateway purely as a *service* (the PVs, via stock ophyd-async EPICS
signals) — nothing imports the gateway's code; the DB variable-type rule
both gateways and GeecsBluesky share lives in `geecs_core.db.variable_types`.

`GEECS-Data-Utils` is the foundational layer — everything depends on it and it
depends on nothing else in the repo. `GeecsScanner` sits at the top of the
DAQ side. `GEECS-Analysis` (the analysis core) and `ScanAnalysis` are the most
actively developed analysis packages. `LogMaker4GoogleDocs` is a standalone legacy package; analysis no longer imports it.

## How Packages Are Used Together (Typical Analysis Flow)

1. **GeecsScanner** (via **GeecsBluesky**'s queueserver worker) runs a scan →
   writes per-shot data files to a date-structured folder on the data server
   (the legacy GEECS-Scanner-GUI — tag `legacy-scanner-final` — wrote the
   same layout)
2. **GEECS-Data-Utils** `ScanPaths` / `ScanData` resolves the folder, loads
   scalar summary data from s-files or TDMS
3. **GEECS-Analysis** compiles the recipe (steps, measure, summaries) and
   measures each shot's frame → a `Measurement` (scalars + processed frame)
4. **ScanAnalysis** `CoreScanAnalyzer` runs that recipe over the scan
   (`create_scan_analyzer`), persists the scalars, folds the per-shot
   results into averages/bins and writes the products and summary figures
   (the legacy `Array1D`/`Array2DScanAnalyzer` wrappers around ImageAnalysis
   were retired 2026-10-16 — tag `legacy-analysis-final`)
5. The **Data Portal** displays saved results; analysis is explicitly requested
   there, a scan at a time from its Analysis tab or a day at a time
   through the analysis worker. Nothing watches by default: the worker
   watches a day for new scans only once an operator starts a watch from
   the day page, and a restart ends it. LiveWatch and Google Docs uploads
   are retired.

## GEECS Data Folder Convention

```
{base_path}/{experiment}/Y{YYYY}/{MM-Month}/{YY_MMDD}/
  ├── scans/
  │   └── Scan{NNN}/
  │       ├── Scan{NNN}.tdms
  │       ├── ScanDataScan{NNN}.txt    (scanner-written scalar summary)
  │       ├── ScanDataScan{NNN}-<stream>.parquet  (the Tiled writer's table per event stream, registered in Tiled)
  │       ├── ScanInfoScan{NNN}.ini    (scan metadata)
  │       ├── <device>/...             (raw per-shot data)
  │       └── analysis_status/         (ScanAnalysis task queue YAML files)
  ├── ECS Live dumps/
  │   └── Scan{N}.txt                  (every settable at the scan's start, N unpadded;
  │                                      the scanner's opt-in ECS live dump)
  └── analysis/
      ├── s{NNN}.txt                   (watched s-file copy)
      └── Scan{NNN}/...                (analysis output tree)
```

`base_path` is typically a network drive (Windows: `Z:/data`, Linux/Mac: mounted
equivalent). Resolved by `GeecsPathsConfig` from `~/.config/geecs_python_api/config.ini`.
The one exception: `[Paths] data_root_experiment = <name>` puts that experiment's
`Y{YYYY}` folders directly in `base_path`, with no `{experiment}/` segment.

## Deleted legacy packages

`GEECS-PythonAPI` (legacy TCP device layer) and `GEECS-Scanner-GUI` (legacy
PyQt5 DAQ front-end) were **deleted from `dev`** at the end of the geecs-core
arc. Their successors: `geecs_core.client.GeecsDevice` for device
get/set/subscribe, `GeecsScanner` + `GeecsBluesky` for scans, and
`geecs_bluesky.optimization` for the Xopt stack. Their final state is
preserved at the tag `legacy-scanner-final` (the M6 cutover merged the
vision line into `master`, 2026-08-20); never adopt them in new code. The
`~/.config/geecs_python_api/config.ini`
path they named is a permanent fleet contract and deliberately keeps its
name (see `GEECS-Core/DESIGN.md`).

`GEECS-Console` (the greenfield PySide6 operator console that succeeded
the Scanner GUI) was **deleted 2026-09-14** as the closing PR of the web
scanner arc (#869): on the native
Bluesky rebuild its submit path called verbs the rebuilt queue client no
longer has, and `GeecsScanner` — the web scanner console — is its
replacement. Its final state is preserved at the tag
`geecs-console-v0.32.1-final`; never adopt it in new code. The
`geecs_bluesky.qs_client` seam, the surface kit and the scanner's service
layer carry everything of it that survived.

`ImageAnalysis` (the per-image analyzer package, with the repo-root
`image_analysis_configs/` tree and its mkdocs pages) was **deleted
2026-10-16** in the v2 deletion arc (#1039). Its final state is preserved
at the tag `legacy-analysis-final`; never adopt it in new code. Its
successors: GEECS-Analysis's algorithms, steps and measures for per-image
analysis, and `ScanAnalysis/scan_analysis/services/` for the vendor
launchers (FROG.dll's `FrogDllRetrieval`, WaveKit's `HasoWaveKit`, the
`geecs-wavekit-doctor` script).

`GeecsPlotter` (GEECSplotter as a standalone web app) was **deleted
2026-10-29**, once the Data Portal carried everything it did: its pages
are the portal's `/plot/` and `/plot/images`, its rules the portal's
`CLAUDE.md`. Never re-create it as a separate package.

`GeecsPanels` was **deleted 2026-11-06** as slice 6 of the device-pages
arc: the prototype device panels, a browser GUI per native-device kind
(camera, scope, motor, supply) with its own CA client, run from a laptop
over the VPN on port 8500 and never deployed on the services box. Its final
state is preserved at the tag `geecs-panels-v0.1.0-final`; never adopt it in new
code. Its successor: GeecsControlRoom's device pages (`/device/<kind>/<name>`:
the camera page, the trace page for scopes and spectrometers, the settables
page for motors, supplies and the GEECS DB devices), drawn over Canopy and
its GEECS module. The configs repo's `panel_devices.yaml` outlives it: it is
GEECS-Schemas' `PanelDevices` document, read by GeecsCanopy, GeecsControlRoom
and the archiver.

## Release & Versioning

Each package is versioned independently using **semantic versioning**:

| Digit | When to bump | Example |
|-------|-------------|---------|
| `0.0.x` patch | Bug fix, no behaviour or API change | `0.7.1 → 0.7.2` |
| `0.x.0` minor | New feature or meaningful behaviour change (backwards-compatible) | `0.7.1 → 0.8.0` |
| `1.0.0` major | Stable production API, deployed across multiple experiments | reserved |

The table says what **kind** of bump a release gets; it no longer says
**when**. A package is bumped **when it is deployed or tagged**, not per
PR — the fleet tooling reads the versions, so they stay, but an ordinary
PR touches neither `pyproject.toml`'s version nor `CHANGELOG.md`. Between
releases a PR is identified by its merge commit, which `/fleet-status`
already shows per host.

**At a deploy or tag** (once per package, in the PR or commit that cuts it):

1. `poetry version patch|minor|major` inside the package — the largest
   kind among the PRs being released
2. `scripts/release_notes.py <Package> --version <new>` prints the draft
   `CHANGELOG.md` entry: one bullet per merged PR that touched the package
   since its previous bump (from `gh pr list --state merged`). Edit it
   (group, cut noise, add the host deploy step) and paste it under the new
   version heading

Existing CHANGELOGs are not rewritten; the per-PR entries already there
stay as history.

Every package has a `CHANGELOG.md` following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format:
`GEECS-Analysis/`, `GEECS-Data-Utils/`, `ScanAnalysis/`,
`LogMaker4GoogleDocs/`, `GeecsBluesky/`, `GEECS-Core/`, `GeecsCAGateway/`,
`GeecsPvaGateway/`, `GEECS-Schemas/`, `GEECS-MCP/`, `GEECS-DataPortal/`,
`GEECS-Interlocks/`, `GEECS-LogTriage/`, `GeecsLogbook/`, `GeecsWebTheme/`, `GeecsScanner/`,
`GeecsArchiver/`, `GeecsCanopy/`, `GeecsControlRoom/`, `GeecsConfigurator/`,
`GeecsAnalysisWorker/`, `GeecsLiveAnalysis/`, `GeecsFrameRelay/`, `GeecsScreens/`
(`scripts/doc_audit.py` checks this list and the repository map above
against the packages on disk).

Git tags (`geecs-scanner-v0.8.0` style) are cut at **milestones** — a state
deployed across experiments or one we may need to reproduce (e.g. the
access-layer landing, 2026-07-06) — not on every merge. The per-package
`CHANGELOG.md` + `pyproject.toml` versions, bumped at each deploy, are
the routine record. Two exceptions, each released by its tag, since a tag
on master is what publishes its image: GeecsLiveAnalysis
(`geecs-live-analysis-v<version>`, `.github/workflows/live-analysis-image.yml`)
and GeecsFrameRelay (`geecs-frame-relay-v<version>`,
`.github/workflows/frame-relay-image.yml`); the steps and the digest pin are
each README's § Deploy.

## Cross-package invariants

These are load-bearing rules that hold across multiple packages. Violating them
has caused real production incidents; the consequences aren't abstract.

### Analysis code is a consumer of scan folders, never a producer

Only the **scanner side** (concretely `claim_scan_number`
in GeecsBluesky's `plans/claim_scan.py`, on every scan entry point)
brings new `scans/ScanNNN/` folders into existence. Everything else — all of
GEECS-Analysis, ScanAnalysis, LogMaker4GoogleDocs, every offline analyzer —
must treat the scan folder as preexisting and refuse to auto-create it.

Concretely, this means analysis-side code must **not**:

- Call `ScanPaths(read_mode=False)` — the create-if-missing path is reserved
  for scanner-side callers
- Use `Path.mkdir(parents=True, ...)` on any path that traverses up through
  `scans/ScanNNN/`. Output subdirectories inside an existing scan folder
  should use `mkdir(exist_ok=True)` only (no `parents=True`)
- Recover from a missing scan folder by creating it — log loudly and skip
  or raise, so the absence is surfaced rather than papered over. Do not try
  to force a `failed` / `no_data` task status into `scans/ScanNNN/analysis_status/`
  when the scan folder itself is absent; that status location lives inside the
  folder analysis code must not create.

**Why this matters:** silently creating a scan folder that *appears* missing —
when really it's just briefly invisible due to an SMB visibility blip, a
permissions glitch, or a snapshot/AV operation on the share — plants an empty
directory entry at the scan path. When the transient resolves, the underlying
data has been orphaned: there is now a different `ScanNNN/` at that path, and
the recovery operation that would have restored the original contents either
silently fails or overwrites the wrong target. We've shipped this failure mode
in production. Don't reintroduce it.

The rule is pinned by tests:

- `ScanAnalysis/tests/test_task_queue.py::TestScanFolderCreationInvariant`
- `GEECS-Data-Utils/tests/test_scan_paths_create_invariant.py`
- `GEECS-Data-Utils/tests/test_himg_stack.py::TestRefusals::test_a_missing_folder_is_never_created`
  and `ScanAnalysis/tests/test_himg_kinds.py::TestConvert::test_missing_device_folder_is_no_data_and_stays_missing`
  — the `.himg` → capture-stack converter, the second analysis-side writer
  into an existing `scans/ScanNNN/<device>/` folder after the FROG per-shot
  sidecar (one file, no directory; ScanAnalysis's CLAUDE.md lists both)
- `GEECS-Data-Utils/tests/test_himg_compact.py::TestCompact::test_touches_only_the_device_folder`
  — the one deliberate exception to "analysis only adds files": the
  `.himg` compaction kinds (`himg_compact` deletes a device's verified
  `.himg` sources after every frame is checked against its stack;
  `himg_restore` rewrites them byte-identically) delete and rewrite files
  inside one existing `scans/ScanNNN/<device>/` folder, never a directory,
  guarded in `geecs_data_utils.io.himg_compact` (refuse while the scan may
  still be written, verify before any delete) and, in the Data Portal,
  behind the `destructive` spec flag's typed-scan-number confirmation
- `GeecsLogbook/tests/test_scan_reader.py::TestScanFolderCreationInvariant`
- `ScanAnalysis/tests/test_core_magspec.py::test_the_writer_never_creates_a_scan_folder`
  — a measure's sibling outputs (the magspec `-interp` / `-interpSpec`
  folders beside the device's raw folder): the suffix folder is the one
  directory created, never the scan folder
- `.importlinter`'s `data-utils-testing-is-test-only` contract — no
  production module imports `geecs_data_utils.testing`, the tests' scan-folder
  builder (`make_scan_folder`)

Each package's CLAUDE.md restates this rule with package-specific guidance for
adding new analyzers/writers.

### Facility values have one home

A facility-specific value — experiment name, gateway address, serving
interface, timezone, data-share mount, configs-repo path, service
account, checkout root — lives in exactly one of two places: the client
`~/.config/geecs_python_api/config.ini`, or the service host's
`/etc/geecs/site.env` (rendered into the unit files by
`deploy/render_units.sh`, consumed by `deploy/bootstrap_host.sh`). Committed
files carry such values only as **examples or placeholders**: the unit
templates use `@PLACEHOLDER@` holes (systemd cannot expand variables in
`WorkingDirectory=`/`User=`/the exec path) and `${VARIABLE}` arguments;
docstrings and `deploy/site.env.example` show HTU values labeled as the
reference deployment; per-experiment *code* lives in
`analyzers/<Experiment>/` packages, which is a different mechanism.

**Why this matters:** the fleet is being stood up on a new services box
and will be recreated at other GEECS facilities (different networks, or
a different DB host on the same one). Every literal `192.168.6.14`,
`Undulator`, `/home/<account>`, or `America/Los_Angeles` baked into a
unit, a script, or a default argument is a fork the next site has to
find by failure. The contract page is `docs/platform/site_profile.md`;
`/land`'s scope check flags new lab literals outside the allowed places.

The rule binds **new** units, scripts, and defaults, and the existing
ones were cleaned up in 2026-09 (the PVA fleet roster comes from the DB
with the deployed set in `config.ini [pva] addr_list`; timezone defaults
are the host's zone; no default experiment in code). The remaining legacy Google-side timezone in
`apps_script/Code.gs` belongs to the standalone LogMaker package.

## Known debt we have deliberately deferred

Items below are *known* and *intentionally not being fixed right now*. If you
look at them and think "this is bad, let me fix it" — please don't. The
deferral is deliberate; the rationale is below. If you encounter a feature
request whose natural scope overlaps one of these, that's the right time to
revisit. Speculative cleanup is not.

- **`extras/` is a legacy dump pending pruning** — ~26 MB of unrelated
  one-off projects and third-party snapshots. Never build there, never cite
  its contents as reference implementations, and don't prune it
  opportunistically: what's still load-bearing needs the owner's judgment.

- **`LogMaker4GoogleDocs` is being replaced, not refactored.** It works in
  production (Google Doc log uploads) and is optional everywhere, but don't
  extend it or use it as a style reference. Its successor is
  `GeecsLogbook/`, being built in phases; LogMaker stays in place and
  untouched until that arc can carry the Google Doc export, at which point
  it is deleted rather than tidied.
  Analysis no longer depends on this package; LiveWatch and its Google Doc
  lookup helpers have been retired.

If you find yourself adding to this list, consider whether you're capturing
real institutional knowledge or accumulating procrastination. Both are
possible.
