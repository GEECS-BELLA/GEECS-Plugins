# GEECS-Plugins — Developer Context for Claude

This is the monorepo for BELLA beamline data acquisition, analysis, and logging
tooling. Python packages use **Poetry**. The GeecsScreens frontend uses pnpm.

## Organization

- **Access.** GEECS-Core is the access library (wire protocol, experiment
  DB, PV naming, the one error tree). Devices still on LabVIEW are served
  as PVs by GeecsCAGateway (scalars) and GeecsPvaGateway (images and
  arrays): transitional. Migrated devices are native EPICS IOCs serving
  their own PVs (below). GEECS-Schemas is the shared config vocabulary,
  the native-device registry (`geecs_schemas.epics`) included.
- **Acquisition.** GeecsBluesky is the scan engine; GeecsScanner is the
  operator's application for it.
- **Data & analysis.** GEECS-Data-Utils finds and reads scan data.
  GEECS-Analysis is the one analysis core: one recipe, run post-scan
  (ScanAnalysis, through GeecsAnalysisWorker for a day), previewed in the
  Data Portal, live on a device's stream (GeecsLiveAnalysis) and in the
  optimizer (GeecsBluesky's `optimize` extra).
- **Operator surfaces, two kinds.** *Applications* are FastAPI services on
  the GeecsWebTheme kit (GeecsScanner, GEECS-DataPortal, GeecsLogbook,
  GeecsConfigurator, the GEECS-Interlocks page): workflows over records,
  files and queues; GeecsScreens does not replace them. *Control views*
  are PV screens over Canopy (GeecsCanopy: the host and the `/geecs`
  module, the one write path) drawn by **GeecsScreens, the preferred route
  for new operator interfaces**; the Control Room's YAML screens are
  expected to move there. GeecsControlRoom stays the facility's front
  page and the device pages.
- **Platform.** `deploy/` (units, `site.env`), Canopy as host,
  GeecsArchiver (history), GEECS-Interlocks (software interlocks; reports
  verdicts, never acts).
- **Maintenance only.** GEECS-MCP (§ "Known debt").

## Repository Map

One line per package; its own `CLAUDE.md` holds the detail and the rules.
Operating the fleet (what runs where; deploying, restarting, checking or
troubleshooting a service) starts at `docs/platform/fleet_map.md`, whose
Runbook column is the runbook index, with `docs/platform/site_profile.md`
(what a site configures), `docs/web_services/` (the operator's view) and
`/fleet-status` (what is actually running).

| Package | Layer | Description |
|---|---|---|
| `GEECS-Core/` | access | The GEECS access library: UDP/TCP transport, experiment DB (`GeecsDb`), PV naming, the shot gate's frame, the `GeecsError` tree, the sync `GeecsDevice` client, `FakeGeecsServer`. Layering rules: its `DESIGN.md` |
| `GEECS-Schemas/` | access | Versioned Pydantic schemas for every registered kind (most are configs-repo documents): scan configs, the v3 `AnalysisRecipe` and `AnalysisGroup`, screens and Screen IR, `InterlockSet`, the native-device registry and family files, `LogEntry`, tiers; the docgen reference. No numerics |
| `GeecsCAGateway/` | access | caproto CA gateway serving LabVIEW devices' scalars as PVs (readback + `:SP`); transitional. Contract: `PV_CONTRACT.md` |
| `GeecsPvaGateway/` | access | pvAccess server on each camera host: LabVIEW images and arrays as NTNDArray PVs; non-scalars stay off the CA gateway. Transitional |
| `GeecsFrameRelay/` | access | One process on each camera host serving its cameras to viewers on the lab network directly: subscribes a camera's raw `PVA:OUTPUT` only while watched, renders each allowed form once per display period, caps streams and rate, refuses to start when the host's worst case does not fit its link. Contract: `FRAME_CONTRACT.md`; the Control Room's camera pages read their raw frames from it; imports nothing in the repo |
| `GeecsBluesky/` | acquisition | The scan engine, a native Bluesky application: `GeecsNamespace` devices (native ones included), the plans, `ShotControl`, the queueserver worker (`qserver/`), the Tiled writer, the `qs_client` |
| `GeecsScanner/` | acquisition | The web scanner console (`geecs-scanner`, :8300): submit, watch and stop scans over `geecs_bluesky.qs_client`; a pure-Python service layer under a JSON API + SSE |
| `GEECS-Data-Utils/` | data | Finds and reads scan data: `ScanPaths`, the `ScanCatalog` (Tiled/folder) seam, scalar and shot tables, binning, image/trace stack readers, `geecs-himg` |
| `GEECS-Analysis/` | analysis | The pure analysis core: recipes of coordinate-aware steps, a measure and summaries. Runners: ScanAnalysis, the portal's preview, GeecsLiveAnalysis, the optimizer |
| `ScanAnalysis/` | analysis | Post-scan analysis over a scan folder: task queue, `CoreScanAnalyzer`, products, the analysis worker's job runner (`scan_analysis.worker`). No web code |
| `GeecsAnalysisWorker/` | analysis | HTTP service (`scan-analysis-worker`, :8900) over ScanAnalysis' job runner: a day's analysis for the portal's day page. Starts idle; nothing imports it |
| `GeecsLiveAnalysis/` | analysis | Runs a GEECS-Analysis recipe on every frame of a device's PVA stream and serves the results as PVs (`geecs-live-analysis <instance.yaml>`). Contract: `PV_CONTRACT.md` |
| `GEECS-LogTriage/` | analysis | Deterministic scan-log error triage into a `TriageReport`; the `/triage` skill's engine |
| `GEECS-DataPortal/` | application | Scan browser (`geecs-data-portal`, :8200): day → scan → metadata, plots (`/plot`), images; read-only except explicit analysis runs, the logbook send and plot settings |
| `GeecsLogbook/` | application | The logbook (`geecs-logbook`, :8400): a scans book over scan folders and an ops book; a day is a query, not a document. Successor to LogMaker4GoogleDocs |
| `GeecsConfigurator/` | application | The one editor for configs-repo documents (`geecs-configurator`, :8800): drawn from the schema, validated, saved by tier through a GitHub App; imported by nothing |
| `GeecsWebTheme/` | surfaces (kit) | The look and layout kit of every web surface: colour tokens (`theme.css`), layout kit (`kit.css`), line plots, the camera canvas and relay client, the FastAPI glue. **Read its `CLAUDE.md` before building a web surface** |
| `GeecsCanopy/` | control | SLAC's Canopy as the display backend: the deploy recipe (pinned image), the Raccoon directory adapter and the GEECS module at `/geecs`, the one write path. Canopy is the host process, never a dependency |
| `GeecsScreens/` | control | PV control screens as Canopy Screen IR documents (pnpm/React): offline preview with fixtures and the live bundle Canopy serves. **The preferred route for new operator interfaces** |
| `GeecsControlRoom/` | control | The facility's front page, and the device pages, presets and setups over Canopy (`geecs-control-room`, :8700), and the YAML screen renderer; new control screens go to GeecsScreens |
| `GeecsArchiver/` | platform | The EPICS Archiver Appliance's deploy recipe and `geecs-archiver`, which derives the archive set (GEECS DB + native-device registry) and reconciles the appliance |
| `GEECS-Interlocks/` | platform | Software interlock server (`geecs-interlocks serve`): reports SAFE / WARNING to Master Control and the shot gate, never acts on devices; fail-safe; a web page with Arm and Reload (site-set port) |
| `GeecsTroubleshoot/` | platform | "What is wrong?" (`geecs-troubleshoot`, :8950): an operator picks a device, an IOC or a scanner and a problem, read-only checks run, the result is posted to the operations logbook. Reads over HTTP with GET alone; its one write is the entry |
| `GEECS-MCP/` | maintenance | **Maintenance only**: no new features until the foundational work is complete, but kept working. MCP server for AI agents, a thin HTTP client of the scanner, portal and logbook (`mcp-is-a-client`); its contract tests gate merges |
| `LogMaker4GoogleDocs/` | legacy | Google Docs/Drive log uploader, being replaced by `GeecsLogbook/`; don't extend |

The native EPICS IOCs GEECS drives directly — their instances, the
decisions they follow, the device catalogue, the simulators and the
hardware-test runbooks — live in the private repo `GEECS-BELLA/geecs-epics`;
its `CLAUDE.md` is the entry point. The two repos are coupled because an
IOC is only half of a device here: geecs-epics holds the IOCs and the
facility facts, and this repo holds everything they plug into — the
registry schema (`geecs_schemas.epics`) and the family files' roles,
GeecsBluesky's native devices (`NativeCamera`, its design note
`NATIVE_DEVICES.md`), GeecsCanopy's directory adapter, GeecsControlRoom's
device pages and GeecsScreens, GeecsArchiver's registry pass, GeecsLiveAnalysis,
and the gateway tooling a migration runs. A change to a registry role or
a family file lands here and is consumed there, and the reverse. Cite that
repo by name and path; copy no host names, accounts or device addresses
from it (an IOC host's CA address is a facility value like any other:
§ "Facility values have one home").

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
`.claude/skills/<name>/SKILL.md`: `/get-started` (newcomer onboarding),
`/land` (the PR ritual), `/check`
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
- **GeecsScreens:** Node + pnpm (`pnpm check`, `pnpm test`; `AUTHORING.md`),
  tested by CI's `operator-screens.yml`; outside import-linter, which checks
  Python imports only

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
                        scripts (plot.js for line plots, frame-viewer.js and frame_relay_client.js for camera images),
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
GeecsLogbook         →  GEECS-Data-Utils (ScanPaths, scan_info and the
                        s-file helpers — it reads scan folders and
                        nothing else), GEECS-Schemas (the
                        LogEntry document and its payload union, the
                        EntryCreate body its create route validates),
                        GeecsWebTheme (web extra — the theme it mounts at
                        /theme itself and the shared FastAPI glue:
                        forwarded-prefix middleware, the `root` templates
                        factory) — its own service (geecs-logbook, :8400),
                        a peer VIEW LAYER of GEECS-DataPortal. Never
                        imports the portal, ScanAnalysis, or anything
                        Bluesky; it reaches the portal over HTTP alone
                        (--portal-url: the scan card's type picker asks
                        it to post a scan type's plots), and the portal's
                        tests mount both apps for that contract
GeecsScreens         →  GeecsWebTheme (shell colours, decoded image display and browser relay client), GEECS-Schemas (Screen
                        IR profile), Canopy (live HTTP and WebSocket APIs)
                        — JS imports and file reads, which Python's
                        import-linter does not see
GeecsControlRoom     →  GEECS-Schemas (the screen document, the family
                        files, PanelDevices), GeecsWebTheme (web extra) —
                        an HTTP and WebSocket client of Canopy (Hare) and
                        of the GEECS module (/geecs), consumed as
                        SERVICES; and a CA client (aioca) of the IOCs for camera
                        plot arrays, traces and live analysis samples, read only,
                        at the PVs the module names (EPICS_CA_* from site.env).
                        Camera pixels travel directly from camera host to browser.
                        Never imports GeecsCanopy, GEECS-Core,
                        GeecsBluesky, the scanner, the portal or the
                        logbook. GeecsCanopy is a DEV-ONLY
                        path dep: the contract test drives the module's
                        own routes in process (geecs_canopy.testing).
                        GeecsScanner is a path dep in the optional
                        `contract` group (never installed on a service
                        host): the home's contract test mounts its app
                        in process
GeecsConfigurator    →  GEECS-Schemas (the registry, the models, the tiers,
                        the storage table), GEECS-Core (configs_repo for
                        the root; never GeecsDb), GeecsWebTheme (web extra:
                        the kit, form.js, the glue). Every other service it
                        asks over HTTP; nothing imports it. GeecsScanner,
                        GEECS-DataPortal and GeecsCanopy are DEV-ONLY path
                        deps: the contract tests mount their apps in process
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
GeecsTroubleshoot    →  GEECS-Schemas (the device registry, the entry
                        shape), GeecsWebTheme. Every other service (the
                        Control Room, the scanner, the logbook) is read
                        over HTTP; GeecsLogbook is a DEV-ONLY path dep
                        for its contract test (`troubleshoot-edges`)
GEECS-MCP            →  (NO runtime intra-repo edge — the
                        `mcp-is-a-client` import contract: an httpx
                        client of GeecsScanner's, GEECS-DataPortal's and
                        GeecsLogbook's HTTP APIs, consumed as SERVICES.)
                        GeecsScanner, GEECS-DataPortal and GeecsLogbook
                        are DEV-ONLY path deps: the contract
                        tests mount their FastAPI apps in process, so a
                        route change there fails the MCP leg in the same
                        PR.  Never imports engine internals; maintenance
                        only, and its leg gates like any other (§ "Known debt")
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
                        (the logbook is reached over HTTP alone,
                        --logbook-url: the scan types and the post of a
                        typed scan's plots when it ends).
                        GEECS-Interlocks and GeecsLogbook are path deps in
                        the optional `contract` group (never installed on a
                        service host): the contract tests mount their apps
                        in process
                        (scan execution is remote: the scanner submits to
                        GeecsBluesky's queueserver worker through
                        geecs_bluesky.qs_client — the `qs-client` extra;
                        the optimization stack's heavy deps install
                        worker-side via GeecsBluesky's `optimize` extra —
                        the scanner ships none)
```

`GEECS-Core` is the GEECS access library: the UDP/TCP wire protocol, the
experiment DB, the PV naming contract, and the exception tree. The gateways
build their servers on it; GeecsBluesky, GeecsScanner, GEECS-Interlocks,
GeecsArchiver, GeecsCanopy and GeecsConfigurator import its library parts
(`GeecsDb`, `pv_naming`, `configs_repo`, wire-level exceptions; GeecsControlRoom
and GeecsScreens never do), and GeecsBluesky consumes the CA gateway purely as a *service* (the PVs, via stock ophyd-async EPICS
signals) — nothing imports the gateway's code; the DB variable-type rule
both gateways and GeecsBluesky share lives in `geecs_core.db.variable_types`.

`GEECS-Data-Utils` is the data layer every analysis and data-reading package
builds on; it depends on nothing else in the repo. `GeecsScanner` sits at the top of the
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
6. The same recipe runs elsewhere through the same core: **GeecsLiveAnalysis**
   on every frame of a device's stream (results as PVs), and the optimizer
   (GeecsBluesky's `optimize` extra) as a live measurement.

The control side, for contrast: a device (a LabVIEW device through the CA
gateway, or a native IOC) → Canopy's Hare for live values → the Control
Room's pages and GeecsScreens; every write goes through the GEECS module's
put route (`/geecs`) with the operator's name.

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
      └── Scan{NNN}/...                (analysis output tree: everything an analysis writes,
                                         per-shot tables and images in <output name><suffix>/)
```

`base_path` is typically a network drive (Windows: `Z:/data`, Linux/Mac: mounted
equivalent). Resolved by `GeecsPathsConfig` from `~/.config/geecs_python_api/config.ini`.
The one exception: `[Paths] data_root_experiment = <name>` puts that experiment's
`Y{YYYY}` folders directly in `base_path`, with no `{experiment}/` segment.

## Deleted legacy packages

Never adopt or re-create these in new code; each final state is kept at its tag.

| Package | Deleted | Tag | Successor |
|---|---|---|---|
| `GEECS-PythonAPI` (legacy TCP device layer), `GEECS-Scanner-GUI` (PyQt5 DAQ front-end) | the M6 cutover, 2026-08-20 | `legacy-scanner-final` | `geecs_core.client.GeecsDevice`; GeecsScanner + GeecsBluesky; `geecs_bluesky.optimization` for the Xopt stack |
| `GEECS-Console` (PySide6 operator console) | 2026-09-14 (#869) | `geecs-console-v0.32.1-final` | GeecsScanner; the `qs_client` seam, the surface kit and the scanner's service layer carry what survived |
| `ImageAnalysis` (+ `image_analysis_configs/`, its mkdocs pages) | 2026-10-16 (#1039) | `legacy-analysis-final` | GEECS-Analysis' algorithms, steps and measures; `ScanAnalysis/scan_analysis/services/` for the vendor launchers (`FrogDllRetrieval`, `HasoWaveKit`, `geecs-wavekit-doctor`) |
| `GeecsPlotter` (standalone GEECSplotter) | 2026-10-29 | — | the Data Portal's `/plot/` and `/plot/images`; its rules in the portal's `CLAUDE.md` |
| `GeecsPanels` (prototype per-kind device GUIs, :8500) | 2026-11-06 | `geecs-panels-v0.1.0-final` | GeecsControlRoom's device pages over Canopy; `panel_devices.yaml` outlives it as GEECS-Schemas' `PanelDevices` |

The `~/.config/geecs_python_api/config.ini` path the legacy packages named
is a permanent fleet contract and deliberately keeps its name (see
`GEECS-Core/DESIGN.md`).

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
`GeecsAnalysisWorker/`, `GeecsLiveAnalysis/`, `GeecsFrameRelay/`, `GeecsScreens/`,
`GeecsTroubleshoot/`
(`scripts/doc_audit.py` checks this list, the repository map above, the
README's package tables and each package's declared docs-site page
(`DOCS_HOME`) against the packages on disk).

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
- Write a recipe's products anywhere but `analysis/ScanNNN/`: `scans/` holds
  what acquisition wrote. The two exceptions, both listed below, are the
  `.himg` stack jobs (how raw data is stored) and the task queue's
  `analysis_status/` records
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
  — the `.himg` → capture-stack converter, the one analysis-side writer
  of a new file into an existing `scans/ScanNNN/<device>/` folder (one file,
  no directory)
- `GEECS-Data-Utils/tests/test_himg_compact.py::TestCompact::test_touches_only_the_device_folder`
  — the one deliberate exception to "analysis never changes raw files": the
  `.himg` compaction kinds (`himg_compact` deletes a device's verified
  `.himg` sources after every frame is checked against its stack;
  `himg_restore` rewrites them byte-identically) delete and rewrite files
  inside one existing `scans/ScanNNN/<device>/` folder, never a directory,
  guarded in `geecs_data_utils.io.himg_compact` (refuse while the scan may
  still be written, verify before any delete) and, in the Data Portal,
  behind the `destructive` spec flag's typed-scan-number confirmation
- `GeecsLogbook/tests/test_scan_reader.py::TestScanFolderCreationInvariant`
- `ScanAnalysis/tests/test_core_per_shot_tables.py::test_a_run_leaves_the_scan_folder_as_acquired_and_its_tables_read_back`
  — a run of each measure with per-shot tables (`frog`, `frog_ptycho`,
  `magspec`, `magspec_columns`) leaves every file under `scans/ScanNNN/` as
  it was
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

- **`LogMaker4GoogleDocs` is being replaced, not refactored.** It works in
  production (Google Doc log uploads) and is optional everywhere, but don't
  extend it or use it as a style reference. Its successor is
  `GeecsLogbook/`, being built in phases; LogMaker stays in place and
  untouched until that arc can carry the Google Doc export, at which point
  it is deleted rather than tidied.
  Analysis no longer depends on this package; LiveWatch and its Google Doc
  lookup helpers have been retired.

- **GEECS-MCP is in maintenance** until the foundational work is
  complete: no new tools or features, but it stays working, because
  htu-assistant's agent reaches the scanner, portal and logbook through it.
  Its contract tests gate a merge like any other leg: a PR that changes a
  scanner, portal or logbook route or a preset field the MCP uses updates
  the MCP (or says why it cannot) in the same PR. Don't delete it without
  the owner.

If you find yourself adding to this list, consider whether you're capturing
real institutional knowledge or accumulating procrastination. Both are
possible.
