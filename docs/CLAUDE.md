# docs/ — Developer Context for Claude

This directory holds the **mkdocs-material** site published at the project's
docs URL. Site config is `mkdocs.yml` at the repo root; everything served is
authored as Markdown (`.md`) or Jupyter notebooks (`.ipynb`) under `docs/`,
with one exception: `docs/sites/` holds self-contained HTML pages (see
"When to put what where" below).

The site is organised into top-level tabs in `mkdocs.yml`'s `nav:`. The
canonical ordering is:

```
Home → Tutorials → Operator surfaces → Acquisition → Analysis → Platform → Agentic Tooling
```

**Operator surfaces** is the operator's tab, in two nav sections that
follow the two kinds of surface (its landing page,
`docs/web_services/index.md`, explains them):

- **Applications** — the FastAPI services on the GeecsWebTheme kit: the
  GEECS Scanner, the Data Portal, the Logbook, the Configurator, the
  Interlocks. One task-oriented page each.
- **Control views** — what is drawn over Canopy: the Operator screens
  page (GeecsScreens, Screen IR: the preferred route for a new operator
  interface), the Control Room, and the authoring page for screens and
  write policy (`docs/geecs_canopy/authoring.md`, kept at its path).

The tab's pages stay under `docs/web_services/` whatever the tab is
called: each service's header links to its own page there (the
Configurator's not yet: its header has no Docs link)
(`https://geecs-plugins.readthedocs.io/en/latest/web_services/<page>/`),
so renaming or moving one of these files breaks a link in a running
service — change the template in the same PR. A nav position is not a
path, so regrouping the nav is safe. Screenshots live in
`docs/web_services/assets/`.

The next three are **purpose groups**, not one-tab-per-package. Each
groups the packages that serve a shared audience, and each opens on a
short section-index landing page (`docs/<group>/index.md`, surfaced via the
`navigation.indexes` theme feature) that orients the reader and links to the
constituent packages:

- **Acquisition** — running scans on the beamline: the scan engine
  (GeecsBluesky), native EPICS devices, GEECS scan mode, design notes.
  The scanner's operator page lives under Operator surfaces.
- **Analysis** — turning acquired data into results: the analysis core
  (GEECS-Analysis) and its runners, Scan Analysis, the vendor measures,
  and the Data Utils path/loading layer they build on.
- **Platform** — the access-and-contract layer everything sits on: the
  Fleet Map and Site Profile, GEECS-Core (device transport + DB + the
  GeecsDevice client), the GEECS Gateway (the transitional EPICS access
  layer for LabVIEW devices — central CA server for scalars plus the
  distributed PVA image gateways on the camera servers), and GEECS
  Schemas (the typed scan-config contract).

Inside a group, each package is its own nav **section** (`navigation.sections`)
and follows roughly Diátaxis: Overview (explanation), Tutorial (when
applicable), How-To pages, Examples (notebooks), API Reference
(mkdocstrings-generated). To document a new package, add a section under the
group that matches its audience rather than creating a new top-level tab —
that one-tab-per-package sprawl is exactly what the purpose grouping replaced.
Every package declares the page that covers it in `scripts/doc_audit.py`'s
`DOCS_HOME` (or `None` with a reason); `doc_audit`'s `docs-coverage` check fails
a package that has none, so a new package adds its entry with its page.

The Tutorials tab is the cross-package, user-facing entry point — it holds
the end-to-end walkthroughs (currently Analysis; Acquisition is stubbed
— see `tutorials/acquisition.md`). Agentic Tooling sits last: the
AI-agent surfaces rather than core suite, in two sections with distinct
audiences — the GEECS MCP Server (agents operating the lab) and Skills
(agents developing the code) — behind a landing page at
`docs/agentic/index.md`.

## When to put what where

| Kind of content | Lives in |
|---|---|
| Cross-package end-to-end tutorial | `docs/tutorials/` |
| Single-package overview, how-to, or reference | `docs/<package>/` |
| API reference auto-generated from docstrings | `docs/<package>/api/` (uses mkdocstrings) |
| Hands-on example using real data | `docs/<package>/examples/*.ipynb` |
| Hero landing surface | `docs/index.md` |
| Self-contained interactive page (a diagram or tool that needs its own script and layout) | `docs/sites/<name>/index.html`, linked from its purpose group's landing page; conventions in `docs/sites/README.md` |

`docs/sites/` is the one place HTML is authored directly. It exists for
pages that are a picture or a tool first (the platform data-flow map is
the first); anything that can be Markdown stays Markdown. A site page is
never in `nav:`; its purpose group's landing page links to it, and the
page links back to the docs root. `docs/sites/README.md` carries the
rules and the page table; add a row when you add a page.

If you find yourself wanting to document a workflow that spans two packages
(say, "configure analysis in the configurator then run from the data portal"), it
belongs under `tutorials/`, not under either constituent package.

## Building & previewing locally

From the repo root:

```bash
poetry run mkdocs serve     # live-reload preview at http://127.0.0.1:8000
poetry run mkdocs build     # static site → ./site/, clean output expected
```

The site must build with `mkdocs build --strict`: CI's `docs` workflow
(`.github/workflows/docs.yml`) runs it on every PR that touches the site
or the sources mkdocstrings renders, with the same installs as
`.readthedocs.yaml`. A warning (a broken link, a docstring parameter
missing from its signature) fails it.
The reference toolchain is `docs/requirements.txt` (what RTD and CI
install); the root Poetry env pins older mkdocstrings/griffe, so when a
local `poetry run mkdocs build` and CI disagree, reproduce CI:
`pip install ./GeecsBluesky ./ScanAnalysis -r docs/requirements.txt` in a
fresh Python 3.11 venv. `docs/requirements.txt` is unpinned, so a red docs
build on a PR that changed nothing the build reads is toolchain drift (a new
release adding a warning): fix the warning or pin the package, in its own PR.

The build pulls in path-installed dev packages (GeecsBluesky, GEECS-Analysis,
ScanAnalysis, etc.) because mkdocstrings imports them to read docstrings.
Missing imports surface as `griffe:` or `mkdocstrings:` warnings.

## Screenshots — author them, don't placeholder them

When documenting a web surface, capture real screenshots of representative
states in the browser. Store PNGs under `docs/<tab>/assets/`, named
`<app>_NN_<state>.png`, and regenerate them when the UI changes. Do not
ship screenshot placeholders. The former LiveWatch screenshot generator
was retired with that GUI.

## Conventions for new pages

- Headings use sentence case for body sections; the page title is the only
  H1.
- Internal links use relative paths (`../scan_analysis/overview.md`), not
  absolute. mkdocs validates these at build time.
- Code samples that exercise the API should be runnable as-is. If a sample
  has external dependencies, mark them explicitly in prose, don't hide them.
- For "Where to start" / "Where to next" sections, prefer linking to
  concrete next pages, not back to the index.
- Material grid cards (`<div class="grid cards" markdown>`) work; they
  require `md_in_html` in `markdown_extensions` (already enabled).
- Admonitions: `!!! note` / `!!! warning` / `!!! tip` for callouts;
  `??? note` for collapsible details.

## Notebook hygiene

`mkdocs-jupyter` is strict about cell metadata:

- Every cell needs a non-empty `id` matching `^[a-zA-Z0-9-_]+$`. Jupyter
  4.5+ assigns these automatically; older notebooks may have empty IDs.
- Notebooks declaring `nbformat_minor < 5` reject the `id` field; either
  bump `nbformat_minor` to `5` or remove the IDs.
- If you add an `.ipynb` to `docs/` and the build errors with
  `NotebookValidationError: '' does not match …`, the cell-ID/nbformat
  combination is the cause. A small fixer is in `scripts/` heritage
  (currently inline in the relevant commit) — it bumps `nbformat_minor`
  to 5 and patches missing IDs with short uuids.
- Notebooks under `docs/` are rendered by mkdocs-jupyter even if they're
  not listed in `nav:`. Move broken-but-archived notebooks out of `docs/`
  or fix them; don't leave them stranded. The one exception: notebooks
  that still work but document a superseded path (the pre-recipe analyzer
  notebooks) may stay in place for one-off use if `mkdocs.yml`'s
  `exclude_docs` lists them and every published link to them points at
  the file on GitHub, never at the unpublished page.

## What `docs/` is *not* for

- **Internal architecture notes for a single package** belong in that
  package's `CLAUDE.md`, not here.
- **Release notes per package** belong in each package's `CHANGELOG.md`.
- **Long discussion threads** (design decisions, future plans) belong in
  GitHub issues/PRs; pull only the conclusions into `docs/`.

Documentation in this directory is for **users of the suite**. Internal
development context lives next to the code it describes.
