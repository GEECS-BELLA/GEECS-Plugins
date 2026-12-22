# GEECS-Schemas

Versioned Pydantic models for every kind in `SCHEMA_REGISTRY` (most are
configs-repo documents; `storage.KIND_STORAGE` says which are not, such as
the family files and log entries):
the scanner's (presets, scan variables, trigger profiles, setups,
experiment defaults, optimizer configs), the analysis documents (recipes,
`.himg` and scalar-column jobs, groups), and the platform's (interlocks,
the native-device registry and family files, panel devices, operator
policy, screens and the Screen IR, the Control Room's home layout, plot
settings, archive policy, derived channels, shot offsets, log entries).
Every kind is authored new-schema only; no legacy-YAML converter remains.

**Configs are schemas; YAML is just serialization.** The package depends
on Pydantic, gest-api (the VOCS model) and jsonschema (the Screen IR's
validator), so the engine, the web surfaces, scripts and docs tooling all
import the same models without hardware or analysis stacks. Xopt and
analysis stay worker-side.

## Design principles

- **Pydantic-first.** Every config is a versioned model (`schema_version`);
  loaders validate on read; GUI editors, scripts, and generated docs share
  the same models. Unknown keys are rejected (`extra="forbid"`) so typos
  fail loudly.
- **Declare intent, derive mechanics.** Legacy configs encoded *how*
  (`synchronous` flags, force-appended `acq_timestamp`, per-state write
  matrices, `shots_per_step` derived from rep-rate×wait). The new models
  declare *what*; the engine derives the rest.
- **Device facts live below the configs.** Limits, units, tolerances, enum
  choices, and per-variable scan policy belong to the GEECS experiment
  database (MySQL; the scan policy is the `expt_device_variable` table —
  `get`/`set`/`startvalue`/`endvalue`), surfaced as gateway PV metadata —
  client YAML never repeats them, it only overrides them.
- **Operator-language documentation is part of the schema.** Every field's
  `description` and every model's first docstring paragraph are written for
  operators; `geecs_schemas.docgen` renders them to Markdown, and a test
  fails CI if a field lacks a description. Docs cannot drift from code.
- **Regenerate, then delete the old reader.** A legacy dialect is migrated
  by regenerating the deployed corpus in the new schema once, then deleting
  its converter; the corpus walk validates every deployed document.

## Versioning policy — two dials

Every top-level document carries an integer `schema_version`
(`VersionedSchemaModel` in `_base.py`), and the package has its own
semver in `pyproject.toml`. They answer different questions and move
independently:

| Dial | Answers | Bump when |
|---|---|---|
| `schema_version` (per document kind, integer) | "Does a reader need a migration step to load this file?" | A field moves, is renamed, is removed, or changes meaning. Never for additive changes. |
| Package version (semver, `CHANGELOG.md`) | "What changed in the code and the schemas?" | Every change. Additive field = minor. A `schema_version` bump = minor, because the migration keeps old documents valid. |

- **Bump `schema_version` only with a migration.** A new format generation
  ships a `mode="before"` validator that lifts the previous layout into the
  new one, so every document ever written keeps validating forever. The
  validator normalizes a stale `schema_version` up to the current one and
  never overwrites a newer one. `ScanRequest._lift_v1_layout` is the
  template.
- **Additive changes do not bump `schema_version`.** A new optional field
  with a default leaves old documents valid and needs no migration, so the
  marker stays put. The change is recorded by the package version, the
  changelog, and the regenerated JSON Schema artifact
  (`docs/geecs_schemas/scan_request.schema.json`, kept current by a no-drift
  test) — the artifact's git history is the field-level audit trail.
  The exporter is a registry (`schema_export.EXPORTED_SCHEMAS`, one
  artifact per entry, one no-drift guard iterating it): every file kind in
  `storage.KIND_STORAGE` is published from there, so a new file kind's
  storage row publishes it; another contract is one line in the registry.
  Either way, regenerate.
- **The marker is an integer, not a semver.** Nothing branches on a minor
  schema version. The finer-grained story lives in the changelog. Do not
  introduce `1.1`-style markers.
- **Each document kind versions on its own, in one of two ways.** A kind
  whose old documents must keep loading (ScanRequest, at v4: archived run
  metadata carries every version) lifts them in a before-validator; the
  staleness test is one helper, `stale_schema_version` in `_base.py`. A
  kind with a single format pins `schema_version: Literal[n]` and refuses
  any other version: TriggerProfile (v2, its v1 layout retired once no
  document carried it), the screens, the home layout and the EPICS
  documents (v1). Preset and the rest stay at v1 until their own layout
  changes.

## Model inventory

`SCHEMA_REGISTRY` in `geecs_schemas/__init__.py` maps every kind string to
its model, and the generated reference
(`docs/geecs_schemas/schema_reference.md`, kept current by a no-drift
test) documents each one field by field; the JSON Schema artifacts sit
beside it. Neither is restated here. Where each kind lives in the
configs repo is `storage.KIND_STORAGE`; its configurator tier is the
model's own `tier`.

The analysis documents are the `geecs_schemas.analysis` subpackage
(`recipe`, `himg`, `scalar`, `group`, and `document.load_analysis_document`,
which reads a top-level `kind` as a job, else a recipe). A recipe's steps
and measure are the analysis core's registry vocabulary, so adding an
analyzer happens in GEECS-Analysis alone. `HimgJob.destructive` marks the
one job whose run deletes data files (`himg_compact`), so a host that
offers one-click runs asks for a typed confirmation first. The native-device
registry and family files are `geecs_schemas.epics`; the screen document
and the Screen IR are `geecs_schemas.screens` and `geecs_schemas.screen_ir`.

One non-model module: `geecs_schemas.restricted_expr` — the shared
AST-whitelist core behind the GEECS expression eval sites (the gateway's
derived channels, the analysis scalar expressions and the optimizer's
objective and constraint formulas).
Stdlib-only; each consumer supplies its whitelist and error wrapping.

## Generated reference docs

```python
from geecs_schemas.docgen import render_reference
print(render_reference())   # Markdown for every registered schema
```

## Tests

```bash
poetry install
poetry run pytest tests -q
```

The suite is hermetic (fixtures under `tests/`). The additional
`integration`-marked test walks the sibling `GEECS-Plugins-Configs` checkout
and validates **every** real config file; it auto-skips when that checkout
is absent.


## Native optimizer documents

`OptimizerConfig` v1 embeds `gest_api.vocs.VOCS` directly. Authors may spell
bounds as `[lo, hi]`; GEST serializes its typed form. The schema package pins
GEST 0.1 to match the worker's validated Xopt release. JSON Schema metadata
covers this field because GEST 0.1's custom mapping types lack schema hooks.
`measurements` selects live signals or camera diagnostics, and `derived`
contains arithmetic expressions (including `camera.image_total`) or an
explicit `python: module:function` callable. Expressions use exact registered
symbols; attribute access is never executed. Python callables are trusted
worker code and receive the reduced measurement mapping.

The six keeper examples are in `tests/fixtures/optimizer_configs/`.
Legacy evaluator/device-requirements documents are refused with a migration
reference. `ScanRequest` no longer accepts optimization; use an `optimize`
preset with an `optimizer_config` ID. The MCP submission migration is #727.
