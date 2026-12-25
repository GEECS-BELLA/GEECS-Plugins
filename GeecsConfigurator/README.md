# GeecsConfigurator

One editor over every GEECS-Schemas document in the configs repository: the
catalogue of every registered kind (where it is kept, its tier, who reads it),
every document of every file kind drawn from its JSON Schema by the theme's
`form.js`, and validate, diff (with the strictest changed tier) and YAML on an
unsaved edit; save, copy, create from blank and delete, each as the kind's
tier says (a commit to main, or a pull request for the maintainer tier;
`CLAUDE.md` § "Tiers: what the Save button does"); setups captured, diffed and applied through the
scanner. Canopy Screen IR files (`<experiment>/screens/*.screen.json`,
GeecsScreens) are checked by the same gate on every save but are not
editable as forms here: edit them as files.

## Run

```bash
poetry install
GEECS_CONFIGS_ROOT=/path/to/GEECS-Plugins-Configs GEECS_EXPERIMENT=<experiment> poetry run geecs-configurator
```

Settings (`geecs_configurator/settings.py`): `GEECS_CONFIGURATOR_CONFIGS_ROOT`
(else `GEECS_CONFIGS_ROOT`, else `config.ini`'s `scanner_config_root_path`),
`GEECS_CONFIGURATOR_EXPERIMENT` (else `GEECS_EXPERIMENT`; any experiment in the
root can be browsed), `_BIND` (127.0.0.1), `_PORT` (8800), `_CORS_ORIGINS`
(the surfaces that embed the editor), `_TITLE`.

## API

The main routes (the app's `/openapi.json` lists every one).

| Route | |
|---|---|
| `GET /api/kinds` | every registered kind: storage (`file`, `code`, `not-a-file` with the reason), tier, path pattern, readers, dry run |
| `GET /api/experiments` | the experiments in the configs root |
| `GET /api/schema/{kind}` | the model's JSON Schema, tiers included |
| `GET /api/documents/{kind}?experiment=` | the documents, valid or not |
| `GET /api/documents/{kind}/{id}?experiment=` | one document with its etag, errors and tier |
| `POST /api/validate/{kind}?experiment=` | `{document, id?}` → errors at pydantic locations; a valid setup's, trigger profile's or scan variables' `devices`: its problems and warnings against the scanner's device list, or why it was not checked |
| `GET /api/device-list?experiment=` | the experiment's devices and their variables, the scanner's list relayed (`&scannable=true`: only what can be scanned) |
| `POST /api/diff/{kind}/{id}?experiment=` | `{document}` → the changes against the stored one, each with its tier, and the strictest |
| `POST /api/yaml` | `{document}` → its YAML |
| `POST /api/dry-run/{kind}?experiment=` | `{document}` → the kind's consumer check of the unsaved draft (the scanner's trigger-profile preflight, the archiver's `onboard --dry-run --policy`), or `ran: false` and why; a save runs it first and a refusal is its 422 |
| `GET /api/readback?variable=` | one live readback of `Device:Variable`, through the scanner |
| `PUT /api/documents/{kind}/{id}?experiment=` | save (etag-guarded; the dry run first) as the tier says |
| `POST /api/delete-check/{kind}/{id}`, `DELETE /api/documents/{kind}/{id}` | who reads it, then delete as the tier says |
| `POST /api/setups/capture`, `GET /api/setups/{name}/diff` | setups against the live values, through the scanner (read-only; a setup is applied from the Control Room's setups page, `_CONTROL_ROOM_URL`) |

## Deploy

A unit template (`deploy/geecs-configurator.service`) rendered from site.env
by `deploy/render_units.sh`; `deploy/bootstrap_host.sh --only configurator`
clones `configurator-checkout`, installs and prints the enable step. Site keys:
`GEECS_CONFIGURATOR_PORT` (unset: not deployed), `_BIND`, `_CORS_ORIGINS`,
`_EXTRA_ARGS`. The applies and dry runs: `_SCANNER_URL`, `_ARCHIVER_COMMAND`, `_APPLY_SECONDS`; the setups' Apply link: `_CONTROL_ROOM_URL`; the configs-root switch is `DEPLOYMENT.md`. The Control Room's home links to it through
`GEECS_CONTROL_ROOM_CONFIG_EDITOR_URL`.

The commit path (the GitHub App once per org; per services box its key, the
experiments it owns, its state directory, the share's clone, the trial on a
throwaway branch) is [DEPLOYMENT.md](DEPLOYMENT.md).
