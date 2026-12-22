# GEECS Data Portal

The scan browser: pick a day, pick a scan, and see what it recorded, from
any browser on the lab network with nothing to install. Built on the
`ScanCatalog` layer in GEECS-Data-Utils (`geecs_data_utils.tiled_catalog`).

```bash
poetry install
poetry run geecs-data-portal --experiment Undulator   # serves on :8200
```

It reads the data share's scan folders, found through
`~/.config/geecs_python_api/config.ini`; `--tiled` lists the Tiled
catalog's runs beside them (the lab service runs with it).

## What it shows

- **The day page** lists a day's scans. With `--analysis-worker-url` it
  also carries **Analyze this day…** (run an analysis group over the day's
  scans) and **Watch for new scans** (analyze each new scan once it
  settles), both run by the analysis worker (GeecsAnalysisWorker) over
  HTTP; the portal never starts it.
- **A scan's run page** has these tabs:
  - **Overview**: the scan's metadata and settings as recorded.
  - **Plot**: GEECSplotter's page (`/plot`): scalars per shot or binned,
    shot filters, fits, a 2-D map over two scan variables, the notebook
    cell that reproduces the figure, and **send** to the scan's logbook
    entry.
  - **Images**: one camera's tiles per bin or per shot, or a
    spectrometer's or scope's trace, with a recipe's processing as a
    preview.
  - **Analysis**: the saved recipes that apply to the scan, run on
    request (needs `--processing-configs` and the `analysis` extra), and
    the `.himg` data-management jobs (compaction asks for the typed scan
    number first).

It never changes recorded data apart from the `.himg` compaction, which
asks for that confirmation. It writes analysis output when you press
**Run**, and your Plot settings set in its own state directory. A shared
settings set or an edited recipe is saved through the configurator, and a
sent plot through the logbook.

## More

- The operator's guide: `docs/web_services/data_portal.md`
- Install, the unit, the reverse proxy, the logbook link: `DEPLOYMENT.md`
- Design and developer rules: `CLAUDE.md`
