# GEECS-LogTriage

Harvest, group, and classify error/warning entries from GEECS scan execution
logs (the `scan.log` written by `geecs_bluesky.callbacks.scan_log`, and the legacy
scanner's before it).

The package is the **Stage 1** floor of an auto-debugger pipeline: a
deterministic Python utility that walks a date's worth of scans, parses each
`scan.log`, normalizes errors into stable fingerprints, classifies them by
exception family (bug candidate vs. config issue vs. hardware issue vs.
operator error), and emits a structured `TriageReport` JSON document.

Stage 2 (LLM triage that opens dedup'd GitHub issues) and Stage 3 (autonomous
fix loop) layer on top of this output but are not part of this package.

## Install

```bash
cd GEECS-LogTriage
poetry install
```

## Quick start

The output is Markdown by default (`render.py`); with `--date` and
`--experiment` and no `--output` it is written as `triage.md` in the day
folder, beside `scans/`. `--format json` gives the `TriageReport` document.

```bash
poetry run geecs-log-triage --date 2026-05-07 --experiment Undulator --level error
```

Date range, as JSON:

```bash
poetry run geecs-log-triage --date-range 2026-05-01:2026-05-07 \
    --experiment Undulator --level warning --format json --output week.json
```

One scan of a day (`--scan N`), or a single scan folder directly:

```bash
poetry run geecs-log-triage --scan-folder /path/to/Scan037 --format json --output one.json
```

## Output shape

`TriageReport` (Pydantic v2) — see `geecs_log_triage.schemas`. Top-level fields:

- `date_range`: `(start, end)`
- `total_scans_examined`
- `total_log_entries`
- `total_errors`
- `grouped`: `dict[fingerprint_hash, list[ErrorOccurrence]]`

Each `ErrorOccurrence` carries the originating `LogEntry`, the `ScanTag` /
folder path, and the `ErrorFingerprint` (with classification).

## How it composes

- Reads logs via `geecs_data_utils.load_scan_log(scan_path)` — owned by
  Data-Utils so anyone can use it (notebooks, plotting, etc.).
- Walks scans via `geecs_data_utils.ScanPaths` — already knows the
  `Y{YYYY}/{MM-Month}/{YY_MMDD}/scans/Scan{NNN}/` convention.
- All output models are Pydantic v2.

The unit tests run on synthetic fixtures; the `/triage` skill
(`.claude/skills/triage/`) runs this package on real days' logs. Developer
context: [`CLAUDE.md`](CLAUDE.md).
