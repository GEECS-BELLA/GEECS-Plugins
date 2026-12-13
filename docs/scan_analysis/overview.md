# Scan Analysis

The Scan Analysis package coordinates analysis across complete experimental
scans. Rather than analysing individual shots in isolation, it iterates a
configured analyzer across every shot in a scan, bins results by the scanned
parameter, renders summary figures, and appends derived scalars back to the
s-file. Run analysis explicitly from the data portal or Python. Each recipe
is compiled and measured by the [analysis core](../analysis/core.md)
(GEECS-Analysis), the same core the portal's preview, the live analyses and
the optimizer run.

The fastest way to see it in action is the
[Analysis tutorial](../tutorials/analysis.md), which walks the canonical
edit → preview → explicit run loop end to end.

---

## Two modes of use

### Interactive / offline

Load a recipe, build its analyzer and call `run_analysis(scan_tag)` with
the tag of the scan you want to process. This is the typical starting point
for developing or debugging a recipe, and for reprocessing historical data.

```python
from geecs_data_utils import ScanTag
from scan_analysis.config import create_scan_analyzer, load_diagnostic

tag = ScanTag(year=2026, month=5, day=8, number=42, experiment="Undulator")
analyzer = create_scan_analyzer(load_diagnostic("UC_TopView"))  # by file stem
display_files = analyzer.run_analysis(tag)
```

The base class handles scan-folder location, s-file loading, and binning;
`CoreScanAnalyzer` runs the recipe on the analysis core and writes the
products. For running a recipe on a scan from Python, see
[analysis without the portal](../analysis/examples/analysis_without_the_portal.ipynb).

### From the data portal

Select a completed scan and open its **Analysis** tab to run a configured
diagnostic. Use a recipe's **edit** to open it in the configurator, preview the
unsaved recipe on the scan, and save it to the configs repository.

LiveWatch and Google Docs uploads have been retired. Nothing analyses a scan
by default. Where a site runs the analysis worker, the portal's day page can
run an analysis group over a whole day, and an operator can start a watch
there that analyses each new scan of that day once it closes; the watch ends
when it is stopped or the worker restarts.

---

## Config-driven workflow

The configuration is two-tier:

* **Per-diagnostic configs** under `scan_analysis_configs/analyzers/`. One
  YAML per camera or 1D signal. Each is an `AnalysisRecipe` (format 3):
  the `input:`, ordered `steps:`, the `measure:`, the `figure:` and
  `summaries:`, and the `scan:` runtime block.

* **Per-group configs** under `scan_analysis_configs/groups/`. One YAML
  per analyzer group — a named collection of analyzer refs that get run
  together. Refs are either bare strings (use the analyzer's own
  `scan.priority`) or dicts with per-group overrides (`enabled: false`,
  `priority: 5`).

Group YAMLs look like:

```yaml
name: HTU_baseline
description: standard HTU shift analysis
analyzers:
  - Amp4Input
  - Amp4Output
  - UC_TopView
  - {ref: GaiaMode, priority: 5}      # bumped vs the analyzer's own default
  - {ref: Amp3Input, enabled: false}  # temporarily disabled here, not deleted
```

`load_analysis_group` loads a group by path-key (`"HTU/baseline"`), resolves
each ref to its diagnostic config, builds a `ScanAnalyzer` for each, and
dispatches them per-scan according to their priorities. Every recipe
becomes a `CoreScanAnalyzer` on the `geecs_analysis` core (the legacy
`Array2DScanAnalyzer` / `Array1DScanAnalyzer` wrappers around ImageAnalysis
were retired in 2026-10; their outputs are pinned as the core's goldens).
Product folders keep the legacy names `Array2DScanAnalyzer` /
`Array1DScanAnalyzer`, a contract their readers consume.

Authoring these YAMLs by hand is fine;
the **[configurator, opened from the portal](../tutorials/analysis.md)** is the friendlier path.

---

## Outputs

Each analyzer produces:

- **Display files** — summary figures (typically `.png`) that visualise
  the scan. Returned from `run_analysis()` for interactive use; recorded
  in the task-queue status file when running through the queue.
- **Derived scalars** appended back to the s-file as new columns.

A group's legacy `upload_to_scanlog` field is accepted but ignored.

---

## Package layout

```
scan_analysis/
├── base.py                   # ScanAnalyzer abstract base
├── task_queue.py             # Heartbeat-based queue; claim/release/status YAML
├── core_analyzer.py          # CoreScanAnalyzer: a recipe run on the analysis core
├── core_*.py                 # the run: source, scan, products, sink, previews
├── config/
│   ├── loader.py                 # load_diagnostic(stem | path)
│   ├── diagnostic_factory.py     # create_scan_analyzer(document, ...)
│   └── analysis_group_loader.py  # discover_analyzers/groups + load_analysis_group,
│                                 #   ResolvedDiagnosticConfig (models: geecs_schemas.analysis)
├── analyzers/common/
│   ├── himg_kinds.py         # the .himg data-management jobs
│   └── scalar_columns.py     # ScalarJob: columns computed from the s-file
├── services/                 # vendor launchers: FROG.dll, WaveKit
├── tools/spectral_interferometry.py
└── worker/                   # the analysis worker's job runner (a group over a day)
```

The Python group workflow: read a group YAML →
`load_analysis_group` → resolves refs →
`create_scan_analyzer(r.diagnostic, id=r.id, priority=r.priority)` builds
each → a `CoreScanAnalyzer` on the analysis core → `run_analysis(scan_tag)`
does the work.

---

## Writing a custom analyzer

For camera and 1D workflows a recipe is enough — the core's steps,
measures and summaries, configured in YAML, get you the behaviour you want
(a new measure is a GEECS-Analysis change). When the per-scan shape is
genuinely different (the `.himg` jobs are the precedent), subclass
`ScanAnalyzer` directly:

```python
from pathlib import Path
from typing import Optional, Union

from scan_analysis.base import ScanAnalyzer


class MyCustomAnalyzer(ScanAnalyzer):
    def _run_analysis_core(self) -> Optional[list[Union[Path, str]]]:
        # self.scan_data / self.auxiliary_data are already populated.
        # Do the analysis, save figures, return their paths.
        return [Path("path/to/summary_figure.png")]

    def cleanup(self) -> None:
        # Release per-scan memory so the task runner can move on.
        super().cleanup()
```

`cleanup()` is required (the base class raises `NotImplementedError`
intentionally) — implement it even if there's nothing to release, so the
runner doesn't accumulate state. See the [API Reference](api/base.md) for
the full surface area.

---

## Examples

| Notebook | What it covers |
|---|---|
| [Analysis without the portal](../analysis/examples/analysis_without_the_portal.ipynb) | Run a recipe on a scan from Python: one shot, every shot, a variant |

The older notebooks on the pre-recipe analyzer path (`basic_usage`,
`basic_usage_1D`, `HTT-magspec`) were removed with that path; they are
readable at the tag `legacy-analysis-final`.

## See also

- The [Analysis tutorial](../tutorials/analysis.md) — the no-Python
  edit → preview → explicit run path.
- [Data Utils overview](../geecs_data_utils/overview.md) — `ScanTag` and
  `ScanPaths`, the path-resolution primitives this package uses.
- [API Reference](api/base.md) — the `ScanAnalyzer` base class surface.
