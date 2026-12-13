# GEECS Data Utils

GEECS Data Utils finds and reads scan data: it resolves scan folders from a date and scan number, loads the per-shot scalars, lists a day's runs from Tiled or the share, joins each device's records to shots, and reads the stacks devices write. Every other data consumer in the suite builds on it — GEECS-Analysis, ScanAnalysis, GeecsBluesky, the Data Portal, the logbook — and it depends on nothing else in the repo. Use it directly to load and explore scan data from a script.

```python
from geecs_data_utils import ScanData, ScanPaths, ScanTag

tag = ScanTag(year=2024, month=6, day=15, number=42, experiment="Undulator")
folder = ScanPaths(tag=tag).get_folder()         # raises if the folder is missing

data = ScanData.from_date(year=2024, month=6, day=15, number=42, experiment="Undulator")
df = data.data_frame                              # one row per shot
```

The base path comes from `~/.config/geecs_python_api/config.ini` (`GeecsPathsConfig`). Analysis code only reads scan folders; it never creates one.

---

## What is in the package

| Layer | Modules | What it does |
|---|---|---|
| Paths | `ScanTag`, `ScanPaths`, `GeecsPathsConfig` | The GEECS folder convention: experiment, date and scan number to a folder |
| Scalars | `ScanData`, `data.dataset.DatasetBuilder`, `data.binning` | The s-file (or TDMS) as a DataFrame; multi-scan datasets, outlier rules and binning |
| Correlations | `analysis.correlation.CorrelationReport` | Ranked correlations of a target column against everything recorded |
| Scan catalog | `tiled_catalog` (`ScanCatalog`, `TiledScanCatalog`), `folder_catalog` | A day's runs from Tiled, or from the share's `ScanInfo` files for scans Tiled never recorded; the Data Portal browses through this layer |
| Shot table | `shot_table`, `shot_join` | Which record of each per-shot device belongs to which shot |
| Frames | `frames` (`Frame`, `Axis`) | Coordinate-aware samples, the input the analysis core measures |
| Stacks | `io.scan_stack`, `io.scope_stack`, `io.arrays` | The per-scan HDF5 stacks: images, lineouts, waveforms and native scope captures |
| HASO `.himg` | `io.himg_stack`, `io.himg_compact`, the `geecs-himg` command | Lossless conversion of HASO's one-file-per-shot captures into a stack, verification, and compaction |
| Analysis status | `analysis_status` | Reads the task queue's per-scan status files |

The package's `CLAUDE.md` on GitHub carries the detail of each layer.

---

## Examples

| Notebook | What it covers |
|---|---|
| [Basic Usage](examples/basic_usage.ipynb) | Loading scan data, resolving paths, reading s-files |
| [Correlation Analysis](examples/correlation_analysis.ipynb) | Building a dataset across scans and ranking correlations |

---

## API Reference

- [Core Modules](api/core_modules.md)
