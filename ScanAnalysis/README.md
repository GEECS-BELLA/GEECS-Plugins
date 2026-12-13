# ScanAnalysis

The post-scan runner of the [GEECS-Analysis](../GEECS-Analysis/README.md)
core: it runs a recipe across a completed scan, bins the results, writes
derived scalars and products, and renders summary figures. The same recipe
also runs in the portal preview, live in GeecsLiveAnalysis and in
GeecsBluesky's optimizer ([one recipe, several runners](../docs/analysis/core.md)).
Python 3.11 is required.

The operator entry point is the **Data Portal Analysis tab**: it runs the
recipes through this package and previews an unsaved recipe through
`scan_analysis.core_preview`; the recipes themselves are edited and saved
in the configurator. Install the portal's `analysis` extra to enable these
features. A whole day runs through the analysis worker
([GeecsAnalysisWorker](../GeecsAnalysisWorker/README.md), over this
package's `scan_analysis.worker` and the task queue), which also watches a
day for new scans once an operator starts a watch. Nothing analyses a scan
with no one asking.

For Python use, install with `poetry install` from this directory (or the
repository root), then load a recipe or group with `scan_analysis.config`
and call the resulting analyzer's `run_analysis(scan_tag)`. See the
[analysis tutorial](../docs/tutorials/analysis.md) and
[developer context](CLAUDE.md) for configuration and output contracts.

LiveWatchGUI, LiveTaskRunner and Google Docs uploads are retired; a group's
`upload_to_scanlog` field is accepted but ignored.
Analysis never creates raw scan folders.
