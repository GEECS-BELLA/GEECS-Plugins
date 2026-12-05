# GeecsLiveAnalysis

A live analysis: the GEECS-Analysis recipe a scan's analysis runs, run on
every frame of a device's raw PVA stream and served as PVs by a
pythonSoftIOC. One process (one container) per analysis, on the device's
host. The names it serves are [`PV_CONTRACT.md`](PV_CONTRACT.md).

Why it exists, and its rules, are the facility repo's decision 25
(`geecs-epics/docs/decisions.md`): one algorithm, one home — the recipe
file is the same one ScanAnalysis reads, so a live number and the scan's
number for the same frame agree.

## Run

```
geecs-live-analysis instance.yaml
```

An instance file:

```yaml
prefix: "experiment:analysis_name:"         # the analysis's own prefix
stream: "experiment:device:PVA:OUTPUT"      # the driver's raw NTNDArray
recipe: Device.yaml                         # a recipe document; relative to this file
sample:
  elements: [x_CoM, y_CoM, image_total]     # after UniqueId and Flags; append-only
saturation: 4095                            # optional: raw counts that flag Saturated
no_beam: {value: image_total, below: 1.0e4} # optional: flag NoBeam
prec: 3
```

The recipe may not need anything but the frame yet: frame and table
inputs, per-shot scalars and service measures are refused at start.

## Develop

```
poetry install
poetry run pytest
```
