# GeecsLiveAnalysis

A live analysis: the live runner of the [GEECS-Analysis](../GEECS-Analysis/README.md)
core. The recipe a scan's analysis runs is run on every frame of a device's
raw PVA stream and served as PVs by a pythonSoftIOC; one process (one
container) per analysis, on the device's host. The names it serves are
[`PV_CONTRACT.md`](PV_CONTRACT.md); the rules are [`CLAUDE.md`](CLAUDE.md);
the other runners are in [`docs/analysis/core.md`](../docs/analysis/core.md);
the operator's view is the Control Room's live-analysis page
([`docs/web_services/control_room.md`](../docs/web_services/control_room.md#the-live-analysis-page)).

Why it exists, and its rules, are the facility repo's decision 25
(`geecs-epics/docs/decisions.md`): one algorithm, one home — the recipe
file is the same one ScanAnalysis reads, so a live number and the scan's
number for the same frame agree.

An instance that says `live_steps: true` also takes the recipe's steps
(ROI, background, masks, filters) while it runs, by a put to `Steps`: the
edit applies from the next frame, is flagged on every frame it computes,
and is gone at a restart, where the file is the recipe again
(`PV_CONTRACT.md`, "Settings").

## Run

```
geecs-live-analysis instance.yaml
```

An instance file:

```yaml
schema_version: 1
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
inputs, per-shot scalars and service measures are refused at start. A
camera recipe reads the camera's frames; a line recipe reads one channel
of a scope's captures (`loading: {data_type: pva_stack, trace_index: 0}`
for channel A), so its stream is the scope's `PVA:OUTPUT`.

## Deploy

An instance runs the published image, pinned by digest:
`ghcr.io/geecs-bella/geecs-live-analysis:<version>@sha256:…`, the digest
from the publishing run's summary. The version alone is not a pin: a
registry tag can be moved, and only this workflow refuses to overwrite one.
The `live-analysis-image` workflow builds and smoke-tests the image on every
pull request that can change it and on every merge to master. It publishes
only from a release tag `geecs-live-analysis-v<version>`: the tag must name
the version in `pyproject.toml` and a commit on master, and a published
version is never overwritten. So a release is: `poetry version
patch|minor`, the CHANGELOG entry, merge, tag. The image freezes
GEECS-Analysis, GEECS-Schemas and GEECS-Data-Utils as they stand at the
tag, so a fix in one of them alone reaches an instance only through a new
version of this package. The same tag publishes the wavefront's image
([below](#the-live-wavefront)), and neither before both have built and passed.

The package is public: it took this public repo's visibility on its first
publish (0.1.0, 2026-12-06; an anonymous pull of the manifest succeeds), so
the IOC hosts pull without credentials.

`deploy/smoke.sh <image> [<commit>]` is the smoke test: the image starts
with no network, runs as a non-root user, and names the commit.

To build by hand, use `deploy/Dockerfile` (its header has the build line;
pass `--build-arg GEECS_BUILD_COMMIT=$(git rev-parse HEAD)` so `Core_RBV`
names the commit the core was frozen at). It sets every numeric library's thread
count to 1: an instance analyses one frame at a time, and a host runs
several beside its camera IOCs. Size a host by about 190 MB resident per
instance (one instance, 1600x1200 uint16 frames, the `beam` measure,
measured 2026-12-05 before the thread pin). The process exits when its
analysis thread fails or its stream subscription is lost, so its compose
service needs a restart policy.

## Develop

```
poetry install
poetry run pytest
```

## The live wavefront

`geecs-live-wavefront <instance.yaml>` serves a HASO's wavefront live
([WAVEFRONT_CONTRACT.md](WAVEFRONT_CONTRACT.md)), in an image of its own with Wine
(`deploy/Dockerfile.wavefront`; WaveKit itself is mounted, never in it). An
instance:

```yaml
schema_version: 1
prefix: "experiment:haso_wavefront:"
stream: "experiment:u_haso:PVA:OUTPUT"
header_from: /camera/hdf5_layout.xml        # the sensor's IOC's layout: its header
sensor_config: WFS_HASO4_LIFT_680_8244_gain_enabled.dat
grid: {columns: 170, rows: 126, pitch_mm: 0.0813, lift_factor: 4}
wavekit: {root: /mnt/share/software/WaveKit, threads: 2}
```

Run it with a tmpfs of 400 MB at `/work` (each frame passes through files) and a volume at
`/state`. On an IOC host, held to three cores, a HASO4 LIFT 680 took 0.9 s a frame live
and 24 s for LIFT beside it. A `geecs-live-analysis-v<version>` tag publishes
this image beside the other, as `ghcr.io/geecs-bella/geecs-live-wavefront`.
