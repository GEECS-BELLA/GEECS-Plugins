# GeecsLiveAnalysis: Developer Context for Claude

A live analysis. It runs a GEECS-Analysis recipe on each frame of a device's
raw PVA stream (a camera's frames, or a scope's captures) and serves the
results as PVs, from a pythonSoftIOC: one
process (one container) per analysis, on the device's host. The names it
serves are `PV_CONTRACT.md`. The facility's rule for it is decision 25 in
the private facility repo (`geecs-epics/docs/decisions.md`).

## Layout

```
geecs_live_analysis/
  config.py     # InstanceConfig (prefix, stream, recipe, sample layout, flag rules, live_steps); read_recipe (bytes + sha256)
  analysis.py   # compile_live (refuses what a live host cannot bind); Analyzer: RawFrame -> Result (a line
                #   recipe: the channel's trace by GEECS-Data-Utils' scope_capture); the flag bits;
                #   check_steps / apply_steps / revert: the recipe's steps changed while it runs
  curves.py     # a measure's curves (MeasureSpec.emitted_curves) as one array of one frame, and its layout as JSON
  source.py     # LatestSlot (newest frame wins, the rest counted as dropped); PvaSource (one p4p monitor);
                #   the NTNDArray's numeric attributes kept on the frame
  ioc.py        # Records: the softioc records of PV_CONTRACT.md, posting a Result to them, the settings' puts
  wavefront/    # geecs-live-wavefront: a HASO's live wavefront, a program of its own (below)
  __main__.py   # geecs-live-analysis <instance.yaml>: build, iocInit, monitor, analyse forever
deploy/
  Dockerfile    # the image; context = the repository root
  smoke.sh      # the image starts (no network), non-root, names its commit; CI runs it
tests/
  test_analysis.py  # the core's numbers, the sample, the flags, the refusals
  test_scope.py     # a line recipe on scope captures: the live charge is the stack reader's, bit for bit
  test_source.py    # the slot; NTNDArray id, stamp and copy
  test_resilience.py  # long text, a dying worker, a raising callback: never a quiet stop
  test_ioc.py       # end to end on loopback: a p4p fake camera in, the real command, aioca reads
```

## The live wavefront

`geecs-live-wavefront` (`wavefront/`, its records `WAVEFRONT_CONTRACT.md`) runs
the `haso` measure on WaveKit. It is beside the recipe host, not in it: that
host refuses a measure with a service, serves no maps, and takes its settings
from a file, where an operator's are put, shared and kept (`/state`).

- **The measure and the engine are a scan's**: `geecs_analysis.measures.haso`
  on `geecs_data_utils.wavekit.ResidentWaveKit`, which runs the worker a scan's
  `HasoWaveKit` runs. Never compute a number here; `service.py` turns the
  settings into a `HasoSpec` and nothing else.
- **The engine is kept between frames.** Checked against fresh starts, exactly
  equal, over changing backgrounds, references and masks (2026-12-16). A frame
  that fails drops it, so a start (a second or two) follows every refused frame:
  a dark frame is not handed over at all.
- **Two WaveKit processes**, live and LIFT: LIFT takes many seconds and must not
  hold the live wavefront up. About 1.3 GB for both.
- **The sensor's header is its IOC's** (`header_from`: the HDF5 layout its files
  carry), so WaveKit refuses a `sensor_config` that is another sensor's.
- **Millimetres, not grid points**, for the pupil: the two grids differ.
- The tests run the real worker on a stand-in SDK
  (`geecs_data_utils.testing.fake_wavekit`). The real one is tried by hand, in
  the image (`deploy/Dockerfile.wavefront`).

## Rules

- **One algorithm, one home.** Every number comes from GEECS-Analysis'
  `analyze_compiled` on the raw frame, the call ScanAnalysis and the
  optimizer make. This package computes no analysis of its own beyond
  two host values on the raw frame (`raw_max`, `saturated_pixels`). A
  new analysis is a GEECS-Analysis measure, never code here.
  `test_scalars_are_the_cores_own` pins it.
- **Raw frames only.** The stream is the driver's own NTNDArray (an
  areaDetector camera's or a scope's `PVA:OUTPUT`), never a frame after a
  transform or ROI plugin. The frames are then the ones a scan saves, so a recipe
  means the same thing live and offline. A compressed frame (`codec.name`
  set) is refused, as is one whose pixel count disagrees with its
  dimensions: `source.frame_from_ntndarray` decodes the structure itself
  (`nt=False`), because p4p's automatic unwrap runs before the callback
  and an unwrap that raises closes the subscription for good.
- **A failed frame is a flagged result.** An exception from the core
  becomes that frame's `NoResult` flag (alone: never also `NoBeam`),
  NaN scalars and `LastError_RBV`. It never ends the IOC. `NoResult`
  means the analysis raised, never "a sample element is NaN", so
  appending an element changes no flag.
- **Nothing stops quietly.** Anything else that raises in the analysis
  thread ends the process (`os._exit`): a stopped container is seen and
  restarted, frozen records are not. The p4p callback never raises (p4p
  closes a subscription for good when it does): a bad frame is reported
  in `StreamStatus_RBV` and `Connected_RBV`. A subscription p4p drops
  anyway is seen by the source's watchdog, which ends the process. Long-string records are cut by UTF-8 bytes
  (`ioc.fit_text`), which is what softioc counts.
- **The analysis judges no result.** Flags report conditions, and a
  client's masks decide what they mean. A saturated spot keeps its
  numbers.
- **A frame is analysed once.** A PVA monitor delivers the server's held
  value again on every reconnect; the source drops a frame whose
  `uniqueId` and stamp equal the last one's.
- **Newest frame wins.** A frame not yet analysed when a newer one
  arrives is dropped and counted, so a slow recipe shows as
  `Dropped_RBV` rather than as lag.
- **The frame's stamp everywhere.** Every per-frame record is set with
  the NTNDArray's `timeStamp` (`TSE=-2`) and posts on every frame
  (`MDEL=-1`). The sample is set last, so a
  monitor on it sees the frame's other records already posted.
- **The sample is append-only.** Elements are added only at the end
  (`PV_CONTRACT.md`).
- **Live steps are the file's recipe with other steps.** A put of
  `Steps` (`live_steps: true` only) replaces the recipe's `steps` and
  nothing else: the document is compiled by the same `_compile` the file
  is, so a put is refused for exactly what a file would be. The measure
  is never put: the records are built from its scalars before `iocInit`.
  The swap is under the lock `analyze` takes for its recipe, so a frame is
  analysed and flagged (`Edited`, bit 3) with one recipe, and it carries
  the revision it was computed with: `post` shows the revision before the
  sample, and never moves it backwards. The file is the truth at start:
  an edit is never written to it and is gone at a restart, which
  `Revision_RBV` going back to 0 shows a client.
- **Steps are compared as validated.** `compiled_steps_text` is the one
  spelling (each step's name and its non-default parameters, from the
  validated model): the file's steps and a put's are both made by it, so
  `Edited`, `Applied_RBV` and "nothing to change" never depend on how
  JSON was written.
- **Nothing a client puts raises into softioc.** softioc does not handle
  an exception out of `validate`: the put goes through and the record
  shows text that is not running. `_steps_valid` therefore refuses on any
  exception (a `RecursionError` from a deep nest was the case found), and
  a refusal is `validate` returning False, which keeps the record's value
  and does **not** become a CA put error: hence `Refused_RBV`. `Steps`
  and `Revert` are blocking, so a put's completion is its settlement and
  two clients' puts are judged one after the other. The IOC's own write
  to `Steps` (the file's steps after a revert) is processed through the
  same handlers, which let that one text through, so monitors see it.
- **A put's cost is bounded by a revert, not by the schema.** A valid
  step can take minutes a frame (`gaussian` with a huge sigma). `_watch`
  (a thread, `live_steps` only) reverts when a frame has been in analysis
  longer than `live_steps_timeout_s` with steps put. The file's steps are
  never timed.
- **A scope's channel is built as the scan reader builds it.** A line
  recipe reads one channel (`loading.trace_index`, A = 0) of a scope's
  capture: the frame `(samples, channels)` and its NDAttributes
  (`SampleInterval`, `PreTriggerSamples`, `Enabled<CH>` ...) go to
  GEECS-Data-Utils' `scope_capture`, the builder the `pva_stack` reader
  uses, and its `[time, volts]` to `analyze_compiled`, so a live charge
  and the scan's are the same number (`test_the_live_charge_is_the_stack_readers`).
  A capture the builder refuses (no time axis, the channel off) is that
  frame's `NoResult`. The host values read the measured channel's volts.
- **Refused at start:** a line recipe whose input is not the scan's
  capture stack (`loading.data_type: pva_stack`: a LabVIEW `.tdms` file is
  not what the stream carries), a stitched trace or auxiliary channels,
  frame or table inputs, a per-shot-scalar measure, a service measure. `compile_document` refuses
  the inputs itself when no source host is given, as it does for the
  optimizer.
- **Imports:** GEECS-Analysis, GEECS-Schemas and GEECS-Data-Utils only
  (the `live-analysis-edges` import contract). Nothing imports this
  package: it is consumed as PVs (`gateways-are-services`).

## Not yet (the facility arc's next slices)

Calibration inputs, PV inputs from other devices; named recipe variants
and committing a live edit to the recipe; access security on `Steps`.

The image is published from a release tag `geecs-live-analysis-v<version>`
by `.github/workflows/live-analysis-image.yml` (the README's Deploy).

Calibration inputs need a move first. Binding a recipe's tables and file
backgrounds (with the rule that a failed background load falls back to
`background_constant`) lives only in ScanAnalysis' `prepare_recipe`,
which this package may not import. Its scan-independent half moves down
(beside the core, taking the readers as callables), and both hosts call
it; a second copy here is where live and offline would drift.

## Tests

From the package dir: `poetry install --with dev && poetry run pytest -q`.
`test_ioc.py` starts the real command in a subprocess on 127.0.0.1, on
ports picked at random, with every automatic address list off.
