# Native scope capture stacks

Stacks written by a native EPICS scope IOC's NDFileHDF5 plugin
(`.gitattributes` marks them binary). NDFileHDF5 writes the IOC host's name
as the `hostname` attribute of `/entry/instrument/NDAttributes`; this repo is
public, so a capture from a lab host is committed only after that attribute is
replaced by `ioc-host` and every object is copied (`h5py` `Group.copy`, which
keeps chunks and filters) into a fresh file, so no freed space keeps the old
string — check with `strings` before committing. Values, attributes and
layout are otherwise the writer's. Every `*.h5` here is
read by `tests/test_scope_stack.py::test_a_writer_stack_conforms`, which pins
`geecs_data_utils.io.scope_stack` and the scope kind of
`io.scan_stack.stack_content_kind` against the writer rather than against a
synthetic file. To add one, drop the file here (scrubbed as above) under a
new name and add its row; the test picks it up.

| file | writer | captures | attributes |
|---|---|---|---|
| `sim_2026-12-03.h5` | the scope simulator (ADCSimDetector under the scope family's layout), 2026-12-03 | 5 × 3000 samples × 2 channels, both enabled, 4 ns, 1500 pre-trigger | Float64 (the simulator's; the PicoScope driver writes the integral ones as Int32) |
| `picoscope5242d_2026-12-04.h5` | the PicoScope 5242D's IOC, a by-hand capture on the external trigger, no beam; `hostname` scrubbed | 5 × 3000 samples × 2 channels (A, B; no C/D attributes: a two-channel model), 4 ns, 1500 pre-trigger | Int32 for the integral ones (`PreTriggerSamples`, `Enabled<CH>`, `ResolutionBits`), Float64 for `SampleInterval`, `Range<CH>`, `Offset<CH>` |
