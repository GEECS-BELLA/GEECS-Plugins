# Scanner Configs, Explained

Everything the scanner does is driven by a handful of config files in the
experiment's folder of the configs repository. Each answers a single
question, and a scan is those answers put together. This page is the
plain-language map; the per-field [Schema reference](schema_reference.md)
is generated straight from the code, so it can never drift from what the
scanner accepts. The same reference covers the other kinds GEECS-Schemas
defines — analysis recipes and groups, interlocks, screens, the native-device
registry and its family files, log entries, plot settings and the rest. Edit
any of them in the [Configurator](../web_services/configurator.md).

## The scanner's config kinds

**Preset — "what scan am I running?"**
A saved scan: the devices that record it and the plan call that runs it.
The plan is one of the worker's scan plans — `count` (stand still and
collect shots), `sweep` (move one or more variables through positions,
several axes moving together, or across a grid with `combine: product`) or `optimize` — with its arguments
(`shots_per_step`, the acquisition mode `strict` or `fly`, …). Each device
entry says whether its images are saved and whether it is **required**: a
required device is waited on every shot and a missed shot is refired; a
device that is not still records every shot it takes but never holds one.
A preset *is* a queue item in waiting: the scanner expands it into the plan
call at submission.

**Scan variables — "what am I allowed to sweep?"**
The catalog behind the Variable dropdown. Each entry gives a friendly name
("JetZ (mm)") to a device knob, or defines a *pseudo* variable that moves
several devices together from one number (a jet position that also tracks a
probe stage, for example).

**Trigger profile — "how are shots fired?"**
The machine's trigger states — OFF, STANDBY, SCAN, SINGLESHOT, ARMED — and,
for each one, the exact device writes that put the machine there, in the
order they are sent. A profile can also run scans in GEECS scan mode
([GEECS scan mode](../acquisition/scan_mode.md)) and name a shot gate (the
interlock server that must say safe before each shot). Each operating
condition — laser on, laser off, no gas — is its own profile file, and a
preset names the one it wants.

**Setups — "put the machine in a named state."**
Named checklists of steps — set a variable, wait, check a readback, apply
another setup — one file per setup in `setups/`. A setup is applied as its
own queue item (the scanner's Setups panel, or a Control Room button),
never from inside a scan.

**Experiment defaults — "what applies when a preset is silent?"**
The default trigger profile, whether background telemetry is on, whether
LabVIEW cameras also write their native files, and Master Control's ECS
live dump. The worker reads them at every scan.

## Recorded devices vs background telemetry

A preset's devices are the scan's own: every subscribed scalar of each is a
column of every row, and its images are saved when asked. Everything else
the experiment marks for scan logging is still recorded, the way Master
Control did it: **background telemetry** reads every such scalar into every
row *softly* — from the monitor cache, never waited on. A device that does
not answer when the scan starts is left out of that scan with a log line;
one whose readings are invalid reads `NaN`. Soft recording cannot slow or
stall a scan, so there is no reason to throw that data away. It is on by
default (`ExperimentDefaults.background_telemetry`) and a preset can turn it
off (`Preset.background_telemetry`).

!!! info "Where the database facts come from"

    The GEECS experiment database is **MySQL**. Per-experiment,
    per-device-variable scan policy lives in one table,
    **`expt_device_variable`** (joined to devices via `expt_device`).
    Four columns drive everything this page calls "database behavior":

    | Column | Meaning |
    |---|---|
    | `get` | `'yes'` = the variable is logged for scans — the source of background telemetry |
    | `set` | `'yes'` = written at scan boundaries (the *set-side*: applied by the device itself in GEECS scan mode, never by the engine) |
    | `startvalue` | the value written at scan start |
    | `endvalue` | the value written at scan end |

    The database rows themselves get no schema in this package — device
    facts live below the configs; the configs only *override* them.

Two boundaries follow from the design rather than from preference:

- **Images are only ever saved for the scan's own devices.** File saving
  needs coordination with the device; there is no "soft" version of it.
- **If you need a device synchronous to the shots, it is a preset device.**
  Softness means never waiting; synchronicity means waiting. Does any
  analysis need it shot-by-shot? Then put it in the preset, required.

## How they fit together when a scan runs

```mermaid
flowchart LR
    P["Preset<br/><i>devices + plan call</i>"]
    SV["Scan variables<br/><i>what 'jet_z' actually moves</i>"]
    TP["Trigger profile<br/><i>how shots are fired</i>"]
    ED["Experiment defaults<br/><i>what a preset leaves out</i>"]
    SCAN(("the scan"))

    P -- "sweep axes: jet_z, ..." --> SV
    P -- "trigger_profile: htu" --> TP
    ED -. "when the preset is silent" .-> SCAN
    SV --> SCAN
    TP --> SCAN
    P --> SCAN
```

When you press Start, the preset is expanded and checked before anything
moves: every name must resolve (a device the worker serves, a scan variable
in the catalog, a trigger profile on disk), and every file must validate in
the current schema. A refusal names exactly what is wrong, before any
hardware is touched and before a scan number is used up. Change what a name
*means* (say, add a write to a trigger profile) and every preset using that
name picks up the change.

## Habits worth knowing

- **Typos fail loudly.** Config files are checked when loaded — a misspelled
  field name is an immediate error naming the bad key, not a setting that
  silently does nothing.
- **You describe intent, not mechanics.** Synchronization flags,
  `acq_timestamp` bookkeeping and parallel laser-off files are gone on
  purpose: the engine derives them. The legacy files were regenerated once
  in the new format, and an old-format file is refused rather than converted.
- **`schema_version` is not something you maintain.** It marks the file
  layout generation, and the tools migrate old files forward automatically
  when they load; the number only changes when a field moves or is renamed.

## Where to next

- **[Running a scan](running_a_scan.md)** — what fills the gaps in a preset,
  why the engine never applies the database's scan-boundary writes, and
  where the data lands.
- **[GEECS Scanner](../web_services/scanner.md)** — the page you run scans from.
- **[Schema reference](schema_reference.md)** — every field of every kind,
  its type, default and what it does.
