---
name: scan-issue
description: >
  Find out what happened with a scan: it failed, stopped, would not go on,
  ran slowly, missed shots, or lacks data. Use for "what went wrong with
  scan 12", "why was the scan slow", "this camera is always slow when
  recording", "did every shot land", "how did today's scans go", or any
  question about a scan folder. Reads what the scan recorded; needs no
  hardware.
---

# /scan-issue: what happened with a scan

One method for a scan that failed, stopped, ran slowly or lacks data.

## 1. Read the report

`geecs-scan-report` (GEECS-Data-Utils, `scan_report.py`) reads the scan's
folder and prints how it ended, the shots taken, the time
between fires by what it waited for, the last device to deliver, the devices
that missed shots, and the log's warnings and errors grouped:

```bash
cd GEECS-Data-Utils
poetry run geecs-scan-report --date 2026-12-08 --scan 8   # one scan
poetry run geecs-scan-report --date 2026-12-08            # a line for each scan of the day
poetry run geecs-scan-report /path/to/scans/Scan008       # by folder
```

`--experiment NAME` for another than this machine's own, `--json` for a
program. The data share must be mounted (`~/.config/geecs_python_api/config.ini`
names it); if it is not, say so and stop. Where a checkout's environment lacks
the command, `python -m geecs_data_utils.scan_report` is the same.

Without a shell but with the read-only GEECS-MCP server (a Troubleshoot
session), `look_scan` gives the same report, `look_scans` the day,
`look_scan_log` the log and `look_scan_shots` the shot table.

**Compare with the scans around it** (the day's list): the same scan that
worked an hour before says more than any single log.

## 2. Read it by what went wrong

**Failed.** The reason is the scanner's own last words. The cause is usually
the first error, seconds before, or something set before the scan began:

- `MotorLimitsError`: the scan asks for a position outside the axis' limits.
  The preset's range or the limits are wrong, not the motor.
- `<camera>-driver-acquire didn't match True`: that camera did not start. Its
  IOC's log at that time says why.
- `NotConnectedError`: nobody served that PV.
- `CANothing: <pv>`: with a timeout, nobody served it, or a set was not
  answered in time by a device that is there (a `set ... failed` line just
  before says it was a set). With `Channel write request failed`, the PV was
  there and that one write failed. For a set, look at the device and its IOC
  at that moment.
- A Python error from a `geecs_*` module (`KeyError`, `TypeError`): a bug.
  Read the function the traceback names before saying what it is.

A scan refused before it had a number has no folder: the reason is on the
scanner's page and in its queue's history.

**Not finished.** The folder has no end: the scan is still running (the
scanner's page says), or its scanner died. The shot table is written only at
the end, so there is no figure on speed yet; `scan.log` is written as it goes.

**Stopped early.** The scanner records a scan that was stopped as a `success`;
the report says "stopped early" and gives the shots taken. (The number
planned is given for a count alone: a sweep's folder does not hold it.) Look for `paused:`
above it: a scan pauses itself when a required device misses every try of two
shots in a row, is down, or free-runs, when nothing saw a fire, or when the
interlocks withhold permission too long, and then waits for a person. A pause with no
reason was a person's.

**Slow.** Compare the time per shot with the trigger's period (1 s at 1 Hz):

- **An ordinary shot takes two periods, or another whole number of them:** one
  device delivers too late for the next trigger, on every shot. It is the one
  under "last device to deliver", named on nearly every row. Something is
  always last, so it matters only when its time is close to a period or over.
  First suspects: a long exposure (the log's `stamps timed from the trigger:
  exposure ...` line gives the one used), then large frames.
- **Time under "a later trigger than usual, after X was last":** the same thing
  on some shots only. X is often just too late, and each time costs a period,
  though the time per shot looks right, for that is the middle value. Its time
  under "last device to deliver" is close to a period.
- **Much time under "no record from X":** X misses shots, and each costs its
  timeout and another fire (about 3 s). A camera that misses under 1 % is
  known behaviour; more, or one device alone, is that device, its cable or its
  host.
- **Much time under "a step to the next position":** the motor or supply, or
  how tightly it has to settle (the log's `setting ...` and `moving ...` lines give its tolerance).
- **Under "the shot gate's hold":** the interlock server withheld permission.
- **Before the first fire:** getting devices ready. What comes before the log
  begins (the queue, the checks before a scan) is not in the folder.

**Data missing.** `missing` counts the fires a required device gave no record
for; a missed shot was taken again, so the scan can still be whole. The `stack
check` lines compare the frames in a camera's file with the shots, and name the
cameras under each: look for the one whose counts differ. A device
that is down and not required is left out of the scan, with a warning at its
start.

## 3. Go to the source where the report is not enough

In the scan's folder: `scan.log` in full, `ScanInfoScanNNN.ini` (what was
asked), `ScanDataScanNNN.txt` (a row per shot, the values) and
`ScanDataScanNNN-primary.parquet` (a row per fire; `GeecsBluesky/EVENT_SCHEMA.md`
says what each column means). `Not read:` in the report names what the folder
lacks: a scan of LabVIEW, an older one, one that is running and one that failed
before its first shot have no such table.

How the scanner behaves (what refires, what pauses, what refuses) is
`GeecsBluesky/CLAUDE.md`, "Acquisition". Once a device is named, the question
is that device's: its IOC's log at that time and the notes on its type.

## 4. Say it

Lead with what happened and what to do now, then the figures that show it.
Keep apart what was recorded and what you infer: that a camera was last on 38
of 38 shots is recorded, that its exposure is why is not, until a scan with a
shorter one is faster. Say what would settle it.

A bug in this repository: show the draft of the issue, with the scan, the
traceback and the function, and file it only when the person says so.
