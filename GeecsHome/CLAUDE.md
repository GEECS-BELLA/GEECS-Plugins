# GeecsHome — Developer Context for Claude

The facility's front page. Configuration and running it: `README.md`.

```
geecs_home/
  site.py     # Site: the site file's models (facility, experiments, rooms, services)
  sources.py  # Sources: cached HTTP reads of the scanners, the Control Rooms and health routes
  view.py     # pure: the answers and the site file -> what the page draws
  app.py      # /, /api/state, /healthz
  static/home.js   # draws /api/state; the tab is the address's hash
```

## Rules

- **It reads and links.** Every route is a GET, and a device or a screen opens
  on the surface that owns it, in a new tab. No PV, no key, no database.
- **One home per facility, one Control Room per experiment.** The Control Room
  needs Canopy and an experiment's registry; the home must work where there is
  neither.
- **It judges nothing.** A device's word, colour and cause are the Control
  Room's (`/api/home/devices`), a run's are the scanner's (`run_word`,
  `run_kit`). `view.py` only sorts and counts them.
- **"Clear" needs every device judged.** A device with no value yet, or whose
  alarms were not read, is `unsure`: said apart from what needs attention, and
  while there is one nothing reads clear or all live.
- **A source that does not answer is said to be unread**, one in another shape
  too. A device answer stands in for at most 30 s while the next is read.
- **Rooms and dormant devices are the site file's**; a dormant device counts
  nowhere, and is flagged when it is on after all or its review date has passed.
- **Reads are shared.** One read per source per period however many tabs poll:
  the Control Room's read asks Canopy about every device.
- **The Systems page reads one file** (`server_ioc_status_file`; its fields:
  `README.md`), written by the facility's own check: the home holds no ssh key
  and runs nothing on a host. A status over 5 minutes old is shown as old, and
  nothing in it reads well.
- The page is drawn from tokens and the kit (`GeecsWebTheme/CLAUDE.md`).
