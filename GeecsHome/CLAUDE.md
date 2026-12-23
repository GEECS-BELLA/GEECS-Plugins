# GeecsHome — Developer Context for Claude

The facility's front page. Configuration and running it: `README.md`.

```
geecs_home/
  site.py     # Site: the site file's models (facility, experiments, rooms, services, dormant)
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
  `run_kit`). `view.py` only sorts and counts them: `unknown` (no value yet) is
  counted apart from what needs attention.
- **A source that does not answer is said to be unread.** Never its last
  answer, never "all live".
- **Room and dormant are the site file's.** A dormant device counts nowhere,
  and is flagged when it is live after all or its review date has passed.
- **Reads are shared.** One read per source per period however many tabs poll:
  the Control Room's read asks Canopy about every device.
- The page is drawn from tokens and the kit (`GeecsWebTheme/CLAUDE.md`).
