# GeecsLogbook

The logbook: two books in one store, its own web service (port 8400).

- **Scans**: `/day/2026-09-11`, one page per day over that day's scan
  folders. A day is a **query**, not a document: scans appear because
  their folders do, and their facts are read per request, never stored.
  Above them sit the day sections (Day intro, Summary, Calibrations, with
  **Copy from** the last run's calibrations).
- **Ops**: `/month/2026-09`, routine operations read by month, from the
  notes store alone (never the share), with tag filters.

Notes cite each other by permalink (`/entry/{id}`), stored relative so no
mount prefix reaches the record. An agent's notes are posted like anyone's,
marked as an agent's by their kind; the Data Portal's **send** posts plots into a scan's entry.
Composer type buttons come from `logbook_templates/*.md` in the configs
checkout (`examples/logbook_templates/README.md`).

This package is a **consumer of scan folders**, never a producer (the
repository `CLAUDE.md`'s invariant).

```bash
geecs-logbook --experiment <name> [--notes-db PATH] [--templates-dir DIR]
```

- The user guide: `docs/web_services/logbook.md`
- Deployment (the unit and its `@<Instance>` template, the state
  directory, the reverse proxy): `deploy/DEPLOYMENT.md`
- Design and developer rules: `CLAUDE.md`
