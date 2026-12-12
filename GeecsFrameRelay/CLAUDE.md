# GeecsFrameRelay: Developer Context for Claude

The frame relay (#1592 piece 3, its MVP): a camera host's watched cameras,
by form and rate, to viewers on the lab network. `FRAME_CONTRACT.md` is
what it serves and is pinned by `tests/test_contract.py`; a change to a
header, a parameter, a status or the refusal changes both in one PR.

## Layout

```
geecs_frame_relay/
  contract.py   # the contract's names: pinned against FRAME_CONTRACT.md
  settings.py   # the settings file: the host's link and each camera's profile (rules 4-6)
  budget.py     # rule 7: scan writes + viewers + MJPEG against the link
  frames.py     # NTNDArray -> owned frame -> a form (full, region, overview) -> LE uint16 + gzip
  relay.py      # streams, caps, the monitor while watched, the HTTP routes
  __main__.py   # geecs-frame-relay check | serve
  static/viewer.html  # the test viewer page
deploy/         # Dockerfile (context = this folder), relay.example.yaml
scripts/load.py # the load client of the host measurements
```

## Rules

- **Source.** Only a camera's raw `PVA:OUTPUT` on this host, found through
  `EPICS_PVA_NAME_SERVERS` (the cameras' PVA server ports), never a
  broadcast and never a chain plugin. The relay never sits between a camera
  and an analysis or a loop: they subscribe to the camera themselves.
- **Only while watched.** A camera's monitor opens with its first stream and
  closes with its last; a stream is released when its viewer stops asking
  for `release_after_s`.
- **Newest only.** The relay holds the newest p4p value per watched camera
  and renders a form at most once per display period, for all its viewers.
  A viewer is sent no new frame within one period of its last.
- **No intra-repo imports.** It depends on nothing in the repo, so its image
  builds from this folder alone (the `frame-relay-edges` import contract).
  The shared NTNDArray decoder of #1523 is a later slice.
- **No facility values.** Hosts, PVs, ports and link speeds are in each
  host's settings file in the private facility repo.
