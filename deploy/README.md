# deploy/ — the fleet's host-side recipe

Cross-cutting deployment tooling for the service fleet (the per-service
runbooks live next to each service; the intended fleet is
`docs/platform/fleet_map.md`; the contract this directory implements is
`docs/platform/site_profile.md`).

| File | What it is |
|---|---|
| `site.env.example` | The host half of the site profile — every facility-specific value a service host needs, HTU/Undulator as the worked example. Copy, edit, install at `/etc/geecs/site.env`. |
| `experiments.env.example` | One experiment **instance**'s values (ports by slot, its DB experiment, its CA addressing), installed at `/etc/geecs/experiments/<Instance>.env` and read by the instance template units (`<unit>@.service`) after site.env. The main experiment has no such file. |
| `experiment.sh` | The instance verb: `up <Instance>` writes the instance file (ports from the first free slot), scaffolds the experiment's configs folder when absent, renders + installs + enables `<unit>@<Instance>` (sudo) and prints the ports and the scanner URL; `down` stops and disables them (file, state, configs and data stay); `list` shows every instance. |
| `site_env_lib.sh` | Shared loader (mirrors systemd's `EnvironmentFile=` parsing). Sourced by the two scripts. |
| `render_units.sh` | Fill the `@PLACEHOLDER@` holes in every service's unit template from a site.env into a staging directory; prints the root install lines. |
| `bootstrap_host.sh` | Idempotent, unprivileged fresh-host bootstrap: per-service clones, poetry envs with each service's extras, the baked MCP venv, `config.ini` rendered from site.env if absent, units rendered to staging; prints the root steps. |

Fresh host, in order:

```bash
git clone <repo> <root>/qs-checkout && cd <root>/qs-checkout   # the worker's clone hosts the bootstrap
cp deploy/site.env.example ~/site.env && $EDITOR ~/site.env   # as the service account
deploy/bootstrap_host.sh ~/site.env                           # unprivileged, rerunnable
# ...then the printed sudo lines (site.env → /etc/geecs, units → /etc/systemd/system, enable)
scripts/fleet_status.sh                                       # from any client: every row systemd / clean
```

A second experiment beside the main one is an **instance**: its values in
`/etc/geecs/experiments/<Instance>.env` (from `experiments.env.example`), then
`deploy/bootstrap_host.sh ~/site.env --experiment <Instance>` renders the
instance templates and prints the `enable --now <unit>@<Instance>` lines. It
never re-renders, restarts or pulls under the main experiment's units.
In practice the whole deploy is one verb, run as root. The code steps drop
to the service account, and only the installs and `systemctl` stay root.
The clone holding the script must be readable by the service account.

```bash
sudo deploy/experiment.sh up <Instance> --db-experiment '<DB name>' --address <this host> --broadcast <its broadcast> [--ca-extra '<IOC hosts>'] [--ref <ref>]
sudo deploy/experiment.sh down <Instance>     # then `up <Instance>` again: no flags, the instance file is reused
deploy/experiment.sh list
```

Moving the main experiment from its plain units onto an instance has its own
order, so that two workers never run at once. It is in
`docs/platform/site_profile.md` § "Moving an experiment from plain units to
an instance".

The unit templates themselves stay with their services, each in its
package's `deploy/`; this directory only knows their list, `TEMPLATES` in
`render_units.sh` (the main experiment's units, then the `@` instance
templates). Two shapes to know: GeecsBluesky's `qserver/deploy/` holds three
units (the manager, the `geecs-qserver-ready` readiness oneshot, rendered
and enabled together, and `geecs-tiled-writer`, the Tiled writer over the
engine's spool, from the same clone and env); GeecsArchiver and GeecsCanopy
each carry a `render_conf.sh` that fills their non-unit conf (compose.yaml,
and the archiver's appliances.xml) from the same `site.env`, called by the
bootstrap. The live analyses (GeecsLiveAnalysis) are not units here: each
runs from its own image on the device's host.
