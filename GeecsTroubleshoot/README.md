# GeecsTroubleshoot

Something is wrong: an operator picks the device, the IOC or the scanner, then
what they see. Read-only checks run at once, and the result is posted to the
operations logbook, with a line left for what fixed it.

- The operator's page: [Troubleshoot](../docs/web_services/troubleshoot.md).
- The rules for changing it: [CLAUDE.md](CLAUDE.md).

## A new facility

On a box that already runs the logbook and the scanner, one key in
`/etc/geecs/site.env` is enough:

```
GEECS_TROUBLESHOOT_PORT=8950
```

and, without a front door on that box, `GEECS_TROUBLESHOOT_BIND=0.0.0.0`: the
default is for a front door and answers nobody else. Then
`deploy/bootstrap_host.sh --only troubleshoot`. The experiment is
`GEECS_EXPERIMENT`; its logbook and scanner are found on this machine at their
usual ports, and the Control Room by its own `GEECS_CONTROL_ROOM_*` keys.

Ask what is connected (it reads, posts nothing, and exits 1 when a source that
is set does not answer):

```
sudo systemd-run --quiet --wait --pipe -p User=<service account> \
  -p EnvironmentFile=/etc/geecs/site.env -E GEECS_TROUBLESHOOT_STATE_DIR=/tmp \
  -E HOME=<its home> -p WorkingDirectory=<checkout root>/troubleshoot-checkout/GeecsTroubleshoot \
  <GEECS_POETRY> run geecs-troubleshoot check
```

(`site.env` is systemd's format: a shell that sources it can stop at a value
with a space.)

Each source adds evidence, and a check whose source is not set is left out:

| Source | Key | Without it |
|---|---|---|
| Logbook | `GEECS_TROUBLESHOOT_LOGBOOKS` (default: this box's) | nothing is posted |
| Scanner | `GEECS_TROUBLESHOOT_SCANNERS` (default: this box's) | no scanner cases |
| Control Room | `GEECS_TROUBLESHOOT_CONTROL_ROOM_URL` (default: this box's, by its port key) | a device's connection only: no values, alarms or heartbeat, no shared services |
| Device registry | `GEECS_CONFIGS_ROOT` (the site's own key) | a device is not matched to its IOC |
| IOC status | the Control Room's; `GEECS_TROUBLESHOOT_IOC_STATUS_FILE` names the file it reads, for when it does not answer | no IOC cases, and nothing about a device's IOC |

The browser addresses (without them a post and its case do not link to each
other), several experiments on one box and extra health routes:
the keys' comments in `deploy/site.env.example`. Last, link the page where
operators start: an entry in `GEECS_SURFACES`, and one in the Control Room's
home file.

## Addresses

A link can name the subject and the problem; it fills the form and creates
nothing: `/device/<name>[/<problem>]`, `/ioc/<host>/<service>[/<problem>]`
(a shared service's host is `services`), `/scanner/<experiment>[/<problem>]`.
`GET /api/cases/<id>` is a whole case; `GET /healthz` answers while the process
runs.

## Development

`poetry install`, `poetry run pytest`. The tests answer for every service in
memory and post to the real logbook app.
