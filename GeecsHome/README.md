# GeecsHome

The facility's front page (`geecs-home`, port 8850): a card and a tab per
experiment, what needs attention, the devices by room, the devices that are
off on purpose, and links to every other surface. The same page at every
facility; one site file says what it shows. It reads other services over HTTP
and writes nothing.

## Configure

Copy `examples/home.yaml` to the services box (`/etc/geecs/home.yaml`), fill it
in and name it in `site.env`:

| Key | What |
|---|---|
| `GEECS_HOME_FILE` | the site file; required |
| `GEECS_HOME_PORT` | the port; without it `deploy/bootstrap_host.sh` installs no home |
| `GEECS_HOME_BIND` | the address it listens on, default `127.0.0.1` |

The file is read once: restart `geecs-home` after an edit. A file that does not
validate stops the start, and the reason is in the journal.

A facility without a Control Room leaves `server_control_room_url` out: its
experiments show their run and their links, and no devices.

## Run it here

```
poetry install
GEECS_HOME_FILE=examples/home.yaml poetry run geecs-home
```
