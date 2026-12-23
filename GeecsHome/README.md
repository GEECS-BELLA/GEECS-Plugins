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

## The Systems page

Set `server_ioc_status_file` in the site file to show every IOC host and
whether what should run there does. The page reads that JSON file and nothing
else: a facility's own check writes it, every minute or so, on the services
box (BELLA's is the IOC status script in its private facility repo).

| Field | What |
|---|---|
| `checked` | when, ISO 8601 with a time zone; over 5 minutes old, the page says so and calls nothing well |
| `wanted_at` | when the list of what should run was last fetched, or null when the check does not know; over an hour old, the page says so |
| `hosts[].host`, `.ok`, `.error` | its name; whether it was read; if not, why |
| `hosts[].services[].name` | the container or IOC; a stopped one named after a dormant device (`U_Old_Box`: `u-old-box`) is not a fault |
| `.state` | `running`, `restarting`, `stopped` (listed, not running), `bench`, `unlisted` (running, not from its host file); any other word is not known, and never well |
| `.since` | since when, ISO 8601, or null |
| `.behind` | true when it has changes waiting for a deploy; null when not known |

Other fields are ignored.

## Run it here

```
poetry install
GEECS_HOME_FILE=examples/home.yaml poetry run geecs-home
```
