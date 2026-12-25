# GeecsTroubleshoot

Something is wrong: an operator picks the device, the IOC, the scanner or one
scan, then what they see. Read-only checks run at once, and a second button posts the
result to the operations logbook, with a line left for what fixed it.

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
`GEECS_EXPERIMENT`; its logbook, scanner and Data Portal are found on this machine at
their usual ports, and the Control Room by its own `GEECS_CONTROL_ROOM_*` keys.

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
| Data Portal | `GEECS_TROUBLESHOOT_PORTAL_URL` (default: this box's); it lists the scans and reads their folders. `GEECS_CONTROL_ROOM_PORTAL_URL`, its address in a browser, makes a case link to its scan | no case about one scan |
| Control Room | `GEECS_TROUBLESHOOT_CONTROL_ROOM_URL` (default: this box's, by its port key) | a device's connection only: no values, alarms or heartbeat, no shared services |
| Device registry | `GEECS_CONFIGS_ROOT` (the site's own key) | a device is not matched to its IOC |
| IOC status | the Control Room's; `GEECS_TROUBLESHOOT_IOC_STATUS_FILE` names the file it reads, for when it does not answer | no IOC cases, and nothing about a device's IOC |
| Restart helper | `GEECS_TROUBLESHOOT_RESTART_SOCKET` ("Restarting an IOC", below) | no case offers a restart |
| IOC logs | `GEECS_TROUBLESHOOT_IOC_LOG_DIR` ("The IOC logs", below) | nothing an IOC printed |

The browser addresses (without them a post and its case do not link to each
other), several experiments on one box and extra health routes:
the keys' comments in `deploy/site.env.example`. Last, link the page where
operators start: an entry in `GEECS_SURFACES`, and one in the Control Room's
home file.

## The IOC logs

A folder with one `<host>.json` per IOC host, written every few minutes by the
facility's own collector, so this service needs no key to a host and no Docker
rights:

```
{"read": "<ISO time with its zone>",
 "services": {"<IOC's service name>": {
   "seen": "<ISO time with its zone>", "started": "<Docker's UTC time>",
   "began": "<time or null>", "ready": "<time or null>",
   "errors": [{"text": "...", "count": 3, "first": "<time>", "last": "<time>",
               "minutes": ["2026-12-23T10:41", "2026-12-23T10:42"]}],
   "tail": [["<time>", "<line>"]],
   "previous": {the same, of the container this one replaced}}}}
```

`seen`: when the container was last there. `began`, `ready`: when the IOC last
said that it starts and that it finished; null for a program that is no IOC.
`minutes`: the last three different minutes a line was printed in. A line
that repeats now is a problem; an older one is quoted only when fewer than three
other IOCs print it, since a healthy IOC prints some at every start.

## Restarting an IOC

With `GEECS_TROUBLESHOOT_RESTART_SOCKET` set, a case about an IOC, or a device
that has one, offers to restart it: a name and a confirmation, no password. It
is refused while a scan runs, or while no scanner says that none does (an
experiment without a scanner address gets no restart). The page then
looks whether the fault is gone, and the logbook gets who pressed and what came
of it. Without the setting no case offers one.

`<this page>/restart/<host>/<IOC>` is the same button with no report: any page
may link there. A press opens a case that holds the restart and nothing else,
and only the restart is posted. The Control Room links there from its Systems
page and from a native device's page once `GEECS_CONTROL_ROOM_TROUBLESHOOT_URL`
is set.

This service has no key to a host and starts no program: it asks the
facility's own helper on that local socket, which decides what may be
restarted. One JSON line each way:

```
{"do": "check" or "restart", "host": "<IOC host>", "service": "<IOC's service name>"}
{"result": "...", "text": "<a sentence for the person>"}
```

`check` changes nothing and answers `can` or `refused`; the text of `can` is
what the person should know before the press ("only when the stage stands
still"), or empty, and the confirmation shows it. `restart` answers when
it is over: `done`, `no_camera` (started, and its camera refused it),
`not_ready` (started, and slow), `failed`, `refused`
(nothing was touched) or `unknown` (it may have happened). HTU's helper is
geecs-epics' Ansible role `ioc_restart`: it runs on the services box as an
account of its own, whose key can only restart the IOCs that are in service on
each host. Another facility applies the same role with its own sentences
and web services' group (the role's defaults name both), or writes one that answers
these two questions.

## Investigating a case

`geecs-troubleshoot investigate <a case's address>` opens a Claude session on
the case in your terminal. It says what is wrong and what to do, and you can
answer ("cable and power are fine, what next?"). It can look at anything the
read-only GEECS-MCP server shows (states, logs, live values, hosts, history,
scans, the logbook) and at the facility's repos, and it can change nothing. It runs
on your own machine with your own key; the page's service holds none. `--model`
picks another model.

What you type is yours, though: a line that starts with `!` runs on your
machine, as in any Claude Code session.

It needs [Claude Code](https://code.claude.com), this package with its extra
`investigate`, and the read-only server set up
(`GEECS-MCP/deploy/DEPLOYMENT.md`, "The read-only server"). Then:

```
export GEECS_TROUBLESHOOT_CLAUDE_URL=<the model's address>
export GEECS_TROUBLESHOOT_CLAUDE_KEY=<your key, sent as a Bearer token>
export GEECS_TROUBLESHOOT_LOOK="<GEECS-MCP's python> -m geecs_mcp --read-only"
export GEECS_TROUBLESHOOT_REPOS=<the facility repo's clone>:<this repo's clone>
```

The first time, Claude Code asks for a colour theme and whether you trust the
folder: choose **Yes** (its default is to exit). A clone that does not know
its main branch needs `git remote set-head origin -a` once.

The session reads copies of what is committed on each repo's main branch as
you last fetched it, never the clone itself. Copies, cases and the
conversations are kept in `~/.geecs-troubleshoot` (`GEECS_TROUBLESHOOT_HOME`:
a folder of its own), readable by you alone.

## Claude on a case's page

The same session, for an operator in the browser: **Investigate** on a case's
page starts it, the answer appears as it is written, and they can go on
talking. It is off until a facility sets it up, and the page then has no such
part.

A service of its own runs the sessions, `geecs-troubleshoot chat`, as an
account of its own, because it holds two keys: the model's, and an ssh key the
IOC hosts know. It answers this machine alone; the page's process hands it the
words. It asks nobody who they are, so any program on the box can use its
port, and anyone who can open the page can use it. So it has limits (the head
of `chat.py`): two answers at once, ten minutes for one, 20 answers a day on a
case and 150 on all. Conversations are kept in its home, one file a case.

Set it up once, on the box that runs Troubleshoot, in one shell and in this
order. The account's home holds everything but the model's key.

**1. The account, and Claude Code.** The number pins its version: what a
session cannot do rests on its options, and the service never updates it.

```
cd /
H=/var/lib/geecs-troubleshoot-chat
sudo useradd --system --create-home --home-dir $H --shell /usr/sbin/nologin geecs-troubleshoot-chat
sudo chmod 700 $H
as() { sudo -u geecs-troubleshoot-chat -H "$@"; }
as mkdir -p -m 700 $H/.ssh $H/.config/geecs_python_api
as bash -c 'curl -fsSL https://claude.ai/install.sh | bash -s 2.1.358'
```

**2. Its two ssh keys**: one for the IOC hosts, one that can only read the
private facility repo. A public facility repo needs no second key and is
cloned by its `https` address.

```
as ssh-keygen -q -t ed25519 -N "" -C geecs-look -f $H/.ssh/id_ed25519
as ssh-keygen -q -t ed25519 -N "" -C geecs-troubleshoot-chat -f $H/.ssh/facility_repo
as tee $H/.ssh/config <<'END'
Host facility-repo
    HostName github.com
    User git
    IdentityFile ~/.ssh/facility_repo
    IdentitiesOnly yes
END
as cat $H/.ssh/facility_repo.pub
as ssh -T facility-repo
```

Add the line that `cat` printed to the facility repo on GitHub (Settings,
Deploy keys, without write access) before the last command. That one asks
about GitHub's host key: compare it with
[GitHub's fingerprints](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints),
then answer `yes`. It should greet the repo by its name.

**3. The clones and the programs.** The service fetches both clones by itself.

```
as git clone https://github.com/GEECS-BELLA/GEECS-Plugins $H/GEECS-Plugins
as git clone facility-repo:<owner>/<the facility repo>.git $H/<the facility repo>
as python3.11 -m venv $H/venv
as $H/venv/bin/pip install $H/GEECS-Plugins/GEECS-MCP $H/GEECS-Plugins/GeecsTroubleshoot
```

**4. The IOC hosts.** On each one, install `geecs-look` and the first key,
held to it (`GEECS-MCP/deploy/DEPLOYMENT.md`, "The read-only server"): that
key can then look, and do nothing else. **Do not put it there without that
line**: the account it logs in to can do anything on the host. Then accept
each host's own key once; it should answer with the host's load:

```
as cat $H/.ssh/id_ed25519.pub
as ssh <account>@<address> load
```

**5. The read-only server's settings.** Write them, as that same page says,
with `as tee $H/.config/geecs_python_api/config.ini`. Its `inventory` can be
the copy that each session refreshes:
`$H/sessions/work/<the facility repo>/ansible/inventory/hosts.yml`, written
out in full.

**6. The model's key**, alone, in a file of root's:
`GEECS_TROUBLESHOOT_CLAUDE_KEY=<key>`.

```
sudo install -m 0600 /dev/null /etc/geecs/troubleshoot-chat.env
sudoedit /etc/geecs/troubleshoot-chat.env
```

**7. In `/etc/geecs/site.env`.** `GEECS_TROUBLESHOOT_CHAT_MODEL` picks another
of the models in `investigate.MODELS`; empty is the first.

```
GEECS_TROUBLESHOOT_CHAT_PORT=8951
GEECS_TROUBLESHOOT_CLAUDE_URL=<the model's address>
GEECS_TROUBLESHOOT_REPOS=/var/lib/geecs-troubleshoot-chat/<the facility repo>:/var/lib/geecs-troubleshoot-chat/GEECS-Plugins
```

**8. Start it**, and restart the page's service so that it shows the new part:

```
sudo install -m 0644 <a clone>/GeecsTroubleshoot/deploy/geecs-troubleshoot-chat.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now geecs-troubleshoot-chat
sudo systemctl restart geecs-troubleshoot
```

What went wrong with an answer: `journalctl -u geecs-troubleshoot-chat`.

To update it: `as git -C $H/GEECS-Plugins pull`, the `pip install` line again
with `--force-reinstall --no-deps` and `GEECS-Schemas` and `GeecsWebTheme`
added, `geecs-look` on the hosts again if it changed, then restart it. To
update Claude Code: its line in step 1 with the newer number, then ask on any
case that it run `id` and read `/etc/hosts`; it must be unable to do either.
To turn it all off: empty the port and restart both.

## Addresses

A link can name the subject and the problem; it fills the form and creates
nothing: `/device/<name>[/<problem>]`, `/ioc/<host>/<service>[/<problem>]`
(a shared service's host is `services`), `/scanner/<experiment>[/<problem>]`,
`/scan/<experiment>[/<problem>]?day=2026-12-08&scan=11`.
`GET /api/cases/<id>` is a whole case, `/api/cases/<id>/chat` its conversation with Claude; `GET /healthz` answers while the process
runs.

## Development

`poetry install`, `poetry run pytest`. The tests answer for every service in
memory and post to the real logbook app.
