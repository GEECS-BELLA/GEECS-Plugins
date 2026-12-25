# GeecsTroubleshoot — agent guide

A click-through report, read-only checks, one logbook entry if asked. Keep it that
small: a subject, a problem, a list of checks.

| Module | Holds |
|---|---|
| `settings.py` | The environment's keys and their defaults |
| `reads.py` | Every read of another service (`Reads`), and the GET-only transport |
| `checks.py` | The checks, and `run` |
| `scan_checks.py` | The checks of one scan, from the Data Portal's report of its folder |
| `paths.py` | The problems of each kind and the checks they run |
| `subjects.py` | The pick lists, with their last good copy |
| `desk.py`, `store.py` | A case's life; the cases on disk |
| `post.py` | The entry's text and the logbook client, the one write |
| `restart.py` | Which IOC a case is about, whether it may be restarted now, and the question to the facility's helper |
| `doctor.py` | `geecs-troubleshoot check` |
| `investigate.py` | `geecs-troubleshoot investigate`: a Claude session on one case, on a person's machine; the session's lock |
| `chat.py` | `geecs-troubleshoot chat`: the service that runs that session for a case's page |
| `talk.py` | The page's calls to that service |

## Rules

- **It reads.** `GetOnly` refuses any method but GET, whatever a check asks:
  the services it reads take writes with no password. The logbook client is
  the one exception over HTTP, and it only creates entries. No check runs a command,
  opens a PV or touches a device's own port: ask the service that already
  watches it.
- **One act: restarting an IOC**, when a person presses, on a case or on its
  own (`/restart/<host>/<IOC>`: `ONLY_RESTART`, a case with no report, which
  has no report to post). Only
  `restart.py` asks for it, on the helper's local socket; the page never
  decides what may be restarted (the IOC's host does), and never restarts
  while a scan runs or while no scanner says that none does. An outcome nobody
  gave is `unknown`, never "restarted". Every restart that may have happened is
  posted with its name. Another kind of act is a decision of the owner, not a
  second verb.
- **The subject decides the checks; the problem is a hint.** A problem may add
  a check and never removes one (pinned), so a wrong guess costs nothing.
- **Three states, and `unknown` is not a fault.** A source that does not
  answer, or is too old, is `unknown` with the reason. A source the facility
  has not set raises `NotHere` and its checks are left out. The one exception
  is a shared service's own health route: no answer there is the finding.
- **"No fault" needs every device read.** Which device has a fault, is unsure
  or is off on purpose is the Control Room's judgement (`attention`,
  `unsure`, `dormant`), never decided again here; with one unread, the answer
  is `unknown`. A partial list keeps what the last good one had.
- **A scan is its day and its number** (`2026-12-08/11`), never a queue item or
  a run's uid: people say it so, and its folder is found with no catalog. Its
  folder is read by the Data Portal (`geecs_data_utils.scan_report`); this
  service has no data share. What the report says is told, and why is left to
  who looks closer: the whole of it is in the finding's `lines`.
- **Say what the source says.** `iocs.json` knows a container runs, never that
  its IOC serves; a LabVIEW device's connection is all that is known of it.
- **An error line in a log is not a fault.** Healthy IOCs print some at every
  start, so `ioc_log` calls a line a problem only while it repeats, and tells
  an older one only when few other IOCs print it. A device's error text stays
  after its error: it is quoted, and is a problem only with the device's state. Which bit of a device is a fault is its
  family file's `fault`, never its alarm: a motor in alarm marks "done moving".
- **No key here that can write.** Canopy's journal needs one that also sets
  devices, so the Control Room reads it (`/api/devices/<name>/writes`).
- **A check posts nothing.** The report is posted when a person presses for it
  on the checked case, in that person's name (the owner's ruling, 2026-12-25);
  a restart is posted without asking.
- **One case, one entry.** The case id is in the post, and an entry is looked
  for before it is created, in the logbook's change feed to its last page (its
  month listing stops at 2,000), so a retry after a lost answer makes no
  second one. The same report within `desk.SAME` opens the case there is.
- **Other services' words are data.** `post.plain` escapes them (no markdown,
  no `#tag`); the pages set text, never markup.
- **The investigation looks at anything and changes nothing**, and what holds
  it to that is `investigate.command`, not `TOLD`: no tool that writes, runs
  a command or starts an agent, files below its own folder alone, and one MCP
  server, the read-only one (GEECS-MCP, "The read-only server"). A tool is
  added there only if it cannot change anything. What should be changed it
  says, and a person does it.
- **One lock, in one place.** `chat.py` starts the session with
  `investigate.command` and adds only how to talk with it. A person's words go
  in by standard input after fixed words, never as an argument. What Claude
  Code, git or the gateway says of a failure goes to the log, without the key.
- **A message is one run that ends.** Nothing waits between two messages, and
  whatever ends one (its answer, Stop, the time limit, the service's end) ends
  its whole process group (`chat._end`, pinned). A turn is settled only once
  that group is gone, so that Stop reaches every session.
- **The page's process starts nothing** (an import contract and a test):
  `talk.py` hands on words, and its POST to `chat.py` is the second exception
  to reading alone.
- **It reads copies of what is committed**, never a checkout, which also
  holds keys and unfinished work.
- **No free text from the operator** in a report (the owner's
  ruling, 2026-12-23): the name is the one typed field. An investigation is a
  conversation: what the operator confirms is what it needs most.
- **A new facility starts with one key.** Nothing here names a site, a new
  source is optional with a line in `doctor.py` saying what is lost without
  it, and a default is the services box's own.

## To add

- A problem: a row in `paths.PROBLEMS`.
- A check: an async function of a `Context` in `checks.py`, and its name in
  `STANDARD` or in the problem that adds it. Raise `Unread` for what could not
  be read.
- A kind of subject: `models.Kind`, both tables of `paths.py`, its list in
  `subjects.py`, its page address in `app.py`, its names in `report.js`.

The page's service runs as the shared service account and holds no key. What
holds one, `chat.py`, is another process with an account of its own.
