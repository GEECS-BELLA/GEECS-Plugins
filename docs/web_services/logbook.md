# Logbook

The logbook is where people write down what happened. It has two books:

- the **scan log**, one page per day, built from that day's scan folders,
  where notes attach to a scan, sit between two scans, or cover the day;
- the **ops book**, one page per month, for routine operations that are
  not about a particular scan (a laser alignment, a vacuum pump swap).

It runs on the services box on port **8400** (`/<experiment>/logbook`
behind the site's front door), beside the [scanner](scanner.md) (8300)
and the [Data Portal](data_portal.md) (8200); where each runs is the
[fleet map](../platform/fleet_map.md).

## The scan log

`/day/2026-09-11` is that day's document. Every scan folder that exists
for the day appears as a block with its number, mode, shot count, status,
start time, saved devices and description, read from the scan folder
when the page loads. The shot count is the shots recorded (the s-file's
rows), followed by the plan when the two differ ("7 of 10 planned"). It
reads "10 planned" while the scan is still recording. Nothing has to be created first: a scan shows up in
the log because its folder exists, and the logbook itself stores none of
those facts, so they can never disagree with the data.

- Above the scans sit three day sections: **Day intro** (what today is
  for), **Summary** (what the day came to) and **Calibrations** (the
  run-specific calibrations in use).
- The rail has **Jump to latest scan** at the top, which opens the day's
  newest scan, a calendar (**Go to a day**), previous and next day, and
  a list of the day's scans to jump to.
- Everything starts folded: the day sections, the scans and the notes
  (a folded note still shows its first words). Open what you want to
  read; the page remembers what you opened on each day, in your browser,
  so a reload or a save leaves it as you had it. **Expand all** /
  **Collapse all** opens or folds everything at once, except each scan's
  list of saved devices, which stays as it was. A note you have
  just saved opens.
- An **interscan operation** (press **+ interscan operation** in the gap
  between two scans, or **+ operation before Scan001** above the first)
  is a note about what was done between them. It
  starts open and Expand all / Collapse all leave it open, so you can
  read it with every scan folded.
- A scan's **Conclusion** sits under its description in the scan's
  header, so you can read why a scan was run and what came of it while
  every scan is folded. Press **+ conclusion** under a scan to write one:
  it is an ordinary note on that scan tagged `#conclusion`, and you can
  also type the tag into any note on the scan yourself. The header shows
  the newest one and counts the rest (**+1 more**). To withdraw a
  conclusion, edit the tag out or delete the note. A draft is not shown
  until someone keeps it; an agent's note is posted kept, so it counts as
  yours does.
- A scan's **Type** says what kind of scan it was, and so which standard
  plots it gets. Press **+ type** under a scan, choose a type (they are
  the experiment's scan types, written in the Configurator), and press
  **Set type and post plots**. That writes a note on the scan in your
  name, `Scan type: Electron beams standard #type-electron-beams-standard`,
  and asks the Data Portal to post the type's plots into one note on
  the scan, also in your name. The header then shows the type and how the post is going:
  **waiting** while the scan is still recording (it posts once the scan
  finishes, for up to two hours), **posting**, **posted** with a
  **plots** link to the note, or **not posted** with the reason. Press
  **post again** to redo it, for example after a recipe is fixed. Typing
  the tag into any note on the scan sets the type too; then press
  **post** in the header. The newest type note counts; to change the
  type, choose another. This is how a Master Control scan gets its plots,
  since it never passes through the web scanner. A scan started from the
  web scanner with a **scan type** chosen already has its type (shown as
  claimed by "the scanner") and posts its plots by itself when it
  finishes; a type note written here still overrides it. The picker
  appears only when the logbook is connected to a portal.
- The page keeps itself up to date: other people's notes, edits and new
  scans appear within about ten seconds without a reload. New ones arrive
  folded and marked **new**; the top bar counts them (**2 new ↓** jumps to
  the first). Nothing changes while you are typing, selecting or clicking,
  and a note you are writing or editing is never touched. If the logbook
  or the data share stops answering, the top bar says the page **may be
  out of date**, with the time live updates paused; reload to be sure.
- **Ops book →** in the header goes to this month's ops book, and the
  day page says how many ops notes were written that day.

## The ops book

`/month/2026-09` lists every ops note of the month, newest day first.
Tags written in notes (`#laser`, `#vacuum`) become chips at the top;
click one to show only those notes, **× clear filter** to show them all.
The **Filter notes…** box searches the text. Each day links to that
day's scan log with **scan log →**.

The ops book reads only the logbook's own store, never the data share,
so it stays fast when the share is slow.

## Write a note

Both books use the same composer.

1. Pick where the note goes: a scan's block, the gap between two scans
   (an interscan operation),
   the day (**Day intro**), or a day in the ops book.
2. Optionally start from a type button (the site's templates, such as
   *result*, *fault*, *laser*, *handover* or *maintenance*). A template
   carries its tag.
3. Write in markdown. Type `#tag` anywhere to tag the note. Paste or
   drop an image to attach it; paste a table from a spreadsheet and it
   becomes a markdown table. In a saved note, click an image to enlarge it
   to the note's full width and click again to shrink it; ⌘-click
   (Ctrl-click) opens the original in a new tab.
4. Enter your name and press **Save**. The name box starts with the name
   remembered in this browser, shared with the other GEECS surfaces, so
   on a shared machine check it is yours.

After saving, a note can be edited or deleted. Every change keeps the
previous version, and a deleted note is hidden rather than erased, so it
can be recovered. If two
people edit the same note, the second save is refused with the current
text rather than silently overwriting the first.

Notes written by an agent are posted like anyone's and marked as an
agent's. A draft (one a writer asked for explicitly) shows a "nobody has
reviewed this" banner until **Keep in log** makes it part of the record.

## Start a day's calibrations

An empty **Calibrations** section offers **Copy from <last run>**: it
copies the most recent earlier day's calibration notes, images included,
as new notes under your name, in the same order. Each calibration is its
own note, so you edit just the one that changed; folded, each shows its
label. Each copy ends with a link to the note it came from. The offer goes once the day has a
calibration note, so a sheet is never doubled.

A first sheet kept as a Word document (.docx) can be brought in once,
through the logbook's API rather than the page: each row of its table
becomes its own note, a heading with the row's text and pictures under
it, and a drawing made of shapes is marked where it was.

```bash
curl -F "file=@calibrations.docx" --form-string "author=<your name>" http://<logbook>:8400/api/day/YYYY-MM-DD/sections/calibrations/import
```

## Link notes together

Every note's **Link** button copies its permalink, `/entry/<id>`. Paste
it into another note and it becomes a labelled link to that note. A
permalink opens whichever page shows the note, in either book.

Figures can also arrive from the Data Portal: its **send to scan log**
button posts a plot into that scan's entry.

## Where notes are kept

Notes live in the logbook's own database on its host, and each is
also written out as a markdown file under `{experiment}/logbook/` on the
data share, in the same year/month/day layout as the scan data but
outside the scan folders (the Summary and Calibrations notes in
`summary/` and `calibrations/` under each day). That copy is readable without the logbook
running and is backed up with the share. The logbook never creates or
changes anything inside a scan folder.

### Reading from the share alone

Where the logbook runs with snapshots on (`--snapshot-interval`), each
day is also saved as one web page, `day.html`, in that day's folder under
`{experiment}/logbook/`, and `logbook/index.html` lists them, newest
first. Open either in a browser straight from the share — no logbook
service needed, so this works wherever the share is reachable. The page
is the day as the logbook drew it, read-only and marked with the time it
was saved: scans, notes and images, Expand all, links to other days (a day nobody wrote in has no file, so
the browser says it cannot find it). It cannot take notes, does not update itself, and has no variable
lookup or calendar; it is redrawn within a tick of the next change.
