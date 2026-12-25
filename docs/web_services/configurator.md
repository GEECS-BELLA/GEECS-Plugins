# Configurator

The configurator edits the configuration files in the configs repository.
That covers trigger profiles, presets, scan variables, setups, the Control
Room's YAML screens and camera panels, the analysis recipes and the rest: every kind GEECS reads
from it is drawn as a form from its schema. Canopy operator screens
(`.screen.json`) are edited as files and checked by the same gate. It is a service of its own (port 8800 in the reference
deployment).

A save is a commit, under your name. You never edit a file on the share by
hand, and nothing is left uncommitted.

!!! note "Name yourself first"
    Type your name in the header's **Operator** field before saving. It is
    the commit's author. A save without it is refused, and the page
    remembers the name in this browser, as the scanner, the portal, the
    logbook and the Control Room do: behind the front door they share one
    remembered name.

## Finding a document

The rail lists every kind by its plain name, in four groups: **Devices** (what
we have), **Building blocks** (what we can do with them), **Runs** (what
operators launch) and **Views** (what people see). A kind marked
**maintainer** is saved as a proposal for review; one marked **read-only**
(EPICS device types) changes by a pull request to GEECS-Plugins.

Pick a kind and the panel at the top says what it is, when to edit it, what it
builds on and what uses it, with links to those kinds. Beside the plain name
is the kind's real one (`panel_devices`), as the files and this documentation
use it. Below are its files: pick one to open its form. A long list has a
**Find** box. The experiment selector at the top switches experiments.

**All devices**, the first entry, is a look-up: the devices the
experiment can use now, whether each runs on EPICS or LabVIEW, its type and
whether it is connected. Find one by name, type or description, or show only
one of the two. The button at the end of a row opens the device's variables:
what each reads as and what it can be set to, in the words a setup's step
takes, and whether it can be scanned, by what name if not this one (a supply's
`current_sp` is scanned as `current`). Only a number can be scanned: a LabVIEW
one always, an EPICS one once its device lists it under **EPICS devices for
scanning**, where the device's type allows it. It needs the experiment's scanner, which keeps the list, and it changes
nothing. A LabVIEW device is listed when it is enabled in the GEECS database;
after a change there, press **Refresh devices…** on the scanner's page, then
**Read again** here.

![All devices, found by a word](assets/configurator_04_devices.png)

A **scan variables** target offers the same settings, by the name a scan gives
them; type any fragment of the device, the variable or its alias. **Validate**
says which targets no scan can use, and what it would take. It refuses no save.

Devices run from LabVIEW come from the GEECS database, not from here. An
experiment with no EPICS devices of its own has nothing under **EPICS
devices** or **EPICS devices for scanning**, and the page says that is normal.

A document that belongs to another facility's services box is shown
**read-only here**. You can browse it, but it is saved from the box that
owns it or by a pull request. In the shared analysis tree, where each
facility has its own folders, this box's folders are listed first; the list
scrolls, and every other facility's documents follow.

![A recipe open in the configurator](assets/configurator_01_document.png)

An analysis recipe opens in sections (Source, Steps, Measure, Figure,
Summaries, Scan), each closed to one line that says what is in it; open
the one you are changing. A step is one line too, its kind in a list:
open it for its parameters, a link to its reference card and, for the
measure, the scalars it writes. The lists offer only the steps and
measures that fit the recipe's frames (images or traces), and an ROI is
one row per axis. The step and measure lists come from the data portal:
on a box whose configurator has no portal, a banner says so and a step is
typed by name. The YAML of the recipe as edited is shown beside the form.

Press a field, or the heading of a list or a section, and the **Help** panel
at the right says what it means, whether it is required, its default and the
tier its change needs. It stays in view as you scroll and follows the Tab
key. In a narrow window, and in the editor drawer on other pages, it is a
strip at the foot.

A long list is one line per entry (a device, a variable, a step): its name
or number and what is set in it. Press an entry to open it. A list of more
than three has **Expand all** and **Collapse all**; an entry you add, and one
with an error, open by themselves, and a closed entry you have edited keeps a
coloured edge. A list of more than ten also has **Find**, over the names and
the lines you see: it only hides entries, and one you have edited or that has
an error always stays in view.

## Editing and saving

- **Validate** checks the form against the schema, and a setup or a trigger
  profile against the real devices too. **Diff against stored**
  lists what you changed. **YAML** shows the file as it would be written.
  None of these write anything.
- The **Tier** panel says what Save will do with your change:
  - an **operator** change commits to the configs repo's main;
  - a **maintainer** change opens a pull request for the maintainer's
    review (the operator policy, the device registry, derived channels);
  - the strictest changed field decides.
- **Save** first asks the document's reader to check your draft. That is the
  scanner for a trigger profile, the archiver for the archive policy, and the
  data portal for an analysis recipe or group. A refusal is shown at the
  fields it names, and nothing is saved. A check that passes with nothing to ask saves on that
  one press. A check that could not run, skipped part of itself, asks a question or prints a plan
  (the archiver's) is shown first, with a second Save under it to confirm.
  Either way the save commits (or proposes) and says what happened.
- If someone changed the file since you opened it, Save says so, shows what
  your edit would change in the file as it is now, and keeps your edit in
  the form. Nothing is merged for you.
- A trigger profile with no `schema_version` (an empty file, or the retired
  legacy format) is shown invalid, and the scanner refuses it. The form cannot
  save it valid: fix the file by hand in the configs repository, or, when no
  preset or experiment default names it, delete it and save a copy of a valid
  profile under its name (a delete is refused while something names the file).
- Edits you make while a save is on its way stay in the form, marked
  unsaved.

**Whether it took effect** is on the **Log** page. A commit is not the same
as applied: the worker reopens its environment when the queue is idle and
empty, the archiver re-onboards, and a gateway restart
is left to a person: the scanner's **Refresh devices…** with its gateway box
ticked, or the maintainer.
Each row says which.

## New, copy and delete

- **New recipe… / New group…** (on the kind's list, and in the drawer)
  asks for a name, one of this box's folders and, for a recipe, its data
  folder and frame kind. It then opens a draft that already works: no
  processing steps, and the standard measure for those frames. Nothing is
  written until you Save. A name another recipe or job already
  uses, anywhere in the analyzers tree, is refused.
- **New optimizer config…** asks only for a name: it goes in the selected
  experiment's `optimizer_configs/` folder, and is refused for an
  experiment this box does not own. It opens on a placeholder (a `Device:Variable` from 0 to
  1, its own reading as the objective, the random generator): replace the
  variable, the measurement and the generator before you Save, since the
  worker refuses a device it does not know when the optimizer runs.
- **Save as a copy** writes the form as a new file beside the original,
  under a new name.
- **Delete…** first checks whether another document names this one. If one
  does, the delete is refused and the referrers are listed. Otherwise you
  confirm by typing the document's name. The file stays in git's history.
  A delete goes as its tier says; an interlock configuration's delete is
  always a proposal for the maintainer's review, though its saves commit
  (the maintainer's ruling, not a safety check: a save can empty the set).

![The start form of a new recipe](assets/configurator_03_new.png)

## Trigger profiles

A trigger profile lists, for each state (off, standby, scan, armed, single
shot), what is written to put the machine there. Each write's device,
variable and value are offered from the experiment's scanner, as a setup's
steps are:

- only devices and variables a scan can write in a profile are offered. A
  LabVIEW device's have the names of the GEECS database, an EPICS device's its
  own (`trigger_source`, not `Trigger.Source`);
- under the value is what it takes: its units and limits, or its words;
- **Validate** marks a name or a value that does not fit the device, at its
  field. It gives a warning for what it cannot be sure of: a device
  disconnected now, a LabVIEW name in another spelling, a value it has no list
  of words for, a word the GEECS database does not list for a LabVIEW choice
  with long words or very many, a device still being moved to EPICS, or a list
  the scanner could not read whole. Saving is not refused over these;
  **Save** asks the scanner's own check, as before.

For an experiment whose scanner this box does not reach, the page says the
devices were not checked, and names are typed by hand.

## Setups

A setup is a named device state ("low power"): ordered set, wait and check
steps. On a setup's page:

- **The step fields suggest** as you type: the experiment's devices, then
  the variables of the device you chose that can be set (or, in a check
  step, read), then a choice's words. Under the value are its units and
  limits. You can still type anything.
- **Validate** also checks the steps against the real devices, as the
  Control Room would accept them. A problem (an unknown name, a read-only
  variable, a value outside its limits) is shown at its field; a warning (a
  device disconnected now, a number with no limits known now) is listed. If
  the scanner does not answer, it says the devices were not checked. The
  setups yours applies are named, not checked: validate each on its own
  page. A save is never refused over these. A setup run from the scan queue takes fewer
  names than the Control Room.
- **Capture from live…** reads the readbacks of the variables you list
  and drafts a setup from them. Nothing is written to a device.
- **Diff against live** compares the setup as committed with the
  machine now.
- **Apply in the Control Room ↗** opens the Control Room's setups page on
  this setup, where you apply it (and confirm its hazard steps). The link
  shows when the site names the Control Room and this box owns the
  experiment.

![A setup diffed against the live readbacks, and its Apply link to the Control Room](assets/configurator_02_setup.png)

What is applied is the setup as committed: save an edit before you apply.

## From other pages

The scanner's preset panel and the data portal's Analysis tab (**edit**,
with the portal's preview of your unsaved recipe on the scan) open the same
editor in a drawer. The Control Room's home links here. The save is the
same everywhere.
