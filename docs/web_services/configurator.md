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

The rail lists every kind. **Configs repo** holds the files you edit;
**package data** (family files) is shown read-only, because it changes by a
pull request to GEECS-Plugins. Pick a kind to list its documents, then pick
a document to open its form. The experiment selector at the top switches
experiments.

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

## Editing and saving

- **Validate** checks the form against the schema. **Diff against stored**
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
editor in a drawer. The Control Room's launcher links here. The save is the
same everywhere.
