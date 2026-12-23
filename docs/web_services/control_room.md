# Control Room

The Control Room is the experiment's home page and its device screens, in
the browser. The home tells you at a glance what is running, which devices
are not live or in alarm, and whether the machine still matches its
baseline. From it you open the screens: dense control panels, one per area,
where you read and set devices. It is a service of its own (port 8700 in
the reference deployment) over Canopy and the GEECS device module, so the
same page works from any machine that can reach it.

Every write you make goes through the GEECS device module, which checks it
(who may write, the device's allow list, the hazard confirm, the run lock,
the limits) and writes one journal row naming you. The page sends each
write **once** and shows the module's answer; it never retries on its own.

!!! note "Name yourself first"
    Type your name in the header's **Operator** field before writing,
    running an action or saving a preset. Without it nothing is sent and a
    screen widget says `unsent · name yourself in the header first`. The name goes
    into the journal; the page remembers it in this browser. The name is
    shared with the other GEECS surfaces in this browser (a name typed in
    the scanner, the logbook or the portal fills it here), so on a shared
    machine check it before a write.

## The home

The screenshots on this page are from the simulator bench, running under
the reference deployment's experiment name.

![The Control Room home](assets/control_room_01_home.jpg)

### The strip

The top row is the summary:

| Field | What it says |
|---|---|
| **Run** | The scan engine's state as the scanner sees it (`idle`, `running`, `paused`, …), with the current scan and shot. `scanner not configured` when the deployment gives no scanner address. |
| **Not live** | How many devices are not fully live. |
| **In alarm** | How many devices have an error. |
| **Baseline** | Shown only when a preset is marked golden. `as baseline` when every saved row matches the live value, `N differ` when some do not, `N not compared` when a row could not be read; it never says `as baseline` while a row is uncompared. |

### Not live and In alarm

Two lists below the strip. **Not live** is every device whose state is
anything but `live`; **In alarm** is every device whose state or any of
whose roles reads `error`. Each row gives the device, its family, its state,
the cause (which roles read which word), its IOC, and the last command the
module journaled for it. A list the module could not give reads `unknown`,
never `none`: an empty list is a fact, an unknown one is not.

The words are the module's verdicts, the same on the home and on every
screen:

| Word | Meaning |
|---|---|
| `live` | The value is being produced now: its counter advanced recently, and it is not in alarm. |
| `stale` | Connected, but the value has stopped updating (its counter has not advanced for a few seconds). The number on screen is old. |
| `off` | The computation behind the value is switched off on the IOC (a statistics plugin disabled, for example). |
| `not answering` | The IOC answers, but the hardware behind it does not (a read, communication or timeout alarm). |
| `unreachable` | The PV is not connected: the IOC, the gateway or the network is down. For a LabVIEW device served by the CA gateway, its device is Disconnected. |
| `error` | A major or invalid alarm, or a tripped fault bit. |
| `unknown` | Nobody can say: the module or the live-value stream is silent, or the record was never processed. |

On a screen you may also see `unknown role` (the screen names a role the
module does not list for that device) or `wrong kind` (the role exists but
does not fit the widget, a setpoint bound to a read-only value, say). Both
are screen-file problems to report, not device faults.

A screen that cannot be drawn at all names its problems instead, and when
they share one cause, that cause comes first: the module has not read the
GEECS DB (its login refused, say), so no DB device on the screen can bind.
Fix the cause, not the screen. The error page asks the server again every
30 s on its own (no script runs on it), so it draws once the module's next
DB read succeeds, within a minute or two; a missing screen file does not
retry.

A value changing on screen is never evidence that it is live; only the
word is.

### The launcher

The launcher lists the experiment's screens by area, a device picker per
family (cameras, motors, supplies, …), and links to the other services
(Scanner, Data Portal, Logbook, Transport, Config editor). A screen opens
here, or, when it is a Canopy operator screen, in Canopy's screen viewer in
a new tab; **Transport** opens the beamline rail there. An entry the page cannot
offer (a screen file that does not exist, a service the deployment has
not configured) is drawn disabled with the reason beside it. Every device,
picked or not, is also in the [device directory](#the-device-directory)
below. **Setups** opens [the setups page](#the-setups-page).

### Presets

A preset is a saved configuration: every registered setpoint, read at the
moment you save. The **Presets** panel lists them newest first: name, when,
by whom, its scope, and its run when it is being restored.

- **Save…** opens a dialog: a name, and optionally a scope (families and
  screens from this home). The scope says what the preset is *for*; the
  save itself always records every registered setpoint. Nothing picked
  means everything.
- **Diff** opens a drawer comparing the preset with live, one row per
  setpoint: device, role, saved, live, tolerance and a word: `same`,
  `differs`, `unsaved` (unreachable when it was saved), `retired` (no
  device has that setpoint any more), `unread` (not connected now) or
  `unsupported` (an array). The rows shown are the preset's scope.
- **Restore** opens the same drawer with the differing devices ticked.
  Untick what you do not want written, press **Restore…** and confirm. The
  restore runs as an action in the module: one write per differing row,
  each through the same checks as a write from a screen, the rows that
  take time to settle (a move, a LabVIEW device's set) last. If
  any row would be refused, nothing is written and the refusal says which.
  The run's progress shows on the preset's row, as on an action button
  below. Nothing differing means nothing to restore (`409`, with what the
  rows read).
- **Golden** marks the preset as the baseline for its scope; the previous
  golden preset of that scope loses the mark. The strip's Baseline chip
  compares the golden presets with live every ten seconds.

![A preset's diff drawer](assets/control_room_02_preset_diff.jpg)

![The restore confirm](assets/control_room_03_restore_confirm.jpg)

### The device directory

The **Devices** panel at the foot of the home lists every native device
the experiment's registry knows (`native_devices.yaml` and
`panel_devices.yaml` in the configs repo), and every GEECS database device
the module serves, not a chosen few: the launcher above is the curated
layer, the directory is the complete one. Devices are grouped by the page
that draws them (camera, trace, motor, supply, sensor, live analysis, loop,
wavefront, haso, grenouille, settables); each
group's heading opens that kind's picker, and each device's name opens its
page. A row gives the device's family, the module's word for it (the same
words as the lists above), the IOC that serves it, and that IOC's
heartbeat: `live` while the IOC's own counter advances, `stale` when it has
stopped, `no IOC` when the device has none, `unknown` when the module has
not answered for it. The chip in the panel's
header counts the live devices.

Type in the filter box to narrow every group at once: each word you type
must appear in a device's name or its family (`cam`, `scope`, `test
spectro`); a group with nothing left hides. A device whose family no page
draws yet is listed last, under **no page yet**, without a link, so the
directory is never silently short. When the module does not answer the
rows stay, their words read `unknown` and the panel says why; a device in
the registry that the module does not serve reads `not on the roster`, its
heartbeat `unknown`. A device added to the registry appears on the next
reload of the home.
The LabVIEW devices served through the CA gateway are listed under
**settables** (the database device type is their family; they have no IOC
of their own); they are read from the module once when the home loads, so
while the module is silent they are not listed and the panel says so.

![The home with the device directory, light theme](assets/control_room_13_directory_light.png)

![The home with the device directory, dark theme](assets/control_room_14_directory_dark.png)

Every device page leads back: its header reads
**Control Room › trace › cct1**, the title the home's link, the kind the
picker's, and the device's name the page you are on.

## A screen

![A screen: the HTU Control Center (a bench of its own bindings), light theme](assets/control_room_21_screen_control_center.png)

A screen is a grid of titled groups, each a column of widgets. Every
widget shows a label, the value, and a status dot with its word. Its
controls are the device pages' own, so a setting works the same on a
screen as on its device's page.

!!! note "New control screens"
    The screens drawn here (the control center, the steering magnets) are
    the Control Room's YAML screens. New control screens are written for
    Canopy's screen viewer instead, and these are expected to move there:
    see [Operator screens](screens.md).

- A **setpoint** is a setting: the field shows the device's setpoint, with
  `set` and `now` under it and `differs` after a write that did not land
  (see [A setting and the numbers under it](#a-setting-and-the-numbers-under-it));
  hover over the field for its limits.
- A **toggle** is a pair of buttons, off and on (or the device's own two
  words); the pressed one is what the device reads, and pressing the other
  writes it. When the device reads neither, neither is pressed.
- A **flipper** is a toggle with its in and out indicators.
- A **select** is a list of the device's own choices; choosing one writes it.
- A **button** sends a command (a jog, a reset) or runs an action.
- A **readout** is read-only, with its word.
- Text notes and pictures are part of the layout only.

A writing widget is greyed out when the module says the role is not
writable, while a write of yours to it is in flight, or when it is bound to
a raw PV rather than a device role (those are read-only by design).

### Writing

Type a value and press Enter (a setpoint: what you typed stays until the
device takes it), choose an option, or press a toggle's other button or a
button. The widget shows `sending`, then the module's answer:

- `accepted`: the write was made and journaled.
- `denied · <code>`: a rule stopped it before anything was sent (see
  [refusals](#when-a-write-is-refused) below).
- `refused · <code>`: the module or the device would not take it.
- `unknown · no_answer`: the page heard nothing back. The write may or may
  not have reached the device: **read the device and the journal before
  repeating it.**

### The hazard confirm

![The hazard confirm](assets/control_room_05_hazard_confirm.png)

Some roles are marked hazardous (by their device family, by the device's
panel file, by the experiment's policy, or by the screen itself). Writing one opens a dialog
naming the device, the role and the value, with the hazard note. **Write**
sends it with your confirmation; **Cancel** sends nothing (`unsent · not
confirmed`).

### Setup buttons

A button may apply a **setup** from the experiment's `setups/`: a fixed
sequence of sets, waits and checks (park a stage, close the shutters).
Pressing it asks once when the setup writes a hazardous role,
then the module runs it step by step, every set through the same checks as
a single write. The button's word follows the run:

| Word | Meaning |
|---|---|
| `ready` | Not running; press to run. |
| `running 2/5` | On step 2 of 5. **Stop** beside it ends the run between steps. |
| `done` | Every step completed. |
| `failed · step 3 · out_of_bounds` | Step 3 failed with that code; the remaining steps were skipped. Hover for the detail (a check's value read, for example). Nothing is retried. |
| `stopped` | You stopped it before it finished. |
| `lost` | The module no longer knows the run (it restarted). The journal says what was written. |

Only one run of a plan at a time: pressing it again while it runs is
refused (`409 already_running`). A confirm covers the setup as it was shown:
one changed since is refused before any write (`409 setup_changed`); press
again to see and confirm the new version.

![An action running](assets/control_room_06_action_running.jpg)

![An action whose check failed](assets/control_room_07_action_failed.jpg)

## The setups page

**Setups** on the home's launcher opens every setup of the experiment in one
list: each file in the experiment's `setups/`, so a setup saved in the
configurator appears here at once, with no screen to edit. Choose one to see
its description, its step count and its hazard steps. Name yourself in the
header, then press **Apply**. The page asks once, always (on a list the wrong
setup is one click away). While the module cannot say which steps are
hazards (it could not read its devices), the page says "hazards unknown" and
Apply waits. Your answer covers the setup exactly as the dialog showed it: if
the setup or its hazard steps changed while you looked (someone saved it in
the configurator, a hazard was added to the policy), the module refuses the
run before writing anything (`denied · setup_changed`) and the page shows the
new version to confirm. Then the module runs it exactly as a [setup
button](#setup-buttons) would: every set through the same checks as a single
write (your grant for the device, the hazard confirm, a camera's run lock,
the bounds), each written to the journal. The word beside Apply follows the
run with the button's words, and **Last run** lists every step with its state
and, for a failed step, why. **Stop** ends a run between steps. The chosen
setup stays in the page's address, so a reload or a shared link opens on it.

**Edit** opens the chosen setup in the configurator, and **New or browse in
the configurator** opens the experiment's setups there, where a new one
starts. Both are missing when the deployment has no configurator configured.

![The setups page with a run on step 3 of 6](assets/control_room_22_setups_running.jpg)

## Camera panels

A camera panel is a named set of up to eight cameras that the Control Room
shows together, four to a row. Each experiment keeps its own panels, so one
experiment's panels never appear in another's.

**Camera panels** on the home's launcher opens the configuration page.
- **Choose a panel:** pick a saved panel from the list, or **New panel…**. A
  new panel needs a name (its file's name: letters, digits, `_`, `.` and `-`)
  and a title.
- **Pick cameras:** tick them in **Cameras**, which lists the experiment's
  cameras. A camera marked **no relay** has no frame relay mapped, so its tile
  will show it as unavailable. Once eight are ticked, the rest are greyed out.
- **Order and labels:** set the order with the arrows, and give a tile a label
  if its camera's name isn't what you want it to read. The tiles under the
  list show the arrangement.
- **Save:** name yourself in the header first. A save is a commit to the
  configs repository through the configurator, with you as its author, the
  same as a save in the configurator itself. A panel that names a device that
  isn't one of the experiment's cameras is refused.
- **If someone else saved first:** if the panel changed since you opened it,
  nothing is saved and your edit stays on the page.
- **Delete…** asks you to type the panel's name, then removes the file. It
  stays in git's history.

When the deployment has no configurator configured, the page lists the
panels but saves nothing, and says so.

Panels replaced the four-camera alignment panel, and its old address,
`/camera-wall`, opens this page. What changed from it:
- **Cameras:** a panel shows registry cameras of the experiment, each from
  its frame relay as the camera page has it. A relay address that is not a
  registered, mapped camera can't be shown.
- **Brightness:** the wall drew every camera from 0 to its full scale until
  you moved its slider, so a weaker beam looked weaker. A panel starts on
  **Auto**, which sets the levels from each frame, so a weaker beam can look
  as bright as before. For a fixed scale, turn **Auto** off and set
  **White** (tick **All cameras** to do it for every camera), and
  **Save to panel** to open it that way for everyone.
- **Full frame:** selecting a tile on the wall showed its 16-bit frame in
  place, at an address of its own. In a panel, **Enlarge** (a double-click)
  shows it, at the same levels with **Auto** off (Auto sets them anew from
  the full frame), and has no address to link to.
- **Colour map:** the wall had one for every tile. In a panel each camera has
  its own; tick **All cameras** to change them together.
- **Look and binning:** the wall was always dark, and its layout could set
  each tile's binning. A panel follows the site's theme, and every overview
  is binned by 2.
- **Offline tiles:** there are none. A camera with no relay says
  **unavailable**.
- **Moving over:** save the old layout's cameras as a panel here, then have
  `GEECS_CONTROL_ROOM_CAMERA_WALL` removed from the box's settings. Until
  then the Control Room starts as before and logs that it is no longer read.

### The panel viewer

**Open**, beside a saved panel, shows it in a window of its own, one window
per panel. The tiles are as large as the window allows with nothing cut, and
each row is only as tall as its images need (a camera with no image yet takes
the others' shape). The window fits itself as it opens: once every camera's
image has arrived, or after 3 s, it shrinks to just hold them. It fits again
by itself whenever the layout changes: back from **Enlarge** to the grid,
the rail opened or closed, the bar hidden or shown, and a camera's image
changing shape (that last one only until you size the window yourself).
**Fit window** (or **F**) fits it on demand, for instance after you resize the
window, or to the enlarged camera's image. A fit keeps the window's width and
gives it the height the images need at that width, taller or shorter, up to
the screen's height; only images too tall for the screen make it narrower.
Pressing it again changes nothing more. A panel opened in a
browser tab rather than its own window has no Fit window: a page can't size
its tab. Each camera is a tile, four to a row, showing its live overview
the right way round, with the camera's crosshairs over it. While a camera's
orientation can't be read, its frame is drawn as it comes, the tile says
**orientation unknown**, and the crosshairs are hidden, as on the camera page. A tile's
corner says how it is:
- **live:** frames are arriving;
- **no frame yet** (amber): none has arrived since the window opened;
- **held frame** (amber): nothing new for more than 3 s, as on the camera page;
- **check source clock** (amber): the camera's clock is ahead of the relay's;
- **no frame** (red): the relay refused or can't be reached;
- **unavailable:** no frame relay is mapped for the camera;
- **not a camera of this experiment** (red): for example, a camera since
  removed. Every tile says why when the experiment's device files don't load.

The window shows the panel as this Control Room's configs have it, which
follows a save once the box's configs checkout has it. When the saved panel
changes, the window says so under its bar, with **Reload** (it never reloads
by itself); it also says when the panel is deleted or no longer loads. This
covers the panel file only: a camera's relay mapping or the experiment's
device files changing is not noticed until you reload.

Click a tile, choose it in **Camera** on the bar at the top, or move with the
arrow keys, to select it; the selected tile is outlined. **Camera page** opens
the selected camera's page, for every control. **Configure** opens the camera
panels page. Hiding or closing the window stops its frames.

**The selected camera's display.** **Colour map**, **Scale** (linear, square
root or log), **Black** and **White** change how the selected camera is
drawn; **Auto** sets both levels from each frame (its 0.1 % and 99.9 %
points), and turning it off keeps the levels the frame was drawn at.
**Crosshairs** lists the camera's crosshairs, each shown or hidden here; one
switched off on the camera says so and isn't drawn. All of these are yours
alone: they are remembered for that camera in this browser, in every panel
that shows it, and nothing is written to the camera.

**All cameras.** Ticking **All cameras** gives every camera the selected
camera's colour map, scale and levels at once, and while it stays ticked,
every change you make to them is made to all the cameras. Levels carry over
as the same share of each camera's full scale, so a 12-bit and a 16-bit camera
look equally bright; **Auto** is Auto for all, and turning Auto off keeps each
camera at the levels its own frame was drawn at. A camera with no frame yet
takes the levels when its first frame arrives. Each camera keeps the result
as its own: untick it, change one camera, and that change is that camera's
alone. Like any display change, it is remembered for each camera in this
browser, so it shows in other panels with that camera too. Hidden crosshairs
stay each camera's. While it's ticked, **Panel's** takes back every camera's
saved display, and **Save to panel** reads **Save all to panel** and saves
every camera's display into the panel. The tick itself starts off each time
the window opens.

**Hiding the bar.** **▴** at the end of the bar, or **H**, hides the bar to
give the images its space; **▾** at the top of the left edge, or **H** again,
brings it back. The window remembers which, and fits itself to the images
each time, even after you have resized it yourself: hidden, it loses the bar's
height; shown, it grows back to hold it, so the images keep their size.

**A panel's saved display.** **Save to panel** stores the selected camera's
colour map, scale and levels in the panel itself (levels only when Auto is
off), through the configurator and as the Operator named on the bar, exactly
as a save on the camera panels page. From then on the panel opens that camera
that way, for everyone. Changes you make to it in that panel are kept for that
panel in this browser; **Panel's** takes the saved display back (the
crosshairs you hide stay yours for the camera). If someone else saved the
panel since you opened it, the save says so: press **Save to panel** again to
save onto the panel as it now is. A camera the
panel saves no display for keeps working as above. Save to panel shows only
when this Control Room has a configurator it can reach. The camera panels
page keeps a saved display when you change the panel's cameras or labels.

**Enlarge** (or **Enter**, or a double-click on a tile) shows the selected
camera alone at its full resolution, at 2 frames a second; the other tiles
ask nothing meanwhile. Scroll to zoom where the pointer is, and drag to move
the image. Selecting another camera enlarges that one. **‹ Grid** or **Esc**
goes back. If the camera host refuses the full frame (the camera held to its
overview, the full frame not served, or the host's frame budget taken), the
tile stays on its overview and says why. Back in the grid, the other tiles
say **resuming** until their next frame.

Moving the pointer over a frame reads out the pixel under it in the tile's
corner: its place in the camera's own geometry and its value (on an
overview, the peak of its bin).

A shift-click on a frame sets a reference mark on the pixel under the
pointer, for example where the beam sits when it is aligned. The mark is
drawn as a dashed ring over later frames, so you can see by eye whether the
beam has moved from it. The viewer does not look for the beam or report an
offset itself: a centre computed over a live frame is easily pulled by a hot
pixel or by noise. **Clear mark** forgets it. The mark is yours alone, kept
for that camera in this browser; it is not a crosshair, and the camera's
crosshairs are not changed. A mark needs the camera's orientation: until it
is read, a shift-click sets none, and a mark is drawn only while the
orientation is the one it was taken at (the footer says when it is hidden).

**Snapshot** saves the selected tile as a PNG, crosshairs and mark included,
with a caption: the camera, its frame number, the time, and the colour map,
levels and scale. **Snapshot all** saves every tile as one picture, under the
panel's title. The file goes wherever your browser saves downloads.

**Controls ›** on the left edge (or **C**) opens the rail: the selected
camera's controls, exactly as on its camera page (acquisition, the
analysis ROI, crosshairs and the camera ROI), with the same checks, hazard
confirms and set/now. Selecting another camera brings its controls; **‹
Controls** closes the rail, and the window remembers whether it was open.
Closing the rail unloads it. Writes from the rail move the real camera, as
from its camera page: name yourself in **Operator** on the bar first (the
name every page of the site shares), and clear any change with the
operators. Links in the rail open in a new tab. A tile that is not a
camera of the experiment has no controls.

## The camera page

A camera's page (`/device/camera/<name>`, from the home's camera picker)
shows its image with the acquisition controls, crosshairs, the analysis ROI,
the lineouts and the histogram beside it. Its controls are every device
page's: **Acquisition** (Stop / Start, exposure, period, gain, trigger mode)
and **Analysis ROI**, and the readings above the image. A setting's `set` and `now` (see
[A setting and the numbers under it](#a-setting-and-the-numbers-under-it))
appear on one line under it only once they have disagreed for half a
second, a move still under way or a value the camera clamps; while they
agree, the field alone shows the value. The camera page shows no dot or state
word beside a value: a setting's name is struck through while any value
it shows is not live (stale, not answering, unreachable, off or in
error), and hovering the name says which and why. Each crosshair has a
group of its own: shown, name, x and y, the x and y **radius** (half the
cross's full span), its colour, picked in one control, and its shape
(cross or rectangle). Each is stored in the camera's IOC, so every viewer
sees the same crosshairs and they survive a restart. Two blocks are the
camera's own: the **camera ROI**, whose four fields you edit together and
apply behind a dialog (it changes what every scan with this camera
saves), and the **display** (colour map, scale, levels), which is yours
alone and writes nothing. Each block has its own colour, and each, like
the readings above the image, closes from the arrow by its name, or all at once from **Collapse all**
beside the camera's name; they open again on the next visit. The image's box takes the frame's own shape, so no empty band
surrounds it; **1:1** shows every pixel at 100 %, the box growing to the
image's own size (the page scrolls where the window is smaller), and
**Fit**, a double click or zooming out brings it back to the window. **Pop out** opens the camera alone in a small window of its
own, about LabVIEW's size: the image and its controls, every group but
Acquisition closed, the rest of the site out of the way (one window per
camera). It has no Operator box: it writes under the name on the main
page. The zoom buttons never move the window: size it by its corner, or
zoom the image with the scroll wheel (or 1:1) to the size you want and
press **Fit window** to fit the window around the image at that zoom, up
to the available screen size. After **1:1**, or Fit window on an image
you had zoomed or panned, it stays centred at that zoom as the window
changes, until you pan, zoom, press **Fit** or hide the controls. Use **Full screen** or **F** to fill the
monitor with the image; **Esc** leaves full screen.

**Hide controls** (or **H**) in a pop-out leaves only the image, filling the
window: every header, the rail, the readings and the plots go out of sight,
and the image keeps its crosshairs, ROI and cursor readout. Size the window
by its corner, tile several on a monitor, or press **F** for full screen.
With the header gone, the image's edge shows its state, and a chip in its
corner says why whenever it is not green: green while frames arrive from a
live camera; amber with no frame yet, a frame held more than 3 s (the camera
wall's threshold too), the camera's clock ahead, or the camera not live; red
when the page has no frame, the camera is in error or a setting is in alarm.
Nothing you do on the image writes to the camera while the controls are
hidden: a click does not move the lineout cursor, and a drag on a crosshair or
the ROI pans the image. **H** or **Escape** brings the controls back, as does the **Show
controls** button in the image's corner while the pointer is over it. A
pop-out always opens with its controls.

**Keys and mouse.** Hovering a button shows what it does, and its key if it
has one; hovering the zoom readout lists the mouse actions. Keys do nothing
while a field, checkbox or list has focus: click the image first.

| Key or action | Where | Does |
|---|---|---|
| **F** | camera page, pop-out | full screen: the image alone, filling the monitor |
| **Esc** | full screen | leaves full screen |
| **H** | pop-out | hides the controls, or brings them back |
| **Esc** | pop-out, controls hidden | brings the controls back |
| scroll on the image | image | zooms about the pointer (on the camera page, scrolling out after **1:1** returns to Fit) |
| drag the image | image | pans (a press that moves less than 4 px is a click) |
| double-click the image | image | fits the image to the window (as **Fit**) |
| click the image | image, lineouts open, controls not hidden | moves the lineout cursor (written to the camera) |
| drag a crosshair's centre, or an edge or corner of the analysis ROI (while shown) | image, controls not hidden | moves it; written to the camera when you let go |

The colour maps are every camera viewer's, opening on grey: the perceptual
maps, GEECSplotter's LabVIEW tables (*enhance low*, *white–blue–yellow*) and
NI Vision's *binary* palette, as in the LabVIEW camera displays. The list,
what each map is and where it is defined are on
[Camera viewers](camera_viewers.md).

Cameras with a configured overview open directly on the relay at up to 1 Hz.
Each overview pixel shows the peak in its sensor bin. The first frame sets white
at its 99.9th percentile on each visit until you save a level. Edit **White** to choose a fixed level; the browser
remembers it for this camera across reloads. Overview and full Raw have separate saved levels. A camera without a relay mapping shows **image unavailable**. If the relay refuses an overview, the page shows its reason. Select **Raw** to request a full frame if the camera offers it.

### Raw view

![The raw view at 1:1, light theme](assets/control_room_08_camera_raw_light.png)

![The raw view at 1:1, dark theme](assets/control_room_09_camera_raw_dark.png)

Tick **Raw** in the image header to see the camera's own frame instead: its
sensor counts, at full precision, with the colour map, scale and levels applied
in your browser. Untick it to go back. The full Raw selection lasts until you leave the page. When a relay is configured, Raw and the loop's
camera display fetch full frames directly from the camera host. A busy relay
shows its refusal on the page.

**What Raw shows.** The frame as the camera driver produced it, before the
IOC rotates or flips it and before any background is subtracted. The page applies the camera's rotate / flip setting itself, so the
crosshairs, the analysis ROI and the cursor sit on the same pixels in both
views, and toggling keeps your zoom. When that setting is one the page does
not know, it draws the frame as the driver sent it, hides the overlays and
says `rotate / flip unknown: the driver's frame as is, overlays hidden`.
The note beside the toggle also names a rotation in use (`Rot90 applied`)
and the camera's full scale (`full scale 4095`); `4095 · full scale
assumed` means the camera did not report one.

**Rate.** Raw requests up to two frames per second. Each visible viewer uses a relay stream and its own share of the host’s network bandwidth. The relay shares its camera subscription and frame encoding across viewers. The chip at the right of the header reads `new
frames/s`: how many new frames the page received over the last two
seconds. It is not the camera's rate: the page asks twice a second, so it
reads at most `2.0`, whatever the camera runs at. A camera triggered at 1 Hz
reads `1.0` (sometimes `1.5`, as frames fall either side of the window), and
a stopped camera reads `0.0` even though the page keeps asking. Raw is for the lab network; a full-size frame is a few
megabytes.

**Levels.** In Raw the black and white inputs, the cursor readout (the
position and value in the image's bottom-left corner as you hover) and the
histogram are in counts of the camera's full scale (0–4095 for a 12-bit
camera), not 0–255. The histogram plot in Raw is the whole raw frame's,
counted in your browser, so it ignores the IOC's histogram setting and
range. Overview plots the bin peaks. Overview and full Raw remember their levels independently. **Auto levels**
puts black and white at the 0.1 and 99.9 percentiles of the frame, and with
**every frame** ticked it does that on each new frame.

!!! note "A hot pixel under auto levels"
    Auto levels puts white at the frame's 99.9th percentile, so the
    brightest 0.1 percent of the frame is drawn white. On a dark frame with
    one hot pixel, that 0.1 percent is the noise's top (a few hundred pixels
    of a 600×600 frame) plus the hot pixel, and they are all the **same
    white**: the hot pixel does not stand out. Under the log scale the floor
    is near white too (the screenshots above: the snow is visible, the hot
    pixel is not distinct); under linear the floor is mid grey, but the hot
    pixel is still one white point among the noise's. The scale does not
    change this; the white level does. To single the pixel out, untick
    **every frame** and set **White** to the full scale (4095): under log
    the floor stays visible as dark snow and the hot pixel is the one bright
    point; under linear the floor goes black and the hot pixel is the only
    lit point. Zoom past 1:1 to see it as a block.

Nothing in Raw writes to the camera.

### When the image is blank

The page loads but the image area shows "No frame" or "image unavailable":

- **"No frame", with "Failed to fetch" (or the browser's network error):**
  the browser refused the relay's frames, with no warning to click through.
  Either the site's certificate authority is not trusted on this machine
  (trust it once: [Operator surfaces](index.md)), or the Control Room's
  origin is not in the relay's allowed `origins`. Open the relay's `/status`
  in the same browser: a certificate warning there means the trust.
- **"Image unavailable", naming the camera:** the camera has no entry in the
  Control Room's relay map (`GEECS_CONTROL_ROOM_FRAME_RELAYS`, read at
  start: a change needs a restart), or the name is misspelled.
- **Refused or held:** the relay names its reason (a stream cap, naming the
  holders, or a hold while a scan writes beyond its reservation, naming the
  writer); its `/status` shows the holds.

The deploy side of all three is `GeecsControlRoom/README.md` and the
relay's `README.md`.

## The wavefront sensor page

A Shack-Hartmann wavefront sensor's page (`/device/wavefront/<name>`) is the
camera page with the sensor's own controls and readings: **Acquisition**,
the **Pupil** the fit uses, and **Analysis** (the Zernike order, the
reference) in the rail; the curvature, the spots found and used, the beam on
the sensor and the warnings above the image. The image is the sensor's spot
field. The page has no lineouts and histogram section: those are a camera's.

Above the image, **View** chooses what the image box shows:

- **Spot field**: the sensor's camera image, as on any camera page. Every
  visit opens here.
- **Wavefront**: the wavefront at each lenslet, in micrometres, one cell per
  lenslet. The colours run from one hue through a neutral at zero to a
  second hue, so the sign reads at a glance; a lenslet with no value (no
  spot, outside the pupil, no fit) is left blank.
- **Intensity**: the light in each lenslet's spot, in counts, pale to
  strong. A lenslet where no spot was accepted is left blank.

![The Wavefront view in the light theme, on synthetic data (defocus and tilt in a round pupil): the view choice, Hold scale, the range and the grid in the header, a cell's value on hover](assets/control_room_22_wavefront_map_light.png)

![The Intensity view in the dark theme, on synthetic data (a Gaussian beam in a round pupil)](assets/control_room_23_intensity_map_dark.png)

**Reading a map.** Row 0 of the sensor's lenslets is at the top, as in the
spot field, and the cells are square. The axes are millimetres from the
centre of the lenslet grid (lenslet column and row while the page cannot
read the lenslet pitch), with y growing downwards like the rows. Hover over
a cell for its place and value. Drag to zoom, double-click for the whole
map; the zoom is kept when you switch between Wavefront and Intensity. The
header shows the colour range, the size of the lenslet grid
(`47 × 35 lenslets` at full frame, fewer in a smaller region) and a chip
with the state of the sensor's analysis: `analysis stale` means the map on
screen is the last one the sensor made, not a new one.

**The colour range** follows the data: every new map is rescaled, the
wavefront symmetric about zero out to its largest magnitude and the
intensity from zero to its largest value. Tick **Hold scale** to keep the
range as it is now, so that a change in the beam shows as a change in
colour and not as a change of scale; a value beyond a held range is drawn
in the scale's end colour. Untick it to rescale again. The held range is
yours alone, per view, and is forgotten when you leave the page.

**When there is no map.** The map's place then says why. Only the red one
is a fault:

- `No wavefront on this frame` (`no fit: none of 47 × 35 lenslets has a
  value`) and `No light on this frame` (`no spot in any of 47 × 35
  lenslets`): the sensor analysed the frame and found nothing to show. This
  is what you see whenever the laser is off or blocked. The map comes back
  with the next frame that has a fit, or light, and Hold scale keeps its
  range meanwhile.
- `No map: the sensor has no analysed frame`: the sensor sent no map at all
  (it is not acquiring, or the frame was not analysed).
- `No map` with a line such as `1200 values for 47 × 35 lenslets`: you
  caught the sensor between two regions; the next read a second later puts
  the map back. `the lenslet counts are not read` means the page itself has
  lost touch with the device's values for the moment (the header says
  `unknown` too); for the first few seconds of that the map stays up, marked
  `47 × 35 lenslets · as last read`.
- `No map` on a red ground is a read that failed, with the reason.

A map is read about once a second while it is on screen, and not at all
while the tab is hidden or the spot field is showing. While a map is on
screen the page stops asking for camera frames; they start again when you
choose **Spot field**. Nothing in these views writes to the sensor.

## The HASO page

An Imagine Optic HASO has a page of its own under **haso** in the device
directory (`/device/haso/<name>`). It opens on the **processed phase**, live.

![The HASO page in the light theme, on a simulated sensor: the settings on the left, the numbers, the processed phase with the pupil's box, and the two lines through the chosen point](assets/control_room_50_haso_light.png)

- **View** picks what the map shows: the processed phase (after the
  reference, the pupil and what is removed), the raw phase, the intensity,
  the slopes in x and y, or the camera's **raw spots**.
- **Live / LIFT**: LIFT is finer (680 × 504 points against 170 × 126) and
  takes several seconds. Press **Compute LIFT**; the page counts the seconds
  and shows it when it is done, and the live map goes on meanwhile. The
  choice says which shot it is of. **Keep recomputing** goes on to the
  newest shot each time. A map computed before the last change of a setting
  says "with earlier settings". A sensor without LIFT has none of this.
- **Pupil**: tick *use only this area*, then type its four edges in
  millimetres (Enter writes) or drag the box, its edges or its corners on
  the map. Nothing is written until you let go.
- **Remove from the phase**: tilts, curvature, astigmatisms.
- **Background and reference**: *Grab* averages the next frames (*frames per
  grab*), *use* applies it, *Clear* forgets it; its state and when it was
  taken are beside it.
- **Click the map** to choose the point the two lines below run through. Scroll
  to zoom, drag to pan when zoomed, double-click for the whole sensor.
  **Hold scale** keeps the colours as they are.

The settings are **shared**: they change for everyone on the page, and stay
when you leave it. They never change how a scan is analysed. **Acquisition**
(exposure, gain, trigger) is the camera's own and does change what a scan
saves, so it is refused while a scan holds the camera, and the page says so.

When something is wrong a notice says what, above the numbers: too bright (with
the percent saturated), no light, no wavefront on this frame (with the
analysis's own reason), the analysis not running while the camera is, the
camera stopped or not answering. A frame with no wavefront is said in the map's
place; the last map is never left up as if it were this one.

![The same page in the dark theme, too much light on the sensor](assets/control_room_51_haso_bright_dark.png)

## The GRENOUILLE page

A GRENOUILLE (a FROG that measures a laser pulse in one shot) has a page of its own
under **grenouille** in the device directory (`/device/grenouille/<name>`): its two
cameras and the pulse, retrieved from every trace as it arrives.

![The GRENOUILLE page: the two cameras' settings on the left, the numbers on top, the trace and the two small maps in the middle, the pulse in time, its spectrum and the last shots on the right](assets/control_room_52_grenouille.png)

- **The numbers**: the **pulse width** from the rms of the pulse, scaled so that a
  Gaussian's is its FWHM, so every part of the pulse counts; the width of the **main
  peak** alone; the **peak power** for each joule of pulse energy; the bandwidth and
  the centre wavelength; the **FROG error**, how far the retrieved trace is from the
  measured one.
- **Temporal / Spatial** picks the camera in the picture: the trace, or the beam.
- **Above the picture**: the colour map, the scale (**log** shows a trace's faint wings)
  and **Auto levels**, which fits black and white to every frame. Turn it off, or type a
  level, to hold them and compare one shot's brightness with the next. This browser
  remembers them for each camera; they change nothing for anyone else or in a scan.
- **Does the retrieval fit?** puts the measured and the retrieved trace side by side.
  When they look different, do not trust the pulse.
- **Pulse in time** and **Spectrum**: the intensity (filled) and the phase (dashed). The
  phase is drawn only where there is light.
- **Last shots**: this page's own history, from when you opened it.
- **Retrieval** (on the left, closed until you open it): how hard the retrieval looks
  (iterations per guess, starting guesses, a target FROG error to stop at, the max time
  per shot; 0 is no limit) and the calibration (delay and wavelength per pixel, the
  trace's centre). One retrieval runs, so a change is **everyone's**, and the archived
  numbers' too; the page says so while it lasts. **Back to the recipe** undoes it, and
  so does a restart of the program, or one shot that takes more than 10 s. **Save to the recipe…** opens the recipe with your
  numbers filled in; nothing is written until you press Save there. A scan's own
  analysis does not use these.

It is a **quick look**: the scan's analysis is the record. A FROG of this kind cannot
tell a pulse from the same pulse reversed in time. A frame with no trace shows no
pulse and says why. A trace cut off at full scale or at the picture's edge, one longer
than the retrieval can hold (a pulse of about 180 to 200 fs, by the calibration), and a retrieval that does not fit
its trace each get a warning, since the pulse is then wrong however good it looks. Each camera's settings are its own and change what a scan saves, so they are
refused while a scan holds that camera.

## The trace page

A trace's page (`/device/trace/<name>`) is one page for every device whose
data is an array over a calibrated axis: an oscilloscope's capture over its
time axis, and a spectrometer's spectrum over its wavelengths (its rail:
Acquisition, Trigger and Background; its readings the peak count and
whether the spectrum is saturated, the background's state, and the
integral, peak, centroid and width of the processed spectrum: the
background-subtracted one while subtraction is on). The page is the same
for both: which controls the
rail carries and which readings sit above the plot come from the device's
family file, never from the page.

![The trace page on the bench scope, light theme](assets/control_room_10_trace_light.png)

![The trace page on the bench spectrometer, dark theme: the processed spectrum, background subtracted, with Show under the plot](assets/control_room_11_trace_dark.png)

- **The rail** is the family's control groups (for a scope: Acquisition,
  Trigger, one group per channel). Each control is drawn by what it is: a
  choice is a list of the record's own choices, a setting a number field
  showing the device's setpoint with two numbers under it (see
  [A setting and the numbers under it](#a-setting-and-the-numbers-under-it)),
  a switch a checkbox. Acquire
  is a **Stop / Start** pair; the highlighted one is what the device is
  doing now. Every
  write goes through the same path as a screen's, with your name from the
  header; a hazard asks first. A channel the scope does not have (its
  `present` reads 0) has no group and no readings.
- **The readings** carry the module's word, as everywhere.
- **The plot** draws one line per channel (A, B, C, D in the theme's trace
  colours; a disabled channel is listed as `C off` and not drawn), at most
  two new captures a second, and only while the tab is visible. It is
  Plotly in the theme's colours, the plot every line plot in the GEECS web
  pages is moving to (the camera page's lineouts and histogram are next).
  The chip is the capture counter's
  word: `trace live` while captures arrive, `stale` when they stop.
  **Hover** for the readout: the axis value and each channel's value
  there. **Drag across the plot** to zoom in on that part (every sample
  inside is drawn); **double-click**, or the toolbar's autoscale or reset,
  for the whole trace again; the toolbar also pans and saves the plot as
  a PNG. Click a channel's name in the legend to hide or show it.
  **Scale** switches linear and log; **Average** averages the last N
  captures. All of these are yours alone: nothing is written to the
  device. Axis numbers carry SI prefixes only for SI units (`2µ` on a
  time axis in s); a wavelength in nm, counts or a percentage read plain.
- **Show** (a spectrometer): the **raw spectrum**, what the sensor read
  (judge saturation and exposure here), or the **processed spectrum**,
  with the saved background subtracted. While **subtract background** is
  on the page shows the processed one, and the raw one while it is off;
  once you pick one yourself, your pick stays. Show is yours alone too.
  It is not the rail's **spectrum kind**, which is the instrument's own
  setting and changes what the device sends.

![A box zoom over the pulse, averaging eight captures](assets/control_room_12_trace_window_average.png)

## The live-analysis page

A live analysis's page (`/device/live_analysis/<name>`) is a view of one
live-analysis IOC: a recipe the portal runs on a scan, run here on every
frame of one stream as it arrives (the B-cave ICT's charge, for one), on
the same [analysis core](../analysis/core.md). The page writes nothing.

- **The readings** are the analysis's health and identity: whether the
  stream is connected and its last event, the frames received, analysed
  and dropped, the analysis time, the last frame's flags and the last
  error; then the **recipe** (its file and a hash of it), the **analysis
  core** that computes it, what is **applied** now, and **steps**: `File`,
  or `Edited` while the steps running differ from the recipe file's (the
  numbers are then not the file's recipe's). The module's word beside
  each, as everywhere: frames stopping makes the counts `stale`.
- **The values** are whatever this analysis computes, as the analysis
  itself names them: one tile per value with its number and a trend. The
  page knows no value in advance; a new recipe with other values shows
  them without any change here. Over the tiles, the frame's id and its
  flags (`NoResult`, `NoBeam`, `Saturated`, `Edited`, as the analysis set
  them; the page judges none). A value the analysis could not compute is
  `—` and a gap in its trend, never a zero. The trend is the frames this
  page has seen since it opened, at most two a second; the archiver keeps
  the history. The chip is the analysed-frames counter's word.
- **The source** is the stream the frames come from and, when a device on
  the module's roster serves it, a button to that device's page (the
  camera or the scope whose frames these are).
- **Steps running** (folded) shows the recipe's steps as the analysis runs
  them, read only. Changing them is not offered on this page.

## Settables pages: motors, supplies and every GEECS device

A device with nothing to plot or picture has a **settables page**: a rail
of controls and a row of readings. Motors (`/device/motor/<name>`) and
power supplies (`/device/supply/<name>`) get it, and so does every GEECS
device the module serves from the GEECS database
(`/device/settables/<name>`): a filter wheel, a PLC, a stage, any device
LabVIEW runs. A new device of any of these kinds needs a row in the
registry or the database, never a new page.

![A motor's settables page on the sim motor, axis m2, light theme](assets/control_room_15_settables_motor_light.png)

- **The rail.** Its groups come from the device's family when the family
  has a panel. A motor has Move, Home and Speed; a supply has Output and
  Faults. Each control is drawn by what it is, as on the trace page:
  - A setting is a number field showing the device's setpoint, with
    `set` and `now` under it (see
    [A setting and the numbers under it](#a-setting-and-the-numbers-under-it)).
    A text setting is a text field.
  - A choice is a list of the record's own choices.
  - A switch is a checkbox, or a pair of buttons such as a supply's
    **Off / On**.
  - A command is a button.
- **The motor's tweak** sits beside the target: **−** and **+** move it
  back or forward by the step in the box between them. Changing the step
  changes the step size on the motor itself. The motor record does the
  moving, so the page never adds anything up.
- **Axes.** A motor with several axes has an **Axis** selector above
  the rail. Each axis has its own rail and readings, and every write names
  its axis.
- **The readings** carry the module's word, as everywhere. For a motor
  they are position, done moving, the two limit switches, and whether the
  target is outside the soft limits. For a supply they are current,
  voltage, output, and the fault and interlock bits.
- **Trends.** A family may name a few values worth watching over time,
  and the page then draws each as a plot under the readings: a feedback
  loop shows its value against its setpoint, and its actuator's position
  against the last target. **Window** picks how far back the plots reach
  (10 s, 30 s, 2 min, 10 min or 1 h); it is your own view and changes nothing on the
  device. The earlier part of each line comes from Canopy's live buffer,
  which starts keeping a value the first time anyone opens its page, so
  the first visit says the buffer "has only now begun keeping" it and
  starts at page load; from then on the line grows as values arrive. If
  the buffer cannot be read, the line under **Window** says why; if a
  later read fails, the earlier past stays drawn and the line says so. A
  busy value's past is thinned to a few thousand of its real readings. A break in a line means
  the value was not known then (the device was not answering, or the
  connection dropped); it is never drawn as zero. Drag up and down in a
  plot to zoom its values, double-click to reset, and click a name in the
  legend to hide that line.
- **Writes** go through the same path as a screen's, with your name from
  the header and sent once. A number or text field writes when you press
  **Enter** (the next section says what happens to what you typed), so an
  arrow key or the field's little arrows never move a motor on their own. A step typed
  in the tweak's box and not yet written is sent first when you press
  **−** or **+**. A list, a checkbox or a button writes
  when you choose it. A hazard asks first (a supply's output, a motor's
  home), and the module's answer is shown under the rail.

![A supply's settables page on the sim FAST-PS, dark theme: the IOC refused the current write, and the page says so](assets/control_room_17_settables_supply_dark.png)

**When a device has no panel**, as every GEECS database device and any
family not yet given one, the page lays it out automatically. Every
setting comes first, in the device's own order. When a device has four
or more switches (a PLC's channels, say), they get a compact grid of
their own, headed **Switches**. Every other value it reports follows as
a reading. Nothing is hidden. The page notes "Laid out automatically"
under the rail.

![A GEECS database device (the sim trigger box) laid out automatically, light theme](assets/control_room_18_settables_db_device_light.png)

Every role, with its PV and the module's word, is still in the **Every
role** fold under the page.

The home's **Devices** directory lists the GEECS database devices under
**settables** with the rest. It reads them from the module when the home
loads; if the module does not answer, the directory says so and lists
the registry's devices alone.

![The motor's page, dark theme](assets/control_room_16_settables_motor_dark.png)

## The loop page

A feedback loop (a stabilization) has a page of its own under **loop** in
the device directory, laid out to fit the window without scrolling.

- **Across the top**: the mode (Off, Shadow, Closed) and what the loop
  says of itself: the mode it actually took, its state, the reason and
  why. A loop that is Closed and takes no step says why: *Deadband* (the
  error is inside it) or *BelowStep* (the correction is smaller than the
  actuator can make). A close the loop refuses reads back **Off** with the
  reason.
- **On the left**: the picture (below), or the trends for a loop with no
  camera.
- **On the right, the tabs.** *Operate*: the error in large figures, the
  position against the target for each axis, *use current value*, *accept
  jump*, and the value's trend: each frame's value, the setpoint and the
  last full average. *Controller*: gain, deadband, largest
  step and travel limits for each axis, the actuator's position and last
  step, the number of samples averaged, and the counters, then the other
  trends: the averaged error and the actuator's. (A loop with no camera
  has every trend on the left instead.)
- **The averaged error's trend** has one value for each full average, the
  number the loop compares with the deadband to decide a step. Each is held
  until the next average completes, so a flat line can also mean that the
  loop is holding or has tripped: *Averages completed* counts up only when
  a new one arrives. The last full average on the value's trend is held the
  same way; with *Average* at 1 it is each frame's value, and covers that
  line.

Where the loop's sensor is a camera, the camera's **raw frame** is drawn
on the left with two marks: a cross on the measured position and a
ring on the target. The frame is the same camera's, in the analysis's
coordinates (not rotated or flipped), so the marks are in the same pixels
as the numbers; it is refreshed at most twice a second, so on a jittering
beam the cross is not always on the spot in the picture. When the loop
says *NoBeam*, *NoFrames* or *Invalid*, the cross is not drawn and the
page says why. While the loop is **Off** it judges nothing, so the cross
is simply where it measures the frame's centre of mass, beam or not, and
the page says the value is not judged. The chip beside the picture says whether new frames are
arriving.
The picture is a view only: nothing you do on it changes the loop or the
camera.

Where the loop steers on a **live analysis**, a third tab, **Measurement**,
shows that analysis without leaving the page: the frame it last analysed
and that frame's flags, each value it computed under the analysis's own
name, whether its stream is connected, how many frames it has received,
analysed and dropped, which recipe and analysis core it runs, and whether
its steps have been edited since it started. *Steps running* lists the
recipe's steps as the analysis is running them, and the region the recipe
crops the frame to is drawn on the picture as a dashed box (not drawn
when the page cannot be sure where that region is on the raw frame). The tab is read only; *Open its
page* goes to the analysis's own page, which also keeps a trend of each
value.

## A setting and the numbers under it

Every setting on a device page (an integration time, a motor's target, a
supply's current) is drawn the same way.

![A spectrometer's integration time after a write of 20 s that the device read back as 10 s: set 20, now 10, differs (light theme)](assets/control_room_19_setpoint_differs_light.png)

- **The field shows the device's setpoint**, and follows it while you are
  not in it: if someone else changes it, the field changes too. To change
  it, click in, type over it and press **Enter**. While the field has the
  cursor it holds still, so nothing arriving from the device lands in what
  you are typing.
- **What you type is kept until the device takes it.** The field's border
  is marked while it holds your value. It stays when you click away, when
  the write is refused (out of bounds, not permitted, no operator name in
  the header) and when another write is still in flight, so you can fix it
  and press Enter again. It is cleared when the module accepts the write;
  the field then shows the setpoint again. **Esc** drops what you typed.
- **`set`** under the field is the setpoint the device holds now: what you
  (or anyone) last wrote. It is shown where the setpoint is a record of
  its own (a camera or spectrometer parameter, a motor's target, a
  supply's current setpoint, a GEECS device's setpoint PV).
- **`now`** is the measured value: what the device reports it is actually
  using or where it actually is (the integration time the spectrometer
  used, the motor's position, the supply's output current). Where the
  setpoint and the measured value are one and the same record (a motor's
  speed), only `now` is shown.
- Each carries its word (`live`, `stale`, …) like every reading.
- **`differs`** appears after a write of yours has settled (a second after
  the module accepted it, and for a motor once it has stopped moving) when
  `now` is further from `set` than the device's tolerance: the motor's
  retry deadband, a supply's set tolerance from its IOC (`current set
  tolerance` among the expert roles), a
  GEECS device's tolerance from the GEECS database, else one step in the
  last digit the device shows. Where the device names a tolerance record
  that gives no tolerance (an IOC that does not serve it yet, or serves it
  INVALID, zero or negative), the page has no tolerance and marks nothing: it never falls
  back to the last digit. It
  means the device did not get where you asked (a value it clamped, a
  motor that stopped short, a supply still ramping). It goes away when the
  two agree again. While the page cannot reach the module it is hidden,
  with every word `unknown`, and it comes back if the two still differ
  once the page hears from the module again. The page only marks writes made from it: a reload, or a
  write from another screen, starts with no mark.
- **A GEECS device** (one LabVIEW serves): the field shows the device's
  value, and `set` is the last value written through the gateway since it
  started, which reads 0 until the first write.

![The same, dark theme, after a write of 30 s](assets/control_room_20_setpoint_differs_dark.png)

## When a write is refused

The code after `denied` or `refused` says why. The ones you will meet:

| Code | HTTP | In operator words |
|---|---|---|
| `confirm_required` | 428 | This role needs the hazard confirm, and it was not given. Write again and confirm the dialog. |
| `run_lock_held` | 423 | A scan holds this device. Wait for the scan to end (or stop it on the scanner page) and write again. |
| `run_lock_unreadable` | 423 | The module could not tell whether a scan holds the device, so it refused to be safe. |
| `out_of_bounds` | 422 | The value is outside the device's limits (the bracket beside the setpoint). |
| `bounds_unknown` | 422 | The device has no limits recorded, so the module will not write it. For a LabVIEW device, its GEECS DB row needs a min and max. |
| `already_running` | 409 | That action is already running. |
| `nothing_to_restore` | 409 | No row of the preset in scope differs from live. |
| `not_permitted` | 403 | The experiment's policy grants your name no write to this device or role. |
| `not_allowed` | 403 | The role is not on this device's allow list. |
| `journal_unavailable` | 503 | The module could not write its journal, so it sent nothing. Tell whoever runs the services. |

A `denied` answer, and a `refused` one with a code from the table, writes
nothing: the module stopped before the put left. A `refused` answer with
any other code came back from Hare *after* the put was dispatched (a
timeout, a PV that would not connect, a put the IOC rejected), and then
the device may or may not have taken the value: the module's journal
holds an `attempted` row for it, and the readback is the truth. Read the
row's value before writing again rather than assuming nothing happened.
A LabVIEW device (served through the CA gateway) has no run lock: a scan
driving it does not stop a write from here.

## Where to next

- Writing a new control screen: [Operator screens](screens.md).
- Writing a YAML screen, the home's launcher, a setup or the write
  policy: [Authoring screens and policy](../geecs_canopy/authoring.md).
- Running scans: [GEECS Scanner](scanner.md).
