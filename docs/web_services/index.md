# Operator surfaces

Everything an operator uses at the beamline is a page in a browser;
nothing is installed on an operator machine, which trusts the site's
certificate authority once (below). The pages are of two kinds.

**Applications** are workflows over records, files and queues: run a
scan, look at what it recorded, write down what happened, change the
configuration, watch the interlocks. Each is its own FastAPI service on a
fleet host, on its own port, styled by the shared GeecsWebTheme kit, so
each gets its own bookmark: `http://<worker-host>:<port>/`.

**Control views** watch and set devices: live PVs with a designed layout.
They are drawn over Canopy, whose GEECS device module is the one path for
an operator's write (policy, hazard confirm, run lock, limits, journal).
The [Control Room](control_room.md) is the facility's front page and
the device pages; new control screens are
[Screen IR documents](screens.md) drawn by GeecsScreens in Canopy's
viewer, the preferred route for a new operator interface. Applications
are not being replaced by screens.

The host and the units behind each service are on the
[fleet map](../platform/fleet_map.md).

Where the site runs a **front door**, the same pages also have names
under one `https://` address, and the pages link to each other by name:

| Page | Address |
|---|---|
| Control Room | `https://<name>/` |
| Canopy screens, transport rail | `https://<name>/canopy/screens/operator.html?screen=<screen>`, `/canopy/screens/transport.html` (opened from the Control Room) |
| Scanner, Logbook | `https://<name>/<experiment>/scanner`, `/<experiment>/logbook` (the experiment in lowercase) |
| Data Portal, Configurator | `https://<name>/portal`, `/config` |

`<name>` is your site's. The port addresses keep working. A browser
warns on the name until the site's certificate authority is trusted on
that machine, a one-time step your site's runbook describes (at the
GEECS-BELLA sites, the facility repo geecs-epics' workstation runbook,
`runbooks/workstation.md` in its docs). The same
authority signs each camera host's frame relay, which the page of a
camera configured with a relay, and the camera panel viewer, fetch frames from
directly. A frame request cannot
be clicked through a warning, so on a machine that does not trust it the
pages load but **the camera images stay blank**. Trusting it once covers
the relays too. The setup is in the
[Site Profile](../platform/site_profile.md#a-front-door).

Every service's header, the Control Room's included, carries a **Docs**
link back to its page here, except the Configurator's, which does not
have one yet.

## Applications

<div class="grid cards" markdown>

-   :material-camera-iris:{ .lg .middle } **GEECS Scanner** · port 8300

    ---

    Run scans. Pick a preset or compose a scan, start it, watch it shot
    by shot, pause or stop it; move a device, apply a setup, check
    shot-offset calibration.

    [:octicons-arrow-right-24: GEECS Scanner](scanner.md)

-   :material-magnify:{ .lg .middle } **Data Portal** · port 8200

    ---

    Look at what a scan recorded. Day → scan → metadata, scalar plots,
    2D grid maps, camera images and traces; run a saved analysis on a
    scan and edit its recipe.

    [:octicons-arrow-right-24: Data Portal](data_portal.md)

-   :material-notebook-edit:{ .lg .middle } **Logbook** · port 8400

    ---

    Write down what happened. The **scan log** is a day document over
    that day's scan folders; the **ops book** holds routine operations
    by month. Notes link to each other by permalink.

    [:octicons-arrow-right-24: Logbook](logbook.md)

-   :material-file-cog:{ .lg .middle } **Configurator** · port 8800

    ---

    Edit the configuration files: trigger profiles, presets, setups,
    screens, analysis recipes. A save is a commit under your name, or a
    pull request for the maintainer.

    [:octicons-arrow-right-24: Configurator](configurator.md)

-   :material-shield-alert:{ .lg .middle } **Interlocks** · port 8650

    ---

    Watch the software interlocks Master Control reads: the verdict, each
    interlock and its checks, a trend against the limit. Read only;
    configurations are edited in the Configurator.

    [:octicons-arrow-right-24: Interlocks](interlocks.md)

-   :material-stethoscope:{ .lg .middle } **Troubleshoot** · port 8950

    ---

    Something is wrong? Pick the device, the IOC or the scanner and what
    you see. The checks run by themselves, and you can post the result to the
    operations logbook.

    [:octicons-arrow-right-24: Troubleshoot](troubleshoot.md)

</div>

## Control views

<div class="grid cards" markdown>

-   :material-monitor-dashboard:{ .lg .middle } **Control Room** · port 8700

    ---

    Watch and set the devices. The experiment's home (what is running,
    what is not live or in alarm, the baseline), the device screens, action
    buttons, and presets to save, compare and restore.

    [:octicons-arrow-right-24: Control Room](control_room.md)

-   :material-vector-square:{ .lg .middle } **Operator screens** · in Canopy

    ---

    Designed control screens (Screen IR) drawn by GeecsScreens in
    Canopy's viewer, opened from the Control Room's home; the
    preferred route for a new operator interface.

    [:octicons-arrow-right-24: Operator screens](screens.md)

-   :material-pencil-ruler:{ .lg .middle } **Authoring screens and policy**

    ---

    The files behind the control views: screens, the home's list of them,
    setups behind buttons, and who may write what.

    [:octicons-arrow-right-24: Authoring](../geecs_canopy/authoring.md)

</div>

The ports are the reference deployment's; a site can move them (the
Interlocks page defaults to 8600, but a box that runs Canopy uses 8600
for Canopy).

The services talk to each other only through links (the Control Room's
home links to the others): the portal's
run page links to that scan in the logbook, and the portal's Plot tab can
send a figure into the scan's log entry.
