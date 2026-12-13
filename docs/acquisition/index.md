# Acquisition

Running scans on the beamline — choosing what gets recorded, driving the
scan, and capturing per-shot data and images into both the classic GEECS
scan folder and a structured Tiled run. The operator uses the GEECS
Scanner; the scan engine behind it is GeecsBluesky.

<div class="grid cards" markdown>

-   :material-camera-iris:{ .lg .middle } **GEECS Scanner**

    ---

    The operator front end, in a browser: pick a preset or compose a
    scan, submit it to the Bluesky queueserver, watch it live, move a
    device, apply a setup. The same presets it submits can be
    queued headlessly from your own scripts. Its operator page lives
    under [Operator surfaces](../web_services/index.md), beside the Data
    Portal and the Logbook.

    [:octicons-arrow-right-24: Scanner page](../web_services/scanner.md) ·
    [Running a scan](../web_services/scanner.md#running-a-scan)

-   :material-engine:{ .lg .middle } **Scan engine**

    ---

    GeecsBluesky's queueserver worker: the registered plans (`count`,
    `sweep`, `optimize`), strict and fly acquisition, the shot gate, and
    the run record every scan leaves behind.

    [:octicons-arrow-right-24: Scan engine](engine.md)

-   :material-chip:{ .lg .middle } **Native EPICS devices**

    ---

    Devices moved off LabVIEW onto their own IOCs: the registry that
    names them, how they take part in a scan, and what else in the suite
    draws, archives and analyses them.

    [:octicons-arrow-right-24: Native devices](native_devices.md)

-   :material-magnify:{ .lg .middle } **Reading it back**

    ---

    Recorded scans are browsed in the [Data Portal](../web_services/data_portal.md) (day → scan →
    metadata, scalar plots, images, from any browser) and read from
    Python through the `ScanCatalog` layer in Data Utils.

    [:octicons-arrow-right-24: Data Utils](../geecs_data_utils/overview.md) ·
    [Where the data lands](../web_services/scanner.md#where-the-data-lands)

-   :material-sync:{ .lg .middle } **GEECS scan mode**

    ---

    Run a scan with the devices behaving as under Master Control: paused
    between shots, one shot-numbered file per announced shot, their own
    start and end values applied. One flag on the trigger profile.

    [:octicons-arrow-right-24: Scan mode](scan_mode.md)

</div>

Something misbehaving? Start at the scanner page's
[health chips](../web_services/scanner.md#when-something-is-wrong), then
the [fleet map](../platform/fleet_map.md) for the service behind the chip.
