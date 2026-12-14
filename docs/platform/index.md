# Platform

The access-and-contract layer everything else sits on: how you talk to
GEECS devices, how GEECS is exposed to the wider EPICS ecosystem, and how a
scan and its data are described.

Want the whole platform on one screen first? The
**[Data Flow Map](../sites/data_flow/index.html)** draws how devices, the
gateways, the scan engine, storage and people connect, and where OSPREY plugs
in. Click any block for what it does, how it works, its status and next steps.

Looking for what is actually *deployed* — which host runs which service,
on what port, with what health check, and how they all link together?
Start at the **[Fleet Map](fleet_map.md)**. Deploying the same fleet on a
new box, a different network, or another GEECS facility? The
**[Site Profile](site_profile.md)** is the contract: one home per
facility value, and the bootstrap that stands a host up from it.

<div class="grid cards" markdown>

-   :material-lan-connect:{ .lg .middle } **GEECS-Core**

    ---

    The GEECS access library — the GEECS wire protocol (UDP
    command/response, TCP live subscription), the entry-level
    `GeecsDevice` client for scripts and notebooks, the experiment
    database, and the PV naming contract. The shared `config.ini` it
    reads is documented in the
    [Getting Started tutorial](../tutorials/getting_started.md).

    [:octicons-arrow-right-24: Overview](../geecs_core/overview.md) ·
    [Example notebook](../geecs_core/examples/geecs_device_basics.ipynb)

-   :material-transit-connection-variant:{ .lg .middle } **GEECS Gateway**

    ---

    The GEECS access layer as EPICS services: a central Channel Access
    server mirroring GEECS devices as scalar/control PVs, plus distributed
    pvAccess gateways on the camera servers serving live images as
    NTNDArray PVs — so Canopy, an Archiver Appliance, or ophyd-async /
    Bluesky can talk to GEECS like any other IOC, no bespoke bridge
    required. This is the path for devices still on LabVIEW; migrated
    devices serve their own PVs
    ([native EPICS devices](../acquisition/native_devices.md)).

    [:octicons-arrow-right-24: Client overview](../geecs_gateway/client_overview.md) ·
    [Camera images (PVA)](../geecs_gateway/image_pvs.md)

-   :material-file-tree:{ .lg .middle } **GEECS Schemas**

    ---

    The typed contract for how a scan is described: the handful of config
    kinds that drive the engine, in plain language, plus a per-field
    reference generated straight from the code so it can never drift.

    [:octicons-arrow-right-24: Scanner configs](../geecs_schemas/schemas_overview.md) ·
    [Running a scan](../geecs_schemas/running_a_scan.md) ·
    [Schema reference](../geecs_schemas/schema_reference.md)

-   :material-monitor-dashboard:{ .lg .middle } **GEECS module (Canopy)**

    ---

    SLAC's Canopy as the display backend, with the GEECS device module
    inside it: the one path for an operator's write (policy, hazard
    confirm, run lock, limits, journal), setups and presets. The screens
    drawn over it are under Operator surfaces.

    [:octicons-arrow-right-24: Operator screens](../web_services/screens.md) ·
    [Authoring screens and policy](../geecs_canopy/authoring.md)

</div>
