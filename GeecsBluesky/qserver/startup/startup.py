"""bluesky-queueserver RE Manager startup profile for a GEECS worker.

Loaded by ``start-re-manager --startup-dir <this directory>``
(``launch_re_manager.sh``).  Defines the module-level ``RE`` the manager
keeps across queue items (``--keep-re``; ``qserver/README.md``
Troubleshooting), exports every device of the experiment as a noun
(:class:`~geecs_bluesky.namespace.GeecsNamespace`) and registers the GEECS
plans (:data:`~geecs_bluesky.plan_names.GEECS_PLAN_NAMES`, bound by
:func:`~geecs_bluesky.plans.registry.bind_plans`).  Every run claims a GEECS
scan number and leaves ScanInfo, the s-file, ``scan.log`` and the
detectors' native files in its folder.

**Import order is load-bearing**: ``geecs_bluesky`` is imported first; its
``__init__`` (:func:`~geecs_core.epics_env.apply_epics_address_config`)
sets the EPICS address variables from ``config.ini`` before any device
import creates libca's CA context, which reads them once.  They come from
the config file, never the GEECS DB (an import-time round trip, circular).

**Environment**: ``QS_EXPERIMENT`` wins when set (one worker per
experiment), else ``config.ini``'s ``[Experiment] expt`` via
``GeecsPathsConfig``; neither fails loud.  ``QS_DEVICE_NAMESPACE=off`` is
the hermetic switch (no namespace, trigger profiles or scan claim; the
plans register but refuse to run).  ``QS_CONNECT_TIMEOUT`` (seconds,
default 20) bounds :func:`~geecs_bluesky.devices.background.warm_up`.
"""

from __future__ import annotations

import logging
from functools import partial
import os

# Must import geecs_bluesky before anything that could pull in aioca — see
# the module docstring above.
import geecs_bluesky  # noqa: F401

from geecs_bluesky import environment_stamp
from geecs_bluesky.config_resolver import ConfigsRepoResolver
from geecs_bluesky.devices.background import warm_up_on
from geecs_bluesky.devices.scan_mode import ScanModeControl
from geecs_bluesky.exceptions import GeecsConfigurationError
from geecs_bluesky.namespace import GeecsNamespace, motor_targets
from geecs_bluesky.plan_names import GEECS_PLAN_NAMES
from geecs_bluesky.plans.claim_scan import GeecsScanPathProvider
from geecs_bluesky.plans.ecs_dump import ecs_dump_targets, ecs_live_dump_enabled
from geecs_bluesky.plans.ecs_dump import warm_up as warm_up_ecs_dump
from geecs_bluesky.plans.registry import TriggerProfiles, bind_plans
from geecs_bluesky.run_engine import make_run_engine

logger = logging.getLogger(__name__)


def _resolve_experiment() -> str:
    """``QS_EXPERIMENT`` env, falling back to ``config.ini``'s ``[Experiment]``.

    Raises
    ------
    RuntimeError
        Neither source yields a name — fail loud at worker startup.
    """
    experiment = os.environ.get("QS_EXPERIMENT")
    if experiment:
        return experiment

    from geecs_data_utils import GeecsPathsConfig

    experiment = GeecsPathsConfig().experiment
    if experiment:
        return experiment

    raise RuntimeError(
        "No GEECS experiment configured for this worker: set QS_EXPERIMENT "
        "or configure [Experiment] expt in "
        "~/.config/geecs_python_api/config.ini"
    )


def _connect_timeout() -> float:
    """Seconds to bound the warm-up connect; ``QS_CONNECT_TIMEOUT`` or 20.0.

    An unparseable value is a configuration mistake, not a reason to stall
    the worker for the default on every start, so it is reported and the
    default used.
    """
    raw = os.environ.get("QS_CONNECT_TIMEOUT")
    if not raw:
        return 20.0
    try:
        return float(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "QS_CONNECT_TIMEOUT=%r is not a number — using the 20.0 s default", raw
        )
        return 20.0


_experiment = _resolve_experiment()
_hermetic = os.environ.get("QS_DEVICE_NAMESPACE", "db").strip().lower() == "off"

# ── Device namespace ──────────────────────────────────────────────────────
# Every enabled device of the experiment as a long-lived ophyd-async noun —
# built from the GEECS DB (loud on failure), connected on first use by the
# connect_on_demand preprocessor make_run_engine installs outermost.  The
# native-saving detectors share one path provider the claim preprocessor
# points at each run's folder.
_path_provider = GeecsScanPathProvider()
_DEVICE_NAMES: list[str] = []
_resolver = None
_scan_mode = None
namespace = None
# The previous open's environment stamp goes first: an open that writes
# none (hermetic, a failure before the end, an unreadable configs folder)
# then reads as no stamp to a client, never as the last open's.
_stamp: environment_stamp.EnvironmentStamp | None = None
try:
    environment_stamp.stamp_path().unlink(missing_ok=True)
except OSError:
    logger.warning("the previous environment stamp could not be removed", exc_info=True)  # fmt: skip
if _hermetic:
    _profiles = TriggerProfiles({})
else:
    # The configs repo: the trigger profiles (one ShotControl each) a plan's
    # trigger_profile argument resolves against, the experiment default from
    # experiment_defaults.yaml, the setups apply_setup reads (per item), and the
    # measured drain offsets.  Built BEFORE the namespace because each
    # detector's drain_offset is seeded at construction — so a
    # re-measurement reaches the worker at the next environment open, not
    # mid-session.
    _resolver = ConfigsRepoResolver(_experiment)
    # What this open reads, digested BEFORE the reads (a file saved during
    # the open then reads as changed, never as loaded); written as the
    # environment stamp once the trigger profiles are loaded, for clients
    # to tell the configs this worker runs from the configs on disk.
    _opened_at = environment_stamp.now_iso()
    try:
        _inputs = _resolver.environment_inputs()
    except (OSError, RuntimeError):  # advisory: the open goes on without a stamp
        logger.warning("environment inputs not digested; no stamp is written", exc_info=True)  # fmt: skip
        _inputs = None
    try:
        _offsets = _resolver.resolve_shot_offsets()
    except Exception:  # noqa: BLE001 — worker must still start
        # An unreadable or invalid shot_offsets.yaml must not stop the
        # worker coming up — a scan at 1 Hz is unaffected by zero offsets.
        # Loud, because at a tight rep rate it costs rows.
        logger.warning(
            "shot offsets not loaded — every drain offset stays 0.0, which "
            "misjoins rows at a tight rep rate; fix the document or re-run "
            "measure_shot_offsets",
            exc_info=True,
        )
        _offsets = None
    # The scan-variable catalog, read once for which targets it declares
    # `kind: motor` (bound as CaMotor even where the DB tolerance is 0).
    # Best-effort like the shot offsets: an unreadable
    # catalog costs the opt-ins, not the worker.
    try:
        _catalog = _resolver.scan_variable_catalog().variables
    except Exception:  # noqa: BLE001 — worker must still start
        logger.warning(
            "scan-variable catalog not loaded — no 'kind: motor' opt-in "
            "applies; fix the document and reopen the environment",
            exc_info=True,
        )
        _catalog = {}
    # The panel data, read once for which measurements the archiver keeps of
    # the native devices (background telemetry).  Best-effort: an unreadable
    # file costs those columns, not the worker.
    try:
        _panel_devices = _resolver.resolve_panel_devices()
    except (GeecsConfigurationError, OSError, ValueError, RuntimeError):
        logger.warning(
            "panel devices not loaded — scans record only what "
            "native_devices.yaml lists of a native device; fix the document "
            "and reopen the environment",
            exc_info=True,
        )
        _panel_devices = None
    namespace = GeecsNamespace.from_experiment(
        _experiment,
        path_provider=_path_provider,
        drain_offsets=(
            {name: entry.offset_s for name, entry in _offsets.devices.items()}
            if _offsets is not None
            else None
        ),
        motor_targets=motor_targets(_catalog),
        # Devices served by native EPICS IOCs (native_devices.yaml).  NOT
        # best-effort: an unreadable registry fails the environment open —
        # configured but broken is not "no native devices".
        native_devices=_resolver.resolve_native_devices(),
        panel_devices=_panel_devices,
    )
    _DEVICE_NAMES = namespace.export_into(globals())
    _profiles = TriggerProfiles.from_resolver(_resolver, experiment=_experiment)
    _profiles.opened_at = _opened_at
    if _inputs is not None:
        _stamp = environment_stamp.EnvironmentStamp(
            experiment=_experiment,
            opened_at=_opened_at,
            profiles=_profiles.names,
            default_profile=_profiles.default,
            inputs=_inputs,
        )
    # GEECS scan mode (#1084): the one control the scan verbs drive under a
    # trigger profile with use_scan_mode — the experiment's multicast
    # endpoint, boundary rows and device-side root from the DB (fail-soft:
    # a blank row refuses such profiles by name, never the environment),
    # the roster's hosts and command ports, the shared path provider, and
    # the address string the devices see this host as when it is not the
    # bare IP (config.ini [scan_mode] client_ip).  A record a dead worker
    # left is cleared here, with its devices named in the journal.
    from geecs_core.configs_repo import read_config_entry

    _scan_mode = ScanModeControl.from_experiment(
        _experiment,
        path_provider=_path_provider,
        device_endpoints=namespace.roster.device_endpoints,
        client_ip=read_config_entry("scan_mode", "client_ip"),
    )
    _scan_mode.release_stale()

# The package's own INFO lines are the operational record of what happens
# *outside* a run — a manual mv's moves — and the worker's root logger
# sits at WARNING there (the scan log lowers it to INFO only for the run's
# duration).  A level is checked once, at the emitting logger, so
# this reaches the journal whatever the root's level is.  Process policy,
# so it lives here, not in make_run_engine.
logging.getLogger("geecs_bluesky").setLevel(logging.INFO)

# The manager's --keep-re contract needs a top-level `RE` in this module's
# namespace.  tiled=True: when config.ini names a catalog, the run's
# documents are spooled to one file per run
# (geecs_bluesky.tiled.integration.subscribe_tiled_spool, under
# GEECS_TILED_WRITER_STATE) for the geecs-tiled-writer service to register
# off this thread — the ~25 s of dataset registration a full preset costs
# at the stop no longer holds unstage and the box's standby.  claim=True:
# every run is a GEECS scan (number, folder, ScanInfo, s-file, scan.log).
# The ECS live dump (Master Control's per-scan file of every settable,
# <day>/ECS Live dumps/Scan<N>.txt), opt-in per experiment
# (experiment_defaults.yaml's ecs_live_dump, off by default, read at every
# scan): what it reads is the roster's served settables, fixed at
# environment open like the namespace itself.
_ecs_targets = ecs_dump_targets(namespace.roster) if namespace is not None else None
RE = make_run_engine(
    experiment=_experiment,
    tiled=True,
    claim=not _hermetic,
    path_provider=_path_provider,
    ecs_dump_targets=_ecs_targets,
    ecs_dump_enabled=partial(ecs_live_dump_enabled, _resolver),
    column_aliases=namespace.column_aliases() if namespace is not None else None,
)
if not _hermetic:
    # The background telemetry's candidates connect once, here, so a run's
    # probe finds them connected (its 1 s budget then covers the stage and
    # the first reading alone).  Bounded, and never a drop for good.
    warm_up_on(RE, namespace.telemetry(), timeout=_connect_timeout())
    # The ECS live dump's channels, when the dump is on: connected on the
    # RunEngine's loop in the background (aioca keeps channels per loop),
    # never waited for here.  Turned on later, its first scan reads cold
    # (still within the dump's bound).
    if _ecs_targets is not None and ecs_live_dump_enabled(_resolver):
        warm_up_ecs_dump(RE, _experiment, _ecs_targets)

# The plans the manager discovers (every generator function in this
# namespace is a plan to it — profile_ops.plans_from_nspace): the stock
# verbs bound strict, under their own names, plus mv and apply_setup (a
# setup over the namespace), pinned by geecs_bluesky.plan_names
# (the readiness check asserts them).  Never import a stray generator into
# this module.
globals().update(
    bind_plans(_profiles, resolver=_resolver, settables=namespace, scan_mode=_scan_mode)
)

# ZMQ document publisher — the GUI progress stream. bluesky documents
# go to a bluesky-0MQ-proxy (started by launch_re_manager.sh alongside
# Redis); clients (GeecsScanner, GEECS-MCP) consume them with
# bluesky.callbacks.zmq.RemoteDispatcher on the proxy's out port. NOTE the
# manager's --zmq-publish-console stream is a different thing entirely
# (captured stdout/stderr text, not documents). Best-effort, same posture
# as Tiled: a worker without the stream still runs scans correctly — only
# live GUI progress is lost. A zmq PUB connect always "succeeds" (it is
# asynchronous and simply drops while unconnected), so an absent proxy is
# probed explicitly below — that TCP check is what makes the warning real.
_doc_publish_addr = os.environ.get("QS_DOC_PUBLISH_ADDR", "localhost:5567")
if _doc_publish_addr.upper() != "OFF":
    try:
        import socket

        from bluesky.callbacks.zmq import Publisher

        _doc_host, _, _doc_port = _doc_publish_addr.rpartition(":")
        try:
            socket.create_connection(
                (_doc_host or "localhost", int(_doc_port)), timeout=1.0
            ).close()
        except OSError:
            logger.warning(
                "No document proxy listening at %s — GUI progress streams "
                "will be empty until one appears (zmq reconnects on its "
                "own; set QS_DOC_PUBLISH_ADDR, or OFF to silence this)",
                _doc_publish_addr,
            )
        RE.subscribe(Publisher(_doc_publish_addr))
        logger.info("Publishing documents to 0MQ proxy at %s", _doc_publish_addr)
    except Exception:  # noqa: BLE001 — worker must still start
        logger.warning(
            "Could not set up the document publisher for %s — GUI progress "
            "streams will be empty (set QS_DOC_PUBLISH_ADDR, or OFF to "
            "silence this)",
            _doc_publish_addr,
            exc_info=True,
        )

# The environment stamp, last: written only by an open that got this far.
if _stamp is not None:
    try:
        environment_stamp.write_stamp(environment_stamp.stamp_path(), _stamp)
    except OSError:  # advisory: a client then skips its check
        logger.warning("environment stamp not written", exc_info=True)

__all__ = ["RE", *GEECS_PLAN_NAMES, *_DEVICE_NAMES]


# Import on the profile thread before readiness; concurrent numerical imports
# can deadlock Python's module locks.
def _warm_optimizer():
    try:
        import xopt  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        pass  # Worker installed without the optimize extra.
    except Exception:
        logging.getLogger(__name__).exception("optimizer warm import failed")


_warm_optimizer()
