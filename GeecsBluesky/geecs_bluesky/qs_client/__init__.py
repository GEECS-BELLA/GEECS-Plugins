"""The GEECS RE Manager client seam — for every queueserver client.

A GUI is one client of the queue among several: the web scanner,
notebooks and the GEECS MCP submit the same plan items through the same
verbs.  Three modules:

- :mod:`.client` — the :class:`QueueClient` protocol and its
  implementations (:class:`ZmqQueueClient` over the manager's 0MQ control
  socket, :class:`StubQueueClient` offline), the ``[qserver]`` reader of
  ``~/.config/geecs_python_api/config.ini``, and
  :func:`readiness_verdict`, the one definition of "the manager can run
  the GEECS plans".
- :mod:`.presets` — :func:`expand_preset`: a saved
  :class:`geecs_schemas.Preset` into the plan queue item it stands for.
- :mod:`.submit_preflight` — the client-side pre-submit checks and
  :func:`build_submission_record`, the ``SubmissionRecord`` submitted as
  run metadata for provenance.

Importing this package is deliberately light: ``bluesky-queueserver-api``
(the ``qs-client`` extra) and the engine/CA internals load lazily inside
methods, and the parent package's device re-exports are lazy too, so a
client that only submits scans never pays for aioca/ophyd-async.
"""

# The failed-move pause-reason line clients match in the manager's
# console-output stream (the scanner's progress stream, the MCP's
# scan_progress).  Its definition lives in the import-light log_markers
# module so this eager re-export cannot violate the pinned light-import
# contract.
from geecs_bluesky.log_markers import FAILED_MOVE_LOG_PREFIX
from geecs_bluesky.qs_client.client import (
    QserverConfig,
    QueueClient,
    QueueStatus,
    ReadinessVerdict,
    StubQueueClient,
    SubmitResult,
    ZmqQueueClient,
    make_queue_client,
    queue_status_from_manager,
    read_qserver_config,
    readiness_from_reads,
    readiness_verdict,
)
from geecs_bluesky.qs_client.presets import (
    QueueItem,
    expand_against_tree,
    expand_preset,
)
from geecs_bluesky.qs_client.submit_preflight import (
    PreflightQuestion,
    PreflightReport,
    build_submission_record,
    check_worker_configs,
    native_profile_writes,
    run_submit_preflight,
    run_trigger_profile_preflight,
)

__all__ = [
    "FAILED_MOVE_LOG_PREFIX",
    "QserverConfig",
    "QueueClient",
    "QueueStatus",
    "ReadinessVerdict",
    "readiness_verdict",
    "readiness_from_reads",
    "queue_status_from_manager",
    "StubQueueClient",
    "SubmitResult",
    "ZmqQueueClient",
    "make_queue_client",
    "read_qserver_config",
    "QueueItem",
    "expand_against_tree",
    "expand_preset",
    "PreflightQuestion",
    "PreflightReport",
    "build_submission_record",
    "check_worker_configs",
    "native_profile_writes",
    "run_submit_preflight",
    "run_trigger_profile_preflight",
]
