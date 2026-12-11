"""Log-line contract strings that clients grep/parse — import-light on purpose.

A marker lives here (not beside the code that emits it) exactly when
out-of-process consumers parse it from a log/text stream: the emitting
module usually sits deep in the engine (bluesky, devices, aioca), and a
client that only *matches* the string must never pay for that stack —
the ``geecs_bluesky.qs_client`` package import is pinned light, and its
re-export of these markers is a plain eager import of this module.

This module may depend on nothing heavier than the standard library.
"""

from __future__ import annotations

#: The failed-move pause reason line, ``f"{FAILED_MOVE_LOG_PREFIX}:
#: <reason>"`` (ERROR), which stream consumers (the scanner, the MCP)
#: match in the manager's console-output stream.  No engine code emits it
#: today; the clients keep matching it, so the spelling is pinned here and
#: re-exported by ``geecs_bluesky.qs_client``.
FAILED_MOVE_LOG_PREFIX = "FAILED MOVE - pausing for operator"

#: Every pause the plan takes by itself, ``f"{AUTO_PAUSE_LOG_PREFIX}:
#: <reason>"`` (ERROR): a shot gate that withheld the fire too long, two
#: shots in a row that ran out of refires, a required device down, a fire
#: nothing saw, a free-running device.  The progress reducer matches it in
#: the manager's console-output stream as the paused reason; an operator's pause
#: writes no such line.
AUTO_PAUSE_LOG_PREFIX = "pausing the run"
