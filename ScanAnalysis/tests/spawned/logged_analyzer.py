"""The fake analyzer of ``test_worker_parallel.py``, importable by a spawned process."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path


class LoggedAnalyzer:
    """Logs its start and end; picklable, so it runs in a task's own process."""

    def __init__(self, id, base: Path, *, act="run", **attributes):
        self.id = id
        self.priority = 100
        self.base = base
        #: ``run`` | ``hold`` (until ``release``) | ``die`` | ``stubborn``
        #: (hold, deaf to SIGTERM, with a process of its own in a new session)
        self.act = act
        self.workers_requested, self.service = 1, None
        self.__dict__.update(attributes)

    def log(self, *words) -> None:
        fd = os.open(self.base / "log", os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.write(fd, (" ".join(map(str, words)) + "\n").encode())
        os.close(fd)

    def run_analysis(self, tag):
        name = f"{tag.number}{self.id}"
        threads = os.environ.get("OMP_NUM_THREADS")
        self.log("start", name, os.getpid(), self.worker_cap, threads)
        if self.act == "die":
            os.kill(os.getpid(), signal.SIGKILL)
        if self.act == "stubborn":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            helper = subprocess.Popen(["sleep", "60"], start_new_session=True)
            self.log("helper", name, helper.pid)
        while self.act != "run" and not (self.base / "release").exists():
            time.sleep(0.01)
        self.log("end", name)

    def cleanup(self):
        pass
