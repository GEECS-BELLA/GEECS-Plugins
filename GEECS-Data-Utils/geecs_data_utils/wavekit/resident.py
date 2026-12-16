"""WaveKit kept running between frames: a live wavefront's engine.

The same engine object to its caller as
:class:`~geecs_data_utils.wavekit.engine.HasoWaveKit` (the ``haso``
measure's service), and the same worker; only the process outlives the
frame. A start costs seconds, a frame then half a second without LIFT.
"""

from __future__ import annotations

import logging
import queue
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

from geecs_data_utils.process_group import kill_group
from geecs_data_utils.wavekit.engine import HasoWaveKit, HasoWaveKitResult, WaveKitError

logger = logging.getLogger(__name__)

__all__ = ["ResidentWaveKit"]

#: How often a wait for an answer looks whether the worker still runs, in seconds.
LOOK_S = 0.25


class ResidentWaveKit(HasoWaveKit):
    """One worker process for many frames, started at the first and restarted if it dies.

    A frame that fails leaves it running. One that times out, or ends it, is
    that frame's :class:`WaveKitError`, and the next frame starts another.
    One frame at a time, its reference included: a second caller waits.
    :meth:`close` waits for nobody and ends it.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        #: Held for a whole computation, and again by each of its worker jobs.
        self._turn = threading.RLock()
        self._process: Optional[subprocess.Popen] = None
        self._answers: queue.Queue = queue.Queue()
        self._said: deque[str] = deque(maxlen=20)
        self._sensor_files: dict[str, Path] = {}

    def __getstate__(self) -> dict:
        """Refused: a running process cannot travel to a pool worker."""
        raise TypeError(
            "a ResidentWaveKit holds a running process and is not picklable"
        )

    def close(self, wait: float = 5.0) -> None:
        """End the worker, if one runs; waited for *wait* seconds and no longer.

        A process stuck in a read of a hung share does not end even when
        killed. It is left behind: waiting for it would hold the caller too.
        """
        process, self._process = self._process, None
        if process is None:
            return
        kill_group(process)
        try:
            process.wait(wait)
        except subprocess.TimeoutExpired:
            logger.warning("the WaveKit worker (pid %d) has not ended", process.pid)

    def sensor_file(self, sensor_config: str) -> Path:
        """Looked for once: a share that hangs later must not hold the caller up."""
        if sensor_config not in self._sensor_files:
            self._sensor_files[sensor_config] = super().sensor_file(sensor_config)
        return self._sensor_files[sensor_config]

    def compute(self, *args, **kwargs) -> HasoWaveKitResult:
        """The engine's own, one caller at a time: another's reference would delete this one's."""
        with self._turn:
            return super().compute(*args, **kwargs)

    def _reference_slopes(self, pixels, params: dict) -> Path:
        """The reference's slopes; only the newest are kept, for a process that runs for weeks."""
        current = super()._reference_slopes(pixels, params)
        for key, path in list(self._references.items()):
            if path != current:
                del self._references[key]
                path.unlink(missing_ok=True)
        return current

    def _execute(self, workdir: Path) -> subprocess.CompletedProcess:
        with self._turn:
            deadline = time.monotonic() + self.timeout
            if self._process is None or self._process.poll() is not None:
                self._start(deadline)
            try:
                self._process.stdin.write(f"{workdir}\n")
                self._process.stdin.flush()
            except OSError:
                pass  # it is ending: the answer below says so
            answer = self._answer(deadline)
        log = workdir / "stderr.txt"
        stderr = log.read_text(errors="replace") if log.is_file() else ""
        code = int(answer.split()[1])
        return subprocess.CompletedProcess([], code, stdout="", stderr=stderr)

    def _start(self, deadline: float) -> None:
        self.close()
        cmd, env = self._command("--serve")
        # Its own queue: a late line of the last process never answers for this one.
        self._answers = queue.Queue()
        self._said.clear()
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env=env,
            start_new_session=True,
        )
        threading.Thread(
            target=self._listen, args=(self._process, self._answers), daemon=True
        ).start()
        self._answer(deadline)
        logger.info("WaveKit worker started (pid %d)", self._process.pid)

    def _listen(self, process: subprocess.Popen, answers: queue.Queue) -> None:
        """Sort the worker's lines: answers to the caller, the SDK's chatter to the log."""
        for line in process.stdout:
            line = line.strip()
            if line.startswith("@@"):
                answers.put(line)
            elif line:
                self._said.append(line)
        answers.put(None)

    def _answer(self, deadline: float) -> str:
        """The worker's next answer; its silence or its end stops it.

        Its end is seen on the process, never only on its output: Wine's
        background processes inherit the pipe and hold it open after the
        worker is gone, for as long as another worker keeps them running.
        """
        process = self._process
        while True:
            gone = process.poll() is not None
            try:
                answer = self._answers.get(timeout=LOOK_S)
                break
            except queue.Empty:
                if gone:  # and nothing it wrote before it went is left to read
                    answer = None
                    break
            if time.monotonic() > deadline:
                self.close()
                raise subprocess.TimeoutExpired("the WaveKit worker", self.timeout)
        if answer is None:
            said = " / ".join(self._said)
            self.close()
            raise WaveKitError(f"the WaveKit worker ended: {said or 'it said nothing'}")
        return answer
