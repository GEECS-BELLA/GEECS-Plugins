"""The desk: open a case, run its checks, post it, and finish what a restart or a silent logbook left."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import secrets
from collections.abc import Callable
from typing import Optional

from geecs_troubleshoot import checks
from geecs_troubleshoot.models import Case, Subject
from geecs_troubleshoot.paths import checks_for
from geecs_troubleshoot.post import Logbook, NotPosted
from geecs_troubleshoot.reads import Reads
from geecs_troubleshoot.settings import Experiment
from geecs_troubleshoot.store import Store

logger = logging.getLogger(__name__)

#: The same report again within this opens the case there is; after it, the checks are old and run again.
SAME = dt.timedelta(minutes=30)
#: How often a post the logbook did not take is tried again.
RETRY_S = 60.0
#: How long an entry the logbook refuses is tried; one it did not answer for is tried until it does.
GIVE_UP = dt.timedelta(days=1)


class Desk:
    """Every case goes through here."""

    def __init__(self, reads: Reads, logbook: Logbook, store: Store, now: Callable[[], dt.datetime]) -> None:  # fmt: skip
        self._reads, self._logbook, self._store, self._now = reads, logbook, store, now
        self._work: dict[str, asyncio.Task[None]] = {}
        self._retry: Optional[asyncio.Task[None]] = None

    def start(self) -> None:
        """Finish the unfinished cases, now and every ``RETRY_S``."""

        async def loop() -> None:
            while True:
                try:
                    for case in self._store.unfinished():
                        if not case.refused or self._now() - case.created_at < GIVE_UP:
                            self._begin(case)
                except Exception:  # the next round tries again
                    logger.exception("the unfinished cases could not be read")
                await asyncio.sleep(RETRY_S)

        self._retry = asyncio.create_task(loop())

    async def stop(self) -> None:
        """Stop the work; what is unfinished is on disk and starts again."""
        tasks = [t for t in (self._retry, *self._work.values()) if t]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def open(self, exp: Experiment, subject: Subject, problem: str, scan: Optional[str], reporter: str) -> tuple[Case, bool]:  # fmt: skip
        """The case, and whether it is new. No await between the look and the save: two clicks make one case."""
        now = self._now()
        case = Case(id=secrets.token_hex(5), subject=subject, problem=problem, scan=scan, experiment=exp.name, reporter=reporter, created_at=now)  # fmt: skip
        if same := self._store.same_since(case, now - SAME):
            return same, False
        self._store.save(case)
        self._begin(case)
        return case, True

    def _begin(self, case: Case) -> None:
        if case.id in self._work:
            return
        task = self._work[case.id] = asyncio.create_task(self._finish(case))
        task.add_done_callback(lambda t: self._ended(case.id, t))

    def _ended(self, id: str, task: asyncio.Task[None]) -> None:
        self._work.pop(id, None)
        if not task.cancelled() and (exc := task.exception()):
            logger.error("case %s failed", id, exc_info=exc)

    async def _finish(self, case: Case) -> None:
        exp = next((e for e in self._reads.settings.experiments if e.name == case.experiment), None)  # fmt: skip
        if exp is None:
            gone = f"{case.experiment} is not an experiment here any more"
            self._store.save(case.model_copy(update={"status": "checked", "post_problem": gone, "refused": True}))  # fmt: skip
            return
        if case.status == "checking":
            context = checks.Context(case, exp, self._reads, self._now())
            found = await checks.run(context, checks_for(case.subject.kind, case.problem))  # fmt: skip
            case = case.model_copy(update={"findings": found, "status": "checked"})
            self._store.save(case)
        try:
            entry = await self._logbook.post(exp, case, self._reads.settings.browser_url)  # fmt: skip
        except NotPosted as exc:
            logger.warning("case %s not posted: %s", case.id, exc)
            case = case.model_copy(
                update={"post_problem": str(exc), "refused": exc.refused}
            )
        except Exception as exc:  # say so on the case's page, whatever it was
            logger.exception("case %s not posted", case.id)
            case = case.model_copy(update={"post_problem": f"the entry could not be made ({type(exc).__name__})", "refused": True})  # fmt: skip
        else:
            case = case.model_copy(
                update={"entry_id": entry, "post_problem": "", "refused": False}
            )
        self._store.save(case)
