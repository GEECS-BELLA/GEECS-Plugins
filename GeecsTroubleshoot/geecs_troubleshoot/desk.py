"""The desk: open a case, run its checks, post it, and finish what a restart or a silent logbook left."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import secrets
from collections.abc import Callable
from typing import Optional

from geecs_troubleshoot import checks
from geecs_troubleshoot.models import Case, Finding, Restart, Subject
from geecs_troubleshoot.paths import AFTER, checks_for
from geecs_troubleshoot.post import Logbook, NotPosted
from geecs_troubleshoot.reads import Reads
from geecs_troubleshoot.restart import NotNow, Target, ask, offer
from geecs_troubleshoot.settings import Experiment
from geecs_troubleshoot.store import Store

logger = logging.getLogger(__name__)

#: The same report again within this opens the case there is; after it, the checks are old and run again.
SAME = dt.timedelta(minutes=30)
#: How often a post the logbook did not take is tried again.
RETRY_S = 60.0
#: How long an entry the logbook refuses is tried; one it did not answer for is tried until it does.
GIVE_UP = dt.timedelta(days=1)
#: After a restart: the subject is read this often, at most, until it has no fault.
AFTER_TRIES, AFTER_S = 5, 10.0


class Desk:
    """Every case goes through here."""

    def __init__(self, reads: Reads, logbook: Logbook, store: Store, now: Callable[[], dt.datetime]) -> None:  # fmt: skip
        self._reads, self._logbook, self._store, self._now = reads, logbook, store, now
        self._work: dict[str, asyncio.Task[None]] = {}
        self._restarting: dict[Target, asyncio.Task[None]] = {}
        self._retry: Optional[asyncio.Task[None]] = None

    def start(self) -> None:
        """Finish the unfinished cases, now and every ``RETRY_S``."""
        for case in self._store.unfinished():
            for n, r in enumerate(case.restarts):
                if not r.over:  # this service stopped meanwhile, the host did not
                    text = "Troubleshoot itself was restarted before the answer came"
                    self._change_restart(case.id, n, state="unknown", text=text)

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
        tasks = [t for t in (self._retry, *self._work.values(), *self._restarting.values()) if t]  # fmt: skip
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
            case = self._change(case.id, findings=found, status="checked")
        if case.entry_id is None:
            case = await self._post(exp, case)
        for n, restart in enumerate(case.restarts):
            if restart.over and restart.owed:
                try:
                    entry = await self._logbook.post_restart(exp, case, n, self._reads.settings.browser_url)  # fmt: skip
                except NotPosted as exc:
                    logger.warning("restart %d of case %s not posted: %s", n + 1, case.id, exc)  # fmt: skip
                else:
                    self._change_restart(case.id, n, entry_id=entry)

    async def _post(self, exp: Experiment, case: Case) -> Case:
        try:
            entry = await self._logbook.post(exp, case, self._reads.settings.browser_url)  # fmt: skip
        except NotPosted as exc:
            logger.warning("case %s not posted: %s", case.id, exc)
            return self._change(case.id, post_problem=str(exc), refused=exc.refused)
        except Exception as exc:  # say so on the case's page, whatever it was
            logger.exception("case %s not posted", case.id)
            return self._change(case.id, post_problem=f"the entry could not be made ({type(exc).__name__})", refused=True)  # fmt: skip
        return self._change(case.id, entry_id=entry, post_problem="", refused=False)

    def _change(self, id: str, **update: object) -> Case:
        """Change the case as it is on disk now: its posts and its restarts go on side by side."""
        case = self._store.get(id)
        assert case is not None  # none is ever deleted
        case = case.model_copy(update=update)
        self._store.save(case)
        return case

    def _change_restart(self, id: str, n: int, **update: object) -> Case:
        case = self._store.get(id)
        assert case is not None
        restarts = [r.model_copy(update=update) if i == n else r for i, r in enumerate(case.restarts)]  # fmt: skip
        return self._change(id, restarts=restarts)

    # ---- a restart of its IOC ------------------------------------------------

    async def restart(self, exp: Experiment, case: Case, by: str) -> Case:
        """Begin a restart of the case's IOC, if it may be now (``restart.offer``'s refusals)."""
        ioc = await offer(self._reads, case)
        # no await from here to the save: two clicks make one restart
        if ioc in self._restarting:
            raise NotNow("it is being restarted")
        case = self._store.get(case.id) or case
        new = Restart(by=by, at=self._now(), host=ioc.host, service=ioc.service)
        case = self._change(case.id, restarts=[*case.restarts, new])
        n = len(case.restarts) - 1
        task = self._restarting[ioc] = asyncio.create_task(self._restart(exp, case, n, ioc))  # fmt: skip

        def ended(t: asyncio.Task[None]) -> None:
            self._restarting.pop(ioc, None)
            if not t.cancelled() and (exc := t.exception()):
                logger.error("restart of case %s failed", case.id, exc_info=exc)
                self._change_restart(case.id, n, state="unknown", text="something went wrong here")  # fmt: skip

        task.add_done_callback(ended)
        return case

    async def _restart(self, exp: Experiment, case: Case, n: int, ioc: Target) -> None:
        socket = self._reads.settings.restart_socket
        assert socket is not None  # ``offer`` had it
        logger.info("case %s: %s restarts %s on %s", case.id, case.restarts[n].by, ioc.service, ioc.host)  # fmt: skip
        state, text = await ask(socket, "restart", ioc)
        after: list[Finding] = []
        if state in ("done", "not_ready"):
            self._change_restart(case.id, n, state="checking", text=text)
            after = await self._after(exp, case)
        case = self._change_restart(case.id, n, state=state, text=text, after=after)
        self._begin(case)

    async def _after(self, exp: Experiment, case: Case) -> list[Finding]:
        """How the subject is once it has had time to come back; no fault ends the wait early."""
        found: list[Finding] = []
        for _ in range(AFTER_TRIES):
            await asyncio.sleep(AFTER_S)
            context = checks.Context(case, exp, self._reads, self._now())
            found = await checks.run(context, AFTER[case.subject.kind])
            if all(f.state == "ok" for f in found):
                break
        return found
