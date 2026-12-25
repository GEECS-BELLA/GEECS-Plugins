"""The desk: open a case, run its checks, post it when asked, and finish what a restart or a silent logbook left."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import secrets
from collections.abc import Awaitable, Callable
from typing import Optional

from geecs_troubleshoot import checks
from geecs_troubleshoot.models import ONLY_RESTART, Case, Finding, Restart, Subject
from geecs_troubleshoot.paths import AFTER, checks_for
from geecs_troubleshoot.post import Logbook, NotPosted
from geecs_troubleshoot.reads import NotHere, Reads, Unread
from geecs_troubleshoot.restart import NotNow, Target, ask, may, target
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
                # this service stopped meanwhile, the host did not
                if r.state == "restarting":
                    text = "Troubleshoot itself was restarted before the answer came"
                    self._change_restart(case.id, n, state="unknown", text=text)
                elif r.looking:
                    self._change_restart(case.id, n, looking=False)

        async def loop() -> None:
            while True:
                try:
                    for case in self._store.unfinished():
                        if self._due(case):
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

    def post(self, case: Case, by: str) -> Case:
        """Post the checked case, in the name of who asks; asked again, it is the same post."""
        if case.post_by is None and case.entry_id is None:
            case = self._change(case.id, post_by=by, post_at=self._now())
            self._begin(case)
        return case

    def _tried(self, refused: bool, since: dt.datetime) -> bool:
        """Whether a post is still tried: what the logbook refuses, for a day."""
        return not refused or self._now() - since < GIVE_UP

    def _due(self, case: Case) -> bool:
        """Whether the case itself, or one of its restarts, is still to do."""
        return case.status == "checking" or self._post_due(case) or self.posting(case)

    def _post_due(self, case: Case) -> bool:
        """Whether the report itself is to be posted now."""
        return case.owed and self._tried(case.refused, case.post_at or case.created_at)

    def posting(self, case: Case) -> bool:
        """Whether an ended restart of the case is still to be posted."""
        return any(r.over and r.owed and self._tried(r.post_refused, r.at) for r in case.restarts)  # fmt: skip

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
        url = self._reads.settings.browser_url
        asked = case.post_by is not None
        case = await self._post_report(exp, case)
        for n, r in enumerate(case.restarts):
            if r.over and r.owed and self._tried(r.post_refused, r.at):
                entry, why, refused = await self._posted(case.id, self._logbook.post_restart(exp, case, n, url))  # fmt: skip
                self._change_restart(case.id, n, entry_id=entry, post_problem=why, post_refused=refused)  # fmt: skip
        if not asked and (last := self._store.get(case.id)):  # pressed meanwhile
            await self._post_report(exp, last)

    async def _post_report(self, exp: Experiment, case: Case) -> Case:
        if not self._post_due(case):
            return case
        entry, why, refused = await self._posted(case.id, self._logbook.post(exp, case, self._reads.settings.browser_url))  # fmt: skip
        return self._change(case.id, entry_id=entry, post_problem=why, refused=refused)

    async def _posted(self, id: str, post: Awaitable[str]) -> tuple[Optional[str], str, bool]:  # fmt: skip
        """The entry's id; else why there is none, and whether the logbook, or we, would not have it."""
        try:
            return await post, "", False
        except NotPosted as exc:
            logger.warning("case %s: not posted: %s", id, exc)
            return None, str(exc), exc.refused
        except Exception as exc:  # say so on the case's page, whatever it was
            logger.exception("case %s: not posted", id)
            return None, f"the entry could not be made ({type(exc).__name__})", True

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

    def unreported(self, ioc: str, by: str = "", id: str = "") -> Case:
        """A case that is only a restart of ``<host>/<service>``: nothing reported, checked or saved."""
        return Case(id=id, subject=Subject(kind="ioc", name=ioc), problem=ONLY_RESTART, experiment="", reporter=by, created_at=self._now(), status="checked")  # fmt: skip

    async def offer(self, case: Case) -> tuple[Target, str]:
        """The case's IOC, if it may be restarted now, and what to know first; ``NotHere``: there is nothing to offer."""
        if self._reads.settings.restart_socket is None:
            raise NotHere("no restart helper is set here")
        ioc = await target(self._reads, case)
        self._free(ioc)  # before the host is asked, which sees it stopped
        first = await may(self._reads, ioc)
        self._free(ioc)
        return ioc, first

    def _free(self, ioc: Target) -> None:
        if ioc in self._restarting:
            raise NotNow(f"{ioc.service} is being restarted")

    async def restart(self, exp: Experiment, case: Case, by: str) -> Case:
        """Begin a restart of the case's IOC, if it may be now (``offer``'s refusals)."""
        ioc, _ = await self.offer(case)
        return self._press(exp, self._store.get(case.id) or case, ioc, by)

    async def restart_alone(self, name: str, by: str, id: str) -> Case:
        """Begin a restart of ``<host>/<service>`` that no report asked for: its case holds the restart and nothing else.

        ``id``: the press's own, which the case gets. One sent again, because its
        answer was lost, is the restart that it began, however that went on.
        """
        if began := self._began(name, id):
            return began
        case = self.unreported(name, by, id)
        try:
            ioc, _ = await self.offer(case)
        except (NotNow, NotHere, Unread):
            if began := self._began(name, id):  # meanwhile, by the same press
                return began
            raise
        if began := self._began(name, id):
            return began
        exp = ioc.experiments[0]  # whose logbook gets it
        return self._press(exp, case.model_copy(update={"experiment": exp.name}), ioc, by)  # fmt: skip

    def _began(self, name: str, id: str) -> Optional[Case]:
        case = self._store.get(id)
        if case and (case.problem, case.subject.name) != (ONLY_RESTART, name):
            raise NotNow("that press was for something else: reload the page")
        return case

    def _press(self, exp: Experiment, case: Case, ioc: Target, by: str) -> Case:
        """Save the restart and start it. No await since the offer: two clicks make one restart."""
        new = Restart(by=by, at=self._now(), host=ioc.host, service=ioc.service)
        case = case.model_copy(update={"restarts": [*case.restarts, new]})
        self._store.save(case)
        n = len(case.restarts) - 1
        task = self._restarting[ioc] = asyncio.create_task(self._restart(exp, case, n, ioc))  # fmt: skip

        def ended(t: asyncio.Task[None]) -> None:
            self._restarting.pop(ioc, None)
            if not t.cancelled() and (exc := t.exception()):
                logger.error("restart of case %s failed", case.id, exc_info=exc)
                last = self._change_restart(case.id, n, looking=False).restarts[n]
                if last.state == "restarting":
                    self._change_restart(case.id, n, state="unknown", text="something went wrong here")  # fmt: skip

        task.add_done_callback(ended)
        return case

    async def _restart(self, exp: Experiment, case: Case, n: int, ioc: Target) -> None:
        socket = self._reads.settings.restart_socket
        assert socket is not None  # ``offer`` had it
        logger.info("case %s: %s restarts %s on %s", case.id, case.restarts[n].by, ioc.service, ioc.host)  # fmt: skip
        state, text = await ask(socket, "restart", ioc)
        look = state in ("done", "no_camera", "not_ready")
        case = self._change_restart(case.id, n, state=state, text=text, looking=look)
        if look:
            after = await self._after(exp, case)
            case = self._change_restart(case.id, n, looking=False, after=after)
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
