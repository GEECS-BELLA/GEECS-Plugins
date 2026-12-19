"""Run one live analysis: ``geecs-live-analysis <instance.yaml>``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from pathlib import Path

from geecs_live_analysis.analysis import Analyzer
from geecs_live_analysis.config import load_config, read_recipe
from geecs_live_analysis.source import LatestSlot, PvaSource

log = logging.getLogger("geecs_live_analysis")


def _work(analyzer: Analyzer, slot: LatestSlot, records, on_fatal=None) -> None:
    """Analyse the newest frame, post it, repeat; never returns while the slot is open.

    A frame's analysis failing is that frame's flag (``Analyzer.analyze``
    never raises for it). Anything else that raises here would leave the
    IOC serving its last values forever, so it ends the process instead:
    a stopped container is seen and restarted, frozen records are not.
    """
    try:
        while True:
            frame = slot.take()
            if frame is None:
                return
            records.post(analyzer.analyze(frame))
    except BaseException:
        log.exception("the analysis thread failed: stopping the IOC")
        (on_fatal or _die)()


def _watch(analyzer: Analyzer, records, limit: float, period: float = 1.0) -> None:
    """Go back to the file's steps when a frame takes too long with steps put live.

    A step put while the analysis runs can cost far more than the file's.
    The frame in flight still runs to its end, on the steps it started with:
    the revert is what the frames after it are analysed with.
    """
    import time

    while True:
        time.sleep(period)
        try:
            revision = analyzer.overdue(time.monotonic(), limit)
            # said once: the slow frame stays in flight after its steps are reverted
            if revision is not None and records.timed_out(limit, revision):
                log.error(
                    "a frame took longer than %g s with an edit put live: reverted",
                    limit,
                )
        except Exception:  # the watch outlives one bad look
            log.exception("the watch on steps put live failed once")


def _die() -> None:
    logging.shutdown()
    os._exit(1)


def main(argv: list[str] | None = None) -> None:
    """Build the records from the instance file, start the IOC and the analysis."""
    parser = argparse.ArgumentParser(prog="geecs-live-analysis", description=__doc__)
    parser.add_argument("config", type=Path, help="the instance file")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )

    from softioc import asyncio_dispatcher, builder, softioc

    from geecs_live_analysis.ioc import Records, core_identity

    config = load_config(args.config)
    recipe = read_recipe(config.recipe)
    analyzer = Analyzer(config, recipe)
    slot = LatestSlot()
    records = Records(analyzer, slot)
    dispatcher = asyncio_dispatcher.AsyncioDispatcher()
    builder.LoadDatabase()
    softioc.iocInit(dispatcher, enable_pva=False)
    source = PvaSource(
        config.stream,
        slot,
        on_status=records.stream_status_changed,
        on_lost=_die,
    )
    source.open()
    threading.Thread(target=_work, args=(analyzer, slot, records), daemon=True).start()
    if config.live_steps or config.live_measure:
        threading.Thread(
            target=_watch,
            args=(analyzer, records, config.live_steps_timeout_s),
            daemon=True,
        ).start()
    log.info(
        "%s: %s on %s, %s",
        config.prefix,
        recipe.identity,
        config.stream,
        core_identity(),
    )
    softioc.non_interactive_ioc()


if __name__ == "__main__":
    main()
