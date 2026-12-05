"""Run one live analysis: ``geecs-live-analysis <instance.yaml>``."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from pathlib import Path

from geecs_live_analysis.analysis import Analyzer
from geecs_live_analysis.config import load_config, read_recipe
from geecs_live_analysis.source import LatestSlot, PvaSource

log = logging.getLogger("geecs_live_analysis")


def _work(analyzer: Analyzer, slot: LatestSlot, records) -> None:
    """Analyse the newest frame, post it, repeat; never returns while the slot is open."""
    while True:
        frame = slot.take()
        if frame is None:
            return
        result = analyzer.analyze(frame)
        if result.error:
            log.warning("frame %d: %s", result.unique_id, result.error)
        records.post(result)


def main(argv: list[str] | None = None) -> None:
    """Build the records from the instance file, start the IOC and the analysis."""
    parser = argparse.ArgumentParser(prog="geecs-live-analysis", description=__doc__)
    parser.add_argument("config", type=Path, help="the instance file")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )

    from softioc import asyncio_dispatcher, builder, softioc

    from geecs_live_analysis.ioc import Records

    config = load_config(args.config)
    recipe = read_recipe(config.recipe)
    analyzer = Analyzer(config, recipe)
    slot = LatestSlot()
    records = Records(analyzer, slot)
    dispatcher = asyncio_dispatcher.AsyncioDispatcher()
    builder.LoadDatabase()
    softioc.iocInit(dispatcher, enable_pva=False)
    source = PvaSource(config.stream, slot, on_error=records.stream_error)
    source.open()
    threading.Thread(target=_work, args=(analyzer, slot, records), daemon=True).start()
    log.info("%s: %s on %s", config.prefix, recipe.identity, config.stream)
    softioc.non_interactive_ioc()


if __name__ == "__main__":
    main()
