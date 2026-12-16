"""Run one live wavefront: ``geecs-live-wavefront <instance.yaml>``."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from geecs_data_utils.wavekit import ResidentWaveKit

from geecs_live_analysis.analysis import RawFrame
from geecs_live_analysis.source import LatestSlot, PvaSource
from geecs_live_analysis.wavefront.config import (
    WavefrontConfig,
    load_wavefront_config,
    sensor_header,
)
from geecs_live_analysis.wavefront.service import Grab, Store, compute

log = logging.getLogger("geecs_live_analysis.wavefront")


def resident(config: WavefrontConfig) -> ResidentWaveKit:
    """A WaveKit process for this sensor, started at its first frame."""
    kit = config.wavekit
    engine = ResidentWaveKit(
        kit.root / kit.sdk,
        kit.root / kit.python,
        kit.root / kit.configs,
        sensor_header(config.header_from),
        launcher=kit.launcher,
        timeout=kit.timeout_s,
    )
    engine.threads = kit.threads
    engine.sensor_file(
        config.sensor_config
    )  # a wrong name stops the start, not a frame
    return engine


class Host:
    """The two threads: every frame without LIFT, and LIFT on the frame it is asked about.

    Each has a WaveKit process of its own, so a LIFT of many seconds never
    holds the live wavefront up.
    """

    def __init__(self, config: WavefrontConfig, store: Store, make=resident) -> None:
        self.config, self.store = config, store
        self.slot = LatestSlot()
        self.engine = make(config)
        self.lift_engine = make(config) if config.grid.lift_factor > 1 else None
        self.records = None
        self._newest: RawFrame | None = None
        self._grabs: dict[str, Grab] = {}
        self._lock = threading.Lock()
        #: Held while a grab is saved, or a held frame cleared: one ends before the other.
        self._saving = threading.Lock()
        self._asking = threading.Condition()
        self._asked: RawFrame | None = None
        self._follow = False

    # ---- what a put asks for (called from the records' handlers)
    def grab(self, name: str) -> None:
        """Start taking the mean of the next frames."""
        with self._lock:
            self._grabs[name] = Grab(name, self.store.settings.grab_frames)
        self.records.show_grab(name, True)

    def clear(self, name: str) -> None:
        """Stop a grab, and forget what is held; one being saved is forgotten once it is."""
        with self._lock:
            self._grabs.pop(name, None)
        with self._saving:
            self.store.drop_frame(name)
        self.records.show_grab(name, False)

    def ask_lift(self) -> None:
        """LIFT on the newest frame; while one runs, on the one asked about last, after it."""
        if self._newest is None:
            self.records.lift_error.set("no frame yet")
            return
        with self._asking:
            self._asked = self._newest
            self._asking.notify()

    def follow_lift(self, on: bool) -> None:
        """Whether LIFT goes on to the newest frame each time it finishes."""
        self._follow = on
        if on and self._newest is not None:
            self.ask_lift()

    # ---- the threads
    def live_once(self, frame: RawFrame) -> None:
        """One live frame: the grabs first, so a background is the light as it came."""
        self._newest = frame
        self._feed(frame)
        result = compute(frame, self.store.held(), self.config, self.engine, lift=False)
        self.records.post(result, self.slot.received, self.slot.dropped)
        if self._follow:
            self.ask_lift()

    def _feed(self, frame: RawFrame) -> None:
        with self._lock:
            grabs = dict(self._grabs)
        for name, grab in grabs.items():
            mean = grab.add(frame.data)
            if mean is not None:
                self._keep(name, grab, mean, frame.timestamp)

    def _keep(self, name: str, grab: Grab, mean: np.ndarray, stamp: float) -> None:
        taken = datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M:%S")
        with self._saving:
            with self._lock:
                if self._grabs.get(name) is not grab:
                    return  # cleared, or asked for again, meanwhile
                del self._grabs[name]
            try:
                self.store.keep_frame(name, mean, f"{taken}, mean of {grab.count}")
            except OSError as exc:  # a full or read-only folder costs the grab alone
                log.exception("the %s was not kept", name)
                self.records.setting_error.set(f"the {name} was not kept: {exc}")
        self.records.show_grab(name, False)

    def lift_once(self) -> None:
        """LIFT on the frame asked about, under the settings of now."""
        with self._asking:
            self._asking.wait_for(lambda: self._asked is not None)
            frame, self._asked = self._asked, None
        self.records.lift_state.set(1)
        result = compute(
            frame, self.store.held(), self.config, self.lift_engine, lift=True
        )
        self.records.post_lift(result)

    def run(self, on_fatal) -> None:
        """Start the threads; an exception out of either ends the process (``on_fatal``)."""

        def live() -> None:
            while (frame := self.slot.take()) is not None:
                self.live_once(frame)

        def lift() -> None:
            while True:
                self.lift_once()

        for loop in (live, lift) if self.lift_engine else (live,):
            threading.Thread(target=_guard, args=(loop, on_fatal), daemon=True).start()


def _guard(loop, on_fatal) -> None:
    try:
        loop()
    except BaseException:
        log.exception("a wavefront thread failed: stopping the IOC")
        on_fatal()


def main(argv: list[str] | None = None) -> None:
    """Build the records, start the IOC, its stream and its threads."""
    parser = argparse.ArgumentParser(prog="geecs-live-wavefront", description=__doc__)
    parser.add_argument("config", type=Path, help="the instance file")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )

    from softioc import asyncio_dispatcher, builder, softioc

    from geecs_live_analysis.wavefront.ioc import WavefrontRecords

    config = load_wavefront_config(args.config)
    header = sensor_header(config.header_from)
    store = Store(config.state_dir, hashlib.sha256(header).hexdigest())
    host = Host(config, store)
    host.records = WavefrontRecords(config, store, host)

    def die() -> None:
        for engine in (host.engine, host.lift_engine):
            if engine is not None:
                engine.close(wait=0)
        logging.shutdown()
        os._exit(1)

    dispatcher = asyncio_dispatcher.AsyncioDispatcher()
    builder.LoadDatabase()
    softioc.iocInit(dispatcher, enable_pva=False)
    source = PvaSource(
        config.stream,
        host.slot,
        on_status=host.records.stream_status_changed,
        on_lost=die,
    )
    source.open()
    host.run(die)
    log.info("%s on %s, %s", config.prefix, config.stream, config.sensor_config)
    softioc.non_interactive_ioc()


if __name__ == "__main__":
    main()
