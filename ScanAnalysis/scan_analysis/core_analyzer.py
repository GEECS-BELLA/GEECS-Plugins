"""Run analysis documents on the core behind the ScanAnalyzer contract."""

from __future__ import annotations

import contextlib
import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd
from geecs_analysis.registry import (
    AnalysisImage,
    MeasureDefinition,
    SiblingOutput,
    measure_definition,
    summary_definition,
)
from geecs_data_utils.io.analysis_outputs import is_output_name
from geecs_data_utils.io.scan_stack import ShotRef
from geecs_data_utils.shot_files import StackMappingUnavailable
from geecs_schemas.analysis import WaterfallSummary

from scan_analysis.base import DataUnavailableWarning, RunOutcome, ScanAnalyzer
from scan_analysis.core_products import ProductCollector, ProductPlan
from scan_analysis.core_recipe import AnalysisDocument, ScanRecipe, scan_recipe
from scan_analysis.core_scan import PreparedScan, prepare_scan
from scan_analysis.core_sink import (
    AnalysisImageStack,
    ShotStore,
    analysis_image_folder,
    remove_analysis_stack,
    analysis_table_folder,
    write_analysis_image,
    write_analysis_table,
    save_products,
    shot_store_path,
    write_shot_table,
    write_sibling_outputs,
)
from scan_analysis.core_source import OutputUnavailable, source_directory
from scan_analysis.core_workers import effective_workers
from scan_analysis.recipe_record import RunRecord

logger = logging.getLogger(__name__)

__all__ = ["CoreScanAnalyzer", "write_scalars_into_rows"]


def write_scalars_into_rows(rows: pd.DataFrame, records: list[dict]) -> None:
    """Write each record's scalars, in place, into the rows of its shot.

    The outcome of assigning cell by cell in record order — a later record
    for the same shot wins, a key a record lacks leaves that shot's cell
    alone, a new column is NaN on every other row, and a key whose shots
    match no row still creates its column — written as one aligned
    assignment per column. Cell by cell, a 3600-shot run's 18 scalars took
    ~12 s against a 187-column s-file (worker host, 2026-09-26); this takes tens
    of milliseconds.

    Parameters
    ----------
    rows : pandas.DataFrame
        The scan's s-file rows, keyed by a ``Shotnumber`` column; mutated.
    records : list of dict
        One mapping per shot: ``Shotnumber`` plus the scalars to write.
    """
    shots = rows["Shotnumber"]
    keys = dict.fromkeys(k for r in records for k in r if k != "Shotnumber")
    for key in keys:
        given = {r["Shotnumber"]: r[key] for r in records if key in r}
        hit = shots.isin(list(given))
        if hit.any():
            rows.loc[hit, key] = shots[hit].map(given)
        else:
            # An empty assignment still creates the column, as the cell
            # loop did, with the dtype that value gives it.
            rows.loc[hit, key] = next(iter(given.values()))


#: The progress phase a run reports, by whether a unit is a bin (frames
#: averaged before analysis) or one shot.
UNIT_PHASES = {False: "shot", True: "bin"}
#: The phase after the last unit: the scalars and products being written.
WRITING_PHASE = "writing products"


def _hidden_images(stacks: Iterable[Path]) -> str:
    """Why a run whose old analysis *stacks* could not be removed is degraded."""
    names = ", ".join(map(str, stacks))
    return f"this run's images are hidden until an earlier run's {names} is removed"


class CoreScanAnalyzer(ScanAnalyzer):
    """Explicit scan execution of one analysis document on ``geecs_analysis``.

    Honors the contract the task queue, the portal and MCP already call:
    ``run_analysis(scan_tag)`` returns the display files (``None`` when the
    s-file is missing), raises ``DataUnavailableWarning`` when the device
    recorded nothing, persists scalars to the sidecar and the s-file, and
    ``cleanup()`` drops per-scan state. Scan-tag handling, s-file reading and
    scalar persistence are inherited unchanged from :class:`ScanAnalyzer`.

    Compiling the document at construction surfaces one that does not bind
    to the registry (``RecipeError``) or asks for what the core does not do
    (``UnsupportedRecipe``) before any scan is touched. Scalars are
    persisted before products are written, so a product write failure — or
    a result the products cannot fold, raised after the persist — never
    loses them, and the output directory is created only when a product is
    saved.

    The run streams: each outcome's scalars are queued and its measurement
    folded into the products (``ProductCollector``) as it arrives, so a
    camera scan holds one running frame per product however long it is.
    The recipe's ``scan.workers`` asks for a process pool; the count it gets
    is ``core_workers.effective_workers`` — capped by :attr:`worker_cap`
    (a host's override; ``None`` reads the client ``config.ini``) and serial
    for a small run — and is logged with the unit count. Outputs do not
    depend on the count.

    Each run counts what it did into a fresh :class:`RunOutcome` on
    :attr:`outcome` (units attempted, succeeded and failed, shots that
    failed to load, NaN values, product and scalar writes that did not
    land, fold errors): every failure the run logs and continues past is
    counted there, so a host can tell a degraded run from a clean one.
    """

    #: A host's cap on the workers any run gets (the portal, the task
    #: queue); ``None`` resolves ``core_workers.host_worker_cap`` at run time.
    worker_cap: Optional[int] = None

    def __init__(self, document: AnalysisDocument, *, id: str, priority: int) -> None:
        self.document = document.model_copy(deep=True)
        # Compiling here surfaces a recipe that does not bind to the registry
        # at construction, before any scan is touched.
        self.spec: ScanRecipe = scan_recipe(self.document)
        super().__init__(device_name=self.spec.device)
        self.id = id
        self.priority = priority
        # scalar_sidecar_path prefers ``id``; keep the legacy fallback name too.
        self._output_name = self.spec.output_name
        self.display_contents: list[str] = []
        #: The products chosen by the last run, for inspection and tests.
        self.last_plan: Optional[ProductPlan] = None

    @property
    def workers_requested(self) -> int:
        """The pool the recipe asks for (``scan.workers``), before any cap."""
        return self.spec.workers

    @property
    def service(self) -> Optional[str]:
        """The external program the measure runs per frame, or ``None``."""
        return measure_definition(self.spec.recipe.analysis.measure).service

    def _run_analysis_core(self) -> Optional[list[Union[Path, str]]]:
        self.outcome = RunOutcome()
        document = self.document
        scan_folder = Path(self.scan_directory)
        data_dir = source_directory(self.spec, scan_folder)
        if not data_dir.is_dir() or not any(data_dir.iterdir()):
            raise DataUnavailableWarning(
                f"Data directory '{data_dir}' does not exist or is empty for "
                f"device '{self.device_name}'. Skipping analysis."
            )
        try:
            prepared = prepare_scan(document, scan_folder, self.auxiliary_data)
        except (StackMappingUnavailable, OutputUnavailable) as exc:
            raise DataUnavailableWarning(str(exc)) from exc
        self.display_contents = []
        self.last_plan = None
        if not prepared.groups:
            logger.warning(
                "No data files mapped for %s; nothing to analyze.", self.device_name
            )
            return []
        record = self.new_run_record(
            document,
            resolved=prepared.prepared.recipe.analysis.model_dump(mode="json"),
            engine_files=prepared.engine_files(),
            units=UNIT_PHASES[prepared.average_before_analysis],
        )
        try:
            absent = [
                name
                for name, shots in prepared.source.siblings
                if is_output_name(name) and not shots
            ]
            self.outcome.sibling_outputs_absent = len(absent)
            display = self._analyze(prepared, scan_folder, record)
            report = self.outcome.report()
            reasons = [report["message"]] if report["message"] else []
            if absent:
                reasons.append(
                    f"stitched without {', '.join(absent)}: no shot of it in this scan"
                )
            if self._stacks_left:
                reasons.append(_hidden_images(self._stacks_left.values()))
            report["message"] = "; ".join(reasons) or None
            record.finish(**report)
        except BaseException as exc:
            record.finish(
                "failed",
                message=f"{type(exc).__name__}: {exc}",
                counts=self.outcome.model_dump(),
            )
            raise
        finally:
            self.outcome.product_write_failures += int(record.save_failed)
        return display

    def _analyze(
        self, prepared: PreparedScan, scan_folder: Path, record: RunRecord
    ) -> list[Union[Path, str]]:
        """Run the units, then write the scalars and the products."""
        # One legacy knob: the waterfall's ``sort_key`` both requests the
        # per-shot waterfall and names the s-file column; the column resolves
        # against the rows refreshed by the s-file merge below, as the wrapper
        # did. The first waterfall summary carries it.
        stack = next(
            (s for s in self.spec.summaries if isinstance(s, WaterfallSummary)), None
        )
        sort_key = stack.sort_key if stack is not None else None
        collector = ProductCollector(
            prepared.prepared.recipe,
            self.auxiliary_data,
            average_before_analysis=prepared.average_before_analysis,
            noscan=self.noscan,
            sort_requested=bool(sort_key),
            keep_shots=any(
                summary_definition(s).consumes == "shots" for s in self.spec.summaries
            ),
        )
        self._execute(prepared, collector, record)
        plan = collector.plan(
            self.auxiliary_data,
            parameter_column=None if self.noscan else self.find_scan_param_column()[0],
            sort_column=self.find_column_for_key(sort_key) if sort_key else None,
            sort_bounds=stack.sort_bounds if stack is not None else None,
            sort_sigma=stack.sort_sigma if stack is not None else 3.0,
        )
        if (
            (plan.singles or plan.summary or plan.shots)
            and not self.noscan
            and not sort_key
        ):
            # Figures name the scan by the cleaned ScanInfo string, not the
            # s-file column, exactly as the legacy renderers did (bin singles
            # included, so a one-bin scan is labelled the same way).
            plan = replace(plan, position_label=self.scan_parameter or "")
        self.last_plan = plan
        saved = save_products(
            plan,
            self.spec,
            scan_folder,
            record.wrote,
            tables=prepared.prepared.tables,
        )
        self.outcome.product_write_failures += len(saved.failed)
        for note in saved.notes:
            logger.warning("%s: %s", self.device_name, note)
        self.display_contents = [str(path) for path in saved.display_files]
        return list(self.display_contents)

    def _execute(  # noqa: C901
        self, prepared: PreparedScan, collector: ProductCollector, record: RunRecord
    ) -> None:
        """Stream the units into the collector; log failures; persist scalars.

        Nothing per unit outlives its iteration but its scalar records and
        what the collector keeps.
        """
        workers = effective_workers(
            self.spec.workers, len(prepared.groups), cap=self.worker_cap
        )
        logger.info(
            "%s: %d units, %d worker%s",
            self.device_name,
            len(prepared.groups),
            workers,
            "" if workers == 1 else "s",
        )
        for service in prepared.prepared.inputs.values():
            # A service that runs one external process per shot (WaveKit)
            # shares the cores among the pool's concurrent shots.
            share = getattr(service, "share_cores", None)
            if callable(share):
                share(workers)
        pending: list[dict] = []
        definition = measure_definition(prepared.prepared.recipe.analysis.measure)
        store: ShotStore | None = None
        if (
            definition.shot_store is not None
            and self.spec.save
            and not prepared.average_before_analysis
        ):
            store = ShotStore(
                shot_store_path(
                    self.spec, Path(self.scan_directory), definition.shot_store
                )
            )
        images: dict[AnalysisImage, AnalysisImageStack | None] | None = None
        if (
            definition.analysis_images
            and self.spec.save
            and not prepared.average_before_analysis
        ):
            images = dict.fromkeys(definition.analysis_images)
        self._image_stacks = images
        self._stacks_removed: set[AnalysisImage] = set()
        self._stacks_left: dict[AnalysisImage, Path] = {}
        try:
            fold_error = self._stream(
                prepared, collector, workers, pending, definition, store, record
            )
        except BaseException:
            if store is not None:
                self._discard_store(store)
            self._close_image_stacks(record, keep=False)
            raise
        # Every unit is in; what is left (the store, the scalar merge, the
        # products) is writing, which a long camera scan spends a while on —
        # said so, not left at "N of N" looking hung.
        self.report_progress(len(prepared.groups), len(prepared.groups), WRITING_PHASE)
        if store is not None:
            # The store is a product: like every product write, its final
            # flush and rename must never cost the run its scalars.
            try:
                kept = store.close()
            except OSError as exc:
                self.outcome.product_write_failures += 1
                logger.warning(
                    "%s: shot store %s not kept (%s); the run's scalars are unaffected",
                    self.device_name,
                    store.path.name,
                    exc,
                )
            else:
                record.wrote(kept)
                if kept is not None:
                    logger.info(
                        "%s: %d shots stored in %s", self.device_name, store.count, kept
                    )
        self._close_image_stacks(record, keep=True)
        if self._stacks_left:
            self.outcome.product_write_failures += len(self._stacks_left)
            logger.warning(_hidden_images(self._stacks_left.values()))
        self._persist_scalars(prepared, pending, record)
        if fold_error is not None:
            raise fold_error

    def _write_shot_files(
        self,
        prepared: PreparedScan,
        outcome,
        definition: MeasureDefinition,
        record: RunRecord,
    ) -> None:
        """Write one unit's per-shot files: the sidecar, the sibling outputs, the analysis images."""
        if definition.sidecar is not None:
            self._write_sidecar(prepared, outcome, definition.sidecar, record)
        if definition.sibling_outputs:
            self._write_siblings(prepared, outcome, definition.sibling_outputs, record)
        if definition.analysis_images:
            self._write_analysis_images(prepared, outcome, record)
        if definition.analysis_tables:
            self._write_analysis_tables(
                prepared, outcome, definition.analysis_tables, record
            )

    def _write_analysis_tables(
        self, prepared: PreparedScan, outcome, tables, record: RunRecord
    ) -> None:
        """Write one shot's analysis tables under the analysis folder.

        Only for a saving per-shot run and a unit of one loaded shot, as the
        analysis images. A failure is logged and counted; the run goes on
        with its scalars.
        """
        if (
            not self.spec.save
            or prepared.average_before_analysis
            or len(outcome.loaded_shots) != 1
        ):
            return
        shot = outcome.loaded_shots[0]
        scan_folder = Path(self.scan_directory)
        for table in tables:
            if table.absent_from(outcome.measurement.extras):
                continue
            try:
                write_analysis_table(
                    outcome.measurement,
                    table,
                    analysis_table_folder(self.spec, scan_folder, table),
                    shot,
                    prepared.file_numbers,
                    record.wrote,
                )
            except (OSError, ValueError) as exc:
                self.outcome.product_write_failures += 1
                logger.warning(
                    "Shot %s: analysis table %s not written: %s",
                    shot,
                    table.suffix,
                    exc,
                )

    def _close_image_stacks(self, record: RunRecord, *, keep: bool) -> None:
        """Finish the run's analysis-image stacks; a failure costs the stack, never the run."""
        images, self._image_stacks = getattr(self, "_image_stacks", None), None
        for stack in (images or {}).values():
            if stack is None:
                continue
            try:
                kept = stack.close(keep=keep)
            except OSError as exc:
                self.outcome.product_write_failures += 1
                logger.warning(
                    "%s: %s not kept (%s)", self.device_name, stack.path.name, exc
                )
            else:
                record.wrote(kept)
                if kept is not None:
                    logger.info(
                        "%s: %d images stacked in %s",
                        self.device_name,
                        stack.count,
                        kept,
                    )

    def _write_analysis_images(
        self, prepared: PreparedScan, outcome, record: RunRecord
    ) -> None:
        """Write one shot's analysis images under the analysis folder, in the raw data's format.

        A per-shot file gets a PNG; a frame of a capture stack is appended to
        the image's stack. Once a run's first PNG is written, the stack an
        earlier run left, which would hide it, is removed (tried again after the
        next PNG if that fails). A failure to write is logged and counted; the run
        goes on with its scalars (a failed stack is discarded and not retried).
        """
        images = self._image_stacks
        if not images or len(outcome.loaded_shots) != 1:
            return
        shot = outcome.loaded_shots[0]
        reference = prepared.source.references[shot]
        scan_folder = Path(self.scan_directory)
        for image, stack in list(images.items()):
            try:
                if isinstance(reference, ShotRef):
                    if stack is None:
                        stack = AnalysisImageStack(
                            analysis_image_folder(self.spec, scan_folder, image)
                        )
                        images[image] = stack
                    stack.add(outcome.measurement, image, reference)
                else:
                    folder = analysis_image_folder(self.spec, scan_folder, image)
                    write_analysis_image(
                        outcome.measurement,
                        image,
                        folder,
                        shot,
                        prepared.file_numbers,
                        record.wrote,
                    )
                    if image not in self._stacks_removed:
                        try:
                            remove_analysis_stack(folder)
                            self._stacks_removed.add(image)
                            self._stacks_left.pop(image, None)
                        except OSError as exc:
                            self._stacks_left[image] = folder / f"{folder.name}.h5"
                            logger.warning("%s: old stack not removed: %s", folder, exc)
            except (OSError, ValueError) as exc:
                self.outcome.product_write_failures += 1
                logger.warning(
                    "Shot %s: analysis image %s not written: %s",
                    shot,
                    image.suffix,
                    exc,
                )
                if isinstance(stack, AnalysisImageStack):
                    with contextlib.suppress(OSError):
                        stack.close(keep=False)
                    del images[image]

    def _persist_scalars(
        self, prepared: PreparedScan, pending: list[dict], record: RunRecord
    ) -> None:
        """Write this run's rows to the s-file and the sidecar: the same rows in both.

        The run owns its declared columns (``declared_columns``, plus any it
        produced) on the rows of every unit it analyzed: a success writes its
        values, a NaN included, and a unit that failed after loading writes
        them missing (``cleared_records``). Rows outside the run, and shots
        that failed to load, keep their cells. Whether a declared column the
        run did not produce exists is decided by the merge, against the
        s-file read under its lock, so a failed run creates no all-NaN
        column; the sidecar then holds exactly the columns the merge wrote,
        so a run that wrote none replaces an earlier run's sidecar with its
        bare rows. When the merge is refused, the in-memory rows decide.
        """
        if not pending:
            return
        updates = pd.DataFrame(pending)
        produced = [c for c in updates.columns if c != "Shotnumber"]
        targets = produced + [
            c for c in prepared.declared_columns() if c not in produced
        ]
        if not targets:
            return
        # On disk before the cells change: a run that dies past here leaves
        # the shots and columns it may have changed. A row with no values is
        # a unit that failed after loading (``cleared_records``).
        record.save(
            sfile="writing",
            columns=targets,
            shots_blanked=[int(r["Shotnumber"]) for r in pending if len(r) == 1],
        )
        # The legacy wrapper wrote its scalars into the in-memory rows
        # before persisting, so a waterfall sorted by one of this run's
        # own columns resolves even when the s-file merge is refused.
        existing = set(self.auxiliary_data.columns)
        known = [c for c in targets if c in produced or c in existing]
        rows = updates.reindex(columns=["Shotnumber", *known])
        write_scalars_into_rows(self.auxiliary_data, rows.to_dict("records"))
        try:
            merged = self.append_to_sfile(updates, targets=targets)
        except Exception:
            # A write that failed after the read (the share, a duplicate
            # shot on disk) propagates and fails the run, as it always did;
            # the sidecar, independent of the s-file, still keeps this
            # run's values, resolved from the in-memory rows.
            self.outcome.scalar_write_failures += 1
            record.content.update(sfile="failed", columns=known)
            record.wrote(self.scalar_sidecar_path())
            self.write_scalar_sidecar(rows)
            raise
        if merged is None:
            # A refused merge (the lock held past its timeout, an unreadable
            # s-file) is logged where it happens; counted here, so the run
            # cannot report a clean success.
            self.outcome.scalar_write_failures += 1
            record.content.update(sfile="refused", columns=known)
        else:
            rows = updates.reindex(
                columns=["Shotnumber", *(c for c in targets if c in merged.columns)]
            )
            record.content.update(sfile="written", columns=list(rows.columns[1:]))
        record.wrote(self.scalar_sidecar_path())
        if self.write_scalar_sidecar(rows) is None:
            self.outcome.scalar_write_failures += 1
        # Figures can take minutes to draw: say now that the cells changed.
        record.save()

    def _stream(
        self,
        prepared: PreparedScan,
        collector: ProductCollector,
        workers: int,
        pending: list[dict],
        definition: MeasureDefinition,
        store: ShotStore | None,
        record: RunRecord,
    ) -> ValueError | None:
        """The per-outcome loop: fold, persist per shot, queue the scalars.

        Returns the first fold error (raised by the caller once the scalars
        are persisted), or ``None``.
        """
        fold_error: ValueError | None = None
        # Progress per run unit, counted as the outcomes arrive (in group
        # order, whatever the worker count): a failed unit is still one
        # done. The host's sink (the portal's run record) is told before
        # the first unit too, so the page has a total at once.
        phase = UNIT_PHASES[prepared.average_before_analysis]
        total = len(prepared.groups)
        self.report_progress(0, total, phase)
        counts = self.outcome
        for done, outcome in enumerate(prepared.run(workers=workers), start=1):
            self.report_progress(done, total, phase)
            counts.units_attempted += 1
            counts.shots_load_failed += len(outcome.load_failures)
            for failure in outcome.load_failures:
                logger.warning(
                    "Skipping shot %s in unit %s (load failed: %s)",
                    failure.shot,
                    outcome.group.key,
                    failure.message,
                )
            if outcome.error is not None or outcome.measurement is None:
                logger.error(
                    "Analysis failed for unit %s: %s", outcome.group.key, outcome.error
                )
                counts.units_failed += 1
                pending.extend(prepared.cleared_records(outcome))
                continue
            counts.units_succeeded += 1
            record.start()
            record.content["shots_written"].extend(map(int, outcome.group.shots))
            counts.nan_values += sum(
                1 for v in outcome.measurement.scalars.values() if not math.isfinite(v)
            )
            for note in outcome.measurement.notes:
                logger.warning("Unit %s: %s", outcome.group.key, note)
            # A result the products cannot fold (units or axes that disagree,
            # a repeated key) is raised only after the scalars are persisted,
            # as the old sequence planner raised after the s-file merge.
            if fold_error is None:
                try:
                    collector.add(outcome)
                except ValueError as exc:
                    fold_error = exc
                    counts.fold_errors += 1
            self._write_shot_files(prepared, outcome, definition, record)
            if store is not None and len(outcome.loaded_shots) == 1:
                store = self._store_shot(store, outcome.loaded_shots[0], outcome)
            pending.extend(prepared.scalar_records(outcome))
        return fold_error

    @staticmethod
    def _discard_store(store: ShotStore) -> None:
        """Drop a store's part file on the way out of a failed run; never raise."""
        try:
            store.close(keep=False)
        except OSError as exc:
            logger.warning("Shot store %s not discarded: %s", store.path.name, exc)

    def _store_shot(self, store: ShotStore, shot: int, outcome) -> ShotStore | None:
        """Append one shot to the store; a store failure drops the store, not the run.

        Like the sidecar, the store is per single-shot unit only (a bin's
        averaged frame has no one shot). A write or shape failure is
        logged, the partial store is discarded, and the run goes on with
        its scalars and products. A store that never opened because its
        ``.part`` already exists (a run that died mid-way, or a second run
        on the same scan) is logged as an error naming the file: every
        rerun is scalars-only until someone removes it.
        """
        try:
            store.add(shot, outcome.measurement)
        except (OSError, ValueError) as exc:
            # Never opened: the part belongs to another run (live or dead),
            # and the discard below leaves it alone.
            stale = store._handle is None and store.part.exists()
            (logger.error if stale else logger.warning)(
                "Shot %s: shot store not written (%s); %s",
                shot,
                exc,
                f"remove {store.part} once nothing is analyzing this scan"
                if stale
                else f"discarding {store.path.name}",
            )
            self.outcome.product_write_failures += 1
            self._discard_store(store)
            return None
        return store

    def _write_sidecar(
        self, prepared: PreparedScan, outcome, name: str, record: RunRecord
    ) -> None:
        """Write one shot's sidecar table beside its file, as the legacy analyzer did.

        Written whatever ``save`` says (the legacy analyzer wrote it on every
        analyzed shot) and only for a single-shot unit: a bin's averaged
        frame has no one shot to sit beside. A write failure is logged and
        the run goes on; the shot's scalars are unaffected.
        """
        measurement = outcome.measurement
        if not measurement.extras or len(outcome.loaded_shots) != 1:
            return
        shot = outcome.loaded_shots[0]
        try:
            write_shot_table(
                measurement,
                prepared.source.references[shot],
                shot,
                name,
                prepared.file_numbers,
                record.wrote,
            )
        except (OSError, ValueError) as exc:
            self.outcome.product_write_failures += 1
            logger.warning("Shot %s: %s table not written: %s", shot, name, exc)

    def _write_siblings(
        self,
        prepared: PreparedScan,
        outcome,
        outputs: tuple[SiblingOutput, ...],
        record: RunRecord,
    ) -> None:
        """Write one shot's sibling outputs beside the raw folder, as the legacy analyzer did.

        Written whatever ``save`` says and only on a per-shot run: a raw bin
        is an averaged unit even when one shot loaded (the legacy per-bin
        path had no file to name them by). A failure — the
        scan folder briefly invisible, a full share — is logged and the run
        goes on with its scalars, as the legacy analyzer's was.
        """
        if prepared.average_before_analysis:
            # A raw bin of one loaded shot is still an averaged unit.
            return
        shot = outcome.loaded_shots[0]
        try:
            write_sibling_outputs(
                outcome.measurement,
                outputs,
                prepared.source.references[shot],
                shot,
                self.spec.output_name or self.spec.device,
                prepared.file_numbers,
                record.wrote,
            )
        except (OSError, ValueError) as exc:
            self.outcome.product_write_failures += 1
            logger.warning("Shot %s: sibling outputs not written: %s", shot, exc)

    def cleanup(self) -> None:
        """Release the loaded s-file and the display list after a run."""
        self.auxiliary_data = None
        self.display_contents = []
        self.last_plan = None
        logger.debug("[CoreScanAnalyzer] cleanup() complete.")
