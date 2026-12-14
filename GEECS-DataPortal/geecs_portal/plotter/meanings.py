"""What each data column means, in words, for the plot pages.

Two sources, joined per column:

- the experiment's ``column_descriptions.yaml`` in the configs repo
  (GEECS-Schemas' ``ColumnDescriptions``: written by people, keyed by a
  column's device name or its alias);
- the analysis recipes in the configs repo's analyzers tree: each recipe
  names its columns by the one rule (``AnalysisRecipe.scalar_column``) and
  its measure says what each scalar means (``scalar_docs``); a
  ``scalar_columns`` job's columns carry their own ``description``.

A column is looked up by its device name, then by its alias, in the file;
then in the recipes. An entry in the file wins over a recipe's wording.

Both sources are re-read when their files change, checked at most every
:data:`RECHECK_S` seconds, so an edit saved through the configurator shows
without a restart and a page render does not walk the share each time.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, TypeVar

import yaml
from geecs_data_utils.data.sfile import column_alias, plain_column
from geecs_schemas import COLUMN_DESCRIPTIONS_FILENAME, ColumnDescriptions
from geecs_schemas.analysis import (
    AnalysisRecipe,
    ScalarJob,
    load_analysis_document,
)
from geecs_schemas.storage import STORAGE_ROOT_PATHS

logger = logging.getLogger(__name__)

#: Seconds between checks of the source files for changes.
RECHECK_S = 30.0

T = TypeVar("T")

#: What a bad file or recipe raises: I/O, YAML, a validation or compile
#: refusal (pydantic's ValidationError, RecipeError and UnsupportedRecipe are
#: ValueErrors), or a document of the wrong shape.
_UNREADABLE = (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError)


@dataclass(frozen=True)
class Meaning:
    """One column's meaning and where it came from."""

    text: str
    #: ``current``, ``outdated`` or ``unused`` (the file's word; a recipe's
    #: columns are ``current``).
    status: str = "current"
    #: Where it was written: ``"column descriptions"`` or ``"recipe <folder>/<name>"``
    #: (the recipe's path under the analyzers tree; the first in path order wins).
    source: str = ""


class _Watched:
    """A value rebuilt from files when their fingerprint changes."""

    def __init__(self, fingerprint: Callable[[], object], build: Callable[[], T]):
        self._fingerprint = fingerprint
        self._build = build
        self._lock = threading.Lock()
        self._checked = float("-inf")
        self._print: object = None
        self._value: dict = {}

    def get(self) -> dict:
        with self._lock:
            now = time.monotonic()
            if now - self._checked < RECHECK_S:
                return self._value
            self._checked = now
            try:
                current = self._fingerprint()
            except OSError as exc:
                logger.info("column meanings: cannot read the sources (%s)", exc)
                return self._value
            if current != self._print:
                try:
                    self._value = self._build()
                except OSError as exc:
                    logger.info("column meanings: cannot read the sources (%s)", exc)
                    return self._value
                self._print = current
            return self._value


class ColumnMeanings:
    """The meanings of an experiment's columns, from the configs repo.

    Parameters
    ----------
    configs_root : Path, optional
        The configs repo's root; ``None``: no meanings at all.
    experiment : str
        The experiment whose ``column_descriptions.yaml`` is read.
    """

    def __init__(self, configs_root: Optional[Path], experiment: str):
        self.file: Optional[Path] = None
        self.analyzers: Optional[Path] = None
        #: Why nothing is read, for the columns page; empty when the file is.
        self.unread = ""

        if configs_root is not None:
            if experiment:
                folder = STORAGE_ROOT_PATHS["experiment"].replace(
                    "<experiment>", experiment
                )
                self.file = Path(configs_root) / folder / COLUMN_DESCRIPTIONS_FILENAME
            else:
                self.unread = (
                    "no experiment is configured, so only the analysis recipes "
                    "describe columns"
                )
            self.analyzers = (
                Path(configs_root) / STORAGE_ROOT_PATHS["analysis"] / "analyzers"
            )
        else:
            self.unread = "this portal was started without a configs root, so nothing is described"

        self._hand = _Watched(self._file_print, self._read_file)
        self._recipes = _Watched(self._tree_print, self._read_recipes)

    def lookup(self, column: str) -> Optional[Meaning]:
        """The meaning of *column* (as the s-file header writes it), if known."""
        plain, alias = plain_column(column), column_alias(column)
        hand = self._hand.get()
        for key in (plain, alias):
            if key and key in hand:
                return hand[key]
        return self._recipes.get().get(plain)

    def table(self, columns: Iterable[str]) -> dict[str, Meaning]:
        """*columns* that have a meaning → that meaning."""
        found = {}
        for column in columns:
            meaning = self.lookup(column)
            if meaning is not None:
                found[column] = meaning
        return found

    def rows(self, columns: Optional[Iterable[str]]) -> list[dict]:
        """The columns page's rows: each column's name, alias and meaning.

        *columns* ``None``: every entry the file holds (no scan open).
        Sorted by name, capitals ignored.
        """
        if columns is None:
            pairs = [(name, meaning) for name, meaning in self._hand.get().items()]
            listed = [
                {"column": name, "name": name, "alias": "", "meaning": meaning}
                for name, meaning in pairs
            ]
        else:
            listed = [
                {
                    "column": column,
                    "name": plain_column(column),
                    "alias": column_alias(column) or "",
                    "meaning": self.lookup(column),
                }
                for column in columns
            ]
        return sorted(listed, key=lambda row: row["name"].lower())

    # -- the file ---------------------------------------------------------

    def _file_print(self) -> object:
        if self.file is None or not self.file.is_file():
            return None
        stat = self.file.stat()
        return (stat.st_mtime, stat.st_size)

    def _read_file(self) -> dict[str, Meaning]:
        if self.file is None or not self.file.is_file():
            return {}
        try:
            data = yaml.safe_load(self.file.read_text(encoding="utf-8"))
            doc = ColumnDescriptions.model_validate(data)
        except _UNREADABLE:  # a bad file is logged, never a broken page
            logger.warning(
                "column meanings: %s is not readable", self.file, exc_info=True
            )
            return {}
        return {
            name: Meaning(entry.description, entry.status, "column descriptions")
            for name, entry in doc.columns.items()
        }

    # -- the recipes ------------------------------------------------------

    def _recipe_files(self) -> list[Path]:
        if self.analyzers is None or not self.analyzers.is_dir():
            return []
        return sorted(
            path
            for pattern in ("*.yaml", "*.yml")
            for path in self.analyzers.rglob(pattern)
        )

    def _tree_print(self) -> object:
        return frozenset(
            (str(path), stat.st_mtime, stat.st_size)
            for path in self._recipe_files()
            for stat in (path.stat(),)
        )

    def _read_recipes(self) -> dict[str, Meaning]:
        found: dict[str, Meaning] = {}
        for path in self._recipe_files():
            try:
                document = load_analysis_document(
                    yaml.safe_load(path.read_text(encoding="utf-8"))
                )
                columns = _document_columns(document)
            except _UNREADABLE:  # one bad recipe must not hide the rest
                logger.debug("column meanings: skipping %s", path, exc_info=True)
                continue
            source = (
                "recipe " + path.relative_to(self.analyzers).with_suffix("").as_posix()
            )
            for column, text in columns.items():
                kept = found.setdefault(column, Meaning(text, source=source))
                if kept.text != text:
                    logger.debug(
                        "column meanings: %s is described by %s and %s; %s kept",
                        column,
                        kept.source,
                        source,
                        kept.source,
                    )
        return found


def _document_columns(document: object) -> dict[str, str]:
    """The s-file columns one analysis document writes → what each means."""
    if isinstance(document, ScalarJob):
        return {
            column.name: column.description or _formula_text(column)
            for column in document.columns
        }
    if isinstance(document, AnalysisRecipe):
        from geecs_analysis.recipe import compile_document

        measure = compile_document(
            document, allow_file_backgrounds=True
        ).analysis.measure
        docs = type(measure).scalar_docs
        return {
            document.scalar_column(key): docs.get(key, "")
            for key in sorted(measure.emitted_scalars())
            if docs.get(key)
        }
    return {}


def _formula_text(column: object) -> str:
    """A scalar job column without a description: say how it is computed."""
    expr = getattr(column, "expr", None)
    if expr:
        return f"Computed from other columns: {expr}"
    labels = [case.label for case in getattr(column, "cases", None) or []]
    otherwise = getattr(column, "otherwise", None)
    if otherwise:
        labels.append(otherwise)
    if labels:
        return "A condition over other columns: " + " / ".join(labels) + "."
    return "A condition over other columns."
