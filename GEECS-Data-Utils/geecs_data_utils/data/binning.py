"""Per-bin aggregation — the pure core of the binned plot.

The analysis-tabs flagship primitive:
:func:`bin_frame` takes any frame plus a :class:`BinningConfig` and
returns centers with asymmetric error bands — frame in, result out,
no instance state.  It replaces the former stateful
``ScanData.binned_scalars`` implementation (145 lines on a property
with an ``id(df)`` cache key and a fragmented-insert output); the
``BinningConfig`` vocabulary — the good part — moved here unchanged,
and ``ScanData`` keeps thin compatibility wrappers.

Every number a web endpoint serves from this module is reproducible in
a notebook by the same one call — the arc's reproducibility doctrine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Literal, Optional, Sequence, Tuple

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

    from geecs_data_utils.scan_conditions import ScanCondition

AggT = Literal["mean", "median"]
ErrT = Literal["std", "stderr", "mad", "iqr", "percentile"]
DropT = Literal["any", "all"]


@dataclass(frozen=True)
class BinningConfig:
    """Configuration for per-bin aggregation.

    The binner computes, for each selected value column in each bin,
    three subcolumns: ``(value, "center")``, ``(value, "err_low")``,
    ``(value, "err_high")``.

    Parameters
    ----------
    bin_col
        Column name giving bin identity (or the source for numeric
        binning).
    value_cols
        Columns to aggregate; ``None`` selects all numeric columns
        except ``"Shotnumber"`` (the bin source column IS included —
        its per-bin center is the natural X axis).
    agg
        Center estimator per bin: ``"mean"`` or ``"median"``.
    err
        Error definition per bin:

        - ``"std"``       : sample standard deviation (symmetric)
        - ``"stderr"``    : std / sqrt(N) (symmetric)
        - ``"mad"``       : median absolute deviation (×1.4826 when
          ``scale_to_sigma``; symmetric)
        - ``"iqr"``       : inter-quantile offsets using `percentiles`
          (asymmetric: ``err_low = center − q_low``,
          ``err_high = q_high − center``, clipped at 0)
        - ``"percentile"``: same as ``"iqr"`` with arbitrary bounds
    ddof
        Degrees of freedom for ``"std"``/``"stderr"``.
    percentiles
        ``(low, high)`` quantiles for the asymmetric methods.
    scale_to_sigma
        Scale ``"mad"`` by 1.4826 toward σ.  Ignored elsewhere.
    min_count
        Minimum samples for a bin to be reported.
    dropna
        Row policy before grouping over the selected value columns:
        ``"any"`` drops a row when any (non-all-NaN) value column is NA;
        ``"all"`` drops only all-NA rows.  Columns that are entirely NaN
        never cause drops (they aggregate to NaN instead).

    Numeric binning (optional)
    --------------------------
    bin_edges
        Explicit edges for ``pd.cut``.
    bin_width
        Uniform width; edges built from the data range (or `origin`).
        At most ``MAX_BINS`` bins, as for a count and quantiles.
    bin_count
        That many equal-width bins over the data range (from `origin`
        when given), the lowest value in the first bin; one bin when every
        value is the same.
    quantile_bins
        e.g. 10 → deciles via ``pd.qcut``.
    right
        Include the right edge (``pd.cut`` semantics).
    label
        Numeric-bin labels: ``"interval"``, ``"left"``, ``"center"``
        (default), or ``"right"``.
    origin
        Starting point for width-bins; data minimum when ``None``.
    """

    bin_col: str = "Bin #"
    value_cols: Optional[Iterable[str]] = None
    agg: AggT = "median"
    err: ErrT = "iqr"
    ddof: int = 1
    percentiles: Tuple[float, float] = (0.25, 0.75)
    scale_to_sigma: bool = False
    min_count: int = 1
    dropna: DropT = "any"

    # numeric binning options
    bin_edges: Optional[Sequence[float]] = None
    bin_width: Optional[float] = None
    bin_count: Optional[int] = None
    quantile_bins: Optional[int] = None
    right: bool = True
    label: Literal["interval", "left", "center", "right"] = "center"
    origin: Optional[float] = None


@dataclass(frozen=True)
class BinnedFrame:
    """The result of :func:`bin_frame`.

    Attributes
    ----------
    frame : pandas.DataFrame
        MultiIndex columns ``(value_col, {"center","err_low","err_high"})``,
        one row per surviving bin (``min_count`` applied).  The row
        index carries the bin labels (raw values for identity binning;
        interval-derived labels named ``"{src} (binned)"`` for numeric
        binning — the legacy naming, kept deliberately).
    counts : pandas.Series
        Samples per surviving bin — a separate series, not a pseudo
        column (the old ``("count", "center")`` shape special-case
        lives only in the ``ScanData`` compatibility wrapper).
    """

    frame: "pd.DataFrame"
    counts: "pd.Series" = field(repr=False)


#: :func:`_numeric_bins`' answer for a width, count or quantiles over no finite value.
_NO_VALUES = object()

#: The most bins a width, a count or quantiles may ask for.
MAX_BINS = 5000


def _check_bin_count(wanted: float, change: str) -> None:
    """Raise ``ValueError`` when *wanted* bins exceed :data:`MAX_BINS`; *change* is the remedy."""
    if wanted > MAX_BINS:
        raise ValueError(f"{wanted:.7g} bins asked for, at most {MAX_BINS}: {change}")


def _numeric_bins(s: "pd.Series", cfg: BinningConfig) -> object:
    """*s* cut per the config's numeric mode, with its edges; ``None`` for identity binning.

    Explicit edges, then a width, then a count of equal-width bins, then
    quantiles. A width, a count and quantiles span the finite values: an
    infinite one is left unlabelled like a NaN, and with no finite value
    at all the answer is :data:`_NO_VALUES`. The edges returned (``None``
    for explicit edges, which are the config's own) are the bins' true
    ones: ``pd.cut``'s ``include_lowest`` lowers the first category's
    left edge a little, which a centre label must not show.
    """
    import numpy as np
    import pandas as pd

    if cfg.bin_edges is not None:
        return pd.cut(s, bins=list(cfg.bin_edges), right=cfg.right), None
    if cfg.bin_width is None and cfg.bin_count is None and cfg.quantile_bins is None:
        return None
    values = s.astype(float)
    finite = values.where(np.isfinite(values))
    if finite.isna().all():
        return _NO_VALUES
    if (
        cfg.quantile_bins is not None
        and cfg.bin_width is None
        and cfg.bin_count is None
    ):
        _check_bin_count(cfg.quantile_bins, "ask for fewer bins")
        bins, edges = pd.qcut(
            finite, q=max(1, int(cfg.quantile_bins)), duplicates="drop", retbins=True
        )
        return bins, edges
    vmin = finite.min() if cfg.origin is None else cfg.origin
    vmax = finite.max()
    if vmax < vmin:
        vmin, vmax = vmax, vmin
    if cfg.bin_width is not None:
        wanted = np.ceil((vmax - vmin) / float(cfg.bin_width))
        _check_bin_count(wanted, "use a wider bin")
        n = int(wanted) or 1
        edges = vmin + np.arange(n + 1, dtype=float) * float(cfg.bin_width)
    else:
        _check_bin_count(cfg.bin_count, "ask for fewer bins")
        count = max(1, int(cfg.bin_count))
        if vmax == vmin:  # one value: one bin centred on it
            vmin, vmax, count = vmin - 0.5, vmax + 0.5, 1
        edges = np.linspace(float(vmin), float(vmax), count + 1)
    bins = pd.cut(finite, bins=edges, right=cfg.right, include_lowest=True)
    return bins, edges


def compute_bin_key(
    frame: "pd.DataFrame", cfg: BinningConfig
) -> "tuple[pd.Series, str]":
    """Return ``(bin_labels, bin_name)`` per the config's binning mode.

    Identity binning returns the source column untouched under its own
    name; numeric binning (explicit edges / uniform width / quantiles)
    returns interval-derived labels under ``"{src} (binned)"``.  A
    non-numeric source always bins by identity.

    Parameters
    ----------
    frame : pandas.DataFrame
        The rows to bin.
    cfg : BinningConfig
        The binning configuration.

    Returns
    -------
    tuple of (pandas.Series, str)
        The per-row bin labels and the grouping column name.

    Raises
    ------
    KeyError
        When ``cfg.bin_col`` is absent.
    ValueError
        When the config asks for more than ``MAX_BINS`` bins.
    """
    import numpy as np
    import pandas as pd

    src = cfg.bin_col
    if src not in frame.columns:
        raise KeyError(f"Bin column {src!r} not found in DataFrame.")
    s = frame[src]

    if not pd.api.types.is_numeric_dtype(s):
        return s, src

    found = _numeric_bins(s, cfg)
    if found is None:
        return s, src
    if found is _NO_VALUES:
        return pd.Series(np.nan, index=s.index), f"{src} (binned)"
    bins, edges = found

    if cfg.label == "interval":
        labels = bins.astype(str)
    else:
        if edges is None:
            left = np.asarray(bins.cat.categories.left, dtype=float)
            right = np.asarray(bins.cat.categories.right, dtype=float)
        else:
            left, right = np.asarray(edges[:-1], float), np.asarray(edges[1:], float)
        if cfg.label == "left":
            label_vals = left
        elif cfg.label == "right":
            label_vals = right
        else:  # "center"
            label_vals = (left + right) / 2.0
        codes = bins.cat.codes.to_numpy()
        picked = np.full(len(codes), np.nan)
        ok = codes >= 0
        picked[ok] = label_vals[codes[ok]]
        labels = pd.Series(picked, index=s.index)
    return labels, f"{src} (binned)"


def bin_rows(
    frame: "pd.DataFrame",
    cfg: Optional[BinningConfig] = None,
    mask: "Optional[Sequence[bool]]" = None,
) -> "list[tuple[object, tuple[int, ...]]]":
    """Each bin's label and its rows, by position in the WHOLE table.

    :func:`compute_bin_key`'s labels over the rows *mask* keeps, rows with
    no label (an empty ``Bin #``) a bin of their own (last), ``min_count``
    applied to the rows per bin. This is the binning before
    :func:`bin_frame`'s row policy (its ``dropna`` over the measured
    columns), so a bin whose measurements are all missing is still here.

    Parameters
    ----------
    frame : pandas.DataFrame
        The scan's WHOLE per-shot table, one row per shot, in shot order:
        a returned position is a row of it, and the shot loaders
        (``io.shot_images.load_row_array``) read that row's image. Pass a
        filter as *mask*, never a filtered frame, whose positions would
        name other shots.
    cfg : BinningConfig, optional
        The binning; the default bins by ``Bin #``.
    mask : sequence of bool, optional
        The rows to bin (a filter's pass mask), aligned with *frame*'s
        rows; ``None`` bins every row.

    Returns
    -------
    list of (object, tuple of int)
        Per bin, its label (NaN for the unlabelled rows) and its 1-based
        row positions in *frame*.

    Raises
    ------
    KeyError
        When ``cfg.bin_col`` is absent.
    ValueError
        When the config asks for more than ``MAX_BINS`` bins.
    """
    import numpy as np
    import pandas as pd

    cfg = cfg or BinningConfig()
    positions = np.arange(1, len(frame) + 1)
    kept = frame
    if mask is not None:
        keep = np.asarray(mask, dtype=bool)
        if keep.shape != (len(frame),):
            raise ValueError(f"mask has {keep.size} values for {len(frame)} rows")
        kept, positions = frame.iloc[keep], positions[keep]
    labels, _ = compute_bin_key(kept, cfg)
    return [
        (label, tuple(int(r) for r in group))
        for label, group in pd.Series(positions).groupby(
            np.asarray(labels), dropna=False, sort=True
        )
        if cfg.min_count <= 1 or len(group) >= cfg.min_count
    ]


def _select_value_cols(frame: "pd.DataFrame", cfg: BinningConfig) -> "list[str]":
    import numpy as np

    if cfg.value_cols is not None:
        return [str(c) for c in cfg.value_cols]
    numeric = frame.select_dtypes(include=[np.number]).columns
    return [str(c) for c in numeric if str(c) != "Shotnumber"]


def bin_frame(frame: "pd.DataFrame", cfg: BinningConfig) -> BinnedFrame:  # noqa: PLR0915
    """Aggregate *frame* into bins — pure, stateless, vectorized.

    Parameters
    ----------
    frame : pandas.DataFrame
        The per-shot rows (any provenance mix; typically the filtered
        union frame).
    cfg : BinningConfig
        The aggregation configuration.

    Returns
    -------
    BinnedFrame
        Centers + asymmetric error bands per value column, and the
        per-bin counts.

    Raises
    ------
    KeyError
        When ``cfg.bin_col`` is absent.
    ValueError
        On an unknown ``cfg.err``, or more than ``MAX_BINS`` bins asked for.

    Notes
    -----
    Rows whose *bin* label is NA (a NaN bin column, or a value outside
    explicit ``bin_edges``) survive the row policy — the bin key is a
    grouping key, not a measurement — and aggregate into their own
    NA-labelled bin row.  The legacy implementation silently dropped
    rows whose bin *column* was NaN under ``dropna="any"``; filter them
    upstream when unwanted.
    """
    import numpy as np
    import pandas as pd

    value_cols = _select_value_cols(frame, cfg)

    # Row policy over the selected MEASUREMENT columns: the bin key is
    # excluded (a grouping key is never a measurement — including it
    # would make dropna="all" vacuous), and entirely-NaN columns never
    # cause drops (they aggregate to NaN instead) — both applied to BOTH
    # policies, unlike the legacy implementation.
    valid_cols = [
        c
        for c in value_cols
        if c in frame.columns and c != cfg.bin_col and frame[c].notna().any()
    ]
    bin_labels, bin_name = compute_bin_key(frame, cfg)
    work = frame[
        [c for c in dict.fromkeys([*value_cols, cfg.bin_col]) if c in frame.columns]
    ]
    work = work.assign(**{"__bin__": bin_labels})
    if valid_cols:
        if cfg.dropna == "any":
            work = work.dropna(subset=valid_cols, how="any")
        else:
            work = work.dropna(subset=valid_cols, how="all")

    if work.empty:
        # Keep the two-level column schema even with no rows — consumers
        # (plot helpers, the ScanData wrapper) rely on MultiIndex columns
        # unconditionally.
        empty = pd.DataFrame(
            columns=pd.MultiIndex.from_product(
                [value_cols, ["center", "err_low", "err_high"]]
            )
        ).sort_index(axis=1)
        empty.index.name = bin_name
        counts = pd.Series([], dtype=int)
        counts.index.name = bin_name
        return BinnedFrame(frame=empty, counts=counts)

    g = work.groupby("__bin__", dropna=False, observed=True)
    center = g[value_cols].median() if cfg.agg == "median" else g[value_cols].mean()

    if cfg.err in ("std", "stderr"):
        err = g[value_cols].std(ddof=cfg.ddof)
        if cfg.err == "stderr":
            counts_for_err = g.size().astype(float)
            err = err.div(np.sqrt(counts_for_err), axis=0)
        err_low, err_high = err, err.copy()
    elif cfg.err in ("iqr", "percentile"):
        p_lo, p_hi = float(cfg.percentiles[0]), float(cfg.percentiles[1])
        qtbl = g[value_cols].quantile(q=[p_lo, p_hi])
        lo = qtbl.xs(p_lo, level=-1)
        hi = qtbl.xs(p_hi, level=-1)
        err_low = (center - lo).clip(lower=0)
        err_high = (hi - center).clip(lower=0)
    elif cfg.err == "mad":
        # Vectorized MAD: per-row deviation from the row's bin median,
        # then the per-bin median of those deviations (the legacy
        # implementation looped a Python apply per group).
        med_per_row = g[value_cols].transform("median")
        dev = (work[value_cols] - med_per_row).abs()
        mad = dev.groupby(work["__bin__"], dropna=False, observed=True).median()
        if cfg.scale_to_sigma:
            mad = mad * 1.4826
        err_low, err_high = mad, mad.copy()
    else:
        raise ValueError(f"Unknown err: {cfg.err}")

    pieces = {
        col: pd.concat(
            {"center": center[col], "err_low": err_low[col], "err_high": err_high[col]},
            axis=1,
        )
        for col in value_cols
    }
    out = (
        pd.concat(pieces, axis=1)
        if pieces
        else pd.DataFrame(
            index=center.index, columns=pd.MultiIndex.from_arrays([[], []])
        )
    )

    counts = g.size()
    if cfg.min_count > 1:
        keep = counts[counts >= cfg.min_count].index
        out = out.loc[keep]
        counts = counts.loc[keep]

    out = out.sort_index(axis=1)
    out.index.name = bin_name
    counts.index.name = bin_name
    return BinnedFrame(frame=out, counts=counts)


@dataclass(frozen=True)
class ColumnSummary:
    """One column over a set of rows: its centre and error band, and how many rows had a value.

    ``center - err_low`` / ``center + err_high`` are the band's edges (the
    quartiles for ``err="iqr"``); all three are NaN when ``count`` is 0.
    """

    column: str
    center: float
    err_low: float
    err_high: float
    count: int


def summarize_columns(
    frame: "pd.DataFrame",
    columns: Iterable[str],
    *,
    agg: AggT = "mean",
    err: ErrT = "std",
    percentiles: Tuple[float, float] = (0.25, 0.75),
) -> dict[str, ColumnSummary]:
    """Each of *columns* over all of *frame*'s rows, as :func:`bin_frame` reduces one bin.

    The rows are one bin, each column on its own (a row missing one column
    still counts for the others), its non-numeric cells NaN and left out.
    A column *frame* lacks is left out of the result.
    """
    import math

    import pandas as pd

    out: dict[str, ColumnSummary] = {}
    for column in columns:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        count = int(values.notna().sum())
        if count == 0:
            nan = math.nan
            out[column] = ColumnSummary(column, nan, nan, nan, 0)
            continue
        work = pd.DataFrame({"__all__": 0, "__value__": values})
        result = bin_frame(
            work,
            BinningConfig(
                bin_col="__all__",
                value_cols=["__value__"],
                agg=agg,
                err=err,
                percentiles=percentiles,
            ),
        )
        row = result.frame.iloc[0]
        out[column] = ColumnSummary(
            column,
            float(row[("__value__", "center")]),
            float(row[("__value__", "err_low")]),
            float(row[("__value__", "err_high")]),
            count,
        )
    return out


def summarize_words(
    frame: "pd.DataFrame", columns: Iterable[str]
) -> dict[str, "ScanCondition"]:
    """Each of *columns* that holds words, over all of *frame*'s rows.

    The words are :func:`geecs_data_utils.tiled_schema.word_cells`';
    each column's tally is a :class:`~geecs_data_utils.scan_conditions.ScanCondition`
    (the condition strip's own type, so ``label``, ``mixed`` and
    ``detail`` read the same): ``counts`` from the most common word to
    the least, ties in the order the words first appear, and ``unknown``
    the rows with no word. A column *frame* lacks, or one of numbers
    (:func:`summarize_columns`' job), is left out of the result. Decide a
    column's kind on the whole scan before passing a subset of its rows:
    a numeric column's stray text cell is noise, not a word.
    """
    from geecs_data_utils.scan_conditions import ScanCondition
    from geecs_data_utils.tiled_schema import word_cells

    out: dict[str, ScanCondition] = {}
    for column in columns:
        words = word_cells(frame, column)
        if words is None:
            continue
        counts = words.value_counts(sort=False)  # first-appearance order
        ordered = sorted(counts.items(), key=lambda item: -item[1])  # stable
        out[column] = ScanCondition(
            column, {str(w): int(n) for w, n in ordered}, len(frame) - len(words)
        )
    return out
