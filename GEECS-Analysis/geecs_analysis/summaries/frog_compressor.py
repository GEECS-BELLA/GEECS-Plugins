"""A compressor scan's FROG traces fitted together with one grating-pair model.

The kind consumes the ordered bin panels of a ``frog_ptycho`` recipe: each
bin's averaged measured trace on the FROG grid, at its stage position. It
fits them all at once
(:func:`geecs_analysis.algorithms.grating_compressor.fit_scan`): the
measured fundamental spectrum (a table input) carrying a shared input phase
plus the compressor's own phase at each position, ``dL/dstage`` held at
``cos(alpha - beta_offset)``. Free are ``stage0`` and the input phase.

The fit runs only when the scan steps the compressor: the scan parameter
must name ``stage_variable`` and the panels must cover ``min_positions``
distinct positions. Anything else — a noscan, one shot, a scan of another
variable — raises :class:`~geecs_analysis.render.RenderError`, which a scan
host records as a skipped figure and a note, so a recipe can carry this
kind whatever it is run on.

The numbers are scan-level results beside the figure: ``stage0_mm``, the
input phase ``phi_<k>_fs<k>``, the rms and worst per-position FROG error,
``dl_per_mm`` and the number of positions; the notes give the error and the
compressor's GDD relative to ``stage0`` at each position, whose sign is the
time direction a single trace cannot give. ``gdd_fs2_per_mm`` and
``tod_fs3_per_mm`` are the compressor's rates per mm of reading: with
``stage0_mm`` and ``phi_3`` / ``phi_4`` they are a ``frog_ptycho`` recipe's
time-direction reference (``stage0_mm``, ``reference_tod_fs3``,
``reference_fod_fs4``, the rates, and the stage column), which puts every
later shot — scanned or at fixed compression — on the branch this scan chose.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

from geecs_schemas.analysis.recipe import FrogCompressorSummary

from geecs_analysis.registry import SummaryOutput, summary
from geecs_analysis.render import RenderError

if TYPE_CHECKING:
    from geecs_data_utils.tables import Table
    from geecs_analysis.measurement import Measurement
    from geecs_analysis.render.specs import FigureSpec


def _normalised(name: str) -> str:
    """A scan-variable name as compared: no alias, ``:`` as a space, spaces collapsed, case folded.

    The alias is cut here rather than with data-utils' ``plain_column``: the
    core imports only data-utils' value models.
    """
    return " ".join(name.split(" Alias:")[0].replace(":", " ").split()).casefold()


def steps_the_stage(label: str, stage_variable: str) -> bool:
    """Whether the scan parameter ``label`` is the compressor stage variable.

    ScanInfo writes ``Device:Variable``, the s-file ``Device Variable Alias:...``;
    both name the same variable once normalised. The match is exact, so
    ``... Axis 1`` is not ``... Axis 10``.
    """
    return bool(label) and _normalised(stage_variable) == _normalised(label)


def _panels(
    results: Sequence[Measurement],
    positions: Sequence[float | None],
    options: FrogCompressorSummary,
) -> tuple[list[float], list[object], tuple[int, float, float]]:
    """The finite positions (mm), their traces and the one grid they share."""
    import numpy as np

    from geecs_analysis.steps.frog_grid import frog_grid_of

    stage, traces, grids = [], [], set()
    for result, position in zip(results, positions, strict=True):
        if position is None or not np.isfinite(position):
            continue
        try:
            dt, carrier = frog_grid_of(result.frame)
        except ValueError as exc:
            raise RenderError(f"frog_compressor needs FROG-grid traces: {exc}") from exc
        data = np.clip(np.asarray(result.frame.data, dtype=float), 0.0, None)
        if not np.isfinite(data).all() or data.max() <= 0:
            continue
        grids.add((data.shape[0], dt, carrier))
        stage.append(float(position) * options.stage_scale)
        traces.append(data / data.max())
    if len(grids) > 1:
        raise RenderError("frog_compressor: the bins' traces are on different grids")
    if len(set(stage)) < options.min_positions:
        raise RenderError(
            f"frog_compressor: {len(set(stage))} stage position(s) with a trace, "
            f"fewer than {options.min_positions}; no fit"
        )
    return stage, traces, grids.pop()


@summary(
    FrogCompressorSummary,
    consumes="panels",
    filename="summary_frog_compressor",
    tables=("spectrum",),
)
def frog_compressor(
    results: Sequence[Measurement],
    positions: Sequence[float | None],
    label: str,
    options: FrogCompressorSummary,
    figure: FigureSpec,
    *,
    spectrum: Optional[Table] = None,
) -> SummaryOutput:
    """Fit the compressor model to every bin's trace; draw the per-position error and GDD."""
    import numpy as np

    from geecs_analysis.algorithms import grating_compressor as gc
    from geecs_analysis.algorithms import frog_ptycho
    from geecs_analysis.steps.frog_grid import spectrum_from_table

    if len(results) != len(positions):
        raise RenderError("frog_compressor requires one position per measurement")
    if all(p is None for p in positions):
        raise RenderError("frog_compressor: not a scan (no stage positions); no fit")
    if not steps_the_stage(label, options.stage_variable):
        raise RenderError(
            f"frog_compressor: the scan steps {label!r}, not the compressor stage "
            f"{options.stage_variable!r}; no fit"
        )
    if spectrum is None:
        raise RenderError("frog_compressor needs its spectrum table bound by the host")
    stage, traces, (n, dt, carrier) = _panels(results, positions, options)
    pair = gc.GratingPair(
        groove_density_per_mm=options.groove_density_per_mm,
        alpha_deg=options.alpha_deg,
        separation_m=options.separation_m,
        design_wavelength_nm=options.design_wavelength_nm,
        passes=options.passes,
    )
    model = gc.scan_model(
        pair,
        n=n,
        dt_fs=dt,
        spectrum=spectrum_from_table(spectrum, n, dt, carrier),
        carrier_nm=2.0 * np.pi * frog_ptycho.C_LIGHT * 1e-6 / carrier,
        dl_per_mm=gc.stage_travel(options.alpha_deg, options.beta_offset_deg),
        shortens=options.stage_shortens_separation,
    )
    try:
        fit = gc.fit_scan(model, stage, np.array(traces), max_order=options.max_order)
    except ValueError as exc:
        raise RenderError(f"frog_compressor: {exc}") from exc

    scalars = {
        "stage0_mm": fit.stage0,
        "rms_frog_error": fit.cost,
        "worst_frog_error": float(np.max(fit.per_frame)),
        "dl_per_mm": fit.dl_per_mm,
        "positions": float(len(set(stage))),
    }
    # What a frog_ptycho recipe's time-direction reference needs: stage0,
    # the input phase below, and the compressor's rates per mm of reading.
    scalars["gdd_fs2_per_mm"], scalars["tod_fs3_per_mm"] = model.stage_rates()
    for order, value in enumerate(fit.coeffs, start=3):
        scalars[f"phi_{order}_fs{order}"] = float(value)
    notes = [
        f"at {x:.4f} mm: FROG error {g:.4f}, compressor GDD {d:+.0f} fs^2 from stage0"
        for x, g, d in zip(stage, fit.per_frame, fit.gdd_fs2, strict=True)
    ]
    best = int(np.argmin(np.abs(np.asarray(stage) - fit.stage0)))
    fig = _draw(stage, fit, traces[best], model, figure, label)
    return SummaryOutput(figure=fig, scalars=scalars, notes=tuple(notes))


def _draw(stage, fit, trace, model, style, label):
    """Error and GDD against stage; the trace nearest stage0 beside the model's."""
    from copy import deepcopy

    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from geecs_analysis.algorithms import frog_ptycho

    fig = Figure(
        **{
            "figsize": (9.0, 6.6),
            "dpi": 110,
            "constrained_layout": True,
            **deepcopy(style.fig),
        }
    )
    (error_ax, gdd_ax), (measured_ax, model_ax) = fig.subplots(2, 2)
    x = np.asarray(stage)
    order = np.argsort(x)
    error_ax.plot(x[order], fit.per_frame[order], "o-", color="black", ms=4)
    error_ax.set_ylabel("FROG error")
    error_ax.set_title(
        f"rms {fit.cost:.4f}; stage0 {fit.stage0:.4f} mm", fontsize="small"
    )
    gdd_ax.plot(x[order], fit.gdd_fs2[order], "o-", color="tab:blue", ms=4)
    gdd_ax.axhline(0.0, color="0.5", linewidth=0.8)
    gdd_ax.set_ylabel("compressor GDD from stage0 (fs²)")
    for ax in (error_ax, gdd_ax):
        ax.axvline(fit.stage0, color="tab:red", linestyle="--", linewidth=1)
        ax.set_xlabel(f"{label} (mm)")
    near = float(x[int(np.argmin(np.abs(x - fit.stage0)))])
    modelled = frog_ptycho.shg_trace(model.field(near, fit.stage0, fit.coeffs))
    for ax, data, title in (
        (measured_ax, trace, f"measured at {near:.4f} mm"),
        (model_ax, modelled / max(float(modelled.max()), 1e-300), "model"),
    ):
        ax.imshow(data, aspect="auto", origin="upper", cmap="viridis", vmin=0.0)
        ax.set_title(title, fontsize="small")
        ax.set_xticks([])
        ax.set_yticks([])
    FigureCanvasAgg(fig).draw()
    return fig
