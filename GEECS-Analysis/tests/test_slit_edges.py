"""The ``slit_edges`` measure: chicane slit jaws from UC_ChicaneSlit images.

Three layers. Synthetic profiles pin :func:`find_gap` and
:func:`edge_crossings` (polarity, the outermost crossings, the split flag)
and the measure's notes. Eight real frames (26_1202, frame 10 of
each scan, cropped to the recipes' static ROI) are read through the two
recipes and their jaw shifts checked against the study's own analysis of
the same scans (median frames; stored in ``data/expected/test_slit_edges``).
One ``integration`` test reads whole flashlight scans from the data share
(through ``ScanPaths`` and config.ini) and checks the jaw-step sequence the study published.
"""

from __future__ import annotations

import glob

from pathlib import Path

import numpy as np
import pytest
from geecs_data_utils.frames import Axis, Frame
from geecs_schemas.analysis import AnalysisRecipe

from geecs_analysis.algorithms.slit_edges import (
    edge_crossings,
    find_gap,
    jaw_profile,
    slit_edges,
)
from geecs_analysis.engine.compiled import analyze_compiled
from geecs_analysis.recipe import compile_recipe
from geecs_analysis.run import analyze
from geecs_analysis.specs import Analysis

FRAMES = Path(__file__).parent / "data" / "chicane_slit"
MM_PER_PX = 0.03388
#: The laser axis column (an old note, unverified) the recipes measure from.
REFERENCE_PX = 222.0

#: The two recipe documents: one measure, two lights. The ROI is static and
#: covers the jaws' whole travel; the rotation turns the jaw faces toward
#: the columns (they lean about +20 px per 1000 rows under the flashlight;
#: ``rotate`` −0.69° takes 12 of that off in the step's convention, pinned
#: by test_the_recipes_rotation_leans_against_the_jaw_faces).
STEPS = [
    {"step": "roi", "bounds": [[80, 349], [280, 679]], "units": "axis"},
    {"step": "rotate", "angle": -0.69},
    {"step": "gaussian", "sigma": 1.0},
]
LASER = {
    "schema_version": 3,
    "device": "UC_ChicaneSlit",
    "output_name": "chicane_slit_laser",
    "input": {"kind": "camera"},
    "steps": STEPS,
    "summaries": [{"kind": "average"}],
    "measure": {
        "kind": "slit_edges",
        "polarity": "bright_gap",
        "levels": [0.5],
        "rows": [175, 225],  # the averaged band along the jaw
        "mm_per_px": MM_PER_PX,
        "reference_px": REFERENCE_PX,
        "background_offset_mm": 2.5,
        "background_width_mm": 2.7,
    },
}
ROOMLIGHT = {
    **LASER,
    "output_name": "chicane_slit_roomlight",
    "measure": {
        **LASER["measure"],
        "polarity": "dark_gap",
        "rows": [100, 329],
        "levels": [0.3, 0.5, 0.7],
    },
}
SCALARS = {
    "high_energy_edge_mm",
    "low_energy_edge_mm",
    "gap_mm",
    "centre_mm",
    "contrast",
}


def recipe(document: dict):
    """Compile one of the recipe documents."""
    return compile_recipe(AnalysisRecipe.model_validate(document))


#: The camera's full frame; the committed crops are placed back on it.
SENSOR = (500, 720)


def committed(name: str) -> np.ndarray:
    """A committed frame back at its place on a zero sensor-sized canvas.

    The recipes' ROI is exactly the committed crop, so the zeros around it
    never reach the measure.
    """
    with np.load(FRAMES / f"{name}.npz") as stored:
        image, (y0, x0) = stored["image"], stored["origin"]
    canvas = np.zeros(SENSOR, dtype=image.dtype)
    canvas[y0 : y0 + image.shape[0], x0 : x0 + image.shape[1]] = image
    return canvas


# -- synthetic profiles ------------------------------------------------------


def stripe(
    n: int = 400, left: float = 180.0, right: float = 210.0, height: float = 500.0
):
    """A blurred bright stripe on a sloped background."""
    from scipy.special import erf

    x = np.arange(n, dtype=float)
    edge = 0.5 * (erf((x - left) / 2.0) - erf((x - right) / 2.0))
    return 1000.0 - 0.5 * x + height * edge


def test_find_gap_locates_a_bright_stripe_anywhere():
    for left in (60.0, 180.0, 300.0):
        gap = find_gap(stripe(left=left, right=left + 30), "bright_gap")
        assert left <= gap.centre <= left + 30
        assert abs(gap.left - left) <= 2 and abs(gap.right - (left + 30)) <= 2


def test_find_gap_follows_polarity():
    dark = 2000.0 - (stripe() - (1000.0 - 0.5 * np.arange(400)))
    assert 180 <= find_gap(dark, "dark_gap").centre <= 210
    # Read as a bright gap, a lone dark band has no feature at all.
    with pytest.raises(ValueError, match="no bright_gap"):
        find_gap(dark, "bright_gap")
    with pytest.raises(ValueError, match="polarity"):
        find_gap(dark, "grey_gap")


def test_find_gap_ignores_a_single_spike():
    p = stripe()
    p[320] += 5000.0
    assert 180 <= find_gap(p, "bright_gap").centre <= 210


def test_edge_crossings_interpolate_the_outermost_crossings():
    q = np.zeros(50)
    q[20:31] = 1.0
    q[19], q[31] = (
        0.25,
        0.75,
    )  # half height: 19 + 0.25/0.75 on the left, 31 + 0.25/0.75 on the right
    (c,) = edge_crossings(q, [0.5])
    assert c.left == pytest.approx(19 + 1 / 3)
    assert c.right == pytest.approx(31 + 1 / 3)
    assert c.level == pytest.approx(0.5) and not c.split


def test_edge_crossings_flag_two_horns():
    q = np.zeros(60)
    q[15:25] = 1.0
    q[35:45] = 1.0
    q[25:35] = 0.3  # the middle falls below half height
    (c,) = edge_crossings(q, [0.5])
    assert c.left == pytest.approx(14.5) and c.right == pytest.approx(44.5)
    assert c.split
    (low,) = edge_crossings(q, [0.2])
    assert not low.split


def test_edge_crossings_need_both_sides():
    q = np.r_[np.ones(10), np.zeros(10)]
    (c,) = edge_crossings(q, [0.5])
    assert np.isnan(c.left) and np.isnan(c.right)


def test_slit_edges_detrends_around_the_gap_wherever_it_sits():
    for left in (100.0, 250.0):
        e = slit_edges(stripe(left=left, right=left + 30), "bright_gap", (0.5,), 20, 30)
        assert e.left == pytest.approx(left, abs=0.05)
        assert e.right == pytest.approx(left + 30, abs=0.05)
        assert e.background[0][1] < e.left < e.right < e.background[1][0]


def test_dark_gap_edges_sit_at_each_faces_own_level():
    x = np.arange(400, dtype=float)
    from scipy.special import erf

    # The left face is lit twice as bright as the right one.
    p = (
        3000.0
        + 0.5 * x
        - 600 * 0.5 * (1 + erf((x - 140) / 3))
        + 300 * 0.5 * (1 + erf((x - 180) / 3))
        + 300 * 0.5 * (1 + erf((x - 230) / 3))
    )
    p -= 0  # flat faces between 100-140 and 180-230; background beyond
    e = slit_edges(p, "dark_gap", (0.3, 0.5, 0.7), 15, 30)
    assert 140 <= e.left <= 150 and 175 <= e.right <= 185


def test_a_window_cut_below_half_its_width_is_an_error():
    # Offset 20, width 30: the left window is (left − 50, left − 20), cut at 0.
    # A stripe from 45 keeps 24 samples (at least half: fine); one from 30
    # keeps 9, under half of 30, and is refused.
    slit_edges(stripe(left=45, right=75), "bright_gap", (0.5,), 20, 30)
    with pytest.raises(ValueError, match="half|fall off"):
        slit_edges(stripe(left=30, right=60), "bright_gap", (0.5,), 20, 30)


def test_a_window_off_the_profile_is_an_error():
    with pytest.raises(ValueError, match="fall off"):
        slit_edges(stripe(left=10, right=40), "bright_gap", (0.5,), 20, 30)


def synthetic_image(left: float, right: float) -> Frame:
    """A straight stripe image on sensor-pixel axes, columns 0–399."""
    profile = stripe(left=left, right=right)
    return Frame.from_array(np.tile(profile, (60, 1)))


def measure(frame: Frame, **params) -> dict:
    spec = {
        "kind": "slit_edges",
        "rows": [10, 49],
        "mm_per_px": 0.1,
        "background_offset_mm": 2.0,
        "background_width_mm": 3.0,
        **params,
    }
    return analyze(frame, Analysis.model_validate({"steps": [], "measure": spec}))


def test_the_measure_reports_mm_from_the_reference():
    res = measure(synthetic_image(180, 210), reference_px=200.0)
    s = res.scalars
    assert set(s) == SCALARS
    assert s["high_energy_edge_mm"] == pytest.approx(-2.0, abs=0.01)
    assert s["low_energy_edge_mm"] == pytest.approx(1.0, abs=0.01)
    assert s["gap_mm"] == pytest.approx(3.0, abs=0.01)
    assert s["centre_mm"] == pytest.approx(-0.5, abs=0.01)
    assert s["contrast"] > 0
    ids = {o.id for o in res.overlays}
    assert ids == {
        "jaw_profile",
        "high_energy_edge",
        "low_energy_edge",
        "band_top",
        "band_bottom",
        "crossing_left_0.5",
        "crossing_right_0.5",
    }
    assert res.layout == "slit_edges.bright_gap"
    unset = measure(synthetic_image(180, 210)).scalars
    assert unset["centre_mm"] == pytest.approx(19.5, abs=0.01)


def test_two_horns_keep_their_positions_with_a_note():
    frame = synthetic_image(150, 250)
    data = frame.data.copy()
    data[:, 185:215] -= 400.0  # the middle of a wide stripe sags below half
    res = measure(Frame.from_array(data))
    assert any("two horns" in n for n in res.notes)
    assert res.scalars["gap_mm"] == pytest.approx(10.0, abs=0.05)


def test_no_edges_is_nan_with_a_note():
    res = measure(synthetic_image(10, 40))
    assert np.isnan(res.scalars["gap_mm"])
    assert any("No edges" in n for n in res.notes)


def test_rows_outside_the_frame_are_refused():
    with pytest.raises(ValueError, match="no frame row"):
        measure(synthetic_image(180, 210), rows=[500, 600])


def test_the_spec_checks_its_settings():
    from pydantic import ValidationError

    from geecs_analysis.measures.slit import SlitEdgesSpec

    with pytest.raises(ValidationError):
        SlitEdgesSpec(rows=(10, 5), mm_per_px=0.1)
    with pytest.raises(ValidationError):
        SlitEdgesSpec(rows=(5, 10), mm_per_px=0.1, levels=(0.5, 1.0))
    assert SlitEdgesSpec(rows=(5, 10), mm_per_px=0.1).emitted_scalars() == SCALARS


def test_repeated_levels_are_refused():
    from pydantic import ValidationError

    from geecs_analysis.measures.slit import SlitEdgesSpec

    with pytest.raises(ValidationError, match="repeat"):
        SlitEdgesSpec(rows=(5, 10), mm_per_px=0.1, levels=(0.5, 0.5))


def test_close_but_distinct_levels_get_distinct_crossing_ids():
    from geecs_analysis.render.slit_edges import _CROSSING

    res = measure(synthetic_image(180, 210), levels=[0.50000001, 0.50000002])
    ids = [o.id for o in res.overlays if o.id.startswith("crossing_")]
    assert len(ids) == len(set(ids)) == 4
    levels = {float(_CROSSING.fullmatch(i).group(2)) for i in ids}
    assert levels == {0.50000001, 0.50000002}  # the renderer reads them back exactly


def test_a_descending_column_axis_keeps_the_gap_positive():
    image = synthetic_image(180, 210).data
    xs = np.arange(399, -1, -1, dtype=float)  # column coordinates run 399 → 0
    frame = Frame.from_array(
        image, axes=(Axis(np.arange(60, dtype=float), unit="px"), Axis(xs, unit="px"))
    )
    s = measure(frame).scalars
    assert s["gap_mm"] == pytest.approx(3.0, abs=0.01)
    # High energy is the left edge in sample order: the larger coordinate here.
    assert s["high_energy_edge_mm"] > s["low_energy_edge_mm"]


# -- the committed frames, against the study --------------------------------

#: The pairs (narrow gap, wide gap) of one illumination, and how close each
#: edge's shift between them must come to the study's. The low-power laser's
#: high-energy edge is a slow ramp; the study read it at the gradient's
#: maximum (``straight.py``, a per-scan tilt), this measure at half height,
#: so that one shift is checked loosely. With the target firing the light
#: jitters (13 % shot to shot) and one frame's high-energy edge scatters by
#: ~0.02 mm against the study's 30-frame median, so a pair of frames gets
#: 0.05 mm there.
PAIRS = {
    "flashlight": (ROOMLIGHT, 0.02, 0.02),
    "amplified": (LASER, 0.02, 0.02),
    "amplified_target": (LASER, 0.05, 0.02),
    "low_power": (LASER, 0.12, 0.02),
}


def read(document: dict, name: str) -> dict:
    return analyze_compiled(committed(name), recipe(document)).scalars


@pytest.mark.parametrize("light", sorted(PAIRS))
def test_jaw_shifts_match_the_study(light, expected):
    document, tol_he, tol_le = PAIRS[light]
    narrow, wide = (read(document, f"{light}_{w}") for w in ("narrow", "wide"))
    study = {w: expected(f"study_{light}_{w}") for w in ("narrow", "wide")}
    for scalar, key, tol in (
        ("high_energy_edge_mm", "high_energy_edge_px", tol_he),
        ("low_energy_edge_mm", "low_energy_edge_px", tol_le),
    ):
        ours = wide[scalar] - narrow[scalar]
        theirs = float(study["wide"][key] - study["narrow"][key]) * MM_PER_PX
        assert ours == pytest.approx(theirs, abs=tol), f"{light} {scalar}"


@pytest.mark.parametrize(
    "name",
    [f"{light}_{w}" for light in sorted(PAIRS) for w in ("narrow", "wide")],
)
def test_edges_sit_near_the_studys(name, expected):
    light = name.rsplit("_", 1)[0]
    s = read(PAIRS[light][0], name)
    study = expected(f"study_{name}")
    # Absolute positions depend on how the level is defined (the flashlight's
    # face levels, the low-power ramp read at half height rather than at the
    # gradient's maximum); within 0.1 mm of the study's. Shifts are the
    # strict check (test_jaw_shifts_match_the_study).
    for scalar, key in (
        ("high_energy_edge_mm", "high_energy_edge_px"),
        ("low_energy_edge_mm", "low_energy_edge_px"),
    ):
        assert s[scalar] == pytest.approx(
            (float(study[key]) - REFERENCE_PX) * MM_PER_PX, abs=0.1
        )


def test_the_recipes_rotation_leans_against_the_jaw_faces():
    """The flashlight's jaw faces lean +0.02 px per row; the rotation takes 0.012 off.

    Read in bands of rows, each edge's column grows with the row in the
    recorded frame; ``rotate`` −0.69° in the step's convention removes
    0.012 px per row of that (a positive angle would add it).
    """

    def lean(steps: list) -> np.ndarray:
        frame = analyze(
            Frame.from_array(committed("flashlight_wide").astype(float)),
            Analysis.model_validate({"steps": steps, "measure": {"kind": "none"}}),
        ).frame
        y0 = int(frame.axes[0].values[0])
        centres, edges = [], []
        for start in range(100, 330, 46):
            band = (start - y0, start - y0 + 46)
            e = slit_edges(
                jaw_profile(frame.data, band), "dark_gap", (0.3, 0.5, 0.7), 75, 80
            )
            edges.append((e.left, e.right))
            centres.append(start + 23)
        return np.polyfit(centres, np.array(edges), 1)[0]

    recorded, rotated = lean(STEPS[:1]), lean(STEPS[:2])
    np.testing.assert_allclose(recorded, 0.02, atol=0.006)
    np.testing.assert_allclose(recorded - rotated, 0.012, atol=0.003)


def test_both_recipes_compile_and_emit_the_six_scalars():
    for document in (LASER, ROOMLIGHT):
        compiled = recipe(document)
        assert compiled is not None
    assert set(read(LASER, "amplified_narrow")) == SCALARS


# -- the per-shot figure ------------------------------------------------------


def _texts(fig) -> str:
    return "\n".join(t.get_text() for ax in fig.axes for t in ax.texts)


def _line_colours(ax) -> set:
    from matplotlib.colors import to_hex

    return {to_hex(line.get_color()) for line in ax.get_lines()}


@pytest.mark.parametrize(
    ("document", "name", "laser"),
    [(LASER, "amplified_wide", True), (ROOMLIGHT, "flashlight_wide", False)],
)
def test_the_shot_figure_draws_the_image_the_profile_and_the_numbers(
    document, name, laser
):
    from geecs_analysis.render import single
    from geecs_analysis.render.specs import FigureSpec

    result = analyze_compiled(committed(name), recipe(document))
    fig = single(result, FigureSpec())
    image_ax, profile_ax = fig.axes[:2]
    # Stored orientation: row 0 at the top (the y axis runs downward).
    bottom, top = image_ax.get_ylim()
    assert top < bottom
    assert {"#ff00ff", "#ffa500"} <= _line_colours(image_ax)  # magenta HE, orange LE
    assert {"#ff00ff", "#ffa500"} <= _line_colours(profile_ax)
    text = _texts(fig)
    assert "high-energy edge" in text and "gap" in text and "valid" not in text
    assert f"{result.scalars['gap_mm']:.3f} mm" in text
    assert ("±0.15 mm under laser" in text) is laser
    assert image_ax.images[0].get_cmap().name == "viridis"  # the default map
    styled = single(result, FigureSpec(imshow={"cmap": "magma"}))
    assert styled.axes[0].images[0].get_cmap().name == "magma"  # the recipe's map
    levels = {
        round(line.get_ydata()[0], 3)
        for line in profile_ax.get_lines()
        if line.get_linestyle() == ":"
    }
    assert levels == set(document["measure"]["levels"])


def test_the_figure_follows_the_measurement_through_averages_and_pickling():
    import pickle

    from geecs_analysis.engine.average import average_results
    from geecs_analysis.render import single
    from geecs_analysis.render.specs import FigureSpec

    compiled = recipe(LASER)
    shots = [
        analyze_compiled(committed(n), compiled)
        for n in ("amplified_wide", "amplified_target_wide")
    ]
    assert pickle.loads(pickle.dumps(shots[0])).layout == "slit_edges.bright_gap"
    binned = average_results(shots, compiled, mode="bin")
    assert binned.layout == "slit_edges.bright_gap"
    assert "jaw_profile" in {o.id for o in binned.overlays}
    single(binned, FigureSpec())
    noscan = average_results(shots, compiled, mode="noscan")
    assert noscan.layout == "slit_edges.bright_gap" and not noscan.overlays
    text = _texts(single(noscan, FigureSpec()))
    assert "high-energy edge" in text and "±0.15 mm under laser" in text


def test_the_figure_refuses_what_it_would_draw_wrong():
    from geecs_data_utils.frames import Axis

    from geecs_analysis.render import RenderError, single
    from geecs_analysis.render.specs import FigureSpec

    shot = analyze_compiled(committed("amplified_wide"), recipe(LASER))
    for imshow in ({"extent": (0, 1, 0, 1)}, {"origin": "lower"}):
        with pytest.raises(RenderError):
            single(shot, FigureSpec(imshow=imshow))
    single(shot, FigureSpec(imshow={"origin": "upper", "cmap": "magma"}))
    ys, xs = (a.values for a in shot.frame.axes)
    uneven = Frame.from_array(
        shot.frame.data,
        axes=(Axis(ys, unit="px"), Axis(xs + 1e-3 * (xs - xs[0]) ** 2, unit="px")),
    )
    bent = type(shot)(shot.scalars, uneven, shot.overlays, layout=shot.layout)
    with pytest.raises(RenderError, match="evenly spaced"):
        single(bent, FigureSpec())


def test_a_measurement_without_a_layout_draws_as_before():
    from geecs_analysis.render import single
    from geecs_analysis.render.specs import FigureSpec

    shot = analyze_compiled(committed("amplified_wide"), recipe(LASER))
    plain = type(shot)(shot.scalars, shot.frame, shot.overlays)
    assert plain.layout is None
    titles = {ax.get_title() for ax in single(plain, FigureSpec()).axes}
    assert not any("jaw profile" in t for t in titles)
    assert any(
        "jaw profile" in ax.get_title() for ax in single(shot, FigureSpec()).axes
    )


# -- whole scans on the share ------------------------------------------------

#: The experiment the 26_1202 scans belong to (resolved by ScanPaths through config.ini).
EXPERIMENT = "Undulator"

#: The study's flashlight steps (``side_studies/slit_jaws/result.yaml``):
#: scan pairs, the jaw that moved between them, mm, and the tolerance. The
#: study read each face's level in fixed columns; this measure reads it
#: beside the gap wherever the gap sits, and its high-energy steps come out
#: 0.02–0.04 mm smaller (the lasers' independent steps lie on either side).
FLASHLIGHT_STEPS = [
    (6, 7, "low_energy_edge_mm", 0.29, 0.02),
    (7, 8, "low_energy_edge_mm", 0.27, 0.02),
    (8, 9, "low_energy_edge_mm", -0.36, 0.02),
    (9, 10, "low_energy_edge_mm", -0.35, 0.02),
    (10, 11, "high_energy_edge_mm", -0.44, 0.04),
    (11, 12, "high_energy_edge_mm", -0.47, 0.04),
    (12, 13, "high_energy_edge_mm", 0.56, 0.04),
    (13, 14, "high_energy_edge_mm", 0.52, 0.04),
]


@pytest.mark.integration
@pytest.mark.data
def test_flashlight_scans_reproduce_the_studys_jaw_steps():
    from PIL import Image

    from geecs_data_utils import ScanPaths

    def scan_folder(n: int) -> Path:
        tag = ScanPaths.get_scan_tag(2026, 12, 2, n, experiment=EXPERIMENT)
        return Path(ScanPaths(tag=tag).get_folder())

    try:
        scan_folder(6)
    except (
        OSError,
        ValueError,
        AttributeError,
    ) as exc:  # no config, no share, no folder
        pytest.skip(f"26_1202 scans not reachable through ScanPaths: {exc}")
    compiled = recipe(ROOMLIGHT)

    def scan(n: int) -> dict[str, float]:
        folder = scan_folder(n) / "UC_ChicaneSlit"
        reads = [
            analyze_compiled(np.array(Image.open(f)), compiled).scalars
            for f in sorted(glob.glob(str(folder / "*.png")))
        ]
        assert reads, f"no frames in {folder}"
        return {k: float(np.median([r[k] for r in reads])) for k in SCALARS}

    edges = {n: scan(n) for n in range(6, 15)}
    for a, b, edge, step, tol in FLASHLIGHT_STEPS:
        assert edges[b][edge] - edges[a][edge] == pytest.approx(step, abs=tol), (
            f"Scan{a:03d}→{b:03d} {edge}"
        )
