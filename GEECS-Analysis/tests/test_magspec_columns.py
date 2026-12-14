"""The ``magspec_columns`` measure: energy per column from a camera row and a trajectory table."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from geecs_data_utils.frames import ShotMeta
from geecs_data_utils.io import read_table
from geecs_schemas.analysis import AnalysisRecipe
from geecs_schemas.analysis.recipe import CameraInput
from pydantic import ValidationError

from geecs_analysis.algorithms import magspec_columns as calibration
from geecs_analysis.engine.compiled import analyze_compiled
from geecs_analysis.measures.magspec_columns import MagspecColumnsSpec
from geecs_analysis.pipeline import shot_scalar_columns
from geecs_analysis.recipe import compile_recipe

#: Test column names (the facility's are the recipe's, in the configs repo).
FIELD = "Hall Field"
CURRENT = "Supply Current"
H, W = 60, 200
M = calibration.ELECTRON_MASS_MEV

CAMERA_COLUMNS = [
    "camera", "screen", "frame", "k_mm_per_px", "sign", "c_ref", "r_ref",
    "s_ref_mm", "theta_deg", "reverse_x", "reverse_y", "offset_x", "offset_y",
    "width", "height", "binning", "fiducial_scan", "fitted_by", "date", "note",
]  # fmt: skip
CAMERAS = {
    # side screen, s falling with the column, as Cam1's stored fit
    "SideCam": ["side", "raw_ad", 0.25, -1, 100, 30, 70.0, 0.0],
    # side screen, rotated
    "TiltCam": ["side", "raw_ad", 0.25, 1, 100, 30, 0.0, 2.0],
    # front screen
    "FrontCam": ["front", "raw_ad", 0.5, 1, 0, 30, 10.0, 0.0],
    # fitted on a LabVIEW image
    "OldCam": ["side", "labview_stored", 0.25, -1, 100, 30, 70.0, 0.0],
}


def side_p_eff(s_mm):
    """The synthetic side screen: p/B linear in s, 100 MeV/c/T at s = 0."""
    return 100.0 + 0.5 * np.asarray(s_mm, dtype=float)


def front_p_eff(s_mm):
    """The synthetic front screen: p/B falls as s rises (a hyperbola), as the real one."""
    return 30000.0 / (np.asarray(s_mm, dtype=float) + 50.0)


def write_tables(directory: Path) -> dict[str, Path]:
    """A camera table and a trajectory table in the tracking file's vocabulary."""
    rows = ["\t".join(CAMERA_COLUMNS)]
    for name, (screen, frame, k, sign, c_ref, r_ref, s_ref, theta) in CAMERAS.items():
        rows.append(
            "\t".join(
                str(v)
                for v in [
                    name,
                    screen,
                    frame,
                    k,
                    sign,
                    c_ref,
                    r_ref,
                    s_ref,
                    theta,
                    0,
                    0,
                    0,
                    0,
                    W,
                    H,
                    1,
                    "Scan001",
                    "test",
                    "2026-12-07",
                    "",
                ]
            )  # fmt: skip
        )
    camera = directory / "cameras.tsv"
    camera.write_text("\n".join(rows) + "\n")
    lines = ["side logic\tmomentum [MeV/c]\tside screen [m]\tfront screen [m]"]
    # Front rows first (as the tracking file): s falling with p, then the
    # far tail and the sentinel rows the measure drops; the side cells blank.
    lines.extend(
        f"0\t{front_p_eff(s):.10e}\t\t{s / 1000:.10e}"
        for s in np.arange(150.0, 0.0, -5.0)
    )
    lines.append(f"0\t{1e9:.10e}\t\t{1e-6:.10e}")
    lines.append(f"0\t{1e10:.10e}\t\t{1e-7:.10e}")
    lines.extend(
        f"1\t{side_p_eff(s):.10e}\t{s / 1000:.10e}\t"
        for s in np.arange(-150.0, 150.5, 2.0)
    )
    trajectory = directory / "trajectory.tsv"
    trajectory.write_text("\n".join(lines) + "\n")
    return {"camera_table": camera, "trajectory_table": trajectory}


def recipe(
    paths: dict[str, Path], camera: str, steps=None, **measure_
) -> AnalysisRecipe:
    return AnalysisRecipe.model_validate(
        {
            "device": "TestMagCam",
            "input": {"kind": "camera"},
            "inputs": {key: {"table": str(path)} for key, path in paths.items()},
            "steps": steps or [],
            "measure": {
                "kind": "magspec_columns",
                "camera": camera,
                "camera_table": "camera_table",
                "trajectory_table": "trajectory_table",
                "field_column": FIELD,
                "field_scale": 1e-3,
                **measure_,
            },
        }
    )


def result_spec(paths, **measure_):
    return compile_recipe(
        recipe(paths, "SideCam", **measure_), allow_file_backgrounds=True
    ).analysis.measure


def run(paths, camera, raw=None, shot=None, steps=None, **measure_):
    compiled = compile_recipe(
        recipe(paths, camera, steps, **measure_), allow_file_backgrounds=True
    )
    tables = {request.key: read_table(request.path) for request in compiled.tables}
    raw = beam() if raw is None else raw
    shot = ShotMeta("TestMagCam", 1, scalars={FIELD: 800.0}) if shot is None else shot
    return analyze_compiled(raw, compiled, shot=shot, inputs=tables)


def beam() -> np.ndarray:
    """A dispersed line across the frame: brightest at column 80, rows 20-40."""
    y, x = np.mgrid[0:H, 0:W]
    img = (
        2000 * np.exp(-0.5 * ((x - 80) / 12) ** 2) * np.exp(-0.5 * ((y - 30) / 6) ** 2)
    )
    return (img + 10).astype(np.uint16)


def expected_energy(s_mm, p_eff_of_s, field_t, scale=1.0):
    p = scale * field_t * p_eff_of_s(s_mm)
    return np.sqrt(p * p + M * M) - M


@pytest.fixture
def paths(tmp_path):
    return write_tables(tmp_path)


def test_energy_per_column_is_the_three_layers(paths):
    result = run(paths, "SideCam")
    columns = np.arange(W, dtype=float)
    s = 70.0 - 0.25 * (columns - 100)  # layer 1, sign -1
    energy = result.extras["energy"].data
    np.testing.assert_allclose(result.extras["p_eff"].data, side_p_eff(s), rtol=1e-9)
    np.testing.assert_allclose(energy, expected_energy(s, side_p_eff, 0.8), rtol=1e-9)
    assert result.scalars["field_T"] == pytest.approx(0.8)
    # The energy falls with the column (sign -1); nothing is resampled.
    assert np.all(np.diff(energy) < 0)
    assert result.frame.data.shape == (H, W)
    np.testing.assert_array_equal(result.frame.data, beam())
    assert result.extras["energy"].axes[0] is result.frame.axes[1]
    assert set(result.scalars) == MagspecColumnsSpec.scalar_docs.keys() - {
        "field_from_current_T"
    }
    assert set(result.scalars) == result_spec(paths).emitted_scalars()
    assert not result.notes


def test_the_scalars_are_this_cameras_spectrum(paths):
    result = run(paths, "SideCam")
    energy = result.extras["energy"].data
    counts = np.sum(beam().astype(float), axis=0)
    density = result.extras["density"].data
    assert result.scalars["E_peak_cam_MeV"] == pytest.approx(energy[np.argmax(density)])
    assert result.scalars["E_mean_cam_MeV"] == pytest.approx(
        np.sum(counts * energy) / np.sum(counts)
    )
    assert result.scalars["counts_cam"] == pytest.approx(counts.sum())
    assert result.scalars["E_min_cam_MeV"] == pytest.approx(energy.min())
    assert result.scalars["E_max_cam_MeV"] == pytest.approx(energy.max())
    np.testing.assert_allclose(result.extras["counts"].data, counts)


def test_the_density_is_counts_over_the_energy_step(paths):
    result = run(paths, "SideCam")
    energy = result.extras["energy"].data
    counts = result.extras["counts"].data
    density = result.extras["density"].data
    # Away from the ends: counts / |E(c+1) - E(c-1)| / 2.
    inner = counts[1:-1] / (np.abs(energy[2:] - energy[:-2]) / 2)
    np.testing.assert_allclose(density[1:-1], inner, rtol=1e-12)
    assert result.extras["density"].unit == "counts/MeV"


def test_the_field_is_the_shots_reading_and_never_another_shots(paths):
    doc = recipe(paths, "SideCam", field_t=0.5)
    compiled = compile_recipe(doc, allow_file_backgrounds=True)
    assert shot_scalar_columns(compiled.analysis.measure) == (FIELD,)
    tables = {request.key: read_table(request.path) for request in compiled.tables}
    read = analyze_compiled(
        beam(),
        compiled,
        shot=ShotMeta("TestMagCam", 1, scalars={FIELD: 900.0}),
        inputs=tables,
    )
    fallback = analyze_compiled(
        beam(), compiled, shot=ShotMeta("TestMagCam", 2), inputs=tables
    )
    assert read.scalars["field_T"] == pytest.approx(0.9)
    assert read.scalars["field_recorded"] == 1.0
    assert not any("field_t" in n for n in read.notes)
    assert fallback.scalars["field_T"] == 0.5
    assert fallback.scalars["field_recorded"] == 0.0
    assert any(
        "the field is field_t (0.5 T), not a reading" in n for n in fallback.notes
    )
    assert fallback.extras["energy"].data[0] < read.extras["energy"].data[0]


def test_a_shot_with_no_field_has_no_result(paths):
    with pytest.raises(ValueError, match="no field for this shot"):
        run(paths, "SideCam", shot=ShotMeta("TestMagCam", 1))


def test_the_energy_scale_is_its_own_factor(paths):
    plain = run(paths, "SideCam")
    scaled = run(paths, "SideCam", energy_scale=1.1)
    assert scaled.scalars["energy_scale"] == 1.1
    columns = np.arange(W, dtype=float)
    s = 70.0 - 0.25 * (columns - 100)
    np.testing.assert_allclose(
        scaled.extras["energy"].data,
        expected_energy(s, side_p_eff, 0.8, 1.1),
        rtol=1e-9,
    )
    # p/B does not move with the field or the scale: it is the static part.
    np.testing.assert_array_equal(
        scaled.extras["p_eff"].data, plain.extras["p_eff"].data
    )


def test_the_current_cross_check(paths):
    shot = ShotMeta("TestMagCam", 1, scalars={FIELD: 800.0, CURRENT: 100.0})
    result = run(paths, "SideCam", shot=shot, current_column=CURRENT)
    assert result.scalars["field_from_current_T"] == pytest.approx(0.80529)
    assert result.scalars["field_T"] == pytest.approx(0.8)
    assert "field_from_current_T" not in run(paths, "SideCam").scalars
    missing = run(paths, "SideCam", current_column=CURRENT)
    assert math.isnan(missing.scalars["field_from_current_T"])


def test_the_front_screen_falls_with_position_and_drops_the_sentinels(paths):
    result = run(paths, "FrontCam")
    columns = np.arange(W, dtype=float)
    s = 10.0 + 0.5 * columns
    p_eff = result.extras["p_eff"].data
    # Linear between the table's 5 mm rows: close to the hyperbola, exact on a row.
    on = s <= 145.0
    np.testing.assert_allclose(p_eff[on], front_p_eff(s[on]), rtol=2e-3)
    np.testing.assert_allclose(p_eff[s == 15.0], front_p_eff(15.0), rtol=1e-9)
    # Beyond the table's last row: no energy, not an extrapolation.
    assert np.isnan(p_eff[s > 150.0]).all()
    assert np.all(np.diff(p_eff[on]) < 0)
    table = calibration.screen_table(read_table(paths["trajectory_table"]), "front")
    assert table.p_eff.max() <= calibration.FRONT_MAX_MOMENTUM
    assert np.all(np.diff(table.s_mm) > 0)


def test_columns_off_the_table_are_nan_and_left_out(paths):
    # SideCam's s reaches 70 + 25 = 95 mm at column 0 and -29.75 at 199: all on
    # the table. Move s_ref so the low columns fall off its +150 mm end.
    raw = beam()
    result = run(paths, "SideCam", raw=raw)
    assert np.isfinite(result.extras["energy"].data).all()
    tables = write_tables(paths["camera_table"].parent)
    text = (
        tables["camera_table"]
        .read_text()
        .replace(
            "SideCam\tside\traw_ad\t0.25\t-1\t100\t30\t70.0",
            "SideCam\tside\traw_ad\t0.25\t-1\t100\t30\t140.0",
        )
    )
    tables["camera_table"].write_text(text)
    off = run(tables, "SideCam", raw=raw)
    energy = off.extras["energy"].data
    assert np.isnan(energy[:60]).all() and np.isfinite(energy[61:]).all()
    assert off.scalars["E_max_cam_MeV"] == pytest.approx(np.nanmax(energy))


def test_an_roi_keeps_the_sensor_columns(paths):
    full = run(paths, "SideCam")
    cut = run(
        paths,
        "SideCam",
        steps=[{"step": "roi", "bounds": [[20, 41], [50, 150]]}],
        whole_width=False,
    )
    np.testing.assert_allclose(
        cut.extras["energy"].data, full.extras["energy"].data[50:150], rtol=0
    )
    np.testing.assert_array_equal(
        cut.extras["energy"].axes[0].values, np.arange(50, 150)
    )


def test_a_row_fitted_in_another_frame_is_refused(paths):
    with pytest.raises(ValueError, match="fitted in the labview_stored frame"):
        run(paths, "OldCam")
    old = run(paths, "OldCam", frame="labview_stored")
    np.testing.assert_array_equal(
        old.extras["energy"].data, run(paths, "SideCam").extras["energy"].data
    )


def test_r_ref_outside_the_roi_is_refused(paths):
    with pytest.raises(ValueError, match="r_ref 30 is outside the frame's rows"):
        run(paths, "SideCam", steps=[{"step": "roi", "bounds": [[35, 50], [0, 200]]}])


def test_a_frame_larger_than_the_cameras_image_is_refused(paths):
    with pytest.raises(ValueError, match="outside its 200-pixel width"):
        run(paths, "SideCam", raw=np.zeros((H, W + 10), dtype=np.uint16))


def test_a_rotation_wider_than_a_column_is_noted(paths):
    tilted = run(paths, "TiltCam")
    assert any("rotation moves the screen coordinate" in note for note in tilted.notes)
    level = run(paths, "SideCam")
    assert not any("rotation" in note for note in level.notes)
    # The energy is evaluated at r_ref: theta enters as cos(theta) only.
    columns = np.arange(W, dtype=float)
    s = 0.25 * (columns - 100) * math.cos(math.radians(2.0))
    np.testing.assert_allclose(
        tilted.extras["energy"].data, expected_energy(s, side_p_eff, 0.8), rtol=1e-9
    )


def test_an_unknown_camera_is_refused(paths):
    with pytest.raises(ValueError, match="'NoCam' is not in the camera table"):
        run(paths, "NoCam")


@pytest.mark.parametrize(
    "change, needle",
    [
        ({"camera_table": None}, "needs camera_table and trajectory_table"),
        ({"energy_scale": 0}, "greater than 0"),
        ({"field_scale": 0}, "field_scale must not be zero"),
    ],
)
def test_spec_refusals(paths, change, needle):
    base = {
        "kind": "magspec_columns",
        "camera": "SideCam",
        "camera_table": "camera_table",
        "trajectory_table": "trajectory_table",
    }
    with pytest.raises(ValidationError, match=needle):
        MagspecColumnsSpec.model_validate({**base, **change})


def test_a_camera_row_is_checked(paths, tmp_path):
    table = read_table(paths["camera_table"])
    assert calibration.camera_row(table, "FrontCam").screen == "front"
    bad = tmp_path / "bad.tsv"
    bad.write_text(
        paths["camera_table"]
        .read_text()
        .replace("FrontCam\tfront\traw_ad\t0.5\t1", "FrontCam\tback\traw_ad\t0.5\t1")
    )
    with pytest.raises(ValueError, match="screen 'back' is not side or front"):
        calibration.camera_row(read_table(bad), "FrontCam")


def test_the_peak_is_the_spectrum_per_mev_not_the_brightest_column(paths):
    # Uniform counts on every column: the brightest column is arbitrary, but
    # per MeV the spectrum peaks where a column spans the fewest MeV.
    flat = np.full((H, W), 100, dtype=np.uint16)
    result = run(paths, "FrontCam", raw=flat)
    energy = result.extras["energy"].data
    step = np.abs(np.gradient(energy))
    on = np.isfinite(step)
    assert result.scalars["E_peak_cam_MeV"] == pytest.approx(
        energy[on][np.argmin(step[on])]
    )


def test_negative_counts_are_noted(paths):
    raw = beam().astype(np.int32) - 300
    result = run(paths, "SideCam", raw=raw.astype(np.float64), steps=None)
    assert any("of the summed counts are negative" in n for n in result.notes)
    assert not any("negative" in n for n in run(paths, "SideCam").notes)


def test_a_fixed_field_without_a_column_is_quiet(paths):
    result = run(paths, "SideCam", field_column=None, field_t=0.7)
    assert result.scalars["field_T"] == 0.7 and result.scalars["field_recorded"] == 0.0
    assert not result.notes


def test_a_reversed_probe_is_a_negative_scale(paths):
    shot = ShotMeta("TestMagCam", 1, scalars={FIELD: -800.0})
    flipped = run(paths, "SideCam", shot=shot, field_scale=-1e-3)
    assert flipped.scalars["field_T"] == pytest.approx(0.8)
    with pytest.raises(ValueError, match="not positive"):
        run(paths, "SideCam", shot=shot)


def test_a_blank_side_logic_is_refused_by_row(paths):
    path = paths["trajectory_table"]
    lines = path.read_text().splitlines()
    lines[40] = "\t" + lines[40].split("\t", 1)[1]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="'side logic' is blank on data row 40"):
        run(paths, "SideCam")


def test_the_side_rows_may_come_first(paths, tmp_path):
    # The HTU tracking file lists the side rows before the front rows.
    path = paths["trajectory_table"]
    header, *rows = path.read_text().splitlines()
    side = [r for r in rows if r.startswith("1")]
    front = [r for r in rows if r.startswith("0")]
    flipped = tmp_path / "side_first.tsv"
    flipped.write_text("\n".join([header, *side, *front]) + "\n")
    before = run(paths, "FrontCam").extras["energy"].data
    after = (
        run({**paths, "trajectory_table": flipped}, "FrontCam").extras["energy"].data
    )
    np.testing.assert_array_equal(before, after)


# --- A stored row converted to the raw frame by a measured map ---

RAW_W, RAW_H = 240, 90


def stored_to_raw(a, b, **change):
    """A map placing the 200×60 stored image at raw origin (25, 10), flipped by a, b."""
    fields = dict(
        a=a,
        b=b,
        x0=25 if a == 1 else 25 + W - 1,
        y0=10 if b == 1 else 10 + H - 1,
        width=RAW_W,
        height=RAW_H,
        binning=1,
        reverse_x=0,
        reverse_y=0,
        offset_x=0,
        offset_y=0,
        measured_from="Scan002 raw frame against Scan001 stored image",
    )
    fields.update(change)
    return calibration.StoredToRaw(**fields)


def stored_row(paths, note=""):
    row = dict(read_table(paths["camera_table"]).row(3))
    assert row["camera"] == "OldCam" and row["note"] == ""
    return {**row, "theta_deg": "1.5", "note": note}


def write_row(path: Path, row) -> Path:
    path.write_text("\t".join(row) + "\n" + "\t".join(row.values()) + "\n")
    return path


def full_screen_position(row, c, r):
    """Layer 1 at any pixel, rows included: the rotation's sign matters here."""
    theta = math.radians(float(row["theta_deg"]))
    return float(row["s_ref_mm"]) + float(row["sign"]) * float(row["k_mm_per_px"]) * (
        (c - float(row["c_ref"])) * math.cos(theta)
        + (r - float(row["r_ref"])) * math.sin(theta)
    )


@pytest.mark.parametrize("a, b", [(1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_a_converted_row_gives_each_physical_pixel_its_energy(paths, tmp_path, a, b):
    m = stored_to_raw(a, b)
    parent = stored_row(paths)
    converted = calibration.raw_ad_row(parent, m)
    rng = np.random.default_rng(1)
    cl, rl = np.arange(W), np.arange(H)
    inside = np.ix_(m.y0 + b * rl, m.x0 + a * cl)
    raw = np.zeros((RAW_H, RAW_W), dtype=np.uint16)
    raw[inside] = (rng.random((H, W)) * 100).astype(np.uint16)
    stored = raw[inside]
    old = run(
        {**paths, "camera_table": write_row(tmp_path / "lv.tsv", parent)},
        "OldCam",
        raw=stored,
        frame="labview_stored",
    )
    new = run(
        {**paths, "camera_table": write_row(tmp_path / "raw.tsv", converted)},
        "OldCam",
        raw=raw,
    )
    e_old = old.extras["energy"].data
    e_new = new.extras["energy"].data[m.x0 + a * cl]
    np.testing.assert_array_equal(np.isnan(e_old), np.isnan(e_new))
    np.testing.assert_allclose(e_new, e_old, rtol=1e-12)
    np.testing.assert_allclose(
        new.extras["counts"].data[m.x0 + a * cl], old.extras["counts"].data
    )
    # The rotation, at pixels off r_ref: the same screen position.
    for c, r in [(0, 0), (W - 1, H - 1), (50, 7)]:
        assert full_screen_position(
            converted, m.x0 + a * c, m.y0 + b * r
        ) == pytest.approx(full_screen_position(parent, c, r), abs=1e-9)


def test_a_converted_row_names_its_parent_and_the_raw_camera(paths):
    m = stored_to_raw(-1, 1, reverse_x=1, offset_x=8, offset_y=4)
    converted = calibration.raw_ad_row(stored_row(paths, note="screw at col 100"), m)
    assert converted["frame"] == "raw_ad"
    assert converted["sign"] == "1"
    assert float(converted["c_ref"]) == m.x0 - 100
    assert (converted["width"], converted["height"]) == (str(RAW_W), str(RAW_H))
    assert (converted["reverse_x"], converted["offset_x"], converted["offset_y"]) == (
        "1",
        "8",
        "4",
    )
    assert (converted["fiducial_scan"], converted["fitted_by"]) == ("Scan001", "test")
    note = converted["note"]
    assert f"a=-1 b=1 x0={m.x0} y0={m.y0}" in note
    assert "Scan002 raw frame against Scan001 stored image" in note
    assert note.endswith("parent's note: screw at col 100")


@pytest.mark.parametrize(
    "change, row_change, needle",
    [
        ({}, {"frame": "raw_ad"}, "fitted in raw_ad, not labview_stored"),
        ({"b": 2}, {}, "a and b must be"),
        ({"binning": 2}, {}, "binning 1, the raw frame is binned 2"),
        ({}, {"binning": ""}, "has no binning"),
        ({"width": W}, {}, "outside the raw frame's 200"),
        ({"a": -1, "x0": 150}, {}, "maps to raw pixels 150..-49"),
        ({"x0": 24.5}, {}, "must be whole numbers"),
        ({}, {"binning": "1.9"}, "fitted at binning 1.9"),
        ({"measured_from": "Scan002\tScan001"}, {}, "tab or line break"),
        ({"y0": 40}, {}, "outside the raw frame's 90"),
    ],
)
def test_a_conversion_is_refused(paths, change, row_change, needle):
    row = {**stored_row(paths), **row_change}
    with pytest.raises(ValueError, match=needle):
        calibration.raw_ad_row(row, dataclasses.replace(stored_to_raw(1, 1), **change))


def test_a_row_read_from_the_table_converts_and_writes_back(paths, tmp_path):
    table = read_table(paths["camera_table"])
    converted = calibration.raw_ad_row(dict(table.row(3)), stored_to_raw(-1, 1))
    assert list(converted) == list(table.columns)
    path = write_row(tmp_path / "back.tsv", converted)
    row = calibration.camera_row(read_table(path), "OldCam")
    assert row.frame == "raw_ad"
    assert "a=-1 b=1" in read_table(path).row(0)["note"]


def test_a_table_without_a_note_column_is_refused(paths):
    row = dict(read_table(paths["camera_table"]).row(3))
    del row["note"]
    with pytest.raises(ValueError, match="no note column"):
        calibration.raw_ad_row(row, stored_to_raw(1, 1))


def test_whole_floats_are_written_as_the_integers_they_equal(paths):
    m = dataclasses.replace(
        stored_to_raw(-1, 1), a=-1.0, x0=224.0, binning=1.0, reverse_x=1.0, offset_x=8.0
    )
    converted = calibration.raw_ad_row(stored_row(paths), m)
    assert converted["sign"] == "1"  # the parent's -1 times a = -1
    assert (converted["binning"], converted["reverse_x"], converted["offset_x"]) == (
        "1",
        "1",
        "8",
    )
    assert "a=-1 b=1 x0=224 y0=10" in converted["note"]


@pytest.mark.parametrize("level", [0, -5])
def test_a_spectrum_with_no_positive_value_has_no_peak(paths, level):
    # Beam off, or a background-subtracted frame left at or below zero.
    raw = np.full((H, W), level, dtype=float)
    scalars = run(paths, "SideCam", raw=raw).scalars
    assert math.isnan(scalars["E_peak_cam_MeV"])
    assert math.isnan(scalars["E_mean_cam_MeV"])
    assert scalars["counts_cam"] == level * H * W


# --- The incidence weight ---


def side_angle(s_mm):
    """The synthetic side screen's angle to its normal: 30° at s = −150 mm to 60° at +150."""
    return 45.0 + 0.1 * np.asarray(s_mm, dtype=float)


def front_angle(s_mm):
    return 5.0 + 0.1 * np.asarray(s_mm, dtype=float)


def with_angles(paths, tmp_path):
    """The fixture's trajectory table with both screens' angle columns added."""
    header, *rows = paths["trajectory_table"].read_text().splitlines()
    lines = [
        header
        + "\t"
        + calibration.ANGLE_COLUMNS["side"]
        + "\t"
        + calibration.ANGLE_COLUMNS["front"]
    ]
    for line in rows:
        cells = line.split("\t")
        if cells[0] == "1":
            s = 1000 * float(cells[2])
            lines.append(f"{line}\t{side_angle(s):.10e}\t")
        else:
            s = 1000 * float(cells[3])
            lines.append(f"{line}\t\t{front_angle(s):.10e}")
    path = tmp_path / "trajectory_angles.tsv"
    path.write_text("\n".join(lines) + "\n")
    return {**paths, "trajectory_table": path}


@pytest.mark.parametrize(
    "camera, angle_of_s", [("SideCam", side_angle), ("FrontCam", front_angle)]
)
def test_the_cos_weight_scales_each_column_by_its_incidence(
    paths, tmp_path, camera, angle_of_s
):
    paths = with_angles(paths, tmp_path)
    plain = run(paths, camera)
    weighted = run(paths, camera, incidence_weight="cos")
    row = calibration.camera_row(read_table(paths["camera_table"]), camera)
    on = np.isfinite(plain.extras["energy"].data)
    s = calibration.screen_position(row, np.arange(W))
    angle = weighted.extras["incidence"].data
    np.testing.assert_allclose(angle[on], angle_of_s(s[on]), rtol=1e-6)
    np.testing.assert_allclose(
        weighted.extras["density"].data[on],
        plain.extras["density"].data[on] * np.cos(np.radians(angle[on])),
        rtol=1e-9,
    )
    # The column sums and their total stay the frame's own.
    np.testing.assert_array_equal(
        weighted.extras["counts"].data, plain.extras["counts"].data
    )
    assert weighted.scalars["counts_cam"] == plain.scalars["counts_cam"]
    assert "incidence" not in plain.extras


def test_the_cos_weight_moves_the_mean_toward_the_upright_crossing(paths, tmp_path):
    # SideCam: s falls with the column, and the angle rises with s, so the
    # weight favours the high columns (low s, the more upright crossing).
    paths = with_angles(paths, tmp_path)
    raw = np.ones((H, W))
    plain = run(paths, "SideCam", raw=raw).scalars
    weighted = run(paths, "SideCam", raw=raw, incidence_weight="cos").scalars
    row = calibration.camera_row(read_table(paths["camera_table"]), "SideCam")
    e = run(paths, "SideCam", raw=raw).extras["energy"].data
    on = np.isfinite(e)
    w = np.cos(np.radians(side_angle(calibration.screen_position(row, np.arange(W)))))
    expected = np.sum(e[on] * H * w[on]) / np.sum(H * w[on])
    assert weighted["E_mean_cam_MeV"] == pytest.approx(expected, rel=1e-9)
    assert weighted["E_mean_cam_MeV"] != pytest.approx(
        plain["E_mean_cam_MeV"], rel=1e-3
    )


def test_the_cos_weight_needs_the_angle_column(paths):
    run(paths, "SideCam")  # unweighted: no angle column needed
    with pytest.raises(ValueError, match="no 'bending angle at side screen"):
        run(paths, "SideCam", incidence_weight="cos")


def test_angles_are_read_only_when_weighted(paths, tmp_path):
    # A blank angle on a dropped sentinel row, or anywhere, never touches an
    # unweighted recipe; a weighted one names a blank row it keeps.
    weighted = with_angles(paths, tmp_path)
    path = weighted["trajectory_table"]
    header, *rows = path.read_text().splitlines()
    sentinel = next(
        i for i, r in enumerate(rows) if r.startswith("0\t1.0000000000e+09")
    )
    rows[sentinel] = rows[sentinel].rsplit("\t", 1)[0] + "\t"
    path.write_text("\n".join([header, *rows]) + "\n")
    run(weighted, "FrontCam")
    run(weighted, "FrontCam", incidence_weight="cos")  # the sentinel is cut first
    kept = next(i for i, r in enumerate(rows) if r.startswith("0\t") and i != sentinel)
    rows[kept] = rows[kept].rsplit("\t", 1)[0] + "\t"
    path.write_text("\n".join([header, *rows]) + "\n")
    run(weighted, "FrontCam")
    with pytest.raises(ValueError, match=f"blank on data row {kept + 1}"):
        run(weighted, "FrontCam", incidence_weight="cos")


def test_an_angle_not_from_the_normal_is_refused(paths, tmp_path):
    weighted = with_angles(paths, tmp_path)
    path = weighted["trajectory_table"]
    header, *rows = path.read_text().splitlines()
    i = next(i for i, r in enumerate(rows) if r.startswith("1\t"))
    cells = rows[i].split("\t")
    cells[-2] = "146.0"  # the raw bending angle, before the screen's offset
    rows[i] = "\t".join(cells)
    path.write_text("\n".join([header, *rows]) + "\n")
    with pytest.raises(ValueError, match=f"is 146 on data row {i + 1}"):
        run(weighted, "SideCam", incidence_weight="cos")


def test_the_cos_weight_moves_the_peak(paths, tmp_path):
    # A flat frame on the front screen: the per-MeV spectrum peaks where the
    # dispersion is smallest, and the weight (larger angle at larger s) moves it.
    weighted = with_angles(paths, tmp_path)
    raw = np.ones((H, W))
    plain = run(weighted, "FrontCam", raw=raw)
    cos = run(weighted, "FrontCam", raw=raw, incidence_weight="cos")
    e, d = cos.extras["energy"].data, cos.extras["density"].data
    ok = np.isfinite(e) & np.isfinite(d)
    assert cos.scalars["E_peak_cam_MeV"] == e[ok][np.argmax(d[ok])]
    assert cos.scalars["E_peak_cam_MeV"] != plain.scalars["E_peak_cam_MeV"]
    assert (
        cos.scalars["counts_cam"]
        == plain.scalars["counts_cam"]
        == H * np.sum(np.isfinite(e))
    )


def test_a_frame_narrower_than_the_cameras_image_is_refused(paths):
    # Another crop of the sensor: its column 0 is not the row's.
    with pytest.raises(ValueError, match="not the row's whole 0..199"):
        run(paths, "SideCam", raw=np.zeros((H, W - 3), dtype=np.uint16))


def test_a_column_cut_is_refused_unless_the_recipe_allows_it(paths):
    steps = [{"step": "roi", "bounds": [[0, H], [10, W]]}]
    with pytest.raises(ValueError, match="columns 10..199 are not the row's whole"):
        run(paths, "SideCam", steps=steps)
    assert run(paths, "SideCam", steps=steps, whole_width=False).scalars


#: The strip as an axis-unit roi: sensor rows 20-40, every column.
SENSOR_ROI = [{"step": "roi", "bounds": [[20, 40], [0, W - 1]], "units": "axis"}]


def run_placed(paths, raw, origin, steps=SENSOR_ROI):
    """The SideCam recipe on *raw* placed at sensor *origin* (input.sensor_offset)."""
    document = recipe(paths, "SideCam", steps).model_copy(
        update={
            "input": CameraInput(format="device_hdf5", sensor_offset=True),
        }
    )
    compiled = compile_recipe(document, allow_file_backgrounds=True)
    assert compiled.sensor_offset and compiled.frame_origin is None
    tables = {request.key: read_table(request.path) for request in compiled.tables}
    shot = ShotMeta("TestMagCam", 1, scalars={FIELD: 800.0})
    # What the scan host does with the origin its stack records.
    placed = dataclasses.replace(compiled, frame_origin=origin)
    return analyze_compiled(raw, placed, shot=shot, inputs=tables)


def test_a_crop_of_rows_at_its_sensor_offset_measures_as_the_full_frame(paths):
    full = run(paths, "SideCam", steps=SENSOR_ROI)
    cropped = run_placed(paths, beam()[10:50], (10, 0))
    assert cropped.scalars == full.scalars
    assert cropped.extras.keys() == full.extras.keys()
    for name, extra in full.extras.items():
        np.testing.assert_array_equal(cropped.extras[name].data, extra.data)
        np.testing.assert_array_equal(
            cropped.extras[name].axes[0].values, extra.axes[0].values
        )
    np.testing.assert_array_equal(cropped.frame.data, full.frame.data)
    np.testing.assert_array_equal(cropped.frame.axes[0].values, np.arange(20, 41))


def test_the_default_origin_is_the_frames_own_pixels(paths):
    full = run(paths, "SideCam", steps=SENSOR_ROI)
    unplaced = run_placed(paths, beam(), (0, 0))
    assert unplaced.scalars == full.scalars
    np.testing.assert_array_equal(unplaced.frame.axes[0].values, np.arange(20, 41))


def test_a_placed_crop_without_r_ref_is_refused(paths):
    # Sensor rows 35-59: the roi keeps 35-40, and r_ref 30 is not among them.
    with pytest.raises(ValueError, match="r_ref 30 is outside the frame's rows 35..40"):
        run_placed(paths, beam()[35:], (35, 0))


def test_a_placed_roi_wholly_off_the_crop_is_refused_not_skipped(paths):
    # Sensor rows 45-59 hold none of the roi's 20-40: no full-frame fallback.
    with pytest.raises(ValueError, match="ROI selects no samples"):
        run_placed(paths, beam()[45:], (45, 0))


def test_a_placed_crop_of_columns_is_refused_whole_width(paths):
    with pytest.raises(ValueError, match="not the row's whole"):
        run_placed(paths, beam()[:, 5:], (0, 5), steps=[])
