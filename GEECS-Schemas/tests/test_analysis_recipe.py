"""AnalysisRecipe (format 3): the shape, its refusals, and the version-dispatching loader.

The corpus walk in ``test_analysis_corpus.py`` covers the real files.
"""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from geecs_schemas import SCHEMA_REGISTRY
from geecs_schemas.analysis import (
    SUMMARY_KINDS,
    AnalysisRecipe,
    AverageSummary,
    BandSummary,
    CameraInput,
    ImageGridSummary,
    LineInput,
    FocalScanSummary,
    FrogCompressorSummary,
    ScalarFitSummary,
    WaterfallSummary,
    canonical_document,
    load_analysis_document,
)
from geecs_schemas.schema_export import EXPORTED_SCHEMAS

CAMERA = {
    "schema_version": 3,
    "device": "UC_Test",
    "input": {"kind": "camera"},
    "steps": [
        {"step": "background_constant", "level": 5},
        {"step": "roi", "bounds": [[0, 10], [0, 20]]},
        {"step": "median", "kernel": 3},
    ],
    "measure": {"kind": "beam", "compute_slopes": True},
    "figure": {"imshow": {"vmin": 0}, "overlays": {"com": {"hidden": True}}},
    "summaries": [{"kind": "image_grid", "columns": 2}, {"kind": "average"}],
}
LINE = {
    "schema_version": 3,
    "device": "Spec",
    "output_name": "Spec-interp",
    "scalar_suffix": "_left",
    "input": {
        "kind": "line",
        "folder": "Spec-interp",
        "file_tail": ".txt",
        "loading": {"data_type": "tsv"},
        "x_scale": 1000.0,
        "x_unit": "MeV",
        "label": "Charge density",
    },
    "measure": {"kind": "line"},
    "summaries": [{"kind": "waterfall", "sort_key": "U_Charge"}, {"kind": "average"}],
}
V2 = {"name": "UC_Test", "analyzer": {"kind": "beam"}, "image": {"type": "camera"}}


class TestRegistry:
    def test_registered_and_exported(self):
        assert SCHEMA_REGISTRY["analysis_recipe"] is AnalysisRecipe
        assert EXPORTED_SCHEMAS["analysis_recipe"] is AnalysisRecipe

    def test_summary_kinds_are_the_frozen_seven(self):
        assert SUMMARY_KINDS == {
            "image_grid": ImageGridSummary,
            "waterfall": WaterfallSummary,
            "average": AverageSummary,
            "band": BandSummary,
            "scalar_fit": ScalarFitSummary,
            "frog_compressor": FrogCompressorSummary,
            "focal_scan": FocalScanSummary,
        }
        assert FocalScanSummary.frame_ndim == {2}
        assert FrogCompressorSummary.frame_ndim == {2}
        assert BandSummary.frame_ndim == {1}
        assert ImageGridSummary.frame_ndim == {2}
        assert WaterfallSummary.frame_ndim == {1}
        assert AverageSummary.frame_ndim == {1, 2}
        assert ScalarFitSummary.frame_ndim == {1, 2}
        assert CameraInput.ndim == 2 and LineInput.ndim == 1


class TestScalarFitSummary:
    def test_round_trips_in_a_recipe_on_either_input(self):
        entry = {"kind": "scalar_fit", "scalars": ["kick_1", "kick_2"]}
        for base in (CAMERA, LINE):
            recipe = AnalysisRecipe.model_validate({**base, "summaries": [entry]})
            (fit,) = recipe.summaries
            assert isinstance(fit, ScalarFitSummary)
            assert fit.scalars == ["kick_1", "kick_2"] and fit.model == "linear"
            written = canonical_document(recipe)
            assert written["summaries"] == [entry]
            again = AnalysisRecipe.model_validate(
                yaml.safe_load(yaml.safe_dump(written))
            )
            assert again == recipe

    @pytest.mark.parametrize(
        "entry",
        [
            {"kind": "scalar_fit", "scalars": []},
            {"kind": "scalar_fit"},
            {"kind": "scalar_fit", "scalars": ["k"], "model": "quadratic"},
            {"kind": "scalar_fit", "scalars": ["k"], "degree": 2},
        ],
    )
    def test_refuses_an_empty_list_and_unknown_options(self, entry):
        with pytest.raises(ValidationError):
            AnalysisRecipe.model_validate({**CAMERA, "summaries": [entry]})

    def test_refuses_a_repeated_kind_and_points_at_one_entry(self):
        # The sink names a summary's files by kind, so a second scalar_fit
        # would overwrite the first one's PNG and JSON.
        summaries = [
            {"kind": "scalar_fit", "scalars": ["kick_1"]},
            {"kind": "scalar_fit", "scalars": ["plateau_0"]},
        ]
        with pytest.raises(ValidationError, match="one scalar_fit entry fits"):
            AnalysisRecipe.model_validate({**LINE, "summaries": summaries})

    def test_refuses_any_repeated_summary_kind(self):
        summaries = [{"kind": "average"}, {"kind": "average"}]
        with pytest.raises(ValidationError, match="'average' twice"):
            AnalysisRecipe.model_validate({**CAMERA, "summaries": summaries})


class TestShape:
    def test_camera_recipe_keeps_step_parameters_as_written(self):
        recipe = AnalysisRecipe.model_validate(CAMERA)
        assert [s.step for s in recipe.steps] == [
            "background_constant",
            "roi",
            "median",
        ]
        assert recipe.steps[1].parameters() == {"bounds": [[0, 10], [0, 20]]}
        assert recipe.measure.kind == "beam"
        assert recipe.measure.parameters() == {"compute_slopes": True}
        assert recipe.effective_output_name == "UC_Test"
        assert recipe.input_kind == "camera"
        assert recipe.figure.overlays == {"com": {"hidden": True}}
        assert [s.kind for s in recipe.summaries] == ["image_grid", "average"]
        assert recipe.summaries[0].columns == 2

    def test_line_recipe_reads_its_loader_and_naming(self):
        recipe = AnalysisRecipe.model_validate(LINE)
        assert isinstance(recipe.input, LineInput)
        assert recipe.input.loading.data_type.value == "tsv"
        assert recipe.input.storage_dtype == "float32"
        assert recipe.effective_output_name == "Spec-interp"
        assert recipe.scalar_suffix == "_left"
        assert recipe.summaries[0].sort_key == "U_Charge"
        assert recipe.summaries[0].sort_sigma == 3.0

    def test_defaults_are_minimal(self):
        recipe = AnalysisRecipe.model_validate(
            {"device": "D", "input": {"kind": "camera"}}
        )
        assert recipe.schema_version == 3
        assert recipe.steps == [] and recipe.measure.kind == "none"
        assert recipe.summaries == [] and recipe.inputs == {}
        assert recipe.scan.priority == 100 and recipe.scan.save
        assert not recipe.scan.average_frames_first
        assert recipe.scan.workers == 1

    def test_workers_is_a_positive_count(self):
        recipe = AnalysisRecipe.model_validate(
            {"device": "D", "input": {"kind": "camera"}, "scan": {"workers": 8}}
        )
        assert recipe.scan.workers == 8
        with pytest.raises(ValidationError):
            AnalysisRecipe.model_validate(
                {"device": "D", "input": {"kind": "camera"}, "scan": {"workers": 0}}
            )

    def test_canonical_form_round_trips_with_step_parameters(self):
        recipe = AnalysisRecipe.model_validate(CAMERA)
        written = canonical_document(recipe)
        assert list(written)[0] == "schema_version"
        assert written["steps"][1] == {"step": "roi", "bounds": [[0, 10], [0, 20]]}
        assert (
            AnalysisRecipe.model_validate(yaml.safe_load(yaml.safe_dump(written)))
            == recipe
        )
        # dumping the dict form again is stable
        assert canonical_document(AnalysisRecipe.model_validate(written)) == written


class TestRefusals:
    @pytest.mark.parametrize(
        "patch,needle",
        [
            ({"summaries": [{"kind": "waterfall"}]}, "does not draw camera"),
            ({"summaries": [{"kind": "gif"}]}, "summaries.0"),
            ({"steps": [{"bounds": [[0, 1]]}]}, "step"),
            ({"bogus": 1}, "bogus"),
            ({"schema_version": 2}, "not an analysis recipe"),
            ({"scan": {"mode": "per_bin"}}, "scan.mode"),
        ],
    )
    def test_shape_errors(self, patch, needle):
        with pytest.raises(ValidationError, match=needle):
            AnalysisRecipe.model_validate({**CAMERA, **patch})

    @pytest.mark.parametrize(
        "binding, needle",
        [
            (
                {"path": "a.npy", "table": "t.txt"},
                "exactly one of path, from_scan or table",
            ),
            ({"from_scan": {"scan": 1}, "table": "t.txt"}, "exactly one"),
            ({}, "exactly one"),
            ({"table": "t.txt", "fallback_level": 0}, "not to another from_scan"),
            (
                {"from_scan": {"scan": 1}, "fallback_level": 0},
                "a from_scan with a scan_type",
            ),
            ({"from_scan": {"scan": 1, "scan_type": "background"}}, "not both"),
            ({"from_scan": {"scan_type": "Back ground"}}, "not a scan type's name"),
            ({"table": ""}, "table"),
        ],
    )
    def test_an_input_is_one_of_path_from_scan_or_table(self, binding, needle):
        with pytest.raises(ValidationError, match=needle):
            AnalysisRecipe.model_validate({**CAMERA, "inputs": {"x": binding}})
        AnalysisRecipe.model_validate(
            {**CAMERA, "inputs": {"x": {"table": "calibrations/HTT/cam.txt"}}}
        )

    def test_a_typed_dark_scan_may_fall_back_to_a_constant(self):
        doc = AnalysisRecipe.model_validate(
            {
                **CAMERA,
                "inputs": {
                    "x": {"from_scan": {"scan_type": "background"}, "fallback_level": 0}
                },
            }
        )
        assert doc.inputs["x"].from_scan.scan_type == "background"

    def test_focal_scan_refused_on_a_line_recipe(self):
        with pytest.raises(ValidationError, match="does not draw line"):
            AnalysisRecipe.model_validate(
                {**LINE, "summaries": [{"kind": "focal_scan"}]}
            )

    def test_image_grid_refused_on_a_line_recipe(self):
        with pytest.raises(ValidationError, match="does not draw line"):
            AnalysisRecipe.model_validate(
                {**LINE, "summaries": [{"kind": "image_grid"}]}
            )

    def test_capture_stack_needs_both_switches(self):
        stack = {**LINE["input"], "loading": {"data_type": "pva_stack"}}
        with pytest.raises(ValidationError, match="reads nothing"):
            AnalysisRecipe.model_validate({**LINE, "input": stack})
        AnalysisRecipe.model_validate(
            {**LINE, "input": {**stack, "format": "device_hdf5"}}
        )

    def test_a_v2_document_is_refused_with_a_pointer(self):
        with pytest.raises(ValidationError, match="v2 format is retired"):
            AnalysisRecipe.model_validate(V2)


class TestLoader:
    def test_reads_a_recipe_and_refuses_any_other_version(self):
        assert isinstance(load_analysis_document(CAMERA), AnalysisRecipe)
        assert isinstance(
            load_analysis_document({**CAMERA, "schema_version": "3"}), AnalysisRecipe
        )
        for retired in (V2, {**V2, "schema_version": "2"}):
            with pytest.raises(ValidationError, match="retired"):
                load_analysis_document(retired)

    def test_the_v1_layout_is_refused(self):
        with pytest.raises(ValidationError):
            load_analysis_document({"image_analyzer": "x.y:Z", "name": "D"})


class TestNames:
    def test_device_input_kind_data_folder_and_line_loading(self):
        recipe = AnalysisRecipe.model_validate(LINE)
        assert recipe.device == "Spec"
        assert recipe.input_kind == "line"
        assert recipe.data_folder == "Spec-interp"
        assert recipe.effective_output_name == "Spec-interp"
        assert recipe.line_loading.data_type.value == "tsv"
        camera = AnalysisRecipe.model_validate(CAMERA)
        assert camera.data_folder == "UC_Test" and camera.line_loading is None

    def test_declared_version_is_the_base_parse(self):
        from geecs_schemas._base import declared_schema_version, stale_schema_version

        assert declared_schema_version({"schema_version": "3"}) == 3
        assert declared_schema_version({"schema_version": True}) is None
        assert declared_schema_version({}) is None
        assert stale_schema_version({"schema_version": "1"}, 2)
        assert not stale_schema_version({}, 2)


class TestBandSummary:
    def test_a_band_is_refused_on_a_camera_recipe(self):
        with pytest.raises(ValidationError):
            AnalysisRecipe.model_validate(
                {
                    "device": "Cam",
                    "input": {"kind": "camera"},
                    "summaries": [{"kind": "band"}],
                }
            )

    def test_a_band_round_trips_on_a_line_recipe(self):
        doc = AnalysisRecipe.model_validate(
            {
                "device": "Scope",
                "input": {"kind": "line", "loading": {"data_type": "npy"}},
                "summaries": [
                    {"kind": "band", "statistic": "median", "percentiles": [0.1, 0.9]}
                ],
            }
        )
        (band,) = doc.summaries
        assert isinstance(band, BandSummary) and band.percentiles == (0.1, 0.9)
        assert AnalysisRecipe.model_validate(doc.model_dump()) == doc


# ------------------------------------------------- an analysis output as input


def _output_recipe(**over):
    document = {
        "schema_version": 3,
        "device": "MagSpecLineout",
        "input": {
            "kind": "line",
            "folder": "analysis:py-magspec-interpSpec",
            "loading": {"data_type": "tsv"},
        },
    }
    for key, value in over.items():
        if key == "input":
            document["input"] = {**document["input"], **value}
        else:
            document[key] = value
    return document


def test_an_input_may_name_an_analysis_output():
    from geecs_schemas.analysis import AnalysisRecipe

    recipe = AnalysisRecipe.model_validate(_output_recipe())
    assert recipe.reads_analysis_output
    assert recipe.data_folder == "analysis:py-magspec-interpSpec"
    series = AnalysisRecipe.model_validate(
        _output_recipe(input={"folder": "analysis:py-ebeam/py-ebeamX"})
    )
    assert series.reads_analysis_output
    plain = AnalysisRecipe.model_validate(
        _output_recipe(input={"folder": "UC_Cam-interpSpec"})
    )
    assert not plain.reads_analysis_output


def test_an_analysis_output_input_may_stitch_other_analysis_outputs():
    siblings = ["analysis:py-ebeam", "analysis:py-ebeam/py-ebeamX"]
    recipe = AnalysisRecipe.model_validate(
        _output_recipe(input={"siblings": siblings, "stitch_at": [10.0, 20.0]})
    )
    assert recipe.sibling_folders == tuple(siblings)
    assert recipe.stitch_cuts == (10.0, 20.0)


@pytest.mark.parametrize(
    "over, words",
    [
        ({"device": "analysis:py-magspec-interpSpec"}, "put it in input.folder"),
        (
            {
                "device": "analysis:x",
                "input": {"folder": None, "siblings": ["analysis:a"]},
            },
            "put it in input.folder",
        ),
        ({"input": {"folder": "analysis:"}}, "is not analysis:<folder>"),
        ({"input": {"folder": "analysis:a/b/c"}}, "is not analysis:<folder>"),
        ({"input": {"folder": "analysis:../x"}}, "is not analysis:<folder>"),
        ({"input": {"folder": "analysis:a/.."}}, "is not analysis:<folder>"),
        ({"output_name": "py-magspec-interpSpec"}, "the folder this recipe writes to"),
        ({"input": {"file_tail": ".txt"}}, "leave file_tail unset"),
        ({"input": {"siblings": ["Other"]}}, "all analysis: names or none"),
        ({"input": {"siblings": ["analysis:a", "Other"]}}, "all analysis: names or"),
        (
            {"input": {"folder": "Raw", "siblings": ["analysis:a"]}},
            "all analysis: names or none",
        ),
        ({"input": {"siblings": ["analysis:../x"]}}, "is not analysis:<folder>"),
        ({"input": {"siblings": ["analysis:a/b/c"]}}, "is not analysis:<folder>"),
        (
            {"input": {"siblings": ["analysis:MagSpecLineout"]}},
            "the folder this recipe writes to",
        ),
        ({"input": {"siblings": ["analysis:a", "analysis:a/a"]}}, "repeats a folder"),
        ({"input": {"siblings": ["analysis:a/", "analysis:a"]}}, "repeats a folder"),
        (
            {"input": {"siblings": ["analysis:py-magspec-interpSpec/"]}},
            "the input's own folder",
        ),
        (
            {"inputs": {"bg": {"from_scan": {"statistic": "median"}}}},
            "from_scan background",
        ),
    ],
)
def test_an_analysis_output_input_is_refused_in_words(over, words):
    from pydantic import ValidationError

    from geecs_schemas.analysis import AnalysisRecipe

    with pytest.raises(
        ValidationError, match=words.replace(".", r"\.").replace("<", "<")
    ):
        AnalysisRecipe.model_validate(_output_recipe(**over))


def test_a_capture_stack_does_not_apply_to_an_analysis_output():
    from pydantic import ValidationError

    from geecs_schemas.analysis import AnalysisRecipe

    with pytest.raises(ValidationError, match="device_hdf5 does not apply"):
        AnalysisRecipe.model_validate(
            {
                "schema_version": 3,
                "device": "Ebeam",
                "input": {
                    "kind": "camera",
                    "folder": "analysis:py-ebeam",
                    "format": "device_hdf5",
                },
            }
        )


def test_sensor_offset_defaults_off_and_needs_the_capture_stack():
    assert AnalysisRecipe.model_validate(CAMERA).input.sensor_offset is False
    stack = {"kind": "camera", "format": "device_hdf5", "sensor_offset": True}
    assert AnalysisRecipe.model_validate({**CAMERA, "input": stack}).input.sensor_offset
    with pytest.raises(
        ValidationError, match="sensor_offset .* needs format device_hdf5"
    ):
        AnalysisRecipe.model_validate(
            {**CAMERA, "input": {"kind": "camera", "sensor_offset": True}}
        )
