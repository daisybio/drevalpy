"""Tests for :mod:`drevalpy.cli.experiment`, the ``drevalpy experiment`` command."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from sklearn.preprocessing import StandardScaler
from typer.testing import CliRunner
from upath import UPath

from drevalpy import Tuning
from drevalpy.cli.main import app
from drevalpy.data import CurveQuality, synthetic
from drevalpy.errors import InvalidInputError
from drevalpy.models import Combinations, SkippedCombination
from drevalpy.types.enums import OnError, RandomizationType
from drevalpy.types.results.failure import ExperimentFailedError, RunFailure
from tests.cli._helpers import HELP_ENV, patch_worker, plain
from tests.synthetic import make_run_failure

runner = CliRunner()


class StubExperiment:
    def __init__(self, failures: tuple[RunFailure, ...] = ()) -> None:
        """Hold the failures the command reports."""
        self.failures = failures

    def __repr__(self) -> str:
        """Return a marker the output test can look for."""
        return "STUB-EXPERIMENT-REPR"


@pytest.fixture()
def constructed() -> list[str]:
    return []


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch, constructed: list[str]) -> Mock:
    def fake_construct_model(name: str) -> SimpleNamespace:
        constructed.append(name)
        return SimpleNamespace(name=name)

    recorder = Mock(return_value=StubExperiment())
    monkeypatch.setattr("drevalpy.models.ModelSpec.from_name", fake_construct_model)
    patch_worker(monkeypatch, "drevalpy._experiment", "experiment", recorder)
    return recorder


def _invoke(tmp_path: UPath, *extra: str, split_mode: str = "LPO") -> Any:
    return runner.invoke(
        app,
        ["experiment", "ElasticNet", "TOYv1", split_mode, "--output", str(tmp_path / "results"), *extra],
    )


def test_a_minimal_invocation_forwards_the_documented_defaults(worker: Mock, tmp_path: UPath) -> None:
    result = _invoke(tmp_path)
    output_dir = str(tmp_path / "results")

    assert result.exit_code == 0, result.output
    assert [spec.name for spec in worker.call_args.kwargs["models"]] == ["ElasticNet"]
    forwarded = {key: value for key, value in worker.call_args.kwargs.items() if key != "models"}
    assert forwarded.pop("tuning") == Tuning()
    assert forwarded == {
        "dataset": "TOYv1",
        "split_mode": "LPO",
        "n_splits": 5,
        "validation_ratio": 0.1,
        "randomization_modes": (),
        "randomization_type": RandomizationType.PERMUTATION,
        "robustness_repeats": 0,
        "seed": 42,
        "n_jobs": 1,
        "response_transformation": None,
        "quality": CurveQuality(),
        "wandb_project": None,
        "on_error": OnError.RECORD,
        "output_dir": output_dir,
        "overwrite": False,
    }


def test_the_split_mode_is_a_positional_argument(worker: Mock, tmp_path: UPath) -> None:
    _invoke(tmp_path, split_mode="LSO")

    assert worker.call_args.kwargs["split_mode"] == "LSO"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(["--no-tuning"], {"tuning": None}, id="no-tuning"),
        pytest.param(["--n-splits", "2"], {"n_splits": 2}, id="n-splits"),
        pytest.param(["-n", "3"], {"n_splits": 3}, id="short-n-splits"),
        pytest.param(["--validation-ratio", "0.25"], {"validation_ratio": 0.25}, id="validation-ratio"),
        pytest.param(
            ["--randomization-modes", "SVRC", "--randomization-modes", "svcd"],
            {"randomization_modes": ["SVRC", "SVCD"]},
            id="repeated-randomization-modes",
        ),
        pytest.param(["--randomization-type", "invariant"], {"randomization_type": "invariant"}, id="rand-type"),
        pytest.param(
            ["--tuning-metric", "Pearson", "--tuning-trials", "3", "--tuning-seed", "7"],
            {"tuning": Tuning(metric="Pearson", n_trials=3, seed=7)},
            id="tuning",
        ),
        pytest.param(["--n-jobs", "3"], {"n_jobs": 3}, id="n-jobs"),
        pytest.param(["--robustness-repeats", "4"], {"robustness_repeats": 4}, id="robustness"),
        pytest.param(
            ["--seed", "5"],
            {"seed": 5},
            id="seed",
        ),
        pytest.param(["--wandb-project", "drevalpy"], {"wandb_project": "drevalpy"}, id="wandb"),
        pytest.param(["--no-quality-filter"], {"quality": CurveQuality.off()}, id="no-quality-filter"),
        pytest.param(["--overwrite"], {"overwrite": True}, id="overwrite"),
        pytest.param(["--on-error", "raise"], {"on_error": OnError.RAISE}, id="on-error"),
    ],
)
def test_option_forwarding(worker: Mock, tmp_path: UPath, args: list[str], expected: dict[str, Any]) -> None:
    _invoke(tmp_path, *args)

    assert {key: worker.call_args.kwargs[key] for key in expected} == expected


def test_the_measure_option_sets_the_measure_of_the_dataset(
    worker: Mock, tmp_path: UPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drevalpy.data._resolve.load", lambda name: synthetic())

    _invoke(tmp_path, "--measure", "pEC50")

    assert worker.call_args.kwargs["dataset"].measure == "pEC50"


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--randomization-modes", "SVXX"], id="unknown-randomization-mode"),
        pytest.param(["--randomization-mode", "SVRC"], id="renamed-randomization-modes"),
        pytest.param(["--no-hpo"], id="renamed-tuning-flag"),
        pytest.param(["--hpo-trials", "3"], id="renamed-tuning-option"),
        pytest.param(["--output-dir", "x"], id="renamed-output"),
        pytest.param(["-r", "SVRC"], id="removed-short-randomization-flag"),
        pytest.param(["--precomputed-only"], id="removed-precompute-flag"),
        pytest.param(["--tuning-trials", "many"], id="non-integer-trials"),
        pytest.param(["--response-transformation", "logarithmic"], id="unknown-transformation"),
        pytest.param(["--no-quality-filter", "--min-abs-fold-change", "0.7"], id="threshold-without-filter"),
    ],
)
def test_bad_options_are_usage_errors_and_nothing_runs(worker: Mock, tmp_path: UPath, args: list[str]) -> None:
    result = _invoke(tmp_path, *args)

    assert result.exit_code == 2
    assert worker.call_count == 0


def test_models_come_first_and_at_least_one_is_required(worker: Mock, tmp_path: UPath, constructed) -> None:
    runner.invoke(app, ["experiment", "ElasticNet", "RandomForest", "GDSC2", "LStO", "-o", str(tmp_path / "r")])

    assert constructed == ["ElasticNet", "RandomForest"]
    assert worker.call_args.kwargs["dataset"] == "GDSC2"
    assert worker.call_args.kwargs["split_mode"] == "LStO"
    worker.reset_mock()
    assert runner.invoke(app, ["experiment", "TOYv1", "LPO"], env=HELP_ENV).exit_code == 2
    assert runner.invoke(app, ["experiment", "TOYv1"], env=HELP_ENV).exit_code == 2
    assert runner.invoke(app, ["experiment", "ElasticNet"], env=HELP_ENV).exit_code == 2
    assert worker.call_count == 0


def test_a_recipe_string_is_handed_to_from_name(worker: Mock, tmp_path: UPath, constructed) -> None:
    recipe = "pca[gene_expression]:fingerprints:elasticNet"

    runner.invoke(app, ["experiment", recipe, "TOYv1", "LPO", "-o", str(tmp_path / "results")])

    assert constructed == [recipe]
    assert [spec.name for spec in worker.call_args.kwargs["models"]] == [recipe]


class TestResponseTransformation:
    def test_a_choice_is_forwarded_as_its_unfitted_transformer(self, worker: Mock, tmp_path: UPath) -> None:
        _invoke(tmp_path, "--response-transformation", "standard")

        transformer = worker.call_args.kwargs["response_transformation"]
        assert isinstance(transformer, StandardScaler)
        assert not hasattr(transformer, "mean_")


class TestQualityOptions:
    def test_thresholds_replace_the_defaults(self, worker: Mock, tmp_path: UPath) -> None:
        _invoke(tmp_path, "--min-relevance-score", "2.5", "--min-abs-fold-change", "0.7")

        quality = worker.call_args.kwargs["quality"]
        assert (quality.min_relevance_score, quality.min_abs_fold_change) == (2.5, 0.7)


class TestGroupBy:
    def test_prints_the_grouped_summary_only_when_asked(
        self, worker: Mock, tmp_path: UPath, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[Any] = []

        def fake_format(experiment: Any, group_by: Any, dataset: Any = None) -> str:
            seen.append(group_by)
            return "GROUPED-SUMMARY"

        monkeypatch.setattr("drevalpy.cli.experiment.format_grouped_summary", fake_format)

        plain_result = _invoke(tmp_path)
        grouped = _invoke(tmp_path, "--group-by", "drug")

        assert plain(plain_result.output).strip().endswith("STUB-EXPERIMENT-REPR")
        assert "GROUPED-SUMMARY" in plain(grouped.output)
        assert seen == ["drug"]


class TestOutput:
    def test_run_writes_the_output_directory_and_the_command_reports_it(self, worker: Mock, tmp_path: UPath) -> None:
        out_dir = tmp_path / "nested" / "results"

        result = runner.invoke(app, ["experiment", "ElasticNet", "TOYv1", "LPO", "-o", str(out_dir)])

        assert worker.call_args.kwargs["output_dir"] == str(out_dir)
        assert f"Wrote experiment results to {out_dir}" in plain(result.output)
        assert "STUB-EXPERIMENT-REPR" in plain(result.output)

    @pytest.mark.slow
    def test_end_to_end_a_rerun_resumes_and_other_settings_need_overwrite(self, tmp_path: UPath) -> None:
        dataset, out_dir = tmp_path / "toy.h5mu", tmp_path / "results"
        assert runner.invoke(app, ["synthetic", "-o", str(dataset)]).exit_code == 0
        command = [
            "experiment",
            "NaiveMeanEffectsPredictor",
            str(dataset),
            "LPO",
            "-n",
            "2",
            "--no-tuning",
            "-o",
            str(out_dir),
        ]

        assert runner.invoke(app, command).exit_code == 0
        written = {path.name: path.stat().st_mtime_ns for path in out_dir.rglob("*.npz")}
        assert runner.invoke(app, command).exit_code == 0
        assert {path.name: path.stat().st_mtime_ns for path in out_dir.rglob("*.npz")} == written
        assert len(written) == 2

        conflict = runner.invoke(app, [*command, "--seed", "7"])
        assert conflict.exit_code == 1
        assert "--overwrite" in plain(conflict.output)
        assert "Traceback" not in conflict.output

        assert runner.invoke(app, [*command, "--seed", "7", "--overwrite"]).exit_code == 0
        meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["settings"]["seed"] == 7

    def test_an_unknown_model_is_reported_without_a_traceback_and_nothing_runs(
        self, worker: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: UPath
    ) -> None:
        from drevalpy.models.spec import UnknownModelError

        def unknown(name: str) -> None:
            raise UnknownModelError(name, "no such model")

        monkeypatch.setattr("drevalpy.models.ModelSpec.from_name", unknown)

        result = _invoke(tmp_path)

        assert result.exit_code == 1
        assert plain(result.output).startswith("Error: ")
        assert "Traceback" not in result.output
        assert worker.call_count == 0
        assert not (tmp_path / "results").exists()


class TestGrid:
    """``-S/-D/-P`` expand through ``drevalpy.models.combinations``."""

    @pytest.fixture()
    def grid(self, monkeypatch: pytest.MonkeyPatch) -> Mock:
        specs = [SimpleNamespace(name="view[gene_expression]:fingerprints:ridge"), SimpleNamespace(name="ElasticNet")]
        skipped = [SkippedCombination("view[gene_expression]:fingerprints:naive", "naive takes no features")]
        recorder = Mock(return_value=Combinations(specs=specs, skipped=skipped))
        monkeypatch.setattr("drevalpy.models.combinations", recorder)
        return recorder

    def _invoke_grid(self, tmp_path: UPath, *args: str) -> Any:
        return runner.invoke(app, ["experiment", "TOYv1", "LPO", "-o", str(tmp_path / "results"), *args])

    def test_the_flags_reach_combinations_and_skipped_ones_are_printed(
        self, worker: Mock, grid: Mock, tmp_path: UPath
    ) -> None:
        result = self._invoke_grid(
            tmp_path, "-S", "view[gene_expression]", "-S", "pca[gene_expression]", "-D", "fingerprints", "-P", "ridge"
        )

        assert result.exit_code == 0, result.output
        assert grid.call_args.kwargs == {
            "sample": ["view[gene_expression]", "pca[gene_expression]"],
            "drug": ["fingerprints"],
            "predictors": ["ridge"],
        }
        assert "view[gene_expression]:fingerprints:naive: naive takes no features" in plain(result.output)
        assert [spec.name for spec in worker.call_args.kwargs["models"]] == [
            "view[gene_expression]:fingerprints:ridge",
            "ElasticNet",
        ]

    def test_the_long_option_names_work(self, worker: Mock, grid: Mock, tmp_path: UPath) -> None:
        self._invoke_grid(
            tmp_path, "--sample-featurizer", "view[gene_expression]", "--drug-featurizer", "fingerprints",
            "--predictor", "ridge",
        )  # fmt: skip

        assert grid.call_args.kwargs["predictors"] == ["ridge"]

    def test_grid_specs_are_added_to_the_model_arguments(self, worker: Mock, grid: Mock, tmp_path: UPath) -> None:
        runner.invoke(
            app,
            [
                "experiment",
                "ElasticNet",
                "RandomForest",
                "TOYv1",
                "LPO",
                "-P",
                "ridge",
                "-o",
                str(tmp_path / "results"),
            ],
        )

        assert [spec.name for spec in worker.call_args.kwargs["models"]] == [
            "ElasticNet",
            "RandomForest",
            "view[gene_expression]:fingerprints:ridge",
        ]

    def test_an_invalid_grid_is_reported_as_an_error(
        self, worker: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: UPath
    ) -> None:
        def nothing_valid(**kwargs: Any) -> Combinations:
            raise InvalidInputError("no valid combination")

        monkeypatch.setattr("drevalpy.models.combinations", nothing_valid)

        result = self._invoke_grid(tmp_path, "-P", "ridge")

        assert result.exit_code == 1
        assert "Error: no valid combination" in plain(result.output)
        assert worker.call_count == 0

    def test_featurizer_flags_without_a_predictor_are_a_usage_error(self, worker: Mock, tmp_path: UPath) -> None:
        result = self._invoke_grid(tmp_path, "-S", "pca[gene_expression]")

        assert result.exit_code == 2
        assert worker.call_count == 0


class TestFailures:
    """Recorded failures are printed after the results are saved, and set exit code 1."""

    FAILURE = make_run_failure("ElasticNet", 1)

    def test_failures_set_exit_code_1_are_listed_and_the_results_are_saved(self, worker: Mock, tmp_path: UPath) -> None:
        experiment = worker.return_value = StubExperiment(failures=(self.FAILURE,))

        result = _invoke(tmp_path)

        assert result.exit_code == 1
        assert "1 run(s) failed" in plain(result.output)
        assert "ElasticNet fold 1: RuntimeError: boom" in plain(result.output)
        assert f"Wrote experiment results to {tmp_path / 'results'}" in plain(result.output)
        assert repr(experiment) in plain(result.output)

    def test_every_run_failing_lists_the_failures_and_exits_1(
        self, worker: Mock, tmp_path: UPath, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def all_failed(**kwargs: Any) -> None:
            raise ExperimentFailedError([self.FAILURE])

        patch_worker(monkeypatch, "drevalpy._experiment", "experiment", all_failed)

        result = _invoke(tmp_path)

        assert result.exit_code == 1
        assert "Error: 1 run(s) failed:\n  ElasticNet fold 1: RuntimeError: boom" in plain(result.output)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (
            "scaledGeneExpression[mutations]:fingerprints:randomForest",
            "sample featurizer 'scaledGeneExpression' cannot read the view 'mutations'; valid views: gene_expression",
        ),
        ("oneHot[foo]:fingerprints:randomForest", "sample featurizer 'oneHot' takes no view, but 'foo' was given"),
    ],
)
def test_a_view_the_featurizer_cannot_read_stops_the_run_before_it_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: UPath, model: str, message: str
) -> None:
    recorder = Mock(return_value=StubExperiment())
    patch_worker(monkeypatch, "drevalpy._experiment", "experiment", recorder)

    result = runner.invoke(app, ["experiment", model, "TOYv1", "LPO", "--output", str(tmp_path / "results")])

    assert result.exit_code == 1
    assert message in plain(result.output).replace("\n", " ")
    recorder.assert_not_called()
