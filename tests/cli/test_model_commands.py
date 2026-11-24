"""Tests for the ``final-model``, ``run`` and ``predict`` commands; workers are patched except in the round trip."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from upath import UPath

from drevalpy import Tuning
from drevalpy.cli.main import app
from drevalpy.cli.predict import _checkpoint_path
from drevalpy.data.quality import CurveQuality
from drevalpy.errors import InputNotFoundError
from drevalpy.evaluation import Metric
from drevalpy.types import Dataset, Fold, SelectionMask
from drevalpy.types.results.run import RunResult
from tests.cli._helpers import HELP_ENV, FakeDataset, Recorder, make_runner, patch_worker, plain

runner = make_runner()


class StubModel:
    name = "StubModel"
    measure = "pEC50"

    def __init__(self) -> None:
        """Record saved paths."""
        self.saved: list[str] = []

    def save(self, path: UPath) -> None:
        self.saved.append(str(path))


@pytest.fixture()
def final_model_worker(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder(return_value=StubModel())
    monkeypatch.setattr("drevalpy.models.ModelSpec.from_name", lambda name: f"spec:{name}")
    monkeypatch.setattr("drevalpy.data._resolve.load", lambda name: FakeDataset(name="StubDataset"))
    patch_worker(monkeypatch, "drevalpy._final_model", "final_model", recorder)
    return recorder


def _invoke_final_model(tmp_path: UPath, *extra: str):
    return runner.invoke(app, ["final-model", "ElasticNet", "toy.h5mu", "-o", str(tmp_path / "model"), *extra])


def test_help_lists_the_options() -> None:
    output = plain(runner.invoke(app, ["final-model", "-h"], env=HELP_ENV).output)

    for option in (
        "--output",
        "--tuning",
        "--tuning-metric",
        "--tuning-trials",
        "--tuning-seed",
        "--seed",
        "--response-transformation",
        "--no-quality-filter",
    ):
        assert option in output


class TestFinalModelForwarding:
    def test_forwards_the_defaults(self, final_model_worker: Recorder, tmp_path: UPath) -> None:
        result = _invoke_final_model(tmp_path)

        assert result.exit_code == 0, result.output
        spec, dataset = final_model_worker.args
        assert (spec, dataset.name) == ("spec:ElasticNet", "StubDataset")
        forwarded = dict(final_model_worker.kwargs)
        assert forwarded.pop("response_transformation") is None
        assert forwarded.pop("quality") == CurveQuality()
        assert forwarded.pop("tuning") == Tuning()
        assert forwarded == {
            "seed": 42,
            "n_jobs": 1,
        }

    def test_forwards_overridden_options(self, final_model_worker: Recorder, tmp_path: UPath) -> None:
        _invoke_final_model(
            tmp_path, "--tuning-metric", "Pearson", "--tuning-trials", "2", "--tuning-seed", "9",
            "--seed", "3", "--response-transformation", "standard", "--min-abs-fold-change", "1.5",
        )  # fmt: skip

        assert final_model_worker.kwargs["tuning"] == Tuning(Metric.PEARSON, n_trials=2, seed=9)
        assert final_model_worker.kwargs["seed"] == 3
        assert isinstance(final_model_worker.kwargs["response_transformation"], StandardScaler)
        assert not hasattr(final_model_worker.kwargs["response_transformation"], "mean_")
        assert final_model_worker.kwargs["quality"].min_abs_fold_change == 1.5

    def test_forwards_the_measure_and_records_it(self, final_model_worker: Recorder, tmp_path: UPath) -> None:
        _invoke_final_model(tmp_path, "--measure", "LN_IC50")

        assert final_model_worker.args[1].measure == "LN_IC50"
        assert json.loads((tmp_path / "model" / "metadata.json").read_text())["measure"] == "pEC50"

    def test_no_quality_filter_turns_the_rule_off(self, final_model_worker: Recorder, tmp_path: UPath) -> None:
        _invoke_final_model(tmp_path, "--no-quality-filter")

        assert final_model_worker.kwargs["quality"] == CurveQuality.off()


class TestFinalModelOutput:
    def test_saves_the_checkpoint_the_training_record_and_echoes_the_destination(
        self, final_model_worker: Recorder, tmp_path: UPath
    ) -> None:
        result = _invoke_final_model(tmp_path, "--no-tuning", "--seed", "5", "--response-transformation", "minmax")

        assert final_model_worker.return_value.saved == [str(tmp_path / "model" / "model.zip")]
        record = json.loads((tmp_path / "model" / "metadata.json").read_text())
        assert record["model_name"] == "StubModel"
        assert record["dataset_name"] == "StubDataset"
        assert record["seed"] == 5
        assert record["measure"] == "pEC50"
        assert record["response_transformation"] == "minmax"
        assert record["tuning"] is None
        assert record["drevalpy_version"]
        assert f"StubModel trained on StubDataset (pEC50) -> {tmp_path / 'model'}" in result.output


class TestFinalModelErrors:
    def test_an_unknown_model_fails_before_the_dataset_is_read(self, tmp_path: UPath) -> None:
        result = runner.invoke(app, ["final-model", "NoSuchModel", "missing.h5mu", "-o", str(tmp_path / "m")])

        assert result.exit_code == 1
        assert "Error: " in result.output
        assert "NoSuchModel" in result.output
        assert "Traceback" not in result.output

    def test_an_unknown_dataset_is_an_error_line(self, tmp_path: UPath) -> None:
        result = runner.invoke(app, ["final-model", "NaivePredictor", "no_such_dataset", "-o", str(tmp_path / "m")])

        assert result.exit_code == 1
        assert "Error: Cannot locate .h5mu for dataset 'no_such_dataset'" in result.output


class StubRunResult:
    model_name = "StubElasticNet"
    dataset_name = "StubDataset"
    fold_index = 3

    def __init__(self) -> None:
        """Record saved paths."""
        self.saved: list[str] = []

    def save(self, path: str) -> None:
        self.saved.append(path)


def _write_fold(path: UPath, *, metadata: dict[str, object] | None = None) -> None:
    """Write a real 2x2 ``Fold`` .npz so ``Fold.load`` stays unpatched."""
    train, test, val = (np.zeros((2, 2), dtype=bool) for _ in range(3))
    train[0, 0] = test[1, 1] = val[0, 1] = True
    Fold(
        train=SelectionMask(train),
        test=SelectionMask(test),
        val=SelectionMask(val),
        metadata=dict(metadata or {"fold_index": 3, "split_mode": "LPO"}),
    ).save(path)


@pytest.fixture()
def fold_file(tmp_path: UPath) -> UPath:
    path = tmp_path / "fold_0.npz"
    _write_fold(path)
    return path


@pytest.fixture()
def dataset() -> FakeDataset:
    return FakeDataset()


@pytest.fixture()
def run_worker(monkeypatch: pytest.MonkeyPatch, dataset: FakeDataset) -> Recorder:
    recorder = Recorder(return_value=StubRunResult())
    monkeypatch.setattr("drevalpy.models.ModelSpec.from_name", lambda name: type(f"Stub{name}", (), {}))
    monkeypatch.setattr("drevalpy.data._resolve.load", lambda path: dataset)
    patch_worker(monkeypatch, "drevalpy._run", "run", recorder)
    return recorder


def _invoke_run(fold_file: UPath, tmp_path: UPath, *extra: str):
    out = tmp_path / "out" / "result.npz"
    return runner.invoke(app, ["run", "ElasticNet", str(tmp_path / "ds.h5mu"), str(fold_file), "-o", str(out), *extra])


class TestRunForwarding:
    def test_passes_model_dataset_and_fold_and_forwards_the_defaults(
        self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath, dataset: FakeDataset
    ) -> None:
        result = _invoke_run(fold_file, tmp_path)

        assert result.exit_code == 0, result.output
        model_class, passed_dataset, fold = run_worker.args
        assert model_class.__name__ == "StubElasticNet"
        assert passed_dataset is dataset
        assert isinstance(fold, Fold)
        forwarded = dict(run_worker.kwargs)
        assert forwarded.pop("response_transformation") is None
        assert forwarded.pop("tuning") == Tuning()
        assert forwarded == {
            "seed": 42,
            "wandb_project": None,
            "n_jobs": 1,
            "original": None,
        }

    def test_forwards_overridden_options(self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath) -> None:
        _invoke_run(
            fold_file, tmp_path, "--tuning-metric", "Pearson", "--tuning-trials", "2", "--tuning-seed", "9",
            "--seed", "3", "--n-jobs", "2", "--wandb-project", "my-project", "--measure", "AUC",
        )  # fmt: skip

        assert run_worker.args[1].measure == "AUC"
        assert run_worker.kwargs == {
            "tuning": Tuning(Metric.PEARSON, n_trials=2, seed=9),
            "seed": 3,
            "wandb_project": "my-project",
            "n_jobs": 2,
            "response_transformation": None,
            "original": None,
        }

    def test_a_response_transformation_is_forwarded_unfitted_and_unknown_ones_rejected(
        self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath
    ) -> None:
        _invoke_run(fold_file, tmp_path, "--response-transformation", "standard")
        rejected = _invoke_run(fold_file, tmp_path, "--response-transformation", "logarithmic")

        transformer = run_worker.kwargs["response_transformation"]
        assert isinstance(transformer, StandardScaler)
        assert not hasattr(transformer, "mean_")
        assert rejected.exit_code == 2
        assert run_worker.call_count == 1


class TestFoldSplitMode:
    """The fold file records its split mode; ``run`` neither guesses nor rewrites it."""

    def test_the_fold_is_forwarded_as_written(self, run_worker: Recorder, tmp_path: UPath) -> None:
        fold_file = tmp_path / "fold.npz"
        _write_fold(fold_file, metadata={"fold_index": 3, "split_mode": "LCO"})

        _invoke_run(fold_file, tmp_path)

        assert run_worker.args[2].metadata == {"fold_index": 3, "split_mode": "LCO"}

    def test_a_fold_without_a_split_mode_fails_before_anything_runs(
        self, run_worker: Recorder, tmp_path: UPath
    ) -> None:
        fold_file = tmp_path / "fold.npz"
        _write_fold(fold_file, metadata={"fold_index": 3})

        result = _invoke_run(fold_file, tmp_path)

        assert result.exit_code == 1
        assert "records no split_mode" in plain(result.output)
        assert run_worker.call_count == 0

    def test_the_removed_split_mode_option_is_a_usage_error(
        self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath
    ) -> None:
        assert _invoke_run(fold_file, tmp_path, "--split-mode", "LSO").exit_code == 2


class TestRunOriginal:
    """``--original`` makes the run a stress test: the original run is passed on, and nothing is tuned."""

    @pytest.fixture()
    def original_file(self, tmp_path: UPath) -> UPath:
        from tests.synthetic import make_run_result

        path = tmp_path / "original.npz"
        make_run_result().save(str(path))
        return path

    def test_the_run_file_is_loaded_and_passed_without_tuning(
        self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath, original_file: UPath
    ) -> None:
        result = _invoke_run(fold_file, tmp_path, "--original", str(original_file))

        assert result.exit_code == 0, result.output
        assert isinstance(run_worker.kwargs["original"], RunResult)
        assert run_worker.kwargs["tuning"] is None

    def test_no_tuning_is_accepted_beside_it(
        self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath, original_file: UPath
    ) -> None:
        result = _invoke_run(fold_file, tmp_path, "--original", str(original_file), "--no-tuning")

        assert result.exit_code == 0, result.output
        assert run_worker.kwargs["tuning"] is None

    @pytest.mark.parametrize(
        "flags",
        [
            ["--tuning"],
            ["--tuning-metric", "Pearson"],
            ["--tuning-trials", "3"],
            ["--tuning-seed", "1"],
        ],
        ids=["tuning", "metric", "trials", "seed"],
    )
    def test_a_tuning_option_is_a_usage_error(
        self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath, original_file: UPath, flags: list[str]
    ) -> None:
        result = _invoke_run(fold_file, tmp_path, "--original", str(original_file), *flags)

        assert result.exit_code == 2
        assert "--original reuses the hyperparameters" in plain(result.output)
        assert run_worker.call_count == 0

    def test_a_missing_run_file_is_reported(self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath) -> None:
        result = _invoke_run(fold_file, tmp_path, "--original", str(tmp_path / "absent.npz"))

        assert result.exit_code == 1
        assert plain(result.output).startswith("Error: ")
        assert run_worker.call_count == 0


class TestRunOutput:
    def test_creates_the_parent_saves_and_echoes_a_summary(
        self, run_worker: Recorder, fold_file: UPath, tmp_path: UPath
    ) -> None:
        result = _invoke_run(fold_file, tmp_path)

        destination = tmp_path / "out" / "result.npz"
        assert (tmp_path / "out").is_dir()
        assert run_worker.return_value.saved == [str(destination)]
        assert f"Result: StubElasticNet on StubDataset (fold 3) -> {destination}" in plain(result.output)

    def test_a_missing_fold_file_is_reported_before_anything_runs(self, run_worker: Recorder, tmp_path: UPath) -> None:
        result = _invoke_run(tmp_path / "absent.npz", tmp_path)

        assert result.exit_code == 1
        assert plain(result.output).startswith("Error: ")
        assert "Traceback" not in result.output
        assert run_worker.call_count == 0
        assert not (tmp_path / "out").exists()


@pytest.fixture(scope="module")
def model_dir(dataset_file: str, tmp_path_factory: pytest.TempPathFactory) -> UPath:
    """Train a response-scaled model through the command line once."""
    directory = UPath(tmp_path_factory.mktemp("cli_model")) / "model"
    result = runner.invoke(
        app,
        ["final-model", "NaiveSampleMeanPredictor", dataset_file, "-o", str(directory), "--no-tuning"]
        + ["--response-transformation", "standard"],
    )
    assert result.exit_code == 0, result.output
    return directory


def test_final_model_then_predict_writes_a_run_file_for_every_pair_of_the_grid(
    model_dir: UPath, dataset_file: str, tmp_path: UPath
) -> None:
    out = tmp_path / "predictions.npz"
    result = runner.invoke(app, ["predict", str(model_dir), dataset_file, "-o", str(out)])

    assert result.exit_code == 0, result.output
    assert f"-> {out}" in result.output
    predictions = RunResult.load(out)
    grid = Dataset.load(dataset_file).response_matrix
    assert len(predictions.predictions) == len(predictions.ground_truth) == grid.size
    assert np.isfinite(predictions.ground_truth).sum() == np.isfinite(grid).sum() < grid.size
    assert np.isfinite(predictions.predictions).all()
    assert predictions.n_scored == np.isfinite(grid).sum()
    assert abs(predictions.predictions.mean() - np.nanmean(predictions.ground_truth)) < 0.5
    assert predictions.model_name == "NaiveSampleMeanPredictor"
    assert predictions.dataset_name == "SYNTHETIC"
    assert predictions.metrics


def test_a_missing_npz_suffix_is_added_and_the_checkpoint_file_itself_is_accepted(
    model_dir: UPath, dataset_file: str, tmp_path: UPath
) -> None:
    suffixless = runner.invoke(app, ["predict", str(model_dir), dataset_file, "-o", str(tmp_path / "sub" / "out")])
    from_file = runner.invoke(
        app, ["predict", str(model_dir / "model.zip"), dataset_file, "-o", str(tmp_path / "out.npz")]
    )

    assert suffixless.exit_code == 0, suffixless.output
    assert (tmp_path / "sub" / "out.npz").is_file()
    assert from_file.exit_code == 0, from_file.output


class TestPredictErrors:
    def test_a_missing_model_directory(self, dataset_file: str, tmp_path: UPath) -> None:
        result = runner.invoke(app, ["predict", str(tmp_path / "nope"), dataset_file, "-o", str(tmp_path / "o")])

        assert result.exit_code == 1
        assert f"Error: Model directory not found: {tmp_path / 'nope'}" in result.output
        assert "Traceback" not in result.output
        with pytest.raises(InputNotFoundError):
            _checkpoint_path(tmp_path / "nope")

    def test_a_directory_without_a_checkpoint(self, dataset_file: str, tmp_path: UPath) -> None:
        (tmp_path / "empty").mkdir()

        result = runner.invoke(app, ["predict", str(tmp_path / "empty"), dataset_file, "-o", str(tmp_path / "o")])

        assert result.exit_code == 1
        assert "Error: No model.zip in" in result.output
