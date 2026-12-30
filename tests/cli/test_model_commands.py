"""Tests for the ``final-model``, ``run`` and ``predict`` commands; workers are patched except in the round trip."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from typer.testing import CliRunner
from upath import UPath

from drevalpy import Tuning
from drevalpy.cli.main import app
from drevalpy.data.quality import CurveQuality
from drevalpy.evaluation import Metric
from drevalpy.types import Dataset, Fold, SelectionMask
from drevalpy.types.results._identity import RunIdentity
from drevalpy.types.results.run import RunResult
from tests.cli._helpers import FakeDataset, patch_worker, plain

runner = CliRunner()


class StubModel:
    name = "StubModel"
    measure = "pEC50"

    def __init__(self) -> None:
        """Record saved paths."""
        self.saved: list[str] = []

    def save(self, path: UPath) -> None:
        self.saved.append(str(path))


@pytest.fixture()
def final_model_worker(monkeypatch: pytest.MonkeyPatch) -> Mock:
    recorder = Mock(return_value=StubModel())
    monkeypatch.setattr("drevalpy.models.ModelSpec.from_name", lambda name: f"spec:{name}")
    monkeypatch.setattr("drevalpy.data._resolve.load", lambda name: FakeDataset(name="StubDataset"))
    patch_worker(monkeypatch, "drevalpy._final_model", "final_model", recorder)
    return recorder


def _invoke_final_model(tmp_path: UPath, *extra: str):
    return runner.invoke(app, ["final-model", "ElasticNet", "toy.h5mu", "-o", str(tmp_path / "model"), *extra])


class TestFinalModelForwarding:
    def test_forwards_the_defaults(self, final_model_worker: Mock, tmp_path: UPath) -> None:
        result = _invoke_final_model(tmp_path)

        assert result.exit_code == 0, result.output
        spec, dataset = final_model_worker.call_args.args
        assert (spec, dataset) == ("spec:ElasticNet", "toy.h5mu")
        forwarded = dict(final_model_worker.call_args.kwargs)
        assert forwarded.pop("response_transformation") is None
        assert forwarded.pop("quality") == CurveQuality()
        assert forwarded.pop("tuning") == Tuning()
        assert forwarded == {
            "seed": 42,
            "n_jobs": 1,
            "split_mode": "LPO",
        }

    def test_forwards_the_split_mode(self, final_model_worker: Mock, tmp_path: UPath) -> None:
        result = _invoke_final_model(tmp_path, "--split-mode", "LSO")

        assert result.exit_code == 0, result.output
        assert final_model_worker.call_args.kwargs["split_mode"] == "LSO"

    def test_forwards_overridden_options(self, final_model_worker: Mock, tmp_path: UPath) -> None:
        _invoke_final_model(
            tmp_path, "--tuning-metric", "Pearson", "--tuning-trials", "2", "--tuning-seed", "9",
            "--seed", "3", "--response-transformation", "standard", "--min-abs-fold-change", "1.5",
        )  # fmt: skip

        assert final_model_worker.call_args.kwargs["tuning"] == Tuning(metric=Metric.PEARSON, n_trials=2, seed=9)
        assert final_model_worker.call_args.kwargs["seed"] == 3
        assert isinstance(final_model_worker.call_args.kwargs["response_transformation"], StandardScaler)
        assert not hasattr(final_model_worker.call_args.kwargs["response_transformation"], "mean_")
        assert final_model_worker.call_args.kwargs["quality"].min_abs_fold_change == 1.5

    def test_fewer_than_one_tuning_trial_is_a_usage_error(self, final_model_worker: Mock, tmp_path: UPath) -> None:
        result = _invoke_final_model(tmp_path, "--tuning-trials", "0")

        assert result.exit_code == 2
        assert final_model_worker.call_count == 0

    def test_forwards_the_measure(self, final_model_worker: Mock, tmp_path: UPath) -> None:
        _invoke_final_model(tmp_path, "--measure", "LN_IC50")

        assert final_model_worker.call_args.args[1].measure == "LN_IC50"


class TestFinalModelOutput:
    def test_saves_only_the_saved_model_and_echoes_the_destination(
        self, final_model_worker: Mock, tmp_path: UPath
    ) -> None:
        result = _invoke_final_model(tmp_path, "--no-tuning", "--seed", "5", "--response-transformation", "minmax")

        assert final_model_worker.return_value.saved == [str(tmp_path / "model" / "model.zip")]
        assert not (tmp_path / "model" / "metadata.json").exists()
        assert f"StubModel trained on toy.h5mu (pEC50) -> {tmp_path / 'model'}" in result.output


class TestFinalModelErrors:
    def test_an_unknown_split_mode_is_a_usage_error_that_lists_the_valid_ones(
        self, final_model_worker: Mock, tmp_path: UPath
    ) -> None:
        result = _invoke_final_model(tmp_path, "--split-mode", "XYZ")

        assert result.exit_code == 2
        assert "XYZ" in result.output
        assert all(mode in plain(result.output) for mode in ("LPO", "LPOSeen", "LSO", "LDO", "LTO", "LStO"))
        assert final_model_worker.call_count == 0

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
    identity = RunIdentity(model_name="StubElasticNet", dataset_name="StubDataset", split_mode="LPO", fold_index=3)

    def __init__(self) -> None:
        """Record saved paths."""
        self.saved: list[str] = []

    def save(self, path: str) -> None:
        self.saved.append(path)


def _write_fold(path: UPath, **record: object) -> None:
    """Write a real 2x2 ``Fold`` .npz so ``Fold.load`` stays unpatched."""
    train, test, val = (np.zeros((2, 2), dtype=bool) for _ in range(3))
    train[0, 0] = test[1, 1] = val[0, 1] = True
    Fold(
        train=SelectionMask(train),
        test=SelectionMask(test),
        val=SelectionMask(val),
        **({"fold_index": 3, "split_mode": "LPO"} if not record else record),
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
def run_worker(monkeypatch: pytest.MonkeyPatch, dataset: FakeDataset) -> Mock:
    recorder = Mock(return_value=StubRunResult())
    monkeypatch.setattr("drevalpy.models.ModelSpec.from_name", lambda name: type(f"Stub{name}", (), {}))
    monkeypatch.setattr("drevalpy.data._resolve.load", lambda path: dataset)
    patch_worker(monkeypatch, "drevalpy._run", "run", recorder)
    return recorder


def _invoke_run(fold_file: UPath, tmp_path: UPath, *extra: str):
    out = tmp_path / "out" / "result.npz"
    return runner.invoke(app, ["run", "ElasticNet", str(tmp_path / "ds.h5mu"), str(fold_file), "-o", str(out), *extra])


class TestRunForwarding:
    def test_passes_model_dataset_and_fold_and_forwards_the_defaults(
        self, run_worker: Mock, fold_file: UPath, tmp_path: UPath, dataset: FakeDataset
    ) -> None:
        result = _invoke_run(fold_file, tmp_path)

        assert result.exit_code == 0, result.output
        model_class, passed_dataset, fold = run_worker.call_args.args
        assert model_class.__name__ == "StubElasticNet"
        assert passed_dataset == str(tmp_path / "ds.h5mu")
        assert isinstance(fold, Fold)
        forwarded = dict(run_worker.call_args.kwargs)
        assert forwarded.pop("response_transformation") is None
        assert forwarded.pop("tuning") == Tuning()
        assert forwarded == {
            "seed": 42,
            "wandb_project": None,
            "n_jobs": 1,
            "original": None,
        }

    def test_forwards_overridden_options(self, run_worker: Mock, fold_file: UPath, tmp_path: UPath) -> None:
        _invoke_run(
            fold_file, tmp_path, "--tuning-metric", "Pearson", "--tuning-trials", "2", "--tuning-seed", "9",
            "--seed", "3", "--n-jobs", "2", "--wandb-project", "my-project", "--response-transformation", "standard",
        )  # fmt: skip

        forwarded = dict(run_worker.call_args.kwargs)
        transformer = forwarded.pop("response_transformation")
        assert isinstance(transformer, StandardScaler)
        assert not hasattr(transformer, "mean_")
        assert forwarded == {
            "tuning": Tuning(metric=Metric.PEARSON, n_trials=2, seed=9),
            "seed": 3,
            "wandb_project": "my-project",
            "n_jobs": 2,
            "original": None,
        }


class TestFoldSplitMode:
    """The fold file records its split mode; ``run`` neither guesses nor rewrites it."""

    def test_the_fold_is_forwarded_as_written(self, run_worker: Mock, tmp_path: UPath) -> None:
        fold_file = tmp_path / "fold.npz"
        _write_fold(fold_file, fold_index=3, split_mode="LSO")

        _invoke_run(fold_file, tmp_path)

        assert (run_worker.call_args.args[2].fold_index, run_worker.call_args.args[2].split_mode) == (3, "LSO")

    def test_a_fold_without_a_split_mode_fails_before_anything_runs(self, run_worker: Mock, tmp_path: UPath) -> None:
        fold_file = tmp_path / "fold.npz"
        _write_fold(fold_file, fold_index=3)

        result = _invoke_run(fold_file, tmp_path)

        assert result.exit_code == 1
        assert "records no split_mode" in plain(result.output)
        assert run_worker.call_count == 0


class TestRunOriginal:
    """``--original`` makes the run a stress test: the original run is passed on, and nothing is tuned."""

    @pytest.fixture()
    def original_file(self, tmp_path: UPath) -> UPath:
        from tests.synthetic import make_run_result

        path = tmp_path / "original.npz"
        make_run_result().save(str(path))
        return path

    def test_the_run_file_is_loaded_and_passed_without_tuning(
        self, run_worker: Mock, fold_file: UPath, tmp_path: UPath, original_file: UPath
    ) -> None:
        result = _invoke_run(fold_file, tmp_path, "--original", str(original_file))

        assert result.exit_code == 0, result.output
        assert isinstance(run_worker.call_args.kwargs["original"], RunResult)
        assert run_worker.call_args.kwargs["tuning"] is None

    def test_no_tuning_is_accepted_beside_it(
        self, run_worker: Mock, fold_file: UPath, tmp_path: UPath, original_file: UPath
    ) -> None:
        result = _invoke_run(fold_file, tmp_path, "--original", str(original_file), "--no-tuning")

        assert result.exit_code == 0, result.output
        assert run_worker.call_args.kwargs["tuning"] is None

    @pytest.mark.parametrize(
        "flags",
        [["--tuning"], ["--tuning-trials", "3"]],
        ids=["tuning", "trials"],
    )
    def test_a_tuning_option_is_a_usage_error(
        self, run_worker: Mock, fold_file: UPath, tmp_path: UPath, original_file: UPath, flags: list[str]
    ) -> None:
        result = _invoke_run(fold_file, tmp_path, "--original", str(original_file), *flags)

        assert result.exit_code == 2
        assert "--original reuses the hyperparameters" in plain(result.output)
        assert run_worker.call_count == 0

    def test_a_missing_run_file_is_reported(self, run_worker: Mock, fold_file: UPath, tmp_path: UPath) -> None:
        result = _invoke_run(fold_file, tmp_path, "--original", str(tmp_path / "absent.npz"))

        assert result.exit_code == 1
        assert plain(result.output).startswith("Error: ")
        assert run_worker.call_count == 0


class TestRunOutput:
    def test_saves_and_echoes_a_summary(self, run_worker: Mock, fold_file: UPath, tmp_path: UPath) -> None:
        result = _invoke_run(fold_file, tmp_path)

        destination = tmp_path / "out" / "result.npz"
        assert run_worker.return_value.saved == [str(destination)]
        assert f"Result: StubElasticNet on StubDataset (fold 3) -> {destination}" in plain(result.output)

    def test_a_missing_fold_file_is_reported_before_anything_runs(self, run_worker: Mock, tmp_path: UPath) -> None:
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
    assert predictions.identity.model_name == "NaiveSampleMeanPredictor"
    assert predictions.identity.dataset_name == "SYNTHETIC"
    assert predictions.metrics


def test_the_saved_model_file_itself_is_accepted_and_the_output_is_written_as_given(
    model_dir: UPath, dataset_file: str, tmp_path: UPath
) -> None:
    result = runner.invoke(
        app, ["predict", str(model_dir / "model.zip"), dataset_file, "-o", str(tmp_path / "sub" / "out")]
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "sub" / "out").is_file()


class TestPredictErrors:
    def test_a_missing_model_directory(self, dataset_file: str, tmp_path: UPath) -> None:
        result = runner.invoke(app, ["predict", str(tmp_path / "nope"), dataset_file, "-o", str(tmp_path / "o")])

        assert result.exit_code == 1
        assert f"Error: Model directory not found: {tmp_path / 'nope'}" in result.output
        assert "Traceback" not in result.output

    def test_a_directory_without_a_saved_model(self, dataset_file: str, tmp_path: UPath) -> None:
        (tmp_path / "empty").mkdir()

        result = runner.invoke(app, ["predict", str(tmp_path / "empty"), dataset_file, "-o", str(tmp_path / "o")])

        assert result.exit_code == 1
        assert "Error: No model.zip in" in result.output
