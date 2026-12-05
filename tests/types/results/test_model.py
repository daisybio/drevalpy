"""Tests for the model-level result that aggregates runs across folds."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from upath import UPath

from drevalpy.errors import InvalidInputError
from drevalpy.types.results.model import ModelResult
from drevalpy.types.results.run import TrialResult
from tests.synthetic import make_model_result, make_run_result


def _two_fold_mse() -> ModelResult:
    return ModelResult(
        [make_run_result(fold_index=0, metrics={"MSE": 0.2}), make_run_result(fold_index=1, metrics={"MSE": 0.4})]
    )


class TestConstruction:
    def test_the_names_are_those_of_the_runs(self) -> None:
        result = make_model_result(model_name="RandomForest", dataset_name="Data")

        assert (result.model_name, result.dataset_name) == ("RandomForest", "Data")

    def test_no_run_is_rejected(self) -> None:
        with pytest.raises(InvalidInputError, match="at least one run"):
            ModelResult([])

    @pytest.mark.parametrize("other", [{"model_name": "Other"}, {"dataset_name": "Other"}])
    def test_runs_of_another_model_or_dataset_are_rejected(self, other) -> None:
        with pytest.raises(InvalidInputError, match="share the model and dataset"):
            ModelResult([make_run_result(), make_run_result(**other)])


class TestFoldCount:
    def test_distinct_folds_are_counted_separately_from_stress_test_runs(self) -> None:
        ordinary = make_run_result(fold_index=0)
        robustness = make_run_result(fold_index=0, robustness_repeat=0)
        randomized = make_run_result(fold_index=0, randomization=("SVRC", "gene_expression"))
        result = ModelResult([ordinary, robustness, randomized])

        assert result.n_folds == 1
        assert len(result.runs) == 3
        assert result.select_runs() == [ordinary]
        assert result.select_runs(randomization="all", robustness="all") == [ordinary, robustness, randomized]


class TestPooledPredictions:
    def test_the_ordinary_runs_are_concatenated_in_fold_order(self) -> None:
        first, second = make_run_result(fold_index=0), make_run_result(fold_index=1)
        stress = make_run_result(fold_index=0, robustness_repeat=0)

        predictions, ground_truth = ModelResult([first, second, stress]).pooled_predictions

        np.testing.assert_array_equal(predictions, np.concatenate([first.predictions, second.predictions]))
        np.testing.assert_array_equal(ground_truth, np.concatenate([first.ground_truth, second.ground_truth]))

    def test_a_model_with_only_stress_runs_pools_nothing(self) -> None:
        predictions, ground_truth = ModelResult([make_run_result(robustness_repeat=0)]).pooled_predictions

        assert predictions.size == ground_truth.size == 0


class TestAggregateGroupMetrics:
    def test_reports_a_mean_and_a_group_count_per_metric(self) -> None:
        table = make_model_result(n_folds=2, n_pairs=40).aggregate_group_metrics("drug")

        assert list(table.columns) == ["mean", "n_groups"]
        assert table.loc["Pearson", "n_groups"] == 4
        assert make_model_result(n_folds=1, n_pairs=40).aggregate_group_metrics("sample").loc["MSE", "n_groups"] == 5

    def test_covers_the_metrics_the_runs_carry(self) -> None:
        result = ModelResult([make_run_result(metrics={"MSE": 0.2, "Not a metric": 1.0}, n_pairs=40)])

        assert list(result.aggregate_group_metrics("drug").index) == ["MSE"]

    def test_an_unknown_grouping_is_rejected_even_without_metrics(self) -> None:
        result = ModelResult([make_run_result(metrics={})])

        with pytest.raises(ValueError, match="Unknown grouping"):
            result.aggregate_group_metrics("tissue")  # type: ignore[arg-type]


class TestAggregateMetrics:
    def test_reports_mean_and_sample_std_across_folds(self) -> None:
        table = _two_fold_mse().aggregate_metrics

        assert list(table.columns) == ["mean", "std"]
        assert table.loc["MSE", "mean"] == pytest.approx(0.3)
        assert table.loc["MSE", "std"] == pytest.approx(0.2 / np.sqrt(2))

    def test_std_is_zero_for_a_single_fold(self) -> None:
        result = ModelResult([make_run_result(metrics={"MSE": 0.7})])

        assert result.aggregate_metrics.loc["MSE"].to_dict() == {"mean": pytest.approx(0.7), "std": 0.0}

    def test_an_undefined_fold_is_skipped_with_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        result = ModelResult(
            [
                make_run_result(fold_index=0, metrics={"MSE": 0.2, "Pearson": float("nan")}),
                make_run_result(fold_index=1, metrics={"MSE": 0.4, "Pearson": 0.5}),
            ]
        )

        with caplog.at_level(logging.WARNING, logger="drevalpy.types.results.model"):
            table = result.aggregate_metrics

        assert table.loc["Pearson"].to_dict() == {"mean": pytest.approx(0.5), "std": 0.0}
        assert table.loc["MSE", "mean"] == pytest.approx(0.3)
        assert "ElasticNet: Pearson is undefined in 1 of 2 folds" in caplog.text
        assert "MSE" not in caplog.text

    def test_unions_metric_keys_across_folds(self) -> None:
        result = ModelResult(
            [
                make_run_result(fold_index=0, metrics={"MSE": 0.2}),
                make_run_result(fold_index=1, metrics={"MSE": 0.4, "Pearson": 0.9}),
            ],
        )

        assert list(result.aggregate_metrics.index) == ["MSE", "Pearson"]
        assert result.aggregate_metrics.loc["Pearson", "mean"] == pytest.approx(0.9)


class TestPersistence:
    def test_save_writes_one_file_per_run_and_no_metadata(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "nested" / "ElasticNet"
        result = make_model_result(n_folds=3)

        result.save(directory)

        assert sorted(p.name for p in directory.glob("*.npz")) == sorted(r.identity.filename for r in result.runs)
        assert [p.name.split("_")[0] for p in sorted(directory.glob("*.npz"))] == ["fold-0", "fold-1", "fold-2"]
        assert not (directory / "metadata.json").exists()

    def test_round_trip_preserves_identity_and_fold_order(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "RandomForest"
        result = make_model_result(model_name="RandomForest", n_folds=3)

        result.save(directory)
        loaded = ModelResult.load(directory)

        assert (loaded.model_name, loaded.dataset_name, loaded.n_folds) == ("RandomForest", "SyntheticDataset", 3)
        assert [r.identity.fold_index for r in loaded.runs] == [0, 1, 2]
        np.testing.assert_allclose(loaded.runs[1].predictions, result.runs[1].predictions)

    def test_double_digit_run_order_and_resave_do_not_revive_old_runs(self, tmp_path) -> None:
        result = make_model_result(n_folds=12)
        result.save(tmp_path)
        assert [r.identity.fold_index for r in ModelResult.load(tmp_path).runs] == list(range(12))
        result.runs = result.runs[:2]
        result.save(tmp_path)
        assert [r.identity.fold_index for r in ModelResult.load(tmp_path).runs] == [0, 1]

    def test_a_directory_without_runs_is_rejected_and_a_string_directory_is_accepted(self, tmp_path) -> None:
        empty = UPath(tmp_path) / "empty"
        empty.mkdir()
        with pytest.raises(InvalidInputError, match="holds no run .npz file"):
            ModelResult.load(empty)

        directory = str(UPath(tmp_path) / "ElasticNet")
        make_model_result(n_folds=1).save(directory)
        assert ModelResult.load(directory).n_folds == 1

    def test_two_runs_of_the_same_fold_are_rejected(self, tmp_path) -> None:
        result = ModelResult([make_run_result(), make_run_result()])

        with pytest.raises(InvalidInputError, match="same fold and stress test"):
            result.save(UPath(tmp_path))

    def test_trials_are_forwarded_to_every_fold(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "ElasticNet"
        result = make_model_result(n_folds=2)
        for run in result.runs:
            run.trials = [TrialResult({"alpha": 0.1}, {"MSE": 0.3}, "MSE", np.zeros(4))]
        result.save(directory)

        assert all(run.trials for run in ModelResult.load(directory).runs)
        skipped = ModelResult.load(directory, with_trials=False)
        assert all(run.trials is None for run in skipped.runs)
        assert skipped.n_folds == 2


class TestRepr:
    def test_reports_identity_fold_count_and_metrics(self) -> None:
        text = repr(make_model_result(model_name="RandomForest", n_folds=2))

        assert text.startswith("ModelResult")
        assert "Model: RandomForest" in text
        assert "Folds: 2" in text
        assert "        MSE: 0.3000 +/- 0.1414" in repr(_two_fold_mse()).splitlines()

    def test_omits_the_metric_block_when_no_run_has_metrics(self) -> None:
        assert "Metrics" not in repr(ModelResult([make_run_result(metrics={})]))
