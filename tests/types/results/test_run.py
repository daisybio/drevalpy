"""Per-fold run results: repr, persistence and the metrics table of several runs."""

from __future__ import annotations

import json

import numpy as np
import pytest
from upath import UPath

from drevalpy.types.results.run import RunResult, TrialResult, _intern_ids, metrics_table
from tests.synthetic import REFERENCE_MODEL, make_randomization, make_run_result
from tests.synthetic.results import make_trial_result


def _trial(seed: int, drug_id: str | None = None) -> TrialResult:
    return TrialResult(
        hyperparameters={"alpha": 0.1 * seed},
        metrics={"MSE": 0.5 - 0.1 * seed},
        optimization_metric="MSE",
        predictions=np.full(4, float(seed)),
        drug_id=drug_id,
    )


def _roundtrip(run: RunResult, tmp_path, **load_kwargs) -> RunResult:
    path = UPath(tmp_path) / "fold.npz"
    run.save(path)
    return RunResult.load(path, **load_kwargs)


def test_save_creates_the_parent_directory(tmp_path) -> None:
    path = UPath(tmp_path) / "new" / "dir" / "fold.npz"

    make_run_result().save(path)

    assert RunResult.load(path).identity == make_run_result().identity


class TestRepr:
    def test_reports_the_run_summary(self) -> None:
        run = make_run_result(
            model_name="RandomForest",
            n_pairs=5,
            fold_index=1,
            robustness_repeat=3,
            best_hyperparameters={"alpha": 0.25},
            metrics={"MSE": 0.5},
        )
        run.ground_truth = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
        run.trials = [_trial(0), _trial(1)]

        text = repr(run)
        lines = text.splitlines()

        assert text.startswith("RunResult")
        for expected in (
            "Model: RandomForest",
            "Dataset: SyntheticDataset",
            "Randomization: None",
            "Fold: 1",
            "Measure: LN_IC50",
            "Predictions: 5 pairs",
            "Ground truth: 3 non-NaN values",
            "Scored: 3 pairs",
            "Trials: 2",
        ):
            assert expected in text
        assert "    Hyperparameters:" in lines
        assert "        alpha: 0.25" in lines
        assert "        MSE: 0.5000" in lines

    def test_n_scored_counts_the_pairs_with_a_finite_prediction_and_ground_truth(self) -> None:
        run = make_run_result(n_pairs=5)
        run.predictions = np.array([np.nan, 1.0, 2.0, 3.0, np.inf])
        run.ground_truth = np.array([0.0, np.nan, 2.0, 3.0, 4.0])

        assert run.n_scored == 2
        assert "Scored: 2 pairs" in repr(run)

    def test_reports_randomization_and_omits_absent_trials(self) -> None:
        run = make_run_result(randomization=("SVRC", "gene_expression"))

        assert "Randomization: SVRC (gene_expression)" in repr(run)
        assert "Trials" not in repr(run)


class TestPersistence:
    def test_round_trip_preserves_arrays_and_metadata(self, tmp_path) -> None:
        run = make_run_result(
            n_pairs=9,
            model_name="RandomForest",
            fold_index=2,
            split_mode="LSO",
            best_hyperparameters={"alpha": 0.25},
            execution={"seed": 3},
            randomization=("SVRC", "gene_expression"),
            robustness_repeat=1,
            test_study="StudyA",
        )
        run.raw_metrics = {"RMSE": 1.5, "Pearson": 0.75}
        run.raw_per_drug_pearson = 0.25

        loaded = _roundtrip(run, tmp_path)

        np.testing.assert_allclose(loaded.predictions, run.predictions)
        np.testing.assert_allclose(loaded.ground_truth, run.ground_truth)
        np.testing.assert_array_equal(loaded.sample_ids, run.sample_ids)
        np.testing.assert_array_equal(loaded.drug_ids, run.drug_ids)
        assert loaded.identity == run.identity
        assert (loaded.identity.model_name, loaded.identity.fold_index) == ("RandomForest", 2)
        assert loaded.metrics == pytest.approx(run.metrics)
        assert loaded.best_hyperparameters == {"alpha": 0.25}
        assert loaded.execution == {"seed": 3}
        assert loaded.raw_metrics == {"RMSE": 1.5, "Pearson": 0.75}
        assert loaded.raw_per_drug_pearson == 0.25
        assert loaded.identity.randomization == make_randomization()

    def test_trials_round_trip_and_can_be_skipped(self, tmp_path) -> None:
        run = make_run_result(n_pairs=6)
        run.trials = [_trial(0), _trial(1)]

        loaded = _roundtrip(run, tmp_path)

        assert loaded.trials is not None
        assert [t.hyperparameters for t in loaded.trials] == [t.hyperparameters for t in run.trials]
        assert [t.optimization_metric for t in loaded.trials] == ["MSE", "MSE"]
        np.testing.assert_allclose(loaded.trials[1].predictions, np.full(4, 1.0))

        skipped = RunResult.load(UPath(tmp_path) / "fold.npz", with_trials=False)
        assert skipped.trials is None
        np.testing.assert_allclose(skipped.predictions, run.predictions)
        np.testing.assert_array_equal(skipped.drug_ids, run.drug_ids)

    def test_drug_hyperparameters_and_the_drug_of_each_trial_round_trip(self, tmp_path) -> None:
        run = make_run_result(model_name="SingleDrugElasticNet", n_pairs=6)
        run.drug_hyperparameters = {"D_0": {"predictor.singleDrugElasticNet.alpha": 0.5}, "D_1": {}}
        run.trials = [_trial(0, "D_0"), _trial(1, "D_1")]

        loaded = _roundtrip(run, tmp_path)

        assert loaded.drug_hyperparameters == run.drug_hyperparameters
        assert loaded.trials is not None
        assert [trial.drug_id for trial in loaded.trials] == ["D_0", "D_1"]
        assert "Drug hyperparameters: 2 drugs" in repr(loaded)
        assert "Drug: D_0" in repr(loaded.trials[0])

    def test_empty_trial_list_is_not_serialized(self, tmp_path) -> None:
        run = make_run_result(split_mode="LDO")
        run.trials = []
        path = UPath(tmp_path) / "fold.npz"

        run.save(path)

        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["_metadata"]))
        assert meta["trials"] is None
        assert meta["identity"]["split_mode"] == "LDO"
        assert meta["identity"]["fold_id"] == "fold_0"

    def test_entity_ids_are_stored_as_strings(self, tmp_path) -> None:
        run = make_run_result(n_pairs=3)
        run.sample_ids = np.array([1, 2, 3])

        np.testing.assert_array_equal(_roundtrip(run, tmp_path).sample_ids, np.array(["1", "2", "3"]))

    def test_the_identity_is_stored_once_with_its_randomization_nested(self, tmp_path) -> None:
        run = make_run_result(fold_index=3, split_mode="LSO", randomization=("SVRC", "gene_expression"))
        path = UPath(tmp_path) / "fold.npz"

        run.save(path)

        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["_metadata"]))
        assert meta["identity"] == {
            "model_name": "ElasticNet",
            "dataset_name": "SyntheticDataset",
            "split_mode": "LSO",
            "fold_index": 3,
            "fold_id": "fold_3",
            "randomization": {
                "mode": "SVRC",
                "view": "gene_expression",
                "type": "permutation",
                "views": ["gene_expression"],
                "root_seed": 42,
                "effective_seed": 7,
            },
            "robustness_repeat": None,
            "measure": "LN_IC50",
            "test_study": None,
        }
        assert set(meta) == {
            "identity",
            "best_hyperparameters",
            "drug_hyperparameters",
            "metrics",
            "execution",
            "trials",
            "raw_metrics",
            "raw_per_drug_pearson",
        }

    def test_the_file_is_closed_after_load_and_after_save(self, tmp_path) -> None:
        path = UPath(tmp_path) / "fold.npz"
        make_run_result().save(path)
        RunResult.load(path)

        path.unlink()

        assert not path.exists()


class TestInternIds:
    def test_load_interns_and_stays_lossless_across_resaves(self, tmp_path) -> None:
        run = make_run_result(n_pairs=8, n_samples=3, n_drugs=2)
        first = UPath(tmp_path) / "a.npz"
        run.save(first)
        once = RunResult.load(first)
        once.save(UPath(tmp_path) / "b.npz")
        twice = RunResult.load(UPath(tmp_path) / "b.npz")

        assert once.sample_ids.dtype == object
        assert once.drug_ids.dtype == object
        assert len({id(value) for value in once.sample_ids}) == 3
        np.testing.assert_array_equal(once.sample_ids, run.sample_ids)
        np.testing.assert_array_equal(twice.drug_ids, run.drug_ids)


class TestMetricsTable:
    def test_one_row_per_run_indexed_by_model_and_fold_and_nan_for_a_missing_metric(self) -> None:
        table = metrics_table(
            [
                make_run_result(model_name="A", fold_index=0, metrics={"MSE": 0.2}),
                make_run_result(model_name="B", fold_index=1, metrics={"MSE": 0.4, "Pearson": 0.9}),
            ]
        )

        assert table.index.names == ["model", "fold_index"]
        assert list(table.index) == [("A", 0), ("B", 1)]
        assert list(table.columns) == ["MSE", "Pearson"]
        assert table.loc[("B", 1), "Pearson"] == 0.9
        assert np.isnan(table.loc[("A", 0), "Pearson"])

    def test_no_runs_give_an_empty_table_with_the_index_names(self) -> None:
        table = metrics_table([])

        assert table.empty
        assert table.index.names == ["model", "fold_index"]


class TestTrialResultRepr:
    def test_repr_lists_every_hyperparameter(self) -> None:
        trial = _trial(1)
        trial.hyperparameters = {"alpha": 0.5, "l1_ratio": 0.1}

        text = repr(trial)

        assert text.startswith("TrialResult")
        assert "alpha: 0.5" in text
        assert "l1_ratio: 0.1" in text

    def test_repr_marks_only_the_optimization_metric(self) -> None:
        trial = TrialResult({"alpha": 0.5}, {"MSE": 0.25, "Pearson": 0.75}, "MSE", np.zeros(3))

        lines = repr(trial).splitlines()

        assert "        MSE: 0.2500 *" in lines
        assert "        Pearson: 0.7500" in lines


class TestNormalizedAgainst:
    """``RunResult.normalized_against``: one run normalized against the reference model's run on its fold."""

    def test_treats_pairs_missing_from_the_reference_as_zero(self) -> None:
        reference = make_run_result(model_name=REFERENCE_MODEL, n_pairs=4, n_samples=2, n_drugs=2)
        other = make_run_result(model_name="ElasticNet", n_pairs=4, n_samples=2, n_drugs=2)
        other.sample_ids = np.array(["CL_0", "CL_9", "CL_0", "CL_9"])
        other.drug_ids = np.array(["D_0", "D_0", "D_1", "D_1"])

        run = other.normalized_against(reference)

        ref_by_pair = dict(
            zip(zip(reference.sample_ids, reference.drug_ids, strict=True), reference.predictions, strict=True)
        )
        offsets = [ref_by_pair.get(pair, 0.0) for pair in zip(other.sample_ids, other.drug_ids, strict=True)]
        np.testing.assert_allclose(run.predictions, other.predictions - np.array(offsets))

    def test_yields_no_metrics_when_every_pair_is_nan(self) -> None:
        other = make_run_result(model_name="ElasticNet", n_pairs=4)
        other.predictions = np.full(4, np.nan)

        assert other.normalized_against(make_run_result(model_name=REFERENCE_MODEL, n_pairs=4)).metrics == {}

    def test_carries_trials_over(self) -> None:
        other = make_run_result(model_name="ElasticNet", n_pairs=4)
        other.trials = [make_trial_result()]

        reference = make_run_result(model_name=REFERENCE_MODEL, n_pairs=4)
        run = other.normalized_against(reference)

        assert run.trials is not None
        assert run.trials[0].hyperparameters == {"alpha": 0.1}

    def test_normalizes_interned_id_arrays(self) -> None:
        reference = make_run_result(model_name=REFERENCE_MODEL, n_pairs=8)
        other = make_run_result(model_name="ElasticNet", n_pairs=8)
        for run in (reference, other):
            run.sample_ids = _intern_ids(run.sample_ids)
            run.drug_ids = _intern_ids(run.drug_ids)

        np.testing.assert_allclose(
            other.normalized_against(reference).predictions, other.predictions - reference.predictions
        )

    def test_a_duplicated_reference_pair_resolves_to_its_last_prediction(self) -> None:
        reference = make_run_result(model_name=REFERENCE_MODEL, n_pairs=2)
        reference.sample_ids = np.array(["CL_0", "CL_0"])
        reference.drug_ids = np.array(["D_0", "D_0"])
        reference.predictions = np.array([1.0, 5.0])
        other = make_run_result(model_name="ElasticNet", n_pairs=1)
        other.sample_ids = np.array(["CL_0"])
        other.drug_ids = np.array(["D_0"])
        other.predictions = other.ground_truth = np.array([7.0])

        np.testing.assert_allclose(other.normalized_against(reference).predictions, np.array([2.0]))


class TestPerGroupScore:
    def test_averages_the_defined_drugs_of_a_run(self):
        run = make_run_result(n_pairs=20, n_drugs=4)
        per_drug = [
            np.corrcoef(run.predictions[run.drug_ids == d], run.ground_truth[run.drug_ids == d])[0, 1]
            for d in np.unique(run.drug_ids)
        ]

        assert run.per_group_score("drug", "Pearson") == pytest.approx(np.mean(per_drug))

    def test_a_drug_with_a_constant_prediction_is_counted_as_zero(self):
        run = make_run_result(n_pairs=20, n_drugs=2)
        constant = run.drug_ids == "D_0"
        varying_score = run.per_group_score("drug", "Pearson")
        only_d1 = np.corrcoef(run.predictions[~constant], run.ground_truth[~constant])[0, 1]
        run.predictions = np.where(constant, 0.5, run.predictions)

        assert run.per_group_score("drug", "Pearson") == pytest.approx(only_d1 / 2)
        assert run.per_group_score("drug", "Pearson") != varying_score

    def test_a_run_without_a_defined_group_is_nan_and_an_unknown_grouping_is_rejected(self):
        assert np.isnan(make_run_result(n_pairs=1, n_drugs=1, n_samples=1).per_group_score("drug", "Pearson"))
        with pytest.raises(ValueError, match="Unknown grouping"):
            make_run_result().per_group_score("tissue", "Pearson")  # type: ignore[arg-type]


class TestNbytes:
    def test_counts_trial_predictions_and_interned_strings(self) -> None:
        run = make_run_result(n_pairs=8)
        without = run.nbytes
        run.trials = [make_trial_result(1000)]
        assert run.nbytes > without

        run = make_run_result(n_pairs=8)
        run.sample_ids = _intern_ids(run.sample_ids)
        run.drug_ids = _intern_ids(run.drug_ids)
        assert run.nbytes > run.predictions.nbytes + run.ground_truth.nbytes
