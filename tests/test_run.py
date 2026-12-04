"""Tests for the single model + single fold execution unit (:func:`drevalpy.run`)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import drevalpy
from drevalpy import Tuning, robustness, run
from drevalpy.data import split
from drevalpy.errors import InvalidInputError
from drevalpy.evaluation import Metric
from drevalpy.models import ModelSpec
from drevalpy.registry.splitter import SplitValidationError
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.results.run import RunResult
from tests.execution._stub_model import fold_with_val_pairs
from tests.synthetic.results import make_randomization


def test_end_to_end_with_a_real_model(synthetic_dataset) -> None:
    fold = split(synthetic_dataset, "LSO", n_splits=2)[0]
    result = run(ModelSpec.from_name("ElasticNet"), synthetic_dataset, fold, tuning=None)
    pairs = fold.test.pairs

    assert isinstance(result, RunResult)
    assert (result.identity.model_name, result.identity.dataset_name) == ("ElasticNet", synthetic_dataset.name)
    assert len(result.predictions) == len(result.ground_truth) == len(pairs)
    assert np.isfinite(result.predictions).all()
    assert set(result.metrics) == set(Metric)
    assert result.best_hyperparameters == dict(ModelSpec.from_name("ElasticNet").hyperparameters)
    assert result.trials is None
    np.testing.assert_array_equal(result.sample_ids, synthetic_dataset.sample_ids[pairs[:, 0]])
    np.testing.assert_array_equal(result.drug_ids, synthetic_dataset.drug_ids[pairs[:, 1]])
    expected = synthetic_dataset.response_matrix[pairs[:, 0], pairs[:, 1]]
    np.testing.assert_allclose(result.ground_truth, expected, equal_nan=True)


def test_accepts_model_name_as_string(synthetic_dataset) -> None:
    fold = split(synthetic_dataset, "LSO", n_splits=2)[0]

    result = run("ElasticNet", synthetic_dataset, fold, tuning=None)

    assert result.identity.model_name == "ElasticNet"
    assert isinstance(result, RunResult)


class TestFoldIdentity:
    def test_the_identity_is_that_of_the_fold(self, synthetic_dataset, folds, stub_model) -> None:
        result = run(stub_model.recipe, synthetic_dataset, folds[1], tuning=None)

        identity = result.identity
        assert identity.split_mode == folds[1].split_mode
        assert identity.fold_index == folds[1].fold_index
        assert identity.fold_id == folds[1].digest
        assert "scopes" in result.execution

    def test_a_fold_without_a_record_has_the_default_identity(self, synthetic_dataset, stub_model) -> None:
        shape = synthetic_dataset.response_matrix.shape
        fold = Fold(
            train=SelectionMask(np.eye(*shape, dtype=bool)),
            test=SelectionMask(np.flipud(np.eye(*shape, dtype=bool))),
            val=SelectionMask(np.zeros(shape, dtype=bool)),
        )

        result = run(stub_model.recipe, synthetic_dataset, fold, tuning=None)

        identity = result.identity
        assert (identity.split_mode, identity.fold_index, identity.fold_id) == ("", 0, fold.digest)

    def test_the_dataset_randomization_is_propagated(self, synthetic_dataset, folds, stub_model) -> None:
        test = make_randomization()
        randomized = synthetic_dataset.with_randomization(test)

        result = run(stub_model.recipe, randomized, folds[0], tuning=None)

        assert result.identity.randomization == test


@pytest.mark.parametrize("defect", ["shape", "pair_overlap", "entity_overlap"])
def test_direct_folds_are_validated_before_training(stub_model, synthetic_dataset, defect):
    fold = fold_with_val_pairs(synthetic_dataset.response_matrix.shape, 4)
    if defect == "shape":
        fold = replace(fold, test=SelectionMask(np.zeros((1, 1), dtype=bool)))
    elif defect == "pair_overlap":
        fold = replace(fold, test=SelectionMask(fold.train.mask.copy()))
    else:
        train, test = fold.train.mask.copy(), fold.test.mask.copy()
        train[0, 0], test[0, 0] = False, True
        fold = replace(fold, train=SelectionMask(train), test=SelectionMask(test))

    with pytest.raises(SplitValidationError):
        run(stub_model.recipe, synthetic_dataset, fold, tuning=None)
    assert stub_model.instances == []


class TestNJobs:
    def test_it_reaches_the_final_fit_and_the_tuner_but_not_the_result(
        self, synthetic_dataset, folds, stub_model, tuner
    ) -> None:
        one = run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None)
        two = run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None, n_jobs=3)
        run(stub_model.recipe, synthetic_dataset, folds[0], tuning=Tuning(), n_jobs=2)

        assert [call.train_calls[0]["n_jobs"] for call in stub_model.instances] == [1, 3, 2]
        assert tuner["n_jobs"] == 2
        assert one.execution == two.execution

    @pytest.mark.parametrize("n_jobs", [0, -2])
    def test_an_unusable_count_is_rejected_before_any_fit(self, synthetic_dataset, folds, stub_model, n_jobs) -> None:
        with pytest.raises(InvalidInputError, match="n_jobs"):
            run(stub_model.recipe, synthetic_dataset, folds[0], n_jobs=n_jobs)

        assert stub_model.instances == []


class TestStressTestRuns:
    """``run(original=...)``: a stress-test run reuses the best hyperparameters of its original run."""

    ORIGINAL_ALPHA = {"predictor.elasticNet.alpha": 0.2}

    @pytest.fixture
    def original(self, synthetic_dataset, folds, stub_model, tuner) -> RunResult:
        return run(stub_model.recipe, synthetic_dataset, folds[0], tuning=Tuning())

    def test_the_hyperparameters_of_the_original_reach_the_fit_and_nothing_is_tuned(
        self, synthetic_dataset, folds, stub_model, tuner, original
    ) -> None:
        copy = robustness(folds[0], 1)[0]
        assert original.best_hyperparameters.items() >= self.ORIGINAL_ALPHA.items()

        result = run(stub_model.recipe, synthetic_dataset, copy, original=original, tuning=None)

        assert tuner["tuning"] is None
        assert stub_model.instances[-1].hyperparameters == original.best_hyperparameters
        assert result.best_hyperparameters == original.best_hyperparameters
        assert result.trials is None
        assert result.identity.robustness_repeat == 0

    def test_a_tuning_together_with_an_original_is_refused(
        self, synthetic_dataset, folds, stub_model, original
    ) -> None:
        with pytest.raises(InvalidInputError, match="tuning=None"):
            run(stub_model.recipe, synthetic_dataset, folds[0], original=original)

    @pytest.mark.parametrize(
        ("change", "field"),
        [
            ({"model_name": "Other"}, "model_name"),
            ({"fold_index": 3}, "fold_index"),
            ({"fold_id": "other"}, "fold_id"),
            ({"split_mode": "LDO"}, "split_mode"),
            ({"randomization": make_randomization()}, "randomization"),
            ({"robustness_repeat": 0}, "robustness_repeat"),
        ],
    )
    def test_an_original_that_is_not_the_original_run_of_the_fold_is_refused(
        self, synthetic_dataset, folds, stub_model, original, change, field
    ) -> None:
        with pytest.raises(InvalidInputError, match=f"its {field} is"):
            run(
                stub_model.recipe,
                synthetic_dataset,
                folds[0],
                original=replace(original, identity=replace(original.identity, **change)),
                tuning=None,
            )

    @pytest.mark.slow
    def test_a_single_drug_model_reuses_the_drug_hyperparameters_of_the_original(self, synthetic_dataset) -> None:
        fold = split(synthetic_dataset, "LPO", n_splits=2)[0]
        original = run("SingleDrugElasticNet", synthetic_dataset, fold, tuning=Tuning(n_trials=1))

        result = run("SingleDrugElasticNet", synthetic_dataset, robustness(fold, 1)[0], original=original, tuning=None)

        assert original.drug_hyperparameters
        assert result.drug_hyperparameters == original.drug_hyperparameters
        assert result.best_hyperparameters == original.best_hyperparameters

    @pytest.mark.slow
    def test_a_robustness_run_matches_the_one_of_an_experiment(self, synthetic_dataset) -> None:
        tuning = Tuning(n_trials=2)
        experiment = drevalpy.experiment(
            ["ElasticNet"], synthetic_dataset, "LSO", n_splits=2, robustness_repeats=1, tuning=tuning
        )
        runs = experiment.models[0].runs
        original = next(r for r in runs if r.identity.fold_index == 0 and r.identity.robustness_repeat is None)
        expected = next(r for r in runs if r.identity.fold_index == 0 and r.identity.robustness_repeat == 0)
        fold = split(synthetic_dataset, "LSO", n_splits=2, seed=42)[0]

        result = run("ElasticNet", synthetic_dataset, robustness(fold, 1)[0], original=original, tuning=None)

        assert result.best_hyperparameters == original.best_hyperparameters
        np.testing.assert_array_equal(result.predictions, expected.predictions)
        np.testing.assert_array_equal(result.sample_ids, expected.sample_ids)
        assert result.metrics == expected.metrics
