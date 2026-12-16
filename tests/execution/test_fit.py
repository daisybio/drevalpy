"""The single fit of :func:`drevalpy.execution._fit.fit`: training, transformation, tuning, seeding and tracking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

import drevalpy
from drevalpy import Tuning, run
from drevalpy.data import split
from drevalpy.data.splitters._folds import early_stopping_split
from drevalpy.errors import InvalidInputError, NaNPredictionError
from drevalpy.evaluation import Metric
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.models.response_transformation import get_response_transformation
from drevalpy.types.results.run import TrialResult
from tests._fake_wandb import FakeWandb, install_fake_wandb
from tests.execution._stub_model import FIT_MODULE, fold_with_val_pairs, train_responses


def _predictions(n_pairs: int, n_nan: int) -> np.ndarray:
    predictions = np.arange(n_pairs, dtype=float)
    predictions[:n_nan] = np.nan
    return predictions


class TestCheckNonFinitePredictions:
    def test_finite_predictions_pass_without_a_warning(self, caplog) -> None:
        with caplog.at_level("WARNING"):
            FIT_MODULE._check_non_finite_predictions("Model", _predictions(10, 0), np.zeros(10))

        assert caplog.messages == []

    def test_one_nan_prediction_is_warned_about(self, caplog) -> None:
        with caplog.at_level("WARNING"):
            FIT_MODULE._check_non_finite_predictions("Model", _predictions(100, 1), np.zeros(100))

        assert caplog.messages == ["Model: 1 of 100 test predictions are NaN or infinite and are excluded from scoring"]

    def test_infinite_predictions_count_like_nan(self, caplog) -> None:
        predictions = _predictions(100, 11)
        predictions[11:22] = [np.inf, -np.inf] * 5 + [np.inf]

        with (
            caplog.at_level("WARNING"),
            pytest.raises(NaNPredictionError, match="22 of 100 test predictions are NaN or"),
        ):
            FIT_MODULE._check_non_finite_predictions("Model", predictions, np.zeros(100))

    def test_the_maximum_share_is_still_scored_and_one_more_raises(self, caplog) -> None:
        FIT_MODULE._check_non_finite_predictions("Model", _predictions(100, 20), np.zeros(100))

        with caplog.at_level("WARNING"), pytest.raises(NaNPredictionError, match="21 of 100 test predictions are NaN"):
            FIT_MODULE._check_non_finite_predictions("Model", _predictions(100, 21), np.zeros(100))

    def test_pairs_without_a_finite_response_are_not_counted(self, caplog) -> None:
        ground_truth = np.zeros(10)
        ground_truth[:5] = np.nan

        with caplog.at_level("WARNING"):
            FIT_MODULE._check_non_finite_predictions("Model", _predictions(10, 6), ground_truth)

        assert caplog.messages == ["Model: 1 of 5 test predictions are NaN or infinite and are excluded from scoring"]

    def test_a_larger_share_scores_up_to_it_and_one_more_raises(self) -> None:
        FIT_MODULE._check_non_finite_predictions("Model", _predictions(100, 50), np.zeros(100), 0.5)

        with pytest.raises(NaNPredictionError, match="51 of 100 test predictions are NaN or infinite, more than 50%"):
            FIT_MODULE._check_non_finite_predictions("Model", _predictions(100, 51), np.zeros(100), 0.5)


class TestMaxNanPredictionShare:
    def test_unset_is_the_default_without_a_log_line(self, monkeypatch, caplog) -> None:
        monkeypatch.delenv("DREVALPY_MAX_NAN_PREDICTION_SHARE", raising=False)

        with caplog.at_level("INFO"):
            assert FIT_MODULE.max_nan_prediction_share() == FIT_MODULE.MAX_NAN_PREDICTION_SHARE

        assert caplog.messages == []

    def test_the_variable_sets_the_share_and_is_logged(self, monkeypatch, caplog) -> None:
        monkeypatch.setenv("DREVALPY_MAX_NAN_PREDICTION_SHARE", "0.5")

        with caplog.at_level("INFO"):
            assert FIT_MODULE.max_nan_prediction_share() == 0.5

        assert caplog.messages == [
            "DREVALPY_MAX_NAN_PREDICTION_SHARE: a run may have up to 50% of NaN or infinite test predictions "
            "(default 20%)"
        ]

    @pytest.mark.parametrize("value", ["1.5", "-0.1", "half"])
    def test_a_value_outside_0_to_1_raises(self, monkeypatch, value) -> None:
        from pydantic import ValidationError

        monkeypatch.setenv("DREVALPY_MAX_NAN_PREDICTION_SHARE", value)

        with pytest.raises(ValidationError, match="max_nan_prediction_share"):
            FIT_MODULE.max_nan_prediction_share()

    @pytest.mark.parametrize(("value", "expected"), [(None, 0.2), ("0.5", 0.5)])
    def test_the_run_records_the_share_that_applied(
        self, synthetic_dataset, folds, stub_model, monkeypatch, value, expected
    ) -> None:
        if value is None:
            monkeypatch.delenv("DREVALPY_MAX_NAN_PREDICTION_SHARE", raising=False)
        else:
            monkeypatch.setenv("DREVALPY_MAX_NAN_PREDICTION_SHARE", value)

        result = run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None)

        assert result.execution["max_nan_prediction_share"] == expected


class _NaNForBadModel(DRPModel):
    """A ``DRPModel`` that predicts NaN for every test pair when its spec is named ``Bad``."""

    def predict(self, dataset, scope, *, n_jobs=1):
        predictions = super().predict(dataset, scope, n_jobs=n_jobs)
        return np.full_like(predictions, np.nan) if self.name == "Bad" else predictions


@pytest.mark.slow
def test_experiment_records_a_nan_prediction_error_as_a_failure(synthetic_dataset, monkeypatch) -> None:
    monkeypatch.setattr(FIT_MODULE, "DRPModel", _NaNForBadModel)
    config = ModelSpec.from_name("NaivePredictor").config
    models = [ModelSpec("Bad", config), ModelSpec("Good", config)]

    result = drevalpy.experiment(models, synthetic_dataset, "LSO", tuning=None, n_splits=2)

    assert result.model_names == ["Good"]
    assert [(f.identity.model_name, f.error_type) for f in result.failures] == [
        ("Bad", "NaNPredictionError"),
        ("Bad", "NaNPredictionError"),
    ]


class TestTraining:
    def test_trains_on_train_val_and_predicts_on_test(self, synthetic_dataset, folds, stub_model) -> None:
        run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None)

        model = stub_model.instances[0]
        np.testing.assert_array_equal(model.train_calls[0]["scope"].mask, folds[0].train_val.mask)
        np.testing.assert_array_equal(model.predict_calls[0].mask, folds[0].test.mask)
        assert model.hyperparameters == dict(stub_model.recipe.hyperparameters)
        assert model.train_calls[0]["model_checkpoint_dir"]

    def test_a_run_without_a_valid_prediction_raises(self, synthetic_dataset, folds, stub_model) -> None:
        stub_model.prediction_value = float("nan")

        with pytest.raises(NaNPredictionError, match="test predictions are NaN"):
            run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None)

    @pytest.mark.parametrize(
        ("early_stopping", "n_val", "expects_scope"),
        [
            pytest.param(False, 4, False, id="unsupported"),
            pytest.param(True, 4, True, id="carved-out"),
        ],
    )
    def test_the_early_stopping_scope(
        self, synthetic_dataset, stub_model, early_stopping, n_val, expects_scope
    ) -> None:
        stub_model.early_stopping = early_stopping
        fold = fold_with_val_pairs(synthetic_dataset.response_matrix.shape, n_val)

        run(stub_model.recipe, synthetic_dataset, fold, tuning=None)

        scope = stub_model.instances[0].train_calls[0]["early_stopping_scope"]
        assert (scope is not None) is expects_scope
        if expects_scope:
            expected, _ = early_stopping_split(synthetic_dataset, fold, "LSO")
            np.testing.assert_array_equal(scope.mask, expected.mask)
            assert scope.mask.any()
            assert (scope.mask & ~fold.val.mask).sum() == 0

    def test_early_stopping_needs_two_validation_groups(self, synthetic_dataset, stub_model) -> None:
        stub_model.early_stopping = True
        fold = fold_with_val_pairs(synthetic_dataset.response_matrix.shape, 1)

        with pytest.raises(InvalidInputError, match="validation_ratio"):
            run(stub_model.recipe, synthetic_dataset, fold, tuning=None)
        assert stub_model.instances == []


class TestResponseTransformation:
    def test_the_model_gets_a_transformer_fitted_on_the_training_scope(
        self, synthetic_dataset, folds, stub_model
    ) -> None:
        """Regression: predictions were inverse-transformed but training stayed raw."""
        scaler = StandardScaler()

        run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None, response_transformation=scaler)

        handed = stub_model.instances[0].train_calls[0]["response_transformation"]
        assert float(handed.mean_[0]) == pytest.approx(float(train_responses(synthetic_dataset, folds[0]).mean()))
        assert not hasattr(scaler, "mean_")

    def test_predictions_are_mapped_back_to_the_response_scale(self, synthetic_dataset, folds, stub_model) -> None:
        result = run(
            stub_model.recipe,
            synthetic_dataset,
            folds[0],
            tuning=None,
            response_transformation=StandardScaler(),
        )

        raw = np.arange(len(folds[0].test.pairs), dtype=float)
        reference = StandardScaler().fit(train_responses(synthetic_dataset, folds[0]).reshape(-1, 1))
        np.testing.assert_allclose(result.predictions, reference.inverse_transform(raw.reshape(-1, 1)).ravel())

    def test_no_transformation_hands_the_model_nothing(self, synthetic_dataset, folds, stub_model) -> None:
        result = run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None)

        assert stub_model.instances[0].train_calls[0]["response_transformation"] is None
        np.testing.assert_array_equal(result.predictions, np.arange(len(folds[0].test.pairs), dtype=float))

    @pytest.mark.slow
    def test_the_normalization_reference_trains_on_the_untransformed_response(self, synthetic_dataset, folds) -> None:
        def predictions(name: str, transformation: Any) -> np.ndarray:
            spec = ModelSpec.from_name(name)
            return run(
                spec, synthetic_dataset, folds[0], tuning=None, response_transformation=transformation
            ).predictions

        drug_mean = get_response_transformation("drug_mean")
        np.testing.assert_array_equal(
            predictions("NaiveMeanEffectsPredictor", drug_mean), predictions("NaiveMeanEffectsPredictor", None)
        )
        assert not np.allclose(predictions("NaivePredictor", drug_mean), predictions("NaivePredictor", None))


class TestHyperparameterTuning:
    def test_trials_and_the_tuner_inputs(self, synthetic_dataset, folds, stub_model, monkeypatch) -> None:
        seen: dict[str, Any] = {}
        trials = [
            TrialResult({"predictor.elasticNet.alpha": 0.1}, {"RMSE": 1.0}, "RMSE", np.array([1.0, 2.0])),
            TrialResult({"predictor.elasticNet.alpha": 0.9}, {"RMSE": 2.0}, "RMSE", np.array([3.0, 4.0])),
        ]

        def fake_tune(spec, dataset, fold, **kwargs: Any):
            seen.update(kwargs, spec=spec, fold=fold, dataset=dataset)
            return spec.with_hyperparameters({"predictor.elasticNet.alpha": 0.1}), trials

        monkeypatch.setattr(FIT_MODULE, "tune_spec", fake_tune)

        result = run(
            stub_model.recipe,
            synthetic_dataset,
            folds[0],
            tuning=Tuning(metric=Metric.RMSE, n_trials=3, seed=11),
        )

        assert result.trials == trials
        assert result.best_hyperparameters["predictor.elasticNet.alpha"] == 0.1
        assert seen["spec"] is stub_model.recipe
        assert seen["dataset"] is synthetic_dataset
        assert seen["fold"].stopping is None
        np.testing.assert_array_equal(seen["fold"].train.mask, folds[0].train.mask)
        np.testing.assert_array_equal(seen["fold"].val.mask, folds[0].val.mask)
        assert (seen["tuning"], seen["seed"]) == (Tuning(metric=Metric.RMSE, n_trials=3, seed=11), 42)

    def test_given_hyperparameters_are_fitted_without_tuning(self, synthetic_dataset, folds, stub_model, tuner) -> None:
        spec_with_hparams = stub_model.recipe.with_hyperparameters(
            {"predictor.elasticNet.alpha": 7.5}, check_values=False
        )
        result = run(
            spec_with_hparams,
            synthetic_dataset,
            folds[0],
            tuning=None,
            seed=42,
        )

        assert tuner["tuning"] is None
        assert tuner["spec"].hyperparameters["predictor.elasticNet.alpha"] == 7.5
        assert result.execution["tuning"] is None

    @pytest.mark.slow
    def test_the_best_hyperparameters_of_a_tuned_run_refit_the_same_model(self, synthetic_dataset, folds) -> None:
        # Trial 0 is the spec's own value; a strong alpha makes it lose, so the best values differ from the spec's.
        spec = ModelSpec.from_name("ElasticNet").with_hyperparameters({"alpha": 1e6}, check_values=False)
        tuned = run(spec, synthetic_dataset, folds[0], tuning=Tuning(n_trials=3))
        assert tuned.best_hyperparameters != dict(spec.hyperparameters)

        refit = run(
            spec.with_hyperparameters(tuned.best_hyperparameters, check_values=False),
            synthetic_dataset,
            folds[0],
            tuning=None,
            seed=42,
        )

        assert refit.trials is None
        assert refit.best_hyperparameters == tuned.best_hyperparameters
        np.testing.assert_array_equal(refit.predictions, tuned.predictions)

    @pytest.mark.slow
    def test_a_single_drug_model_refits_every_drug_with_its_own_tuned_values(self, synthetic_dataset) -> None:
        fold = split(synthetic_dataset, "LPO", n_splits=2)[0]
        spec = ModelSpec.from_name("SingleDrugElasticNet")
        tuned = run(spec, synthetic_dataset, fold, tuning=Tuning(n_trials=2))
        assert tuned.drug_hyperparameters
        assert tuned.best_hyperparameters == dict(spec.hyperparameters)

        refit = run(
            spec.with_drug_hyperparameters(tuned.drug_hyperparameters), synthetic_dataset, fold, tuning=None, seed=42
        )

        assert refit.drug_hyperparameters == tuned.drug_hyperparameters
        np.testing.assert_array_equal(refit.predictions, tuned.predictions)

    def test_early_stopping_narrows_the_validation_scope_handed_to_the_tuner(
        self, synthetic_dataset, stub_model, tuner
    ) -> None:
        stub_model.early_stopping = True
        fold = split(synthetic_dataset, "LSO", n_splits=2, validation_ratio=0.3)[0]

        run(stub_model.recipe, synthetic_dataset, fold, tuning=Tuning())

        es_expected, val_expected = early_stopping_split(synthetic_dataset, fold, "LSO")
        np.testing.assert_array_equal(tuner["fold"].stopping.mask, es_expected.mask)
        np.testing.assert_array_equal(tuner["fold"].val.mask, val_expected.mask)


@pytest.mark.parametrize("enable_tuning", [False, True])
def test_final_fit_excludes_stopping_holdout_and_transforms_training_only(
    stub_model, synthetic_dataset, monkeypatch, enable_tuning
):
    stub_model.early_stopping = True
    fold = fold_with_val_pairs(synthetic_dataset.response_matrix.shape, 8)
    es, val = early_stopping_split(synthetic_dataset, fold, "LSO")
    seen = []

    def tune(spec, dataset, fold, **kwargs):
        seen.append({**kwargs, "fold": fold})
        return spec, []

    monkeypatch.setattr(FIT_MODULE, "tune_spec", tune)
    run(
        stub_model.recipe,
        synthetic_dataset,
        fold,
        tuning=Tuning() if enable_tuning else None,
        response_transformation=StandardScaler(),
    )
    call = stub_model.instances[-1].train_calls[0]
    assert not (call["scope"].mask & es.mask).any()
    assert call["scope"] == fold.train | val
    assert call["early_stopping_scope"] == es
    pairs = call["scope"].pairs
    expected = synthetic_dataset.response_matrix[pairs[:, 0], pairs[:, 1]]
    np.testing.assert_allclose(call["response_transformation"].mean_, [np.nanmean(expected.astype(float))])
    if enable_tuning:
        assert seen[0]["fold"].stopping == es
        assert seen[0]["fold"].val == val
        assert seen[0]["fold"].train == fold.train


class TestSeeding:
    @pytest.fixture
    def seeded(self, monkeypatch: pytest.MonkeyPatch) -> list[int]:
        calls: list[int] = []
        monkeypatch.setattr(FIT_MODULE, "seed_everything", calls.append)
        return calls

    def test_the_final_fit_is_seeded_from_the_identity_and_recorded(
        self, synthetic_dataset, folds, stub_model, seeded
    ) -> None:
        first = run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None, seed=3)
        run(stub_model.recipe, synthetic_dataset, folds[1], tuning=None, seed=3)
        run(stub_model.recipe, synthetic_dataset, folds[0], tuning=None, seed=3)

        # Each run seeds before tuning and again before the final fit, with the same seed.
        assert len(seeded) == 6
        assert seeded[0::2] == seeded[1::2]
        assert seeded[0] == seeded[4]
        assert seeded[0] != seeded[2]
        assert first.execution["seed"] == 3

    def test_tuning_and_the_final_fit_are_both_seeded_and_the_sampler_defaults_to_the_seed(
        self, synthetic_dataset, folds, stub_model, seeded, monkeypatch
    ) -> None:
        sampler_states: list[int] = []

        def fake_tune(spec, dataset, fold, **kwargs: Any):
            sampler_states.append(kwargs["tuning"].sampler_seed(kwargs["seed"]))
            return spec.with_hyperparameters({"predictor.elasticNet.alpha": 0.2}), []

        monkeypatch.setattr(FIT_MODULE, "tune_spec", fake_tune)

        run(stub_model.recipe, synthetic_dataset, folds[0], seed=8, tuning=Tuning())
        run(stub_model.recipe, synthetic_dataset, folds[0], seed=8, tuning=Tuning(seed=2))

        assert sampler_states == [8, 2]
        assert len(seeded) == 4
        assert seeded[0] == seeded[1]


@pytest.mark.slow
def test_neural_predictions_follow_the_seed(synthetic_dataset) -> None:
    fold = split(synthetic_dataset, "LSO", n_splits=2, validation_ratio=0.3)[0]
    spec = ModelSpec.from_name("SimpleNeuralNetwork").with_hyperparameters(
        {"units_per_layer": [4, 4], "max_epochs": 2, "batch_size": 8}, check_values=False
    )

    def predict(seed: int) -> np.ndarray:
        torch.manual_seed(np.random.randint(0, 2**31))  # dirty the global RNGs so only ``seed`` can explain equality
        return run(spec, synthetic_dataset, fold, tuning=None, seed=seed).predictions

    first = predict(1)

    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, predict(1))
    assert not np.array_equal(first, predict(2))


@pytest.mark.slow
class TestWandbTracking:
    @pytest.fixture
    def fake_wandb(self, monkeypatch: pytest.MonkeyPatch) -> FakeWandb:
        return install_fake_wandb(monkeypatch)

    def test_trials_and_the_final_fit_each_get_a_run(self, synthetic_dataset, fake_wandb: FakeWandb) -> None:
        fold = split(synthetic_dataset, "LSO", n_splits=2)[1]

        result = run(
            ModelSpec.from_name("ElasticNet"), synthetic_dataset, fold, tuning=Tuning(n_trials=2), wandb_project="proj"
        )

        assert fake_wandb.run_names() == [
            "ElasticNet_split1_trial0",
            "ElasticNet_split1_trial1",
            "ElasticNet_split1_final",
        ]
        final = fake_wandb.runs[-1]
        assert final.project == "proj"
        assert final.tags == ["ElasticNet", "LSO", synthetic_dataset.name, "final"]
        assert final.config["model_name"] == "ElasticNet"
        assert final.config["dataset"] == synthetic_dataset.name
        assert final.config["split_mode"] == "LSO"
        assert final.config["fold_index"] == 1
        assert final.config["hyperparameter_tuning"] is True
        assert final.config.items() >= result.best_hyperparameters.items()
        assert final.summary == {f"test_{key}": value for key, value in result.metrics.items()}
        assert all(run.finished and run.exit_code is None for run in fake_wandb.runs)
        assert fake_wandb.runs[0].config["fold_index"] == 1
        assert [run.tags for run in fake_wandb.runs[:2]] == [["ElasticNet", "LSO", synthetic_dataset.name, "trial"]] * 2

    def test_without_tuning_only_the_final_run_exists(self, synthetic_dataset, fake_wandb: FakeWandb) -> None:
        fold = split(synthetic_dataset, "LSO", n_splits=2)[0]

        run(ModelSpec.from_name("ElasticNet"), synthetic_dataset, fold, tuning=None, wandb_project="p")

        assert fake_wandb.run_names() == ["ElasticNet_split0_final"]
        assert fake_wandb.runs[0].config["hyperparameter_tuning"] is False

    def test_a_failing_final_fit_marks_its_run_failed(
        self, synthetic_dataset, fake_wandb: FakeWandb, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fold = split(synthetic_dataset, "LSO", n_splits=2)[0]

        def explode(self, *args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(DRPModel, "train", explode)

        with pytest.raises(RuntimeError, match="boom"):
            run(
                ModelSpec.from_name("ElasticNet"),
                synthetic_dataset,
                fold,
                tuning=None,
                wandb_project="p",
            )

        assert fake_wandb.runs[0].exit_code == 1
