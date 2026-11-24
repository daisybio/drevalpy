"""Tests for the single model + single fold execution unit (:func:`drevalpy.run`)."""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

import drevalpy
from drevalpy import Tuning, robustness, run
from drevalpy.data import split
from drevalpy.data.splitters._folds import early_stopping_split
from drevalpy.errors import InvalidInputError, NaNPredictionError
from drevalpy.evaluation import Metric
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.models.response_transformation import get_response_transformation
from drevalpy.registry.splitter import SplitValidationError
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.results.run import RunResult, TrialResult
from tests._fake_wandb import FakeWandb, install_fake_wandb

FIT_MODULE = importlib.import_module("drevalpy.execution._fit")


class _StubModel(DRPModel):
    """A ``DRPModel`` that records what ``single`` hands it and predicts ``0..n-1`` (or a constant)."""

    early_stopping: bool = False
    instances: list[_StubModel] = []  # plain class-level config
    prediction_value: float | None = None

    def __init__(self, spec, hyperparameters=None, *, check_values=True, response_transformation=None) -> None:
        super().__init__(
            spec, hyperparameters, check_values=check_values, response_transformation=response_transformation
        )
        self.train_calls = []
        self.predict_calls = []
        type(self).instances.append(self)

    def train(self, dataset, scope, *, early_stopping_scope=None, model_checkpoint_dir="checkpoints", n_jobs=1):
        super().train(
            dataset,
            scope,
            early_stopping_scope=early_stopping_scope,
            model_checkpoint_dir=model_checkpoint_dir,
            n_jobs=n_jobs,
        )
        self.train_calls.append(
            {
                "scope": scope,
                "early_stopping_scope": early_stopping_scope,
                "model_checkpoint_dir": model_checkpoint_dir,
                "n_jobs": n_jobs,
                "response_transformation": self._fitted_response_transformation,
            }
        )

        def fake_prediction(batch):
            if self.prediction_value is None:
                return np.arange(len(batch), dtype=float)
            return np.full(len(batch), self.prediction_value, dtype=float)

        self._predictor._predict = fake_prediction

    def predict(self, dataset, scope):
        self.predict_calls.append(scope)
        return super().predict(dataset, scope)


@pytest.fixture
def stub_model(monkeypatch):
    cls = type("_FreshStubModel", (_StubModel,), {"instances": []})
    cls.recipe = ModelSpec("StubModel", ModelSpec.from_name("ElasticNet").config)
    monkeypatch.setattr(FIT_MODULE, "DRPModel", cls)
    monkeypatch.setattr(ModelSpec, "supports_early_stopping", property(lambda spec: cls.early_stopping))
    return cls


@pytest.fixture
def folds(synthetic_dataset) -> list[Fold]:
    return split(synthetic_dataset, "LSO", n_splits=2)


@pytest.fixture
def tuner(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace ``hpam_tune``; the kwargs of its last call are collected in the returned dict."""
    seen: dict[str, Any] = {}

    def fake_tune(spec, dataset, fold, **kwargs: Any):
        seen.update(kwargs, spec=spec, fold=fold, dataset=dataset)
        return spec.with_hyperparameters({"predictor.elasticNet.alpha": 0.2}), []

    monkeypatch.setattr(FIT_MODULE, "hpam_tune", fake_tune)
    return seen


def _fold_with_val_pairs(shape: tuple[int, int], n_val: int) -> Fold:
    """Return an LSO fold whose validation set is one pair of each of *n_val* samples."""
    train = np.zeros(shape, dtype=bool)
    test = np.zeros(shape, dtype=bool)
    val = np.zeros(shape, dtype=bool)
    train[:2, :] = True
    test[2, :] = True
    val[3 : 3 + n_val, 0] = True
    return Fold(
        train=SelectionMask(train),
        test=SelectionMask(test),
        val=SelectionMask(val),
        metadata={"split_mode": "LSO", "fold_index": 0, "fold_id": "abc123"},
    )


def _train_responses(dataset, fold: Fold) -> np.ndarray:
    pairs = fold.train_val.pairs
    responses = dataset.response_matrix[pairs[:, 0], pairs[:, 1]]
    return responses[~np.isnan(responses)]


def test_end_to_end_with_a_real_model(synthetic_dataset) -> None:
    fold = split(synthetic_dataset, "LSO", n_splits=2)[0]
    result = run(ModelSpec.from_name("ElasticNet"), synthetic_dataset, fold, tuning=None)
    pairs = fold.test.pairs

    assert isinstance(result, RunResult)
    assert (result.model_name, result.dataset_name) == ("ElasticNet", synthetic_dataset.name)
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

    assert result.model_name == "ElasticNet"
    assert isinstance(result, RunResult)


class TestFoldMetadata:
    def test_fold_metadata_is_copied_not_aliased(self, synthetic_dataset, folds, stub_model) -> None:
        result = run(stub_model.recipe, synthetic_dataset, folds[1], tuning=None)

        assert result.split_mode == folds[1].metadata["split_mode"]
        assert result.fold_index == folds[1].metadata["fold_index"]
        assert result.fold_id == folds[1].metadata["fold_id"]
        assert {key: result.fold_metadata[key] for key in folds[1].metadata} == folds[1].metadata
        assert "execution" in result.fold_metadata
        result.fold_metadata["injected"] = "value"
        assert "injected" not in folds[1].metadata

    def test_absent_metadata_falls_back_to_defaults(self, synthetic_dataset, stub_model) -> None:
        shape = synthetic_dataset.response_matrix.shape
        fold = Fold(
            train=SelectionMask(np.eye(*shape, dtype=bool)),
            test=SelectionMask(np.flipud(np.eye(*shape, dtype=bool))),
            val=SelectionMask(np.zeros(shape, dtype=bool)),
        )

        result = run(stub_model.recipe, synthetic_dataset, fold, tuning=None)

        assert (result.split_mode, result.fold_index, result.fold_id) == ("", 0, "")

    def test_the_dataset_randomization_tag_is_propagated(self, synthetic_dataset, folds, stub_model) -> None:
        randomized = synthetic_dataset.with_randomized_views(
            ["gene_expression"], random_state=0, randomization=("SVRC", "gene_expression")
        )

        result = run(stub_model.recipe, randomized, folds[0], tuning=None)

        assert result.randomization == ("SVRC", "gene_expression")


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
            pytest.param(False, 1, False, id="unsupported-single-val-sample"),
            pytest.param(True, 4, True, id="carved-out"),
        ],
    )
    def test_the_early_stopping_scope(
        self, synthetic_dataset, stub_model, early_stopping, n_val, expects_scope
    ) -> None:
        stub_model.early_stopping = early_stopping
        fold = _fold_with_val_pairs(synthetic_dataset.response_matrix.shape, n_val)

        run(stub_model.recipe, synthetic_dataset, fold, tuning=None)

        scope = stub_model.instances[0].train_calls[0]["early_stopping_scope"]
        assert (scope is not None) is expects_scope
        if expects_scope:
            expected, _ = early_stopping_split(synthetic_dataset, fold, "LSO")
            np.testing.assert_array_equal(scope.mask, expected.mask)
            assert scope.mask.any()
            assert (scope.mask & ~fold.val.mask).sum() == 0

    @pytest.mark.parametrize("n_val", [1, 0], ids=["single-val-sample", "no-val-pairs"])
    def test_early_stopping_needs_two_validation_groups(self, synthetic_dataset, stub_model, n_val) -> None:
        stub_model.early_stopping = True
        fold = _fold_with_val_pairs(synthetic_dataset.response_matrix.shape, n_val)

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
        assert float(handed.mean_[0]) == pytest.approx(float(_train_responses(synthetic_dataset, folds[0]).mean()))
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
        reference = StandardScaler().fit(_train_responses(synthetic_dataset, folds[0]).reshape(-1, 1))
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

        monkeypatch.setattr(FIT_MODULE, "hpam_tune", fake_tune)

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
        assert (seen["tuning"], seen["seed"]) == (Tuning(Metric.RMSE, n_trials=3, seed=11), 42)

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
        assert result.fold_metadata["execution"]["hpo"] is None

    @pytest.mark.slow
    def test_the_best_hyperparameters_of_a_tuned_run_refit_the_same_model(self, synthetic_dataset, folds) -> None:
        spec = ModelSpec.from_name("ElasticNet")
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
    fold = _fold_with_val_pairs(synthetic_dataset.response_matrix.shape, 8)
    es, val = early_stopping_split(synthetic_dataset, fold, "LSO")
    seen = []

    def tune(spec, dataset, fold, **kwargs):
        seen.append({**kwargs, "fold": fold})
        return spec, []

    monkeypatch.setattr(FIT_MODULE, "hpam_tune", tune)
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


@pytest.mark.parametrize("defect", ["shape", "pair_overlap", "entity_overlap"])
def test_direct_folds_are_validated_before_training(stub_model, synthetic_dataset, defect):
    fold = _fold_with_val_pairs(synthetic_dataset.response_matrix.shape, 4)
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
        assert one.fold_metadata == two.fold_metadata

    @pytest.mark.parametrize("n_jobs", [0, -2])
    def test_an_unusable_count_is_rejected_before_any_fit(self, synthetic_dataset, folds, stub_model, n_jobs) -> None:
        with pytest.raises(InvalidInputError, match="n_jobs"):
            run(stub_model.recipe, synthetic_dataset, folds[0], n_jobs=n_jobs)

        assert stub_model.instances == []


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
        assert first.fold_metadata["execution"]["seed"] == 3

    def test_hpo_and_the_final_fit_are_both_seeded_and_the_sampler_defaults_to_the_seed(
        self, synthetic_dataset, folds, stub_model, seeded, monkeypatch
    ) -> None:
        sampler_states: list[int] = []

        def fake_tune(spec, dataset, fold, **kwargs: Any):
            sampler_states.append(kwargs["tuning"].sampler_seed(kwargs["seed"]))
            return spec.with_hyperparameters({"predictor.elasticNet.alpha": 0.2}), []

        monkeypatch.setattr(FIT_MODULE, "hpam_tune", fake_tune)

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

    @pytest.mark.parametrize("project", ["p", None])
    def test_without_tuning_only_the_final_run_exists_and_without_a_project_nothing_is_tracked(
        self, synthetic_dataset, fake_wandb: FakeWandb, project
    ) -> None:
        fold = split(synthetic_dataset, "LSO", n_splits=2)[0]

        run(
            ModelSpec.from_name("ElasticNet"),
            synthetic_dataset,
            fold,
            tuning=None,
            wandb_project=project,
        )

        if project is None:
            assert fake_wandb.runs == []
        else:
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
        assert result.robustness_repeat == 0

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
            ({"randomization": ("SVRC", "gene_expression")}, "randomization"),
            ({"fold_metadata": {"robustness_repeat": 0}}, "robustness_repeat"),
        ],
    )
    def test_an_original_that_is_not_the_original_run_of_the_fold_is_refused(
        self, synthetic_dataset, folds, stub_model, original, change, field
    ) -> None:
        with pytest.raises(InvalidInputError, match=f"its {field} is"):
            run(stub_model.recipe, synthetic_dataset, folds[0], original=replace(original, **change), tuning=None)

    @pytest.mark.slow
    def test_a_robustness_run_matches_the_one_of_an_experiment(self, synthetic_dataset) -> None:
        tuning = Tuning(n_trials=2)
        experiment = drevalpy.experiment(
            ["ElasticNet"], synthetic_dataset, "LSO", n_splits=2, robustness_repeats=1, tuning=tuning
        )
        runs = experiment.models[0].runs
        original = next(r for r in runs if r.fold_index == 0 and r.robustness_repeat is None)
        expected = next(r for r in runs if r.fold_index == 0 and r.robustness_repeat == 0)
        fold = split(synthetic_dataset, "LSO", n_splits=2, seed=42)[0]

        result = run("ElasticNet", synthetic_dataset, robustness(fold, 1)[0], original=original, tuning=None)

        assert result.best_hyperparameters == original.best_hyperparameters
        np.testing.assert_array_equal(result.predictions, expected.predictions)
        np.testing.assert_array_equal(result.sample_ids, expected.sample_ids)
        assert result.metrics == expected.metrics
