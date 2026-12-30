"""Tests for the final model (:mod:`drevalpy._final_model`) and predicting a dataset (:mod:`drevalpy._predict`)."""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from upath import UPath

import drevalpy
from drevalpy import Tuning, predict
from drevalpy.data import CurveQuality, synthetic
from drevalpy.data.splitters._folds import validation_split
from drevalpy.errors import InvalidInputError, UnknownNameError
from drevalpy.evaluation import Metric, evaluate
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.registry.splitter import register, splitter_registry
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.enums import EarlyStopping
from drevalpy.types.results.run import RunResult
from tests._fake_dataset import FakeResponseDataset

FINAL_MODEL_MODULE = importlib.import_module("drevalpy._final_model")
FIT_MODULE = importlib.import_module("drevalpy.execution._fit")

RESOLVE_MODULE = importlib.import_module("drevalpy.data._resolve")


class _RecordingModel(DRPModel):
    """A ``DRPModel`` that records the scopes of its fit and fits nothing."""

    fits: list[dict[str, Any]] = []  # plain class-level log, reset by the fixture

    def train(
        self, dataset, scope, *, early_stopping_scope=None, unlabelled_scope=None, model_checkpoint_dir=None, n_jobs=1
    ) -> None:
        type(self).fits.append({"scope": scope, "early_stopping_scope": early_stopping_scope, "n_jobs": n_jobs})


@pytest.fixture
def recorded_fits(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    cls = type("_FreshRecordingModel", (_RecordingModel,), {"fits": []})
    monkeypatch.setattr(FIT_MODULE, "DRPModel", cls)
    return cls.fits


@pytest.fixture
def tuner(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_tune(spec, dataset, fold, **kwargs: Any) -> tuple[ModelSpec, list]:
        seen.update(kwargs, spec=spec, fold=fold)
        return spec.with_hyperparameters({"alpha": 0.5}), []

    monkeypatch.setattr(FIT_MODULE, "tune_spec", fake_tune)
    return seen


def _observed(dataset) -> np.ndarray:
    return np.isfinite(dataset.response_matrix)


def test_a_real_model_is_fitted_and_predicts_every_pair(synthetic_dataset) -> None:
    fitted = drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=None)
    scope = SelectionMask(_observed(synthetic_dataset))

    predictions = fitted.predict(synthetic_dataset, scope)

    assert drevalpy.final_model is FINAL_MODEL_MODULE.final_model
    assert fitted.name == "ElasticNet"
    assert fitted.hyperparameters == dict(ModelSpec.from_name("ElasticNet").hyperparameters)
    assert predictions.shape == (len(scope),)
    assert np.isfinite(predictions).all()
    again = drevalpy.final_model(ModelSpec.from_name("ElasticNet"), synthetic_dataset, tuning=None, seed=42)
    np.testing.assert_array_equal(again.predict(synthetic_dataset, scope), predictions)


def test_a_single_drug_model_fits_an_estimator_for_every_drug(synthetic_dataset) -> None:
    fitted = drevalpy.final_model("SingleDrugElasticNet", synthetic_dataset, tuning=None)
    scope = SelectionMask(_observed(synthetic_dataset))

    assert set(fitted._predictor._models) == {str(drug) for drug in synthetic_dataset.drug_ids}
    assert np.isfinite(fitted.predict(synthetic_dataset, scope)).all()


def test_the_response_transformation_is_fitted_on_a_copy_and_inverted_when_predicting(synthetic_dataset) -> None:
    prototype = StandardScaler()
    fitted = drevalpy.final_model("NaivePredictor", synthetic_dataset, tuning=None, response_transformation=prototype)

    predictions = fitted.predict(synthetic_dataset, SelectionMask(_observed(synthetic_dataset)))

    np.testing.assert_allclose(predictions, np.nanmean(synthetic_dataset.response_matrix), atol=0.05)
    assert hasattr(fitted._fitted_response_transformation, "mean_")
    assert not hasattr(prototype, "mean_")


def test_the_normalization_reference_trains_on_the_untransformed_response(synthetic_dataset) -> None:
    fitted = drevalpy.final_model(
        "NaiveMeanEffectsPredictor", synthetic_dataset, tuning=None, response_transformation=StandardScaler()
    )
    plain = drevalpy.final_model("NaiveMeanEffectsPredictor", synthetic_dataset, tuning=None)

    scope = SelectionMask(_observed(synthetic_dataset))
    assert fitted._fitted_response_transformation is None
    np.testing.assert_array_equal(fitted.predict(synthetic_dataset, scope), plain.predict(synthetic_dataset, scope))


class TestScopes:
    def test_a_model_without_early_stopping_trains_on_every_observed_pair(
        self, synthetic_dataset, recorded_fits
    ) -> None:
        drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=None)

        (fit,) = recorded_fits
        assert fit["early_stopping_scope"] is None
        assert fit["scope"] == SelectionMask(_observed(synthetic_dataset))

    def test_an_early_stopping_model_sets_aside_a_seeded_quarter_of_the_validation_slice(
        self, synthetic_dataset, recorded_fits, monkeypatch
    ) -> None:
        monkeypatch.setattr(ModelSpec, "early_stopping", property(lambda spec: EarlyStopping.OPTIONAL))
        n_validation = max(1, int(int(_observed(synthetic_dataset).sum()) * FINAL_MODEL_MODULE.VALIDATION_RATIO))

        for seed in (1, 1, 2):
            drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=None, seed=seed)

        first, repeated, other = recorded_fits
        stopping, training = first["early_stopping_scope"], first["scope"]
        assert len(stopping) == max(1, int(n_validation * 0.25))
        assert not (stopping.mask & training.mask).any()
        assert (stopping | training) == SelectionMask(_observed(synthetic_dataset))
        assert repeated["early_stopping_scope"] == stopping
        assert other["early_stopping_scope"] != stopping

    def test_pairs_failing_the_quality_rule_are_not_used(self, recorded_fits) -> None:
        dataset = synthetic(low_quality_fraction=0.2)

        drevalpy.final_model("ElasticNet", dataset, tuning=None)
        drevalpy.final_model("ElasticNet", dataset, tuning=None, quality=CurveQuality.off())

        default_fit, unfiltered_fit = recorded_fits
        assert len(default_fit["scope"]) < len(unfiltered_fit["scope"]) == int(_observed(dataset).sum())


class TestTuning:
    def test_the_tuned_hyperparameters_are_used_and_the_scopes_are_disjoint(
        self, synthetic_dataset, recorded_fits, tuner
    ) -> None:

        fitted = drevalpy.final_model(
            "ElasticNet", synthetic_dataset, tuning=Tuning(metric=Metric.PEARSON, n_trials=3, seed=9), n_jobs=3
        )

        assert fitted.hyperparameters["predictor.elasticNet.alpha"] == 0.5
        assert (tuner["tuning"], tuner["seed"]) == (Tuning(metric=Metric.PEARSON, n_trials=3, seed=9), 42)
        assert tuner["n_jobs"] == 3
        fold = tuner["fold"]
        assert not (fold.train.mask & fold.val.mask).any()
        assert fold.val.mask.any()
        assert recorded_fits[0]["scope"] == fold.train | fold.val


def _pairs_slice_of_v2_final_model(dataset, seed: int) -> Fold:
    """The holdout fold ``final_model`` drew before ``split_mode`` existed: a random 10% of the observed pairs."""
    observed = _observed(dataset)
    pairs = np.argwhere(observed)
    train_idx, val_idx = validation_split(np.arange(len(pairs)), 0.1, seed)
    nothing = SelectionMask(np.zeros(observed.shape, dtype=bool))
    return Fold(
        SelectionMask.from_pairs(pairs[train_idx], observed.shape),
        nothing,
        SelectionMask.from_pairs(pairs[val_idx], observed.shape),
        split_mode="LPO",
        random_state=seed,
    )


@pytest.fixture(scope="module")
def diagonal_dataset():
    dataset = synthetic(n_samples=3, n_drugs=3, missing_fraction=0.0, seed=1)
    dataset.response.layers["LN_IC50"] = np.where(np.eye(3, dtype=bool), dataset.response_matrix, np.nan)
    return dataset


class TestSplitMode:
    def test_lpo_seen_repairs_a_final_validation_slice_that_would_take_a_whole_sample(self):
        data = FakeResponseDataset(response=np.ones((10, 2)))
        plain = FINAL_MODEL_MODULE._holdout_fold(data, CurveQuality(), 16, "LPO")
        seen = FINAL_MODEL_MODULE._holdout_fold(data, CurveQuality(), 16, "LPOSeen")
        assert plain.val.mask[8].all()
        assert not len(seen.test) and len(seen.val) == len(plain.val) == 2
        assert seen.train.mask.any(axis=0).all() and seen.train.mask.any(axis=1).all()

    def test_lpo_seen_keeps_the_only_pair_of_a_drug_out_of_the_validation_slice(self):
        data = FakeResponseDataset(response=np.array([[1, 2, 3], [4, 5, np.nan]]))
        with pytest.warns(UserWarning, match="1 of 5 pair groups"):
            fold = FINAL_MODEL_MODULE._holdout_fold(data, CurveQuality(), 0, "LPOSeen")
        assert fold.split_mode == "LPOSeen" and fold.random_state == 0
        assert not len(fold.test) and len(fold.val) == 1
        assert fold.train.mask[0, 2]
        assert fold.train.mask.any(axis=0).all() and fold.train.mask.any(axis=1).all()

    @pytest.mark.parametrize(("model", "options"), [("ElasticNet", {"tuning": None}), ("NaiveDrugMeanPredictor", {})])
    def test_lpo_seen_can_fit_when_every_pair_is_required_in_training(self, diagonal_dataset, model, options):
        fitted = drevalpy.final_model(model, diagonal_dataset, split_mode="LPOSeen", **options)
        scope = SelectionMask(np.eye(3, dtype=bool))
        assert np.isfinite(fitted.predict(diagonal_dataset, scope)).all()

    def test_lpo_seen_still_needs_a_holdout_for_tuning_or_early_stopping(self, diagonal_dataset, monkeypatch):
        with pytest.raises(InvalidInputError, match="no eligible pair groups"):
            drevalpy.final_model("ElasticNet", diagonal_dataset, split_mode="LPOSeen")

        monkeypatch.setattr(ModelSpec, "early_stopping", property(lambda spec: EarlyStopping.OPTIONAL))
        with pytest.raises(InvalidInputError, match="no eligible pair groups"):
            drevalpy.final_model("ElasticNet", diagonal_dataset, tuning=None, split_mode="LPOSeen")

    def test_lpo_seen_skips_an_unused_validation_slice_even_when_a_holdout_is_possible(self):
        data = FakeResponseDataset(response=np.ones((3, 3)), failing_pairs=[(0, 0)])
        fold = FINAL_MODEL_MODULE._holdout_fold(data, CurveQuality(), 0, "LPOSeen", needs_validation=False)
        assert not len(fold.val) and not len(fold.test)
        assert len(fold.train) == 8 and not fold.train.mask[0, 0]

    def test_lpo_seen_without_validation_still_requires_usable_training_pairs(self):
        data = FakeResponseDataset(response=np.array([[1.0, np.nan]]), failing_pairs=[(0, 0)])
        with pytest.raises(InvalidInputError, match="no usable pairs"):
            FINAL_MODEL_MODULE._holdout_fold(data, CurveQuality(), 0, "LPOSeen", needs_validation=False)

    def test_replacing_lpo_seen_respects_the_registered_validation_groups(self):
        data = FakeResponseDataset(response=np.ones((10, 2)))
        register("LPOSeen", description="Sample holdout", validation="LSO", replace=True)(splitter_registry.get("LSO"))
        expected = FINAL_MODEL_MODULE._holdout_fold(data, CurveQuality(), 16, "LSO")
        actual = FINAL_MODEL_MODULE._holdout_fold(data, CurveQuality(), 16, "LPOSeen")
        assert actual == replace(expected, split_mode="LPOSeen")

    @pytest.mark.parametrize("seed", [42, 7])
    def test_the_default_slice_is_the_random_pairs_slice_of_before(self, synthetic_dataset, seed) -> None:
        # unobserved pairs make the pair index differ from the group id, as in real data
        before = _pairs_slice_of_v2_final_model(synthetic_dataset, seed)

        default = FINAL_MODEL_MODULE._holdout_fold(synthetic_dataset, CurveQuality(), seed, "LPO")

        assert not _observed(synthetic_dataset).all()
        assert default == before
        assert default.val.mask.any()

    def test_the_default_reaches_the_tuner_unchanged(self, synthetic_dataset, recorded_fits, tuner) -> None:
        drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=Tuning(n_trials=1))

        assert tuner["fold"] == _pairs_slice_of_v2_final_model(synthetic_dataset, 42)

    @pytest.mark.parametrize(("mode", "axis"), [("LSO", 0), ("LDO", 1)])
    def test_the_slice_holds_out_whole_samples_or_drugs(
        self, synthetic_dataset, recorded_fits, tuner, mode, axis
    ) -> None:
        drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=Tuning(n_trials=1), split_mode=mode)

        fold = tuner["fold"]
        observed = _observed(synthetic_dataset)
        held_out = np.unique(np.argwhere(fold.val.mask)[:, axis])
        trained_on = np.unique(np.argwhere(fold.train.mask)[:, axis])
        assert fold.split_mode == mode
        assert len(held_out) >= 1
        assert not np.isin(held_out, trained_on).any()
        whole = np.take(observed, held_out, axis=axis)
        assert fold.val.mask.sum() == whole.sum()
        assert fold.train.mask.sum() + fold.val.mask.sum() == observed.sum()

    def test_the_early_stopping_set_holds_out_whole_samples(
        self, synthetic_dataset, recorded_fits, monkeypatch
    ) -> None:
        monkeypatch.setattr(ModelSpec, "early_stopping", property(lambda spec: EarlyStopping.OPTIONAL))

        drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=None, split_mode="LSO")

        (fit,) = recorded_fits
        stopping = np.unique(np.argwhere(fit["early_stopping_scope"].mask)[:, 0])
        trained_on = np.unique(np.argwhere(fit["scope"].mask)[:, 0])
        assert len(stopping) >= 1
        assert not np.isin(stopping, trained_on).any()

    def test_an_unknown_mode_is_rejected(self, synthetic_dataset) -> None:
        with pytest.raises(UnknownNameError, match="NoSuchMode"):
            drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=None, split_mode="NoSuchMode")

    def test_a_single_drug_model_cannot_be_made_for_ldo(self, synthetic_dataset) -> None:
        with pytest.raises(InvalidInputError, match="single-drug"):
            drevalpy.final_model("SingleDrugElasticNet", synthetic_dataset, tuning=None, split_mode="LDO")


class TestInputs:
    def test_an_unknown_model_name_is_rejected(self, synthetic_dataset) -> None:
        with pytest.raises(UnknownNameError):
            drevalpy.final_model("NoSuchModel", synthetic_dataset)

    def test_a_dataset_name_is_loaded(self, synthetic_dataset, monkeypatch) -> None:
        loaded: list[str] = []
        monkeypatch.setattr(RESOLVE_MODULE, "load", lambda name: loaded.append(name) or synthetic_dataset)

        assert drevalpy.final_model("NaivePredictor", "anything", tuning=None).name == "NaivePredictor"
        assert loaded == ["anything"]

    def test_fewer_than_two_usable_pairs_are_rejected(self) -> None:
        dataset = synthetic(n_samples=2, n_drugs=1, missing_fraction=0.0)
        ln_ic50 = np.full(dataset.response.shape, np.nan, dtype=np.float32)
        ln_ic50[0, 0] = 1.0
        dataset.response.layers["LN_IC50"] = ln_ic50

        with pytest.raises(InvalidInputError, match="at least 2"):
            drevalpy.final_model("NaivePredictor", dataset, tuning=None, quality=CurveQuality.off())

    def test_n_jobs_reaches_the_final_fit_and_an_unusable_count_is_rejected(
        self, recorded_fits, synthetic_dataset
    ) -> None:
        drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=None, n_jobs=2)
        assert recorded_fits[0]["n_jobs"] == 2

        with pytest.raises(InvalidInputError, match="n_jobs"):
            drevalpy.final_model("ElasticNet", synthetic_dataset, n_jobs=0)


@pytest.fixture(scope="module")
def trained(synthetic_dataset) -> DRPModel:
    return drevalpy.final_model(
        "NaiveSampleMeanPredictor",
        synthetic_dataset,
        tuning=None,
        response_transformation=StandardScaler(),
    )


def test_one_prediction_per_pair_of_the_grid_next_to_its_response(trained: DRPModel, synthetic_dataset) -> None:
    result = predict(trained, synthetic_dataset)
    matrix = synthetic_dataset.response_matrix

    assert len(result.predictions) == matrix.size
    assert int(np.isfinite(result.ground_truth).sum()) == int(np.isfinite(matrix).sum())
    sample_index = {sample: i for i, sample in enumerate(synthetic_dataset.sample_ids)}
    drug_index = {drug: j for j, drug in enumerate(synthetic_dataset.drug_ids)}
    for sample, drug, truth in zip(result.sample_ids[:20], result.drug_ids[:20], result.ground_truth[:20], strict=True):
        np.testing.assert_array_equal(matrix[sample_index[sample], drug_index[drug]], truth)
    np.testing.assert_array_equal(
        result.predictions, trained.predict(synthetic_dataset, SelectionMask(np.ones_like(matrix, dtype=bool)))
    )
    assert abs(np.nanmean(result.predictions) - np.nanmean(result.ground_truth)) < 0.5
    assert result.identity.model_name == "NaiveSampleMeanPredictor"
    assert result.identity.dataset_name == synthetic_dataset.name
    assert set(result.metrics) == set(Metric)
    assert result.best_hyperparameters == trained.hyperparameters


def test_an_unmeasured_pair_gets_a_prediction_and_no_score(trained: DRPModel, synthetic_dataset) -> None:
    result = predict(trained, synthetic_dataset)
    unmeasured = np.isnan(result.ground_truth)

    assert unmeasured.any()
    assert np.isfinite(result.predictions[unmeasured]).all()
    assert result.n_scored == int((~unmeasured).sum())
    assert result.metrics == evaluate(result.predictions[~unmeasured], result.ground_truth[~unmeasured])
    assert result.metrics != evaluate(result.predictions, np.nan_to_num(result.ground_truth))


def test_a_pair_without_features_is_predicted_as_nan_and_not_scored() -> None:
    dataset = synthetic(n_samples=20, seed=1)
    model = drevalpy.final_model("ElasticNet", dataset, tuning=None)
    features = dataset.mdata["gene_expression"]
    matrix = np.asarray(features.X, dtype=float)
    matrix[0, :] = np.nan
    features.X = matrix

    result = predict(model, dataset)

    featureless = result.sample_ids == dataset.sample_ids[0]
    assert featureless.sum() == dataset.response_matrix.shape[1]
    assert np.isnan(result.predictions[featureless]).all()
    assert np.isfinite(result.predictions[~featureless]).all()
    assert result.n_scored == int(np.isfinite(result.ground_truth[~featureless]).sum())


def test_applies_to_another_dataset(trained: DRPModel) -> None:
    other = synthetic(name="OTHER", n_samples=10, seed=7)

    result = predict(trained, other)

    assert result.identity.dataset_name == "OTHER"
    assert len(result.predictions) == other.response_matrix.size


def test_a_loaded_saved_model_predicts_the_same_and_the_result_saves_as_a_run_file(
    trained: DRPModel, synthetic_dataset, tmp_path: UPath
) -> None:
    trained.save(tmp_path / "model")
    loaded = DRPModel.load(tmp_path / "model.zip")
    expected = predict(trained, synthetic_dataset)

    result = predict(loaded, synthetic_dataset)
    result.save(tmp_path / "predictions.npz")
    reloaded = RunResult.load(tmp_path / "predictions.npz")

    np.testing.assert_array_equal(result.predictions, expected.predictions)
    np.testing.assert_array_equal(reloaded.predictions, result.predictions)
    np.testing.assert_array_equal(reloaded.sample_ids, result.sample_ids)
    assert (reloaded.identity.split_mode, reloaded.identity.model_name) == ("", result.identity.model_name)
