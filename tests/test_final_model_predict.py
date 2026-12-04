"""Tests for the final model (:mod:`drevalpy._final_model`) and predicting a dataset (:mod:`drevalpy._predict`)."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from upath import UPath

import drevalpy
from drevalpy import Tuning, predict
from drevalpy.data import CurveQuality, synthetic
from drevalpy.errors import InvalidInputError, UnknownNameError
from drevalpy.evaluation import Metric, evaluate
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.types import SelectionMask
from drevalpy.types.enums import EarlyStopping
from drevalpy.types.results.run import RunResult

FINAL_MODEL_MODULE = importlib.import_module("drevalpy._final_model")
FIT_MODULE = importlib.import_module("drevalpy.execution._fit")

RESOLVE_MODULE = importlib.import_module("drevalpy.data._resolve")


class _RecordingModel(DRPModel):
    """A ``DRPModel`` that records the scopes of its fit and fits nothing."""

    fits: list[dict[str, Any]] = []  # plain class-level log, reset by the fixture

    def train(self, dataset, scope, *, early_stopping_scope=None, model_checkpoint_dir=None, n_jobs=1) -> None:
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

    monkeypatch.setattr(FIT_MODULE, "hpam_tune", fake_tune)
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
        assert (tuner["tuning"], tuner["seed"]) == (Tuning(Metric.PEARSON, n_trials=3, seed=9), 42)
        assert tuner["n_jobs"] == 3
        fold = tuner["fold"]
        assert not (fold.train.mask & fold.val.mask).any()
        assert fold.val.mask.any()
        assert recorded_fits[0]["scope"] == fold.train | fold.val

    @pytest.mark.slow
    def test_tuning_a_real_model_returns_a_fitted_model(self, synthetic_dataset) -> None:

        fitted = drevalpy.final_model("ElasticNet", synthetic_dataset, tuning=Tuning(n_trials=2))

        assert np.isfinite(fitted.predict(synthetic_dataset, SelectionMask(_observed(synthetic_dataset)))).all()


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


def test_a_loaded_checkpoint_predicts_the_same_and_the_result_saves_as_a_run_file(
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
