"""Tests for the scikit-learn, LightGBM and XGBoost tabular predictors and their shared bases."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from drevalpy.components.predictors._mrmr import MRMRSelector, NeighborCappedKNN
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.lightgbm_pred import LightGBMPredictor
from drevalpy.components.predictors.sklearn_models import (
    AdaBoostPredictor,
    ElasticNetPredictor,
    GradientBoostingPredictor,
    KNNPredictor,
    LassoPredictor,
    RandomForestPredictor,
    RidgePredictor,
    SingleDrugElasticNetPredictor,
    SingleDrugKNNPredictor,
    SVRPredictor,
)
from drevalpy.components.predictors.xgboost_pred import XGBoostPredictor
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.data.response_table import ResponseTable
from tests._round_trip import pickle_round_trip
from tests.components.predictors._helpers import neural_batch

TINY_LIGHTGBM = {"n_estimators": 3, "max_depth": 2, "num_leaves": 3, "n_jobs": 1}


def test_an_empty_design_matrix_leaves_the_estimator_unset_and_predicts_nan() -> None:
    predictor = RidgePredictor()

    predictor._fit_matrix(np.empty((0, 3)), np.empty(0))
    preds = predictor._predict_matrix(np.zeros((3, 2)))

    assert predictor._estimator is None
    assert predictor.is_fitted() is False
    assert preds.shape == (3,)
    assert np.isnan(preds).all()
    assert preds.dtype == np.float64


def test_pickle_round_trip_reproduces_predictions() -> None:
    predictor = RidgePredictor(hyperparameters={"alpha": 0.25})
    predictor.fit(neural_batch())
    expected = predictor.predict(neural_batch())

    restored = pickle_round_trip(predictor)

    assert restored.is_fitted()
    assert restored._hyperparameters["alpha"] == pytest.approx(0.25)
    np.testing.assert_allclose(restored.predict(neural_batch()), expected)


@pytest.mark.parametrize("predictor_class", [LassoPredictor, SVRPredictor, KNNPredictor])
def test_each_estimator_fits_and_predicts_one_finite_value_per_pair(predictor_class: type[Predictor]) -> None:
    predictor = predictor_class({"n_neighbors": 2} if predictor_class is KNNPredictor else {})

    predictor.fit(neural_batch())
    predictions = predictor.predict(neural_batch())

    assert predictions.shape == (4,)
    assert np.isfinite(predictions).all()


def test_overridden_hyperparameters_reach_the_estimators() -> None:
    assert RandomForestPredictor({"random_state": 7})._make_estimator().random_state == 7
    assert RandomForestPredictor({"random_state": None})._make_estimator().random_state is None
    assert RandomForestPredictor({"max_depth": None})._make_estimator().max_depth is None
    assert GradientBoostingPredictor({"max_iter": 7})._make_estimator().max_iter == 7
    estimator = AdaBoostPredictor({"min_samples_split": 6, "min_samples_leaf": 3})._make_estimator()
    assert (estimator.estimator.min_samples_split, estimator.estimator.min_samples_leaf) == (6, 3)


def test_seeded_forest_and_boosting_fits_are_reproducible_by_default() -> None:
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(60, 5)), rng.normal(size=60)
    for predictor, params in (
        (RandomForestPredictor, {"n_estimators": 5, "n_jobs": 1}),
        (GradientBoostingPredictor, {"max_iter": 5}),
    ):
        first = predictor(params)._make_estimator().fit(x, y).predict(x)
        second = predictor(params)._make_estimator().fit(x, y).predict(x)
        np.testing.assert_array_equal(first, second)
    assert isinstance(ElasticNetPredictor()._make_estimator(), Ridge)
    assert SingleDrugElasticNetPredictor()._make_estimator().l1_ratio == 0.2


@pytest.mark.parametrize("zoo_name", ["ElasticNet", "SingleDrugElasticNet"])
def test_elasticnet_zoo_presets_do_not_override_alpha(zoo_name: str) -> None:
    spec = ModelSpec.from_name(zoo_name)

    assert {key: value for key, value in spec.hyperparameters.items() if key.endswith(".alpha")} == {
        f"predictor.{spec.config.predictor.name}.alpha": 1.0
    }


@pytest.mark.slow
def test_untuned_zoo_elasticnet_does_not_predict_a_constant_on_the_synthetic_dataset() -> None:
    import drevalpy

    dataset = drevalpy.synthetic()
    fold = drevalpy.data.split(dataset, "LPO", n_splits=2)[0]
    model = DRPModel(ModelSpec.from_name("ElasticNet"))

    model.train(dataset, fold.train)
    predictions = model.predict(dataset, fold.test)

    assert np.nanstd(predictions) > 0.05


def test_single_drug_knn_skips_the_mrmr_step_when_it_selects_no_genes() -> None:
    pipeline = SingleDrugKNNPredictor()._make_estimator()

    assert [name for name, _ in pipeline.steps] == ["scale", "mrmr", "knn"]
    assert isinstance(pipeline.named_steps["mrmr"], MRMRSelector)
    assert isinstance(pipeline.named_steps["knn"], NeighborCappedKNN)
    for mrmr_k in (0, None):
        skipped = SingleDrugKNNPredictor({"mrmr_k": mrmr_k})._make_estimator()
        assert skipped.named_steps["mrmr"] == "passthrough"


def test_single_drug_knn_standardizes_and_selects_per_drug() -> None:
    rng = np.random.RandomState(0)
    ids = [f"cl{i}" for i in range(6)]
    expression = rng.normal(size=(6, 4))
    # d1 has six pairs and responds to gene 2; d2 has two pairs, fewer than n_neighbors.
    response = ResponseTable(
        response=np.concatenate([expression[:, 2], [1.0, 2.0]]),
        sample_ids=np.array([*ids, "cl0", "cl1"]),
        drug_ids=np.array(["d1"] * 6 + ["d2"] * 2),
    )
    sample = FeaturizerOutput(np.array(ids), {"gene_expression": FeatureBlock(expression)})
    predictor = SingleDrugKNNPredictor({"mrmr_k": 2, "n_neighbors": 20})
    predictor.fit(PredictorInput(response, sample=sample))

    first, second = predictor._models["d1"], predictor._models["d2"]
    assert first.named_steps["mrmr"].selected_[0] == 2
    assert first.named_steps["knn"].n_neighbors == 6
    assert second.named_steps["knn"].n_neighbors == 2
    assert not np.allclose(first.named_steps["scale"].mean_, second.named_steps["scale"].mean_)
    query = ResponseTable(
        response=np.full(2, np.nan), sample_ids=np.array(["cl0", "cl0"]), drug_ids=np.array(["d1", "d2"])
    )
    assert np.isfinite(predictor.predict(PredictorInput(query, sample=sample))).all()


def test_estimator_params_resolve_defaults_overrides_and_coercion() -> None:
    assert RidgePredictor()._estimator_params() == RidgePredictor().default_hyperparameters()
    params = XGBoostPredictor(hyperparameters={"n_estimators": "7", "subsample": "0.5"})._estimator_params()

    assert params["n_estimators"] == 7
    assert isinstance(params["n_estimators"], int)
    assert params["subsample"] == pytest.approx(0.5)
    assert "num_leaves" not in XGBoostPredictor(hyperparameters={"num_leaves": 5})._estimator_params()
    assert XGBoostPredictor(hyperparameters={"random_state": None})._estimator_params()["random_state"] is None


def test_xgboost_fit_survives_a_pickle_round_trip() -> None:
    pytest.importorskip("xgboost")
    predictor = XGBoostPredictor(hyperparameters={"n_estimators": 5})
    predictor.fit(neural_batch())

    restored = pickle_round_trip(predictor)

    np.testing.assert_allclose(restored.predict(neural_batch()), predictor.predict(neural_batch()))


def test_lightgbm_fit_predict_and_pickle_round_trip_reproduce_predictions() -> None:
    predictor = LightGBMPredictor(hyperparameters=TINY_LIGHTGBM)
    assert predictor.is_fitted() is False

    predictor.fit(neural_batch())
    expected = predictor.predict(neural_batch())

    assert predictor.is_fitted() is True
    assert expected.shape == (4,)
    assert np.isfinite(expected).all()
    restored = pickle_round_trip(predictor)
    assert restored.is_fitted() is True
    np.testing.assert_allclose(restored.predict(neural_batch()), expected)


def test_lightgbm_empty_training_matrix_leaves_it_unfitted() -> None:
    predictor = LightGBMPredictor(hyperparameters=TINY_LIGHTGBM)

    predictor._fit_matrix(np.empty((0, 3)), np.empty(0))

    assert predictor.is_fitted() is False
    assert np.isnan(predictor._predict_matrix(np.zeros((2, 3)))).all()
