"""``DRPModel`` with drug hyperparameters: one model per drug, fitted on the drug's pairs with its own values."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from drevalpy.errors import NotFittedError
from drevalpy.models import DRPModel
from drevalpy.models.drp_model import ModelState
from drevalpy.types import SelectionMask
from tests.models.synthetic_fixtures import small_data_spec, synthetic_model_dataset_gene_expression_fingerprints

pytestmark = pytest.mark.slow

ALPHA = "predictor.singleDrugElasticNet.alpha"


def _spec():
    return small_data_spec("SingleDrugElasticNet").with_drug_hyperparameters({"d1": {"alpha": 0.01}})


def _all_pairs() -> SelectionMask:
    return SelectionMask(np.ones((2, 2), dtype=bool))


def test_each_drug_is_fitted_alone_with_its_own_values_or_the_spec_values() -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    spec = _spec()
    model = DRPModel(spec, response_transformation=StandardScaler())

    model.train(dataset, _all_pairs())
    predictions = model.predict(dataset, _all_pairs())

    for column, drug_id in enumerate(("d1", "d2")):
        alone = DRPModel(spec.for_drug(drug_id), response_transformation=StandardScaler())
        alone.train(dataset, _all_pairs().of_drug(column))
        own = _all_pairs().pairs[:, 1] == column
        np.testing.assert_array_equal(predictions[own], alone.predict(dataset, _all_pairs().of_drug(column)))
    assert model.state is ModelState.FITTED
    assert model.drug_hyperparameters == {"d1": {ALPHA: 0.01}}
    assert set(model._drug_models) == {"d1", "d2"}
    assert model._drug_models["d1"].hyperparameters[ALPHA] == 0.01
    assert model._drug_models["d2"].hyperparameters[ALPHA] == spec.hyperparameters[ALPHA]


def test_predictions_follow_a_shuffled_pair_order_and_a_drug_without_a_model_is_nan() -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    model = DRPModel(_spec())
    model.train(dataset, _all_pairs().of_drug(0))
    ordered = model.predict(dataset, _all_pairs())
    shuffled = _all_pairs().shuffled(3)

    predictions = model.predict(dataset, shuffled)

    pairs = shuffled.pairs
    np.testing.assert_array_equal(predictions, ordered.reshape(2, 2)[pairs[:, 0], pairs[:, 1]])
    assert np.isfinite(ordered.reshape(2, 2)[:, 0]).all()
    assert np.isnan(ordered.reshape(2, 2)[:, 1]).all()


def test_save_and_load_round_trip(tmp_path) -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    model = DRPModel(_spec(), response_transformation=StandardScaler())
    model.train(dataset, _all_pairs())

    model.save(tmp_path / "model")
    restored = DRPModel.load(tmp_path / "model")

    assert restored.spec == model.spec
    np.testing.assert_array_equal(restored.predict(dataset, _all_pairs()), model.predict(dataset, _all_pairs()))


def test_without_training_pairs_the_model_is_empty_and_cannot_be_saved(tmp_path) -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    model = DRPModel(_spec())

    with pytest.raises(NotFittedError, match="has not been trained"):
        model.predict(dataset, _all_pairs())
    model.train(dataset, SelectionMask(np.zeros((2, 2), dtype=bool)))

    assert model.state is ModelState.EMPTY
    assert np.isnan(model.predict(dataset, _all_pairs())).all()
    with pytest.raises(NotFittedError, match="has not been trained"):
        model.save(tmp_path / "model")
