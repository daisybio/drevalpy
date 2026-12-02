"""Tests for the SRMF predictor."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from drevalpy.components.predictors.literature.srmf.predictor import SRMFPredictor
from drevalpy.registry.predictor import predictor_registry
from drevalpy.types.data.feature_block import FeatureBlock
from tests.components.predictors.literature._helpers import (
    REFERENCE_SEED,
    assert_frozen_reference,
    assert_pickle_round_trip,
    assert_training_predictions,
    finite_predictions,
    seed_literature,
    two_by_two_batch,
)


def test_srmf_predictor_registry_name() -> None:
    assert predictor_registry.get("srmf") is SRMFPredictor


def test_unseen_entity_pairs_fall_back_to_the_training_mean() -> None:
    predictor = SRMFPredictor({"K": 2})
    predictor._best_u = pd.DataFrame([[2.0, 3.0]], index=["d1"])
    predictor._best_v = pd.DataFrame([[5.0, 7.0]], index=["c1"])
    predictor._training_mean = 4.0
    batch = SimpleNamespace(
        drug_ids=np.array(["d1", "missing-drug", "d1", "missing-drug"]),
        sample_ids=np.array(["c1", "c1", "missing-cell", "missing-cell"]),
    )

    predictions = predictor._predict(batch)

    np.testing.assert_allclose(predictions, [31.0, 4.0, 4.0, 4.0])


class TestTinySRMFFit:
    pytestmark = pytest.mark.slow

    def test_learns_finite_factors_and_round_trips_through_pickle(self) -> None:
        seed_literature()
        batch = two_by_two_batch(
            sample_blocks={
                "gene_expression": FeatureBlock(np.array([[0.1, 0.4, 0.9], [1.1, -0.2, 0.5]], dtype=np.float32))
            },
            drug_blocks={
                "fingerprints": FeatureBlock(np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], dtype=np.float32))
            },
        )
        predictor = SRMFPredictor(hyperparameters={"K": 2, "max_iter": 3, "seed": REFERENCE_SEED})
        predictor.fit(batch)
        factors = np.concatenate([predictor._best_u.to_numpy().ravel(), predictor._best_v.to_numpy().ravel()])
        assert np.isfinite(factors).all()
        expected = finite_predictions(predictor, batch)
        assert_training_predictions("srmf", expected)
        assert_frozen_reference("srmf")

        assert_pickle_round_trip(predictor, batch, expected)
