"""Tests for the SRMF predictor."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from drevalpy.components.predictors.literature.srmf.predictor import SRMFPredictor
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.data.response_table import ResponseTable
from tests.components.predictors.literature._helpers import (
    REFERENCE_SEED,
    assert_corrected_training_result,
    assert_frozen_reference,
    assert_pickle_round_trip,
    finite_predictions,
    seed_literature,
    tuned_extremes,
    two_by_two_batch,
)

_RNG = np.random.default_rng(513)
_SAMPLES = np.array([f"s{idx}" for idx in range(6)])
_DRUGS = np.array([f"d{idx}" for idx in range(4)])
_EXPRESSION = _RNG.normal(size=(len(_SAMPLES), 5)).astype(np.float32)
_FINGERPRINTS = (_RNG.random(size=(len(_DRUGS), 8)) < 0.5).astype(np.float32)
_RESPONSE = _RNG.normal(size=(len(_SAMPLES), len(_DRUGS)))
_HYPERPARAMETERS = {"K": 3, "lambda_d": 0.1, "lambda_c": 0.5, "max_iter": 10, "seed": 3}


def _batch(sample_rows: list[int], drug_rows: list[int], pairs: list[tuple[int, int]]) -> PredictorInput:
    """Pair entity rows of the fixed tables; each pair carries its entry of ``_RESPONSE``."""
    sample_idx, drug_idx = (np.array(axis) for axis in zip(*pairs, strict=True))
    return PredictorInput(
        ResponseTable(
            response=_RESPONSE[sample_idx, drug_idx], sample_ids=_SAMPLES[sample_idx], drug_ids=_DRUGS[drug_idx]
        ),
        sample=FeaturizerOutput(_SAMPLES[sample_rows], {"gene_expression": FeatureBlock(_EXPRESSION[sample_rows])}),
        drug=FeaturizerOutput(_DRUGS[drug_rows], {"fingerprints": FeatureBlock(_FINGERPRINTS[drug_rows])}),
    )


#: Training pairs: samples s0-s3 with drugs d0-d2, one pair left out.
_TRAIN = _batch([0, 1, 2, 3], [0, 1, 2], [(s, d) for s in range(4) for d in range(3) if (s, d) != (3, 2)])
#: Pairs to predict: a known pair, a new sample s4, a new drug d3 and a pair of both.
_TEST = _batch([0, 4], [0, 3], [(0, 0), (4, 0), (0, 3), (4, 3)])


def _fitted(batch: PredictorInput) -> SRMFPredictor:
    predictor = SRMFPredictor(_HYPERPARAMETERS)
    predictor.fit(batch)
    return predictor


def test_known_pairs_use_the_factors_of_the_fit() -> None:
    predictor = _fitted(_TRAIN)
    known = _batch([0, 3], [2], [(0, 2), (3, 2)])

    expected = [
        predictor._scale * (predictor._best_u.loc[drug] @ predictor._best_v.loc[sample])
        for sample, drug in (("s0", "d2"), ("s3", "d2"))
    ]

    np.testing.assert_allclose(predictor.predict(known), expected)


def test_unseen_entities_are_factorized_with_the_training_responses() -> None:
    transductive = _fitted(_TRAIN).predict(_TEST)
    # The same factorization as a fit that sees the features of s4 and d3 but no response of theirs.
    with_test_features = _batch(
        [0, 1, 2, 3, 4], [0, 1, 2, 3], [(s, d) for s in range(4) for d in range(3) if (s, d) != (3, 2)]
    )
    reference = _fitted(with_test_features)

    np.testing.assert_allclose(
        transductive,
        [
            reference._scale * (reference._best_u.loc[d] @ reference._best_v.loc[s])
            for s, d in zip(_TEST.sample_ids, _TEST.drug_ids, strict=True)
        ],
    )
    assert not np.isclose(transductive[1:], np.nanmean(_TRAIN.response)).any()


def test_responses_of_the_pairs_to_predict_never_enter_the_fit() -> None:
    predictor = _fitted(_TRAIN)
    training_response = predictor._training.response.copy()
    unknown = replace(_TEST, pairs=replace(_TEST.pairs, response=np.full(len(_TEST), np.nan)))

    np.testing.assert_array_equal(predictor.predict(_TEST), predictor.predict(unknown))
    # Predicting leaves the stored training responses as they were.
    np.testing.assert_array_equal(predictor._training.response, training_response)


def test_the_response_is_scaled_to_unit_maximum_for_the_factorization_and_predictions_are_scaled_back() -> None:
    """As ``predict.m``: divide by the largest absolute response, factorize, multiply the product back."""
    predictor = _fitted(_TRAIN)
    scaled = replace(_TRAIN, pairs=replace(_TRAIN.pairs, response=_TRAIN.response * 7.5))
    other = _fitted(scaled)

    assert predictor._scale == pytest.approx(np.abs(_TRAIN.response).max())
    assert np.nanmax(np.abs(predictor._training.response)) == pytest.approx(1.0)
    np.testing.assert_allclose(other._scale, 7.5 * predictor._scale)
    np.testing.assert_allclose(other.predict(_TEST), 7.5 * predictor.predict(_TEST), rtol=1e-9)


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
        # The max-abs response scaling and the published weights supersede the v2 baseline in training.json for SRMF.
        assert_corrected_training_result("srmf_response_scaling", expected)
        assert_frozen_reference("srmf")

        assert_pickle_round_trip(predictor, batch, expected)


@pytest.mark.parametrize(("name", "value"), tuned_extremes(SRMFPredictor))
def test_fits_at_both_ends_of_every_tuned_regularisation_weight(name, value) -> None:
    predictor = SRMFPredictor({**_HYPERPARAMETERS, name: value})
    predictor.fit(_TRAIN)

    assert np.isfinite(predictor.predict(_TEST)).all()
