"""Tests for the MOLIR predictor, its triplet-loss utilities and the lightning-free omics helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from drevalpy.components.predictors.literature._omics import _realign_omic_matrix
from drevalpy.components.predictors.literature.molir import utils
from drevalpy.components.predictors.literature.molir.predictor import MOLIRPredictor
from drevalpy.components.predictors.literature.molir.utils import MOLIModel, triplet_ranges
from tests.components.predictors._helpers import spy_trainer
from tests.components.predictors.literature._helpers import (
    assert_corrected_training_result,
    assert_frozen_reference,
    assert_pickle_round_trip,
    assert_trainable_parameters_changed,
    finite_predictions,
    seed_literature,
    single_drug_omics_batch,
    trainable_parameter_vector,
    tuned_extremes,
)


def test_triplet_ranges_are_a_tenth_of_the_float32_standard_deviation_and_the_deviation() -> None:
    response = np.array([0.0, 1.0, 2.0, 3.0])
    std = float(np.std(response.astype(np.float32)))

    assert triplet_ranges(response) == (std * 0.1, std)


def _loss_model(gamma: float) -> MOLIModel:
    hyperparameters = dict(MOLIRPredictor.default_hyperparameters())
    hyperparameters.update(
        {
            "gamma": gamma,
            "mini_batch": 4,
            "h_dim1": 2,
            "h_dim2": 2,
            "h_dim3": 2,
            "dropout_rate": 0.0,
            "epochs": 1,
        }
    )
    model = MOLIModel(hyperparameters, 2, 2, 2)
    model.positive_range = 0.1
    model.negative_range = 0.5
    return model


def test_gamma_weights_triplet_loss_and_its_embedding_gradient() -> None:
    embeddings = torch.tensor(
        [[0.0, 0.0], [0.25, 0.0], [0.1, 0.8], [0.9, 0.2]],
        dtype=torch.float32,
    )
    predictions = torch.tensor([[0.2], [0.4], [0.6], [0.8]], dtype=torch.float32)
    response = torch.tensor([0.0, 0.05, 1.0, 1.05], dtype=torch.float32)

    unweighted_embeddings = embeddings.clone().requires_grad_()
    unweighted_loss = _loss_model(0.0)._compute_loss(unweighted_embeddings, predictions, response)
    unweighted_loss.backward()
    weighted_embeddings = embeddings.clone().requires_grad_()
    weighted_loss = _loss_model(1.0)._compute_loss(weighted_embeddings, predictions, response)
    weighted_loss.backward()

    assert weighted_loss > unweighted_loss
    torch.testing.assert_close(unweighted_embeddings.grad, torch.zeros_like(unweighted_embeddings))
    assert torch.count_nonzero(weighted_embeddings.grad).item() > 0


class TestTinyMOLIRFit:
    pytestmark = pytest.mark.slow

    def test_updates_parameters_and_round_trips_through_pickle_without_feature_names(
        self, tmp_path, monkeypatch
    ) -> None:
        checkpoints: list = []
        fit = utils.fit_omics_model
        monkeypatch.setattr(
            utils,
            "fit_omics_model",
            lambda *args, **kwargs: checkpoints.append(fit(*args, **kwargs)) or checkpoints[-1],
        )
        hyperparameters = {
            "epochs": 1,
            # One full batch: BatchNorm over two rows amplifies platform rounding to ~1e-2.
            "mini_batch": 6,
            "h_dim1": 4,
            "h_dim2": 4,
            "h_dim3": 4,
            "dropout_rate": 0.0,
        }
        batch = single_drug_omics_batch(tmp_path)
        seed_literature()
        pristine = MOLIRPredictor(hyperparameters)._build_model((6, 5, 4))
        initial = trainable_parameter_vector(pristine)

        seed_literature()
        predictor = MOLIRPredictor(hyperparameters=hyperparameters)
        predictor.fit(batch)
        fitted = predictor._models["d1"]
        assert_trainable_parameters_changed(initial, fitted)
        (checkpoint,) = checkpoints
        assert checkpoint is not None
        expected = finite_predictions(predictor, batch)
        # The gamma correction supersedes the v2 baseline in training.json for MOLIR.
        assert_corrected_training_result(
            "molir_gamma_weighting",
            expected,
            checkpoint.best_model_score,
        )
        assert_frozen_reference("molir")

        assert_pickle_round_trip(predictor, batch, expected)


class TestMOLIRTrainer:
    def test_runs_on_the_cpu_without_a_default_logger(self, tmp_path, monkeypatch, fake_accelerator) -> None:
        seen = spy_trainer(monkeypatch)
        monkeypatch.chdir(tmp_path)
        hyperparameters = {"epochs": 1, "mini_batch": 6, "h_dim1": 2, "h_dim2": 2, "h_dim3": 2}

        MOLIRPredictor(hyperparameters).fit(single_drug_omics_batch(tmp_path / "ckpt"))

        (kwargs,) = seen
        assert kwargs["accelerator"] == "cpu"
        assert kwargs["logger"] is False
        assert not (tmp_path / "lightning_logs").exists()


def test_generate_triplets_indices_picks_near_and_far_pairs() -> None:
    y = np.array([0.0, 0.05, 5.0])

    positive, negative = utils.generate_triplets_indices(y, positive_range=0.1, negative_range=1.0, random_seed=0)

    assert positive.shape == negative.shape == (3,)
    # The two clustered responses are each other's positive; the outlier is their negative.
    assert positive[0] == 1
    assert positive[1] == 0
    assert negative[0] == negative[1] == 2


def test_generate_triplets_indices_falls_back_for_a_single_response_and_to_the_closest_pair() -> None:
    positive, negative = utils.generate_triplets_indices(
        np.array([2.0]), positive_range=0.1, negative_range=1.0, random_seed=0
    )
    assert (positive.tolist(), negative.tolist()) == ([0], [0])

    y = np.array([0.0, 3.0, 10.0])
    positive, _ = utils.generate_triplets_indices(y, positive_range=0.0, negative_range=1.0, random_seed=0)
    assert positive.tolist() == [1, 0, 1]


def test_generate_triplets_indices_uses_the_process_numpy_seed_by_default() -> None:
    y = np.array([0.0, 0.02, 0.04, 1.0, 1.02, 1.04])
    np.random.seed(123)
    state_before = np.random.get_state()

    first = utils.generate_triplets_indices(y, positive_range=0.05, negative_range=0.5)
    state_after = np.random.get_state()
    np.random.seed(123)
    second = utils.generate_triplets_indices(y, positive_range=0.05, negative_range=0.5)

    assert state_before[2] != state_after[2]
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_generate_triplets_indices_explicit_seed_is_independent_of_process_numpy_seed() -> None:
    y = np.array([0.0, 0.02, 0.04, 1.0, 1.02, 1.04])
    np.random.seed(1)
    first = utils.generate_triplets_indices(y, positive_range=0.05, negative_range=0.5, random_seed=77)
    np.random.seed(999)
    second = utils.generate_triplets_indices(y, positive_range=0.05, negative_range=0.5, random_seed=77)

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


@pytest.mark.parametrize(
    ("values", "model_features", "incoming_features", "expected"),
    [
        ([1.0, 2.0, 3.0], ["g1", "g2"], ["g0", "g1", "g2"], [2.0, 3.0]),
        ([6.0, 7.0, 8.0], ["c2", "c1"], ["c0", "c1", "c2"], [8.0, 7.0]),
        ([10.0, 20.0], ["a", "b", "c"], ["b", "d"], [0.0, 10.0, 0.0]),
        ([10.0, 20.0, 30.0], ["a", "b", "c"], ["c", "a", "b"], [20.0, 30.0, 10.0]),
        ([10.0, 20.0, 30.0], ["a", "b", "missing"], ["c", "a", "b"], [20.0, 30.0, 0.0]),
    ],
    ids=["narrow", "reorder", "zero-fill", "equal-width-permutation", "equal-width-missing"],
)
def test_realign_omic_matrix(values, model_features, incoming_features, expected) -> None:
    result = _realign_omic_matrix(np.array([values]), model_features, incoming_features)

    np.testing.assert_allclose(result, [expected])


def test_realign_omic_matrix_passes_matching_features_through_unchanged() -> None:
    values = np.array([[1.0, 2.0]])

    assert _realign_omic_matrix(values, ["a", "b"], ["a", "b"]) is values


def test_a_drug_with_fewer_pairs_than_a_mini_batch_is_predicted_as_nan(tmp_path) -> None:
    batch = single_drug_omics_batch(tmp_path)
    predictor = MOLIRPredictor({"mini_batch": len(batch) + 1})

    predictor.fit(batch)

    assert predictor._models == {}
    assert np.isnan(predictor.predict(batch)).all()


@pytest.mark.slow
@pytest.mark.parametrize(("name", "value"), tuned_extremes(MOLIRPredictor))
def test_fits_at_both_ends_of_every_tuned_dimension(tmp_path, name, value) -> None:
    # Enough pairs for the largest mini-batch: a drug with fewer pairs than one is predicted as NaN.
    batch = single_drug_omics_batch(tmp_path, n_training=32)
    predictor = MOLIRPredictor({"epochs": 1, name: value})
    predictor.fit(batch)

    finite_predictions(predictor, batch)
