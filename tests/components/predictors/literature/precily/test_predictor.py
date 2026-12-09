"""Tests for the Precily predictor and its feed-forward regressor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from drevalpy.components.predictors.literature.precily.model_utils import PrecilyNetwork
from drevalpy.components.predictors.literature.precily.predictor import PrecilyPredictor
from drevalpy.execution._tracking import tracking_run
from drevalpy.types.data.feature_block import FeatureBlock
from tests._fake_wandb import install_fake_wandb
from tests.components.predictors.literature._helpers import (
    assert_frozen_reference,
    assert_pickle_round_trip,
    assert_trainable_parameters_changed,
    assert_training_predictions,
    finite_predictions,
    seed_literature,
    trainable_parameter_vector,
    tuned_extremes,
    two_by_two_batch,
)


class TestTinyPrecilyFit:
    pytestmark = pytest.mark.slow

    def test_updates_parameters_and_round_trips_through_pickle(self) -> None:
        batch = two_by_two_batch(
            sample_blocks={
                "pathways": FeatureBlock(np.array([[0.1, 0.4, 0.8, 1.2], [1.3, 0.7, -0.2, 0.5]], dtype=np.float32))
            },
            drug_blocks={
                "smilesvec": FeatureBlock(np.array([[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.4, 0.6]], dtype=np.float32))
            },
        )
        hyperparameters = {"epochs": 1, "batch_size": 4, "dropout": 0.0, "learning_rate": 0.01}
        seed_literature()
        pristine = PrecilyPredictor(hyperparameters)
        initial = trainable_parameter_vector(pristine._build_model(8, 0.0))

        seed_literature()
        predictor = PrecilyPredictor(hyperparameters=hyperparameters)
        predictor.fit(batch)
        assert predictor._model is not None
        assert_trainable_parameters_changed(initial, predictor._model)
        expected = finite_predictions(predictor, batch)
        assert_training_predictions("precily", expected)
        assert_frozen_reference("precily")

        assert_pickle_round_trip(predictor, batch, expected)


def test_epoch_losses_are_logged_not_printed_and_sent_to_the_tracking_run(caplog, capsys, monkeypatch) -> None:
    fake = install_fake_wandb(monkeypatch)
    batch = two_by_two_batch(
        sample_blocks={"pathways": FeatureBlock(np.ones((2, 4), dtype=np.float32))},
        drug_blocks={"smilesvec": FeatureBlock(np.ones((2, 4), dtype=np.float32))},
    )

    with caplog.at_level("DEBUG", logger="drevalpy"), tracking_run("proj", name="r"):
        PrecilyPredictor({"epochs": 2, "batch_size": 4, "dropout": 0.0, "learning_rate": 0.01}).fit(batch)

    assert [message[:22] for message in caplog.messages if "train_loss" in message] == [
        "epoch 1/2, train_loss ",
        "epoch 2/2, train_loss ",
    ]
    assert capsys.readouterr().out == ""
    assert [step["epoch"] for step in fake.runs[0].logged] == [1, 2]
    assert all(np.isfinite(step["train_loss"]) for step in fake.runs[0].logged)


def test_network_predicts_one_deterministic_differentiable_scalar_per_row() -> None:
    network = PrecilyNetwork(input_dim=8)
    features = torch.randn(3, 8)

    network.eval()
    with torch.no_grad():
        first = network(features)
        second = network(features)
        single = network(features[:1])
    assert first.shape == (3,)
    assert torch.allclose(first, second)
    assert single.shape == (1,)

    network.train()
    network(features).sum().backward()
    assert network.net[0].weight.grad is not None


@pytest.mark.slow
@pytest.mark.parametrize(("name", "value"), tuned_extremes(PrecilyPredictor))
def test_fits_at_both_ends_of_every_tuned_dimension(name, value) -> None:
    batch = two_by_two_batch(
        sample_blocks={"pathways": FeatureBlock(np.ones((2, 4), dtype=np.float32))},
        drug_blocks={"smilesvec": FeatureBlock(np.ones((2, 4), dtype=np.float32))},
    )
    predictor = PrecilyPredictor({"epochs": 1, name: value})
    predictor.fit(batch)

    finite_predictions(predictor, batch)
