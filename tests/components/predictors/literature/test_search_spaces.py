"""The search spaces of the core literature predictors: what is tuned, at which default, and that it is consistent."""

from __future__ import annotations

import pytest

from drevalpy.components.hyperparameter_space import admits, validate_hyperparameter_space
from drevalpy.components.predictors.literature.dipk.predictor import DIPKPredictor
from drevalpy.components.predictors.literature.ensemblemf.predictor import EnsembleMFPredictor
from drevalpy.components.predictors.literature.molir.predictor import MOLIRPredictor
from drevalpy.components.predictors.literature.paccmann.predictor import PaccMannPredictor
from drevalpy.components.predictors.literature.pharmaformer.predictor import PharmaFormerPredictor
from drevalpy.components.predictors.literature.precily.predictor import PrecilyPredictor
from drevalpy.components.predictors.literature.srmf.predictor import SRMFPredictor
from drevalpy.components.predictors.literature.superfeltr.predictor import SuperFELTRPredictor

#: Predictor, then the tuned hyperparameters with their defaults (the published value, or the 1.7.0 one where noted
#: in the predictor's ``get_hyperparameter_space``).
TUNED = {
    "dipk": (DIPKPredictor, {"lr": 1e-5, "batch_size": 64, "dropout_rate": 0.3}),
    "ensemblemf": (
        EnsembleMFPredictor,
        {"learning_rate": 3e-4, "dropout": 0.2, "batch_size": 2048, "weight_decay": 1e-5},
    ),
    "molir": (
        MOLIRPredictor,
        {
            "mini_batch": 32,
            "learning_rate": 1e-2,
            "dropout_rate": 0.5,
            "weight_decay": 1e-4,
            "h_dim1": 64,
            "h_dim2": 64,
            "h_dim3": 64,
        },
    ),
    "paccmann": (
        PaccMannPredictor,
        {"learning_rate": 1e-3, "batch_size": 64, "dropout": 0.5, "weight_decay": 0.0},
    ),
    "pharmaformer": (PharmaFormerPredictor, {"lr": 1e-5, "dropout": 0.1, "batch_size": 128}),
    "precily": (PrecilyPredictor, {"learning_rate": 1e-3, "dropout": 0.1}),
    "srmf": (SRMFPredictor, {"lambda_l": 0.25, "lambda_d": 0.0, "lambda_c": 0.25}),
    "superfeltr": (SuperFELTRPredictor, {"dropout_rate": 0.5, "weight_decay": 0.01}),
}

#: Models with no published search, whose training knobs are our addition: at most four dimensions.
OUR_ADDITION = ("dipk", "ensemblemf", "paccmann", "pharmaformer")


@pytest.mark.parametrize("name", TUNED)
def test_the_space_validates_and_its_tuned_entries_and_defaults_are_the_documented_ones(name: str) -> None:
    predictor, defaults = TUNED[name]
    space = predictor.get_hyperparameter_space()

    validate_hyperparameter_space(space, context=name)
    tuned = {key: spec for key, spec in space.items() if spec.get("type") != "fixed"}
    assert {key: spec["default"] for key, spec in tuned.items()} == defaults
    assert all(admits(spec, spec["default"]) for spec in space.values())
    assert predictor.default_hyperparameters() == {key: spec["default"] for key, spec in space.items()}


@pytest.mark.parametrize("name", OUR_ADDITION)
def test_a_model_without_a_published_search_tunes_at_most_four_knobs(name: str) -> None:
    predictor, defaults = TUNED[name]

    assert 0 < len(defaults) <= 4
    assert not {"epochs", "patience", "max_epochs", "n_ensemble", "hidden_dim", "heads"} & set(defaults)


def test_the_published_learning_rate_of_dipk_and_the_one_of_1_7_0_are_in_its_range() -> None:
    lr = DIPKPredictor.get_hyperparameter_space()["lr"]

    assert lr["default"] == 1e-5
    assert admits(lr, 1e-4)


def test_precily_restores_the_published_learning_rates_and_dropouts_of_which_1_7_0_kept_two() -> None:
    space = PrecilyPredictor.get_hyperparameter_space()

    assert all(admits(space["learning_rate"], value) for value in (1e-3, 1e-4, 1e-5))
    assert all(admits(space["dropout"], value) for value in (0.1, 0.3, 0.5))
