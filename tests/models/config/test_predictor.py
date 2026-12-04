"""``PredictorConfig``: accepted spellings, its search space, immutability and instantiation."""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from drevalpy.models.config import PredictorConfig
from drevalpy.registry.predictor import predictor_registry

PREDICTOR_SPACE = {"n_estimators": {"type": "int", "low": 2, "high": 20, "default": 4}}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("randomForest", {"name": "randomForest"}),
        ({"name": "randomForest"}, {"name": "randomForest"}),
        (
            {"name": "randomForest", "hyperparameter_space": PREDICTOR_SPACE},
            {"name": "randomForest", "hyperparameter_space": PREDICTOR_SPACE},
        ),
        (
            {"name": "randomForest", "hyperparameter_space": PREDICTOR_SPACE, "defaults": {"n_estimators": 10}},
            {
                "name": "randomForest",
                "hyperparameter_space": {"n_estimators": {**PREDICTOR_SPACE["n_estimators"], "default": 10}},
            },
        ),
    ],
    ids=["name", "canonical", "space", "defaults-in-declared-space"],
)
def test_accepted_predictor_spellings_validate_to_the_canonical_config(raw: object, expected: dict) -> None:
    assert PredictorConfig.model_validate(raw) == PredictorConfig.model_construct(**expected)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"neuralNetwork": {"units_per_layer": [16, 8, 4]}}, "A predictor must be a recipe string or a mapping"),
        (
            {"name": "randomForest", "defaults": {"not_a_knob": 1}},
            "defaults of predictor 'randomForest': 'not_a_knob' is not a tunable hyperparameter",
        ),
        (123, "A predictor must be a recipe string or a mapping"),
    ],
    ids=["one-key", "defaults-not-tunable", "not-a-config"],
)
def test_rejected_predictor_spellings(raw: object, match: str) -> None:
    with pytest.raises(ValidationError, match=re.escape(match)):
        PredictorConfig.model_validate(raw)


class TestHyperparameterSpaceValidation:
    @pytest.mark.parametrize(
        ("space", "match"),
        [
            ({"n_estimators": {"low": 1, "high": 5}}, "default"),
            ({"n_estimators": 5}, "n_estimators"),
            ({"n_estimators": {"low": 1}}, r"PredictorConfig\('randomForest'\).hyperparameter_space"),
        ],
        ids=["no-default", "non-mapping-entry", "error-names-the-config"],
    )
    def test_rejects_invalid_entries(self, space, match) -> None:
        with pytest.raises(ValidationError, match=match):
            PredictorConfig.model_validate({"name": "randomForest", "hyperparameter_space": space})


class TestCreateInstance:
    def test_builds_the_registered_class(self) -> None:
        instance = PredictorConfig(name="elasticNet").create_instance({"alpha": 0.1, "l1_ratio": 0.5})

        assert isinstance(instance, predictor_registry.get("elasticNet"))
        assert PredictorConfig(name="naiveMeanEffects").create_instance() is not None

    def test_unknown_name_raises_at_instantiation_time(self) -> None:
        config = PredictorConfig.model_construct(name="notAPredictor", hyperparameter_space=None)

        with pytest.raises(ValueError, match="notAPredictor"):
            config.create_instance()
