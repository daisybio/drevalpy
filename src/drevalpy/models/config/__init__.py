"""Model configs: which featurizers and predictor a model is composed of, read from a recipe, mapping or YAML file."""

from __future__ import annotations

from .featurizer import FeaturizerConfig
from .model import ModelConfig, from_dict, from_recipe, from_yaml
from .predictor import PredictorConfig

__all__ = [
    "FeaturizerConfig",
    "ModelConfig",
    "PredictorConfig",
    "from_dict",
    "from_recipe",
    "from_yaml",
]
