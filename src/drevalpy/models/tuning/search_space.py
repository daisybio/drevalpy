"""Drawing hyperparameters from the search space of a model.

The space itself is :attr:`drevalpy.models.config.ModelConfig.hyperparameter_space`. :func:`draw` turns a space into
values for one Optuna trial. :func:`per_drug_space` narrows a space to the discrete one per-drug tuning draws from,
so the featurizer fits of different drugs coincide.

Multi-drug tuning ignores the ``grid`` of an entry and draws from its full range.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from drevalpy.components.hyperparameter_space import SpaceType, space_type
from drevalpy.models.hyperparameters import PREDICTOR_SLOT

MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS = 100
"""Featurizer configurations of a per-drug space above which tuning warns: each may cost one fit per fold."""


def _suggest_categorical(trial: Any, name: str, choices: list[Any]) -> Any:
    """Draw one of *choices*, which may be lists such as layer widths.

    Optuna only accepts ``None``, booleans, numbers and strings as categorical choices, so a
    choice list holding anything else is drawn by index.

    :param trial: An ``optuna.Trial`` instance.
    :param name: Parameter name.
    :param choices: The values to choose from.
    :returns: The chosen value.
    """
    if any(isinstance(choice, (list, tuple, dict)) for choice in choices):
        return choices[trial.suggest_categorical(name, list(range(len(choices))))]
    return trial.suggest_categorical(name, choices)


def draw(trial: Any, space: Mapping[str, Any]) -> dict[str, Any]:
    """Draw one value per entry of *space* from an Optuna trial.

    A ``fixed`` entry keeps its ``default`` without asking the trial. A ``pow2`` entry is sampled as
    an integer exponent and returned as the power of two, so replaying a trial's ``params`` through
    this function (``optuna.trial.FixedTrial``) gives the values it trained with.

    :param trial: An ``optuna.Trial`` instance.
    :param space: Search space such as
        ``{"alpha": {"type": "float", "low": 0.001, "high": 10.0, "log": True, "default": 1.0}}``.
    :returns: Drawn values under the keys of *space*.
    """
    result: dict[str, Any] = {}
    for name, spec in space.items():
        kind = space_type(spec)
        if kind is SpaceType.FIXED:
            result[name] = spec["default"]
        elif kind is SpaceType.INT:
            result[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]), log=spec.get("log", False))
        elif kind is SpaceType.FLOAT:
            result[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), log=spec.get("log", False)
            )
        elif kind is SpaceType.CATEGORICAL:
            result[name] = _suggest_categorical(trial, name, list(spec.get("choices", [])))
        elif kind is SpaceType.POW2:
            result[name] = 2 ** trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
    return result


@dataclass(frozen=True)
class PerDrugSpace:
    """The space a per-drug study draws from, with what narrowing it left out."""

    space: dict[str, Any]
    """Predictor entries as declared; each featurizer entry categorical or fixed."""

    continuous_keys: tuple[str, ...]
    """Sorted keys of featurizer ``int``, ``float`` and ``pow2`` entries without a grid, held at their defaults."""

    n_configurations: int
    """Product of the lengths of the featurizer grids and choices: the most featurizer fits per fold."""


def per_drug_space(space: Mapping[str, Any]) -> PerDrugSpace:
    """Narrow *space* to the discrete space per-drug tuning draws from.

    Predictor entries pass through. A featurizer entry with a ``grid`` becomes a ``categorical`` entry over the grid,
    a featurizer ``categorical`` entry stays, and any other featurizer entry becomes ``fixed`` at its ``default``.

    :param space: The qualified, non-fixed search space of a model.
    :returns: The narrowed space, the sorted keys fixed for lack of a grid and the number of featurizer
        configurations (1 without featurizer entries).
    """
    narrowed: dict[str, Any] = {}
    continuous: list[str] = []
    lengths: list[int] = []
    for name, spec in space.items():
        if name.startswith(f"{PREDICTOR_SLOT}."):
            narrowed[name] = spec
        elif "grid" in spec:
            narrowed[name] = {"type": SpaceType.CATEGORICAL, "choices": list(spec["grid"]), "default": spec["default"]}
            lengths.append(len(spec["grid"]))
        elif space_type(spec) is SpaceType.CATEGORICAL:
            narrowed[name] = spec
            lengths.append(len(spec.get("choices", [])))
        else:
            narrowed[name] = {"type": SpaceType.FIXED, "default": spec["default"]}
            if space_type(spec) is not SpaceType.FIXED:
                continuous.append(name)
    return PerDrugSpace(narrowed, tuple(sorted(continuous)), math.prod(lengths))
