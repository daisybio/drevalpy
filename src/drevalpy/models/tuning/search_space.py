"""Drawing hyperparameters from the search space of a model.

The space itself is :attr:`drevalpy.models.config.ModelConfig.hyperparameter_space`. :func:`draw` turns a space into
values for one Optuna trial. :func:`per_drug_space` narrows a space to the discrete one per-drug tuning draws from,
so the featurizer fits of different drugs coincide.

An entry with a ``grid`` is drawn by position: Optuna sees an integer index into the grid, so TPE treats the grid as an
ordered axis, and :func:`draw` returns the grid value. Multi-drug tuning drops every grid with :func:`without_grids` and
draws from the full range. :func:`optuna_grid` lists the values Optuna draws for a space of discrete entries, so a
study whose space is small enough can try every combination with a grid sampler.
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

    A ``fixed`` entry keeps its ``default`` without asking the trial. An entry with a ``grid`` is sampled as an index
    into the grid and returned as the grid value. A ``pow2`` entry is sampled as an integer exponent and returned as the
    power of two, so replaying a trial's ``params`` through this function
    (``optuna.trial.FixedTrial``) gives the values it trained with.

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
        elif "grid" in spec:
            result[name] = spec["grid"][trial.suggest_int(name, 0, len(spec["grid"]) - 1)]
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


def default_params(space: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the parameters of the trial that draws every entry of *space* at its ``default``.

    These are the values :func:`draw` reads from an Optuna trial, not the decoded ones, in the same encoding as
    :func:`optuna_grid`: the index into a ``grid`` or into a categorical list of lists, the exponent of a ``pow2``
    entry. Fixed entries are skipped.

    :param space: A search space.
    :returns: The parameters of the default trial, as ``optuna.Study.enqueue_trial`` takes them; ``None`` when a
        default is not one a trial can draw (outside the range, absent from the grid or choices).
    """
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = space_type(spec)
        if kind is SpaceType.FIXED:
            continue
        value = _default_param(spec, kind)
        if value is None:
            return None
        params[name] = value
    return params


def _default_param(spec: Mapping[str, Any], kind: SpaceType) -> Any:
    """Return the parameter Optuna draws for the default of one non-fixed entry, or ``None`` when it cannot draw it."""
    default = spec["default"]
    if "grid" in spec or kind is SpaceType.CATEGORICAL:
        options = list(spec["grid"] if "grid" in spec else spec.get("choices", []))
        if default not in options:
            return None
        nested = "grid" in spec or any(isinstance(option, (list, tuple, dict)) for option in options)
        return options.index(default) if nested else default
    if kind is SpaceType.POW2:
        exponent = math.log2(default) if default > 0 else math.nan
        return int(exponent) if exponent.is_integer() and spec["low"] <= exponent <= spec["high"] else None
    if not spec["low"] <= default <= spec["high"]:
        return None
    return int(default) if kind is SpaceType.INT else float(default)


def at_values(space: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """Return *space* with the ``default`` of each entry replaced by the value the spec being tuned holds for it.

    A spec holds the defaults of its space unless the caller overrode some (``with_hyperparameters({"epochs": 3})``).
    A ``fixed`` entry then stays at the override in every trial, and trial 0 of a tuned entry is the override, so
    trial 0 is the configuration the spec would have been fitted with untuned.

    :param space: A search space.
    :param values: The spec's values under the qualified keys of *space*; an entry without one keeps its default.
    :returns: The same entries with the spec's values as their defaults.
    """
    return {name: {**spec, "default": values.get(name, spec["default"])} for name, spec in space.items()}


def without_grids(space: Mapping[str, Any]) -> dict[str, Any]:
    """Return *space* with the ``grid`` removed from every entry, so a draw covers the full ranges.

    :param space: A search space.
    :returns: The same entries without a ``grid``.
    """
    return {name: {key: value for key, value in spec.items() if key != "grid"} for name, spec in space.items()}


def optuna_grid(space: Mapping[str, Any]) -> dict[str, list[Any]] | None:
    """List the values Optuna draws for each entry of *space*, when every entry is discrete.

    These are the parameter values of :func:`draw`, not the decoded ones: the index for an entry with a ``grid`` and for
    a categorical entry whose choices are lists, the exponent for a ``pow2`` entry. Fixed entries are skipped.

    :param space: A search space.
    :returns: The values per drawn entry, in the form ``optuna.samplers.GridSampler`` takes; ``None`` when an entry
        has no finite list of values: a ``float`` or a logarithmic ``int`` without a grid.
    """
    values: dict[str, list[Any]] = {}
    for name, spec in space.items():
        if space_type(spec) is SpaceType.FIXED:
            continue
        entry_values = _optuna_values(spec)
        if entry_values is None:
            return None
        values[name] = entry_values
    return values


def _optuna_values(spec: Mapping[str, Any]) -> list[Any] | None:
    """Return the values Optuna draws for one entry, or ``None`` when they are not a finite list."""
    kind = space_type(spec)
    if "grid" in spec:
        return list(range(len(spec["grid"])))
    if kind is SpaceType.CATEGORICAL:
        choices = list(spec.get("choices", []))
        nested = any(isinstance(choice, (list, tuple, dict)) for choice in choices)
        return list(range(len(choices))) if nested else choices
    if kind is SpaceType.POW2 or (kind is SpaceType.INT and not spec.get("log", False)):
        return list(range(int(spec["low"]), int(spec["high"]) + 1))
    return None


@dataclass(frozen=True)
class PerDrugSpace:
    """The space a per-drug study draws from, with what narrowing it left out."""

    space: dict[str, Any]
    """Predictor entries without their grids; each featurizer entry gridded, categorical or fixed."""

    continuous_keys: tuple[str, ...]
    """Sorted keys of featurizer ``int``, ``float`` and ``pow2`` entries without a grid, held at their defaults."""

    n_configurations: int
    """Product of the lengths of the featurizer grids and choices: the most featurizer fits per fold."""


def per_drug_space(space: Mapping[str, Any]) -> PerDrugSpace:
    """Narrow *space* to the discrete space per-drug tuning draws from.

    Predictor entries pass through without a grid, so they keep their full ranges. A featurizer entry with a ``grid``
    keeps its numeric entry, with the grid sorted and extended by the ``default``, so :func:`draw` draws it from the
    grid. A featurizer ``categorical`` entry stays, and any other featurizer entry becomes ``fixed`` at its
    ``default``.

    :param space: The qualified, non-fixed search space of a model.
    :returns: The narrowed space, the sorted keys fixed for lack of a grid and the number of featurizer
        configurations (1 without featurizer entries).
    """
    narrowed: dict[str, Any] = {}
    continuous: list[str] = []
    lengths: list[int] = []
    for name, spec in space.items():
        if name.startswith(f"{PREDICTOR_SLOT}."):
            narrowed[name] = without_grids({name: spec})[name]
        elif "grid" in spec:
            grid = sorted(set(spec["grid"]) | {spec["default"]})
            narrowed[name] = {**spec, "grid": grid}
            lengths.append(len(grid))
        elif space_type(spec) is SpaceType.CATEGORICAL:
            narrowed[name] = spec
            lengths.append(len(spec.get("choices", [])))
        else:
            narrowed[name] = {"type": SpaceType.FIXED, "default": spec["default"]}
            if space_type(spec) is not SpaceType.FIXED:
                continuous.append(name)
    return PerDrugSpace(narrowed, tuple(sorted(continuous)), math.prod(lengths))
