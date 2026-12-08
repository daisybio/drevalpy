"""Helpers shared by the conformance checks of :mod:`~drevalpy.testing.conformance` and the inductive checks.

Kept apart from both so the check modules can import them without importing each other:
the error every check raises, the requirement and construction helpers, and the synthetic
inputs a check falls back on.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from drevalpy.components.featurizers.featurizer import Featurizer
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import InputKind, predictor_inputs
from drevalpy.data import synthetic
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_block import FeatureBlock
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.predictor_input import PredictorInput

from .inputs import build_synthetic_input


class ConformanceError(AssertionError):
    """Raised when a component does not honour the featurizer/predictor contract.

    Subclasses ``AssertionError`` so a failure reads as a test failure when
    raised from inside a test.
    """


def require(condition: object, message: str) -> None:
    """Raise :class:`ConformanceError` with *message* unless *condition* holds."""
    if not condition:
        raise ConformanceError(message)


def _side(cls: type[Any]) -> Side:
    """Return the side the checks run *cls* on: the side it is registered on.

    :param cls: Registered featurizer class.
    :returns: Its ``side``; a :class:`ConformanceError` is raised if *cls* is not registered.
    """
    side = getattr(cls, "side", None)
    require(side is not None, f"{cls.__name__} has no side; register it with register_featurizer(..., side=...)")
    return Side(side)


def instantiate(cls: type[Any], base: type[Any], kwargs: Mapping[str, Any]) -> Any:
    """Construct *cls* with *kwargs* and require the result to be a *base*.

    :param cls: Component class to instantiate.
    :param base: The component base class the instance must derive from.
    :param kwargs: Constructor keyword arguments.
    :returns: The constructed instance.
    :raises ConformanceError: If construction raises ``TypeError`` or the result is not a *base*.
    """
    try:
        instance = cls(**kwargs)
    except TypeError as exc:
        msg = f"{cls.__name__} could not be constructed with {dict(kwargs)!r}: {exc}"
        raise ConformanceError(msg) from exc
    require(isinstance(instance, base), f"{cls.__name__} is not a {base.__name__} subclass instance")
    return instance


def feature_source_for(cls: type[Featurizer], dataset: Dataset) -> FeatureSource:
    """Return a feature source over every entity of a side the featurizer supports.

    :param cls: Registered featurizer class; its own side is used.
    :param dataset: Dataset to wrap.
    :returns: A source for that side.
    """
    side = _side(cls)
    return FeatureSource(dataset, side)


def same_values(got: FeatureBlock, want: FeatureBlock, *, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    """Return whether two blocks hold the same values.

    Numeric values agree within float tolerance. A ragged block is compared entry by entry, each
    entry exactly, since ``==`` on an object array of arrays has no single truth value; other
    values are compared with ``==``.

    :param got: Block of the loaded copy.
    :param want: Block of the original.
    :param rtol: Relative tolerance of numeric values.
    :param atol: Absolute tolerance of numeric values.
    :returns: ``True`` if the values agree.
    """
    got_values, want_values = np.asarray(got.values), np.asarray(want.values)
    if got_values.shape != want_values.shape:
        return False
    if want_values.dtype.kind in "biufc":
        return bool(np.allclose(got_values, want_values, rtol=rtol, atol=atol, equal_nan=True))
    if want.format == FeatureFormat.RAGGED_SEQUENCE:
        return all(
            np.array_equal(got_entry, want_entry, equal_nan=np.asarray(want_entry).dtype.kind in "fc")
            for got_entry, want_entry in zip(got_values, want_values, strict=True)
        )
    return bool(np.all(got_values == want_values))


def default_input(cls: type[Predictor]) -> PredictorInput:
    """Return the synthetic input a predictor check runs on when the caller passes none.

    A predictor that declares ``drug_inputs = Inputs.none()`` gets no drug features, as
    in a real run, where it is configured without a drug featurizer. The input carries the
    response layers the predictor declares in ``response_layers``.

    :param cls: Predictor class under check.
    :returns: A featurized :class:`PredictorInput` over the synthetic dataset.
    """
    if predictor_inputs(cls, Side.DRUG).kind is InputKind.NONE:
        return build_synthetic_input(synthetic(), n_drug_features=None, response_layers=cls.response_layers)
    return build_synthetic_input(synthetic(), response_layers=cls.response_layers)
