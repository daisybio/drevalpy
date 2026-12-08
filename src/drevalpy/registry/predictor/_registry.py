"""The predictor registry and its ``register`` decorator."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from drevalpy.components.hyperparameter_space import validate_component_hyperparameter_space
from drevalpy.components.predictors.inputs import predictor_inputs
from drevalpy.registry._component import LiteratureReference, component_decorator
from drevalpy.registry._registry import Registry
from drevalpy.types.data.feature_source import Side
from drevalpy.types.enums import Accelerator

#: Every registered predictor class, in registration order.
predictor_registry: Registry[type[Any]] = Registry("predictor")


def _validate(name: str, cls: type[Any]) -> None:
    """Check that both sides declare their inputs and that the hyperparameter space is valid.

    ``predictor_inputs`` raises ``TypeError`` for a side without a declaration.

    :param name: Registry name under which *cls* is being registered.
    :param cls: Predictor class.
    """
    for side in Side:
        predictor_inputs(cls, side)
    validate_component_hyperparameter_space(name, cls)


def register(
    name: str,
    *,
    description: str,
    tags: Iterable[str] | None = None,
    reference: LiteratureReference | None = None,
    accelerator: Accelerator | str = Accelerator.NONE,
    license: str | None = None,
    artifact_license: str | None = None,
    transductive: bool = False,
    replace: bool = False,
) -> Callable[[type[Any]], type[Any]]:
    """Return a class decorator that registers a predictor under *name*.

    What the predictor reads from each side is its ``sample_inputs`` / ``drug_inputs``
    declaration; registration checks that both are declared.

    :param name: Registry name used in ``ModelConfig`` and recipes.
    :param description: Short human-readable summary for catalog listings.
    :param tags: Optional discovery tags.
    :param reference: Optional literature citation metadata.
    :param accelerator: ``"optional"`` when the predictor uses a torch accelerator if
        there is one, ``"required"`` when it cannot run without one.
    :param license: SPDX license of the code the predictor was ported from. Without one, the
        predictor has the license of the package that ships it.
    :param artifact_license: SPDX license of the third-party files the predictor downloads.
    :param transductive: Whether the predictor reads, when it is fitted, the features of the entities it
        will be asked to predict, or gives an entity an output that depends on the other entities it is
        given with. Only a transductive predictor receives the unlabelled entities of a fit
        (``data.unlabelled``), and results and plots mark the models that use one.
    :param replace: Replace a predictor already registered under *name* instead of raising.
    :returns: Class decorator that registers and returns the decorated predictor.
    """
    return component_decorator(
        predictor_registry,
        name,
        description=description,
        tags=tags,
        reference=reference,
        accelerator=accelerator,
        license=license,
        artifact_license=artifact_license,
        transductive=transductive,
        replace=replace,
        validate=_validate,
    )
