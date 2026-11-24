"""Splitter registry: maps mode names to validated splitter functions.

A splitter is any callable with the signature::

    (dataset: Dataset, n_splits: int, validation_ratio: float, random_state: int,
     *, quality: CurveQuality) -> list[Fold]

``quality`` is the curve-quality rule the caller asked for. A splitter receives the unfiltered
dataset and decides which pairs to use, normally ``observed_mask(dataset, quality)``; it may
deliberately ignore the rule. Registering a function without a ``quality`` parameter raises.

Register custom splitters with the ``@register`` decorator; validation runs automatically
after each split, with no way to bypass it. The registry also records the mode, the position and the split
arguments in each returned fold, so a splitter leaves those fields of its folds unset.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Protocol

from drevalpy.errors import InvalidInputError
from drevalpy.registry._registry import Registry
from drevalpy.types import Dataset, Fold

from ._groups import Validation
from ._validation import validate_folds

if TYPE_CHECKING:
    from drevalpy.data.quality import CurveQuality


class Splitter(Protocol):
    """Protocol defining the splitter callable signature."""

    def __call__(
        self,
        dataset: Dataset,
        n_splits: int = 5,
        validation_ratio: float = 0.1,
        random_state: int = 42,
        *,
        quality: CurveQuality,
    ) -> list[Fold]:
        """Execute the splitter."""
        ...


#: Every registered splitter, wrapped with its validation, under its canonical mode name.
splitter_registry: Registry[Splitter] = Registry("split mode")


def _wrap_with_validation(fn: Splitter, mode: str, validation: Validation) -> Splitter:
    """Wrap a splitter so validation runs and each fold records its split mode, position and split arguments."""

    @wraps(fn)
    def wrapper(
        dataset: Dataset,
        n_splits: int = 5,
        validation_ratio: float = 0.1,
        random_state: int = 42,
        *,
        quality: CurveQuality,
    ) -> list[Fold]:
        folds = fn(dataset, n_splits, validation_ratio, random_state, quality=quality)
        validate_folds(folds, validation, dataset)
        return [
            replace(
                fold,
                split_mode=mode,
                fold_index=i,
                n_splits=len(folds),
                validation_ratio=validation_ratio,
                random_state=random_state,
            )
            for i, fold in enumerate(folds)
        ]

    return wrapper  # type: ignore[return-value]


def _require_quality_parameter(fn: Splitter, mode: str) -> None:
    """Reject a splitter that cannot receive the ``quality`` keyword.

    :param fn: Splitter being registered.
    :param mode: Mode name, for the message.
    :raises InvalidInputError: If *fn* has neither a ``quality`` parameter nor ``**kwargs``.
    """
    parameters = inspect.signature(fn).parameters
    if "quality" not in parameters and not any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        raise InvalidInputError(
            f"Splitter {mode!r} must accept a keyword parameter 'quality: CurveQuality'; "
            "add `*, quality` to its signature and call observed_mask(dataset, quality)."
        )


def register(
    mode: str,
    *,
    description: str,
    validation: Validation | str,
    replace: bool = False,
) -> Callable[[Splitter], Splitter]:
    """Return a decorator that registers a splitter function under a mode name.

    The splitter is wrapped so that validation runs after every call. Registering a mode
    that is already taken raises ``ValueError`` unless *replace* is true; a function without a
    ``quality`` parameter raises ``InvalidInputError``.

    :param mode: Mode name (e.g. ``"LPO"``, or a custom name).
    :param description: Human-readable description of the splitting approach.
    :param validation: Which leakage constraint to enforce: a :class:`Validation` or its value
        (``"LSO"``, ``"LDO"``, ``"LPO"``, ``"LTO"``, ``"LStO"``).
    :param replace: Replace an already-registered mode instead of raising.
    :returns: Decorator that registers and returns the wrapped function.
    :raises InvalidInputError: If *validation* is not a leakage constraint.

    Example::

        @register("MY_LSO", description="Custom LSO with fraction", validation="LSO")
        def my_lso(dataset, n_splits=5, validation_ratio=0.1, random_state=42, *, quality): ...
    """
    try:
        constraint = Validation(validation)
    except ValueError:
        raise InvalidInputError(
            f"Splitter {mode!r} declares validation={validation!r}; expected one of {', '.join(Validation)}."
        ) from None

    def decorator(fn: Splitter) -> Splitter:
        _require_quality_parameter(fn, mode)
        metadata = {"description": description, "validation": constraint}
        return splitter_registry.register(
            mode, _wrap_with_validation(fn, mode, constraint), metadata=metadata, replace=replace
        )

    return decorator


def get(mode: str) -> Splitter:
    """Return the validated splitter registered under *mode*.

    An unknown *mode* raises :class:`~drevalpy.errors.UnknownNameError`.

    :param mode: Registered mode name.
    :returns: Splitter callable, with validation baked in.
    """
    return splitter_registry.get(mode)
