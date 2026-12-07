"""Search-space entries: their validation, their defaults, and the tunable-component hooks.

Optuna checks the bounds and choices of an entry only when a trial draws it. The checks here run
earlier, when a component registers or a config is built, and cover what Optuna never sees: the
``default`` an untuned model is built with, and values a user passes (:func:`admits`).

An ``int``, ``float`` or ``pow2`` entry may carry an optional ``grid``: a non-empty list of distinct values the
entry admits, one of which is the ``default``. Multi-drug tuning ignores it and draws from the full range. Per-drug
tuning draws a featurizer entry only from its grid (see
:func:`drevalpy.models.tuning.search_space.per_drug_space`), so that the featurizer fits of different drugs coincide
and a cache can serve them; for ``pow2`` the grid values are the powers themselves, such as ``[64, 128, 256]``. A
``fixed`` entry takes no grid, and a ``categorical`` entry needs none, since its ``choices`` are already discrete.
:class:`TunableComponent` lives here rather than in either component package, so ``Featurizer``
and ``Predictor`` need not depend on each other.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from enum import StrEnum
from typing import Any, ClassVar, NoReturn

__all__ = [
    "TunableComponent",
    "admits",
    "default_values",
    "effective_space",
    "fixed_entries",
    "is_fixed",
    "validate_component_hyperparameter_space",
    "validate_hyperparameter_space",
]


class SpaceType(StrEnum):
    """The ``type`` of a search-space entry: how tuning draws its value."""

    FIXED = "fixed"
    """Tuning never draws it; the entry's ``default`` is the value."""

    INT = "int"
    """An integer in ``[low, high]``, on a log scale with ``log``."""

    FLOAT = "float"
    """A float in ``[low, high]``, on a log scale with ``log``."""

    CATEGORICAL = "categorical"
    """One of ``choices``; the type of an entry that declares none."""

    POW2 = "pow2"
    """A power of two ``2**e``, with the exponent ``e`` an integer in ``[low, high]``."""

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        """Reject an unknown type with the list of known ones.

        :param value: The type that matched no member.
        :raises ValueError: Always.
        """
        raise ValueError(f"Unknown hyperparameter type {value!r}. Available: {', '.join(cls)}")


def space_type(spec: Mapping[str, Any]) -> SpaceType:
    """Return the type of the search-space entry *spec*: its ``type``, else ``categorical``.

    :param spec: One search-space entry.
    :returns: The entry's type; a ``type`` that is not a :class:`SpaceType` raises ``ValueError``.
    """
    return SpaceType(spec.get("type", SpaceType.CATEGORICAL))


def is_fixed(spec: Mapping[str, Any]) -> bool:
    """Return whether *spec* is a ``{"type": "fixed", "default": v}`` entry that tuning never draws.

    :param spec: One search-space entry.
    :returns: ``True`` for a fixed entry.
    """
    return spec.get("type") == SpaceType.FIXED


def fixed_entries(values: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Declare each of *values* as a fixed search-space entry.

    :param values: Parameter names mapped to the value tuning must leave untouched.
    :returns: ``{"type": "fixed", "default": value}`` per name.
    """
    return {name: {"type": SpaceType.FIXED, "default": value} for name, value in values.items()}


def _plain(value: Any) -> Any:
    """Return *value* with tuples turned into lists, recursively, so frozen and YAML values compare equal."""
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _is_number(value: Any, *, integer: bool) -> bool:
    """Return whether *value* is a real number (an integer if *integer*); ``bool`` is neither."""
    if isinstance(value, bool):
        return False
    return isinstance(value, int) if integer else isinstance(value, (int, float))


def admits(spec: Mapping[str, Any], value: Any) -> bool:
    """Return whether *value* lies in the search-space entry *spec*, i.e. whether tuning could draw it.

    ``fixed`` entries admit any value: they are never drawn. ``int`` and
    ``float`` entries admit numbers in ``[low, high]``, ``pow2`` entries the powers ``2**low`` to
    ``2**high``, and ``categorical`` entries an element of ``choices`` (tuples and lists compare equal).
    Only the bounds and choices an entry declares are checked. An entry of an unknown ``type``
    raises ``ValueError``, as :func:`space_type` does.

    :param spec: One search-space entry.
    :param value: A hyperparameter value.
    :returns: ``True`` when *value* is inside *spec*.
    """
    if is_fixed(spec):
        return True
    kind = space_type(spec)
    if kind is SpaceType.CATEGORICAL:
        return "choices" not in spec or _plain(value) in [_plain(choice) for choice in spec["choices"]]
    if not _is_number(value, integer=kind is not SpaceType.FLOAT):
        return False
    if kind is SpaceType.POW2:
        if value <= 0 or value & (value - 1):
            return False
        value = value.bit_length() - 1
    return spec.get("low", value) <= value <= spec.get("high", value)


def _problem(name: str, spec: Any) -> str | None:
    """Phrase what is wrong with one search-space entry, or return ``None`` for a valid one."""
    if not isinstance(spec, Mapping):
        return f"non-mapping spec for {name!r}"
    try:
        space_type(spec)
    except ValueError:
        return f"unknown 'type' (one of {', '.join(SpaceType)}) for {name!r}"
    if "default" not in spec:
        return f"missing 'default' for {name!r}"
    if not admits(spec, spec["default"]):
        return f"'default' outside the range or choices for {name!r}"
    if "grid" in spec:
        return _grid_problem(name, spec)
    return None


def _grid_problem(name: str, spec: Mapping[str, Any]) -> str | None:
    """Phrase what is wrong with the ``grid`` of one entry, or return ``None`` for a valid one."""
    if space_type(spec) not in (SpaceType.INT, SpaceType.FLOAT, SpaceType.POW2):
        return f"'grid' not allowed for the {space_type(spec)} entry {name!r}"
    grid = spec["grid"]
    if not isinstance(grid, (list, tuple)) or not grid:
        return f"'grid' must be a non-empty list for {name!r}"
    if any(not admits(spec, value) for value in grid):
        return f"'grid' value outside the range for {name!r}"
    if len(set(grid)) != len(grid):
        return f"'grid' has duplicate values for {name!r}"
    if spec["default"] not in grid:
        return f"'grid' does not contain the 'default' for {name!r}"
    return None


def validate_hyperparameter_space(space: Mapping[str, Any] | None, *, context: str) -> None:
    """Reject entries that are not mappings of a known ``type`` with a ``default`` that :func:`admits`.

    :param space: Local or merged hyperparameter space, or ``None`` / empty.
    :param context: Label included in error messages (class or config field).
    :raises ValueError: Listing every invalid entry.
    """
    problems = [problem for name, spec in (space or {}).items() if (problem := _problem(str(name), spec))]
    if problems:
        raise ValueError(f"Invalid hyperparameter space in {context}: " + "; ".join(problems))


def default_values(space: Mapping[str, Any] | None, *, context: str) -> dict[str, Any]:
    """Validate *space* and return the ``default`` of every entry.

    :param space: Local or merged hyperparameter space, or ``None`` / empty.
    :param context: Label included in error messages (class or config field).
    :returns: Parameter names mapped to their declared ``default`` values.
    """
    validate_hyperparameter_space(space, context=context)
    return {name: spec["default"] for name, spec in (space or {}).items()}


def effective_space(declared: Mapping[str, Any] | None, cls: type[Any]) -> dict[str, Any]:
    """Return the search space a component is tuned over: the one its config declares, else its class's.

    Only an undeclared space (``None``) falls back to the class; a declared empty space tunes nothing.

    :param declared: The ``hyperparameter_space`` of the component's config.
    :param cls: The component class, whose ``get_hyperparameter_space()`` is the fallback.
    :returns: A plain copy of the space, which the caller may change.
    """
    if declared is not None:
        return {name: dict(spec) for name, spec in declared.items()}
    return dict(cls.get_hyperparameter_space())


def validate_component_hyperparameter_space(name: str, cls: type[Any]) -> None:
    """Validate ``cls.get_hyperparameter_space()`` at registration time.

    :param name: Registry name under which *cls* is being registered.
    :param cls: Component class exposing ``get_hyperparameter_space``.
    """
    getter = getattr(cls, "get_hyperparameter_space", None)
    if not callable(getter):
        return
    validate_hyperparameter_space(
        getter(),
        context=f"{name!r} ({cls.__name__}.get_hyperparameter_space())",
    )


class TunableComponent:
    """The tuning hooks every component kind declares identically.

    Both ``Featurizer`` and ``Predictor`` are tuned by the same search-space
    grammar. The default here is the no-op end of the contract: a component with
    nothing to tune returns an empty space.

    Subclasses override ``get_hyperparameter_space`` to declare what is tunable. A component
    that tunes nothing sets :attr:`fixed_hyperparameters` instead.
    ``default_hyperparameters`` is not an override point - it reads whatever the
    space declares, including its ``fixed`` entries.
    """

    #: Parameter names mapped to values tuning never draws; the default space declares exactly these.
    fixed_hyperparameters: ClassVar[Mapping[str, Any]] = {}

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return tunable hyperparameter specs for tuning.

        :returns: Mapping of parameter name to search-space spec dicts: a ``fixed`` entry per
            :attr:`fixed_hyperparameters` item, so empty by default. The values are copies, so a
            caller may mutate a list default without changing the class.
        """
        return fixed_entries(deepcopy(dict(cls.fixed_hyperparameters)))

    @classmethod
    def default_hyperparameters(cls) -> dict[str, object]:
        """Return default hyperparameter values from the search space.

        :returns: Parameter names mapped to their declared ``default`` values.
        """
        return default_values(cls.get_hyperparameter_space(), context=f"{cls.__name__}.get_hyperparameter_space()")
