"""``FeaturizerConfig``: one node of a featurizer tree, checked against its registered class.

What a config may set is read from the class's ``__init__`` and ``input_views``, never from a
list kept beside the featurizer, so a typo or a view the featurizer cannot read fails when the
config is built, with the valid choices. A name not registered on its side is left to
``ModelConfig``, which reports it as the registry does.
"""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, model_validator

from drevalpy.components.featurizers.featurizer import CONCAT
from drevalpy.components.hyperparameter_space import effective_space, validate_hyperparameter_space
from drevalpy.errors import UnknownNameError
from drevalpy.models.config._parse import DEFAULTS, component_fields, expand_featurizer_recipe, fold_defaults
from drevalpy.models.config.immutable import FrozenMapping, thaw_value
from drevalpy.registry.featurizer import get as get_featurizer
from drevalpy.types.data.feature_source import Side

if TYPE_CHECKING:
    from drevalpy.components.featurizers.featurizer import Featurizer
    from drevalpy.types.data.feature_format import FeatureFormat

#: Constructor parameters a config sets through a field of its own, not through ``options``.
_FIELDS = frozenset({"view", "featurizers"})


def requires_explicit_view(cls: type[Any]) -> bool:
    """Return whether a featurizer reads only the view its config names, so a config must name one.

    :param cls: Featurizer class.
    :returns: ``True`` when it declares no ``input_views`` and its ``view`` parameter has no default.
    """
    parameter = inspect.signature(cls).parameters.get("view")
    return not cls.input_views and parameter is not None and parameter.default is parameter.empty


def _with_side(raw: object, side: Side | str) -> object:
    """Return a recipe string or mapping as fields with *side* filled in; anything else unchanged."""
    if isinstance(raw, str):
        raw = expand_featurizer_recipe(raw)
    return {"side": str(side), **raw} if isinstance(raw, Mapping) else raw


class FeaturizerConfig(BaseModel):
    """Which featurizer to build for one side, and how: a node of a featurizer tree.

    ``name`` is looked up in the registry of ``side``; ``view`` selects the input matrix,
    ``options`` fix constructor values and ``hyperparameter_space`` replaces the class's search
    space. ``featurizers`` holds the children of a ``concatFeaturizers`` node, which inherit its
    side. A mapping may also carry ``defaults``, which move the ``default`` of search-space entries.
    :meth:`parse` also reads a recipe string. The config is deeply frozen.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    side: Side
    view: str | None = None
    featurizers: tuple[FeaturizerConfig, ...] | None = None
    options: FrozenMapping | None = None
    hyperparameter_space: FrozenMapping | None = None

    @classmethod
    def parse(cls, raw: object, side: Side | str) -> FeaturizerConfig:
        """Validate a featurizer config in any accepted spelling for *side*.

        :param raw: A recipe string (``name``, ``name[view]``, ``a+b``), a mapping of fields or a
            ``FeaturizerConfig``.
        :param side: The side the featurizer is used on.
        :returns: The validated config.
        :raises ValueError: If *raw* sets the other side. Validation errors propagate.
        """
        config = raw if isinstance(raw, FeaturizerConfig) else cls.model_validate(_with_side(raw, side))
        if config.side != side:
            raise ValueError(
                f"featurizer {config.name!r} has side {config.side.value!r} but is used on the {side} side"
            )
        return config

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: object) -> object:
        """Fold ``defaults`` into the search space and give the children of a concat node its side.

        :param data: A mapping of fields, ``side`` included, or a config.
        :returns: Canonical field mapping, or *data* unchanged if it is a config.
        :raises ValueError: If the mapping has no side.
        """
        if isinstance(data, FeaturizerConfig):
            return data
        if isinstance(data, str):
            data = expand_featurizer_recipe(data)
        fields = component_fields(data, cls, "featurizer", "arguments of the featurizer go under 'options'")
        side = fields.get("side")
        if side is None:
            raise ValueError(
                f"featurizer {fields['name']!r} needs a side: put it in a model config's sample_featurizer or "
                "drug_featurizer slot, or set 'side'"
            )
        if DEFAULTS in fields:
            fold_defaults(fields, get_featurizer(fields["name"], side), f"{side} featurizer {fields['name']!r}")
        children = fields.get("featurizers")
        if children is not None:
            if not isinstance(children, (list, tuple)):
                raise ValueError("featurizers must be a list when set")
            fields["featurizers"] = [_with_side(child, side) for child in children]
        return fields

    @model_validator(mode="after")
    def _check(self) -> FeaturizerConfig:
        """Check the tree, the view and the search space, then the settings against the registered class.

        :returns: This config, unchanged.
        :raises ValueError: If the view is blank; the tree, space and class checks raise their own.
        """
        if self.view is not None and not self.view.strip():
            raise ValueError("view must be a non-empty string when set")
        self._check_tree()
        validate_hyperparameter_space(
            self.hyperparameter_space, context=f"FeaturizerConfig({self.name!r}).hyperparameter_space"
        )
        try:
            cls = self.featurizer_class
        except UnknownNameError:
            return self
        _check_settings(self, cls)
        return self

    def _check_tree(self) -> None:
        """Confine children to a non-empty concat node of the same side, and each selector to one leaf.

        :raises ValueError: If the tree breaks either rule.
        """
        if self.name != CONCAT:
            if self.featurizers is not None:
                raise ValueError(f"Featurizer {self.name!r} does not accept nested featurizers")
            return
        if not self.featurizers:
            raise ValueError("concatFeaturizers requires a non-empty featurizers list")
        other = [child.name for child in self.featurizers if child.side != self.side]
        if other:
            raise ValueError(
                f"concatFeaturizers on the {self.side} side cannot hold featurizers of the other side: {other}"
            )
        repeated = [
            selector for selector, count in Counter(leaf.selector for leaf in self.leaves()).items() if count > 1
        ]
        if repeated:
            raise ValueError(
                f"Duplicate featurizer selector {repeated[0]!r} in one featurizer slot. "
                "Each qualified featurizer may appear at most once per slot."
            )

    @property
    def featurizer_class(self) -> type[Featurizer]:
        """The registered featurizer class this node names on its side."""
        return get_featurizer(self.name, self.side)

    @property
    def effective_space(self) -> dict[str, Any]:
        """The search space this node is tuned over: its declared ``hyperparameter_space``, else its class's."""
        return effective_space(self.hyperparameter_space, self.featurizer_class)

    @property
    def selector(self) -> str:
        """This node in hyperparameter keys and concat blocks: ``name[view]``, or ``name`` without a view."""
        return self.name if self.view is None else f"{self.name}[{self.view}]"

    def leaves(self) -> Iterator[FeaturizerConfig]:
        """Yield the leaf featurizers of this tree, expanding concat nodes in order.

        :yields: This node when it is a leaf, else the leaves of its children.
        """
        if self.name != CONCAT:
            yield self
            return
        for child in self.featurizers or ():
            yield from child.leaves()

    def leaf_kwargs(self) -> dict[str, Any]:
        """Return this leaf's constructor kwargs at default hyperparameters, which ``output_blocks`` and ``views`` read.

        :returns: The ``options``, then the ``default`` of every space entry, then the ``view``.
        """
        kwargs: dict[str, Any] = dict(self.options or {})
        for key, spec in self.effective_space.items():
            kwargs.setdefault(key, spec["default"])
        if self.view is not None:
            kwargs.setdefault("view", self.view)
        return kwargs

    def views(self) -> list[str]:
        """Return the raw views the leaves of this tree read, at default hyperparameters.

        :returns: View names, leaf by leaf.
        """
        return [view for leaf in self.leaves() for view in leaf.featurizer_class.views(leaf.leaf_kwargs())]

    def output_blocks(self) -> dict[str, FeatureFormat]:
        """Return the blocks this tree emits at default hyperparameters: the leaves' blocks in order.

        :returns: Format of each emitted block, by block name.
        """
        return {
            name: block_format
            for leaf in self.leaves()
            for name, block_format in leaf.featurizer_class.output_blocks(leaf.leaf_kwargs()).items()
        }

    def create_instance(self, hyperparameters: Mapping[str, Any] | None = None) -> Featurizer:
        """Build the featurizer, with *hyperparameters* over the ``options`` and the ``view`` unless they set one.

        :param hyperparameters: Constructor values for this node, such as a trial's picks. A concat node
            takes its built children under ``featurizers``.
        :returns: Featurizer instance for this config.
        """
        kwargs = thaw_value({**(self.options or {}), **(hyperparameters or {})})
        if self.view is not None:
            kwargs.setdefault("view", self.view)
        return self.featurizer_class(**kwargs)


def _check_settings(config: FeaturizerConfig, cls: type[Any]) -> None:
    """Check the options and search-space keys of *config* against the constructor of *cls*, then its view.

    :param config: The featurizer config.
    :param cls: Its registered class.
    :raises ValueError: If ``view`` is under ``options``, or a key is not a constructor parameter or names a
        tunable hyperparameter; the message lists the valid keys. The view check raises its own.
    """
    what = f"{config.side} featurizer {config.name!r}"
    options = config.options or {}
    if "view" in options:
        raise ValueError(
            f"{what} takes 'view' as a key next to 'name', not under 'options'; "
            f"write {{name: {config.name}, view: {options['view']}}}"
        )
    parameters = inspect.signature(cls).parameters
    takes_any = any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values())
    keys = sorted(
        key
        for key, parameter in parameters.items()
        if key not in _FIELDS and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    )
    valid = ", ".join(keys) or "none"
    for field, given in (("options", options), ("hyperparameter_space", config.hyperparameter_space or {})):
        unknown = sorted(set(given) - set(keys))
        if unknown and not takes_any:
            raise ValueError(f"{field} of {what} name unknown keys ({', '.join(unknown)}); valid keys: {valid}")
    tunable = sorted(set(options) & set(config.effective_space))
    if tunable:
        raise ValueError(
            f"options of {what} name tunable hyperparameters ({', '.join(tunable)}); "
            "set their value under 'defaults' instead"
        )
    _check_view(config, cls, what, valid)


def _check_view(config: FeaturizerConfig, cls: type[Any], what: str, valid: str) -> None:
    """Reject a missing view the featurizer needs, or a view it cannot read.

    :param config: The featurizer config.
    :param cls: Its registered class.
    :param what: The featurizer, for the messages.
    :param valid: Its options, listed when it takes no view.
    :raises ValueError: If it needs a view and has none, takes no view, or reads only its ``input_views``
        (its ``view`` defaults to one) and the view is none of them.
    """
    parameters = inspect.signature(cls).parameters
    parameter = parameters.get("view")
    if config.view is None:
        if requires_explicit_view(cls):
            raise ValueError(
                f"Featurizer {config.name!r} requires an explicit view, e.g. {config.name}[gene_expression]"
            )
    elif parameter is None:
        if not any(other.kind is other.VAR_KEYWORD for other in parameters.values()):
            raise ValueError(f"{what} takes no view, but {config.view!r} was given; remove it. Its options: {valid}")
    elif cls.input_views and isinstance(parameter.default, str) and config.view not in cls.input_views:
        raise ValueError(
            f"{what} cannot read the view {config.view!r}; valid views: "
            f"{', '.join(sorted(cls.input_views))}. To read another view unchanged, use the 'view' featurizer"
        )
