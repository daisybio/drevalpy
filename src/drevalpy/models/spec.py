"""Named, unfitted model specs shared by users and experiments."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from drevalpy.components.hyperparameter_space import default_values
from drevalpy.errors import UnknownNameError
from drevalpy.models import hyperparameters as hp
from drevalpy.models.config import ModelConfig
from drevalpy.models.config.immutable import freeze_value, thaw_value
from drevalpy.types.enums import Accelerator, EarlyStopping, ModelScope


class UnknownModelError(UnknownNameError):
    """A model name that is neither a zoo name nor a valid recipe.

    :ivar name: The name as given.
    :ivar detail: Why reading *name* as a recipe failed, without the recipe itself repeated.
    """

    def __init__(self, name: str, detail: str) -> None:
        """Build the message naming both readings of *name*.

        :param name: The name as given.
        :param detail: Why the recipe reading failed.
        """
        super().__init__(f"{name!r} is not a zoo name and not a valid recipe: {detail}")
        self.name = name
        self.detail = detail


@dataclass(frozen=True)
class ModelSpec:
    """A public model name, its component configuration and one value per hyperparameter.

    Use :meth:`from_name` for a zoo preset or recipe, or supply a ``ModelConfig`` for a custom
    model. ``hyperparameters`` is keyed by qualified keys (:mod:`drevalpy.models.hyperparameters`)
    and always complete: a key left out takes its space entry's default. A spec holds no fitted
    state and can be reused across folds and tuning trials.

    A single-drug model may also hold ``drug_hyperparameters``: per drug id, the values per-drug
    tuning (:mod:`drevalpy.models.tuning.tune`) chose instead of ``hyperparameters``; a drug without
    an entry uses ``hyperparameters``.
    """

    name: str
    config: ModelConfig
    hyperparameters: Mapping[str, Any] = field(default_factory=dict)
    drug_hyperparameters: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the name and the qualified keys and fill in defaults.

        The config is used as given: a ``ModelConfig`` is validated when built and deep-frozen.

        :raises ValueError: If the name is empty, a hyperparameter key is not a qualified key of the config, or a
            model that is not a single-drug model has drug hyperparameters.
        :raises TypeError: If ``config`` is not a ``ModelConfig``.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ModelSpec.name must be a non-empty model name")
        if not isinstance(self.config, ModelConfig):
            raise TypeError("ModelSpec.config must be a ModelConfig")
        hp.validate(self.hyperparameter_space, self.hyperparameters)
        if self.drug_hyperparameters and self.config.scope is not ModelScope.SINGLE_DRUG:
            raise ValueError(f"{self.name!r} is not a single-drug model, so it has no drug hyperparameters")
        for values in self.drug_hyperparameters.values():
            hp.validate(self.hyperparameter_space, values)
        defaults = default_values(self.hyperparameter_space, context=f"hyperparameter space of {self.name!r}")
        object.__setattr__(self, "hyperparameters", freeze_value({**defaults, **self.hyperparameters}))
        object.__setattr__(self, "drug_hyperparameters", freeze_value(dict(self.drug_hyperparameters)))

    @classmethod
    def from_name(cls, name: str) -> ModelSpec:
        """Resolve a zoo preset by its zoo name, or else read *name* as a recipe.

        A zoo name wins over a recipe reading. The spec is named by *name* exactly as given,
        so a recipe is reported under its full text.

        :param name: Zoo name, or a recipe such as ``"pca[gene_expression]:fingerprints:elasticNet"``.
        :returns: An unfitted, reusable named recipe with default hyperparameters.
        :raises UnknownModelError: If *name* is neither a zoo name nor a valid recipe; ``detail``
            on the error says why the recipe reading failed.
        """
        from drevalpy.models import zoo
        from drevalpy.models.config.model import from_recipe

        try:
            return cls(name, zoo.get(name))
        except UnknownNameError:
            pass
        try:
            config = from_recipe(name)
        except ValueError as exc:
            raise UnknownModelError(name, str(exc)) from exc
        return cls(name, config)

    def with_hyperparameters(self, values: Mapping[str, Any], *, check_values: bool = True) -> ModelSpec:
        """Return this spec with some hyperparameters replaced.

        :param values: New values under short keys (``alpha``, when one component owns it) or
            qualified keys (``predictor.elasticNet.alpha``).
        :param check_values: Whether each value must lie in its search-space entry. ``False`` allows
            values tuning could not draw, such as ``max_epochs=1`` for a quick run; keys are still checked.
        :returns: A spec with the same name and config, and *values* over this spec's values. A key that
            is unknown or ambiguous, or a value outside its entry when *check_values* is set, raises
            ``ValueError``.
        """
        qualified = hp.qualify(self.hyperparameter_space, values, check_values=check_values)
        return self._derive(hyperparameters={**self.hyperparameters, **qualified})

    def with_drug_hyperparameters(
        self, values: Mapping[str, Mapping[str, Any]], *, check_values: bool = True
    ) -> ModelSpec:
        """Return this spec with other drug hyperparameters.

        :param values: Per drug id, the values that drug uses instead of :attr:`hyperparameters`, under short or
            qualified keys; it replaces the drug hyperparameters this spec has.
        :param check_values: As for :meth:`with_hyperparameters`.
        :returns: A spec with the same name, config and hyperparameters. A key that is unknown or ambiguous, or a
            value outside its entry when *check_values* is set, raises ``ValueError``.
        :raises ValueError: If *values* is not empty and the model is not a single-drug model.
        """
        if values and self.config.scope is not ModelScope.SINGLE_DRUG:
            raise ValueError(f"{self.name!r} is not a single-drug model, so it has no drug hyperparameters")
        space = self.hyperparameter_space
        return self._derive(
            drug_hyperparameters={
                drug_id: hp.qualify(space, drug_values, check_values=check_values)
                for drug_id, drug_values in values.items()
            }
        )

    def for_drug(self, drug_id: str) -> ModelSpec:
        """Return the spec one drug of a model with drug hyperparameters is fitted with.

        :param drug_id: The drug.
        :returns: This spec with the drug's own values over :attr:`hyperparameters` and no drug hyperparameters.
        """
        own = self.drug_hyperparameters.get(drug_id, {})
        return self._derive(hyperparameters={**self.hyperparameters, **own}, drug_hyperparameters={})

    def _derive(self, **values: Mapping[str, Any]) -> ModelSpec:
        r"""Return a copy of this spec with some of its value fields replaced by already qualified values.

        A shallow copy keeps the cached search space; qualified keys need no second validation.

        :param \**values: ``hyperparameters`` or ``drug_hyperparameters``, already qualified.
        :returns: The derived spec.
        """
        derived = copy.copy(self)
        for name, value in values.items():
            object.__setattr__(derived, name, freeze_value(value))
        return derived

    @cached_property
    def hyperparameter_space(self) -> dict[str, Any]:
        """The qualified search space of all components, computed once per spec; treat it as read-only."""
        return self.config.hyperparameter_space

    def dump(self) -> dict[str, Any]:
        """Return the spec as plain data, the inverse of :meth:`load`.

        :returns: ``name``, ``config`` (``model_dump(mode="json")``), ``hyperparameters`` and
            ``drug_hyperparameters``.
        """
        return {
            "name": self.name,
            "config": self.config.model_dump(mode="json"),
            "hyperparameters": thaw_value(self.hyperparameters),
            "drug_hyperparameters": thaw_value(self.drug_hyperparameters),
        }

    @classmethod
    def load(cls, data: Mapping[str, Any]) -> ModelSpec:
        """Rebuild a spec from :meth:`dump` output.

        :param data: Mapping with ``name``, ``config``, ``hyperparameters`` and ``drug_hyperparameters``.
        :returns: The equivalent spec.
        """
        config = ModelConfig.model_validate(data["config"])
        return cls(data["name"], config, data["hyperparameters"], data["drug_hyperparameters"])

    @property
    def early_stopping(self) -> EarlyStopping:
        """Whether the recipe stops early, from the early-stopping flags of its components.

        ``REQUIRED`` if any component requires a stopping holdout, ``OPTIONAL`` if the predictor
        supports one, else ``NONE``; see :class:`~drevalpy.plugin.Predictor` for what each level means.
        """
        classes = self._component_classes()
        if any(cls.requires_early_stopping for cls in classes):
            return EarlyStopping.REQUIRED
        return EarlyStopping.OPTIONAL if classes[0].supports_early_stopping else EarlyStopping.NONE

    def _component_classes(self) -> list[type[Any]]:
        """Return the predictor class, then the featurizer leaf classes of the sample and drug side."""
        classes: list[type[Any]] = [self.config.predictor.predictor_class]
        for root in self.config.featurizers().values():
            classes.extend(leaf.featurizer_class for leaf in root.leaves())
        return classes

    @property
    def transductive(self) -> bool:
        """Whether the predictor or a featurizer leaf is transductive: the model sees the unlabelled entities."""
        return bool(self.transductive_components)

    @property
    def transductive_components(self) -> tuple[str, ...]:
        """Registry names of the transductive components, the predictor first, then the sample and drug leaves."""
        predictor = self.config.predictor
        names = [predictor.name] if predictor.predictor_class.transductive else []
        for root in self.config.featurizers().values():
            names.extend(leaf.name for leaf in root.leaves() if leaf.featurizer_class.transductive)
        return tuple(dict.fromkeys(names))

    @property
    def accelerator(self) -> Accelerator:
        """The strongest ``accelerator`` among the predictor and the featurizer leaves."""
        return Accelerator.strongest(cls.accelerator for cls in self._component_classes())

    @property
    def licenses(self) -> tuple[str, ...]:
        """The distinct SPDX licenses of the components' code, then of their downloaded files.

        Components are taken in order: the predictor, then the sample and drug featurizer leaves.
        A component without a declared ``license`` has the license of the package that ships it.
        """
        from drevalpy.registry._component import component_license

        classes = self._component_classes()
        values = [component_license(cls) for cls in classes]
        values += [cls.artifact_license for cls in classes if cls.artifact_license]
        return tuple(dict.fromkeys(values))


def resolve_model(model: ModelSpec | str) -> ModelSpec:
    """Return the model spec an entry point was given: *model* itself, or the spec a name or recipe names.

    ``ModelSpec.from_name`` raises for a string that is neither a zoo name nor a valid recipe.

    :param model: A model spec, or a zoo name or recipe.
    :returns: The model spec.
    :raises TypeError: If *model* is neither a ``ModelSpec`` nor a string.
    """
    if isinstance(model, ModelSpec):
        return model
    if isinstance(model, str):
        return ModelSpec.from_name(model)
    raise TypeError(f"model must be a ModelSpec or a string, not {type(model).__name__}")
