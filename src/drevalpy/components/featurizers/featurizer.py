"""The featurizer interface: declarations plus ``fit`` and ``transform``.

A featurizer turns the views of one entity side into a
:class:`~drevalpy.types.data.feature_block.FeaturizerOutput`. What it
declares on the class body is read without instantiating it: the views it
reads (``input_views``, empty for a featurizer that needs only entity IDs or computes from the SMILES), the
raw views it computes from when a view is absent (``source_views``) and, through
:meth:`Featurizer.output_blocks` and :meth:`Featurizer.views`, the blocks it emits and the views it reads for a config.

The caller (``models/_feature_preparation``) owns everything around
``fit`` and ``transform``: which entities are usable (:meth:`Featurizer.valid_mask`),
the NaN-threshold warning and padding unusable rows back in. So ``fit`` and
``transform`` only ever see usable entity IDs. ``fit`` receives them as one :class:`FitEntities`,
so a featurizer reads only the IDs it needs; one that learns nothing inherits the default ``fit``.

``FitEntities.unlabelled`` holds the usable entities the model will be asked to predict that have no
training pair. Only a featurizer registered with ``transductive=True`` gets them: every caller passes
the entities through :meth:`FitEntities.for_featurizer`, which drops them for any other featurizer,
and so does a featurizer that fits children (``concatFeaturizers``).
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Self

import numpy as np

from drevalpy.components.hyperparameter_space import TunableComponent
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.enums import Accelerator

#: Registry name of the featurizer that concatenates its children; a ``+`` recipe stands for it.
CONCAT = "concatFeaturizers"


@dataclass(frozen=True)
class FitEntities:
    """The usable entity IDs a featurizer is fitted on."""

    #: Usable training entity IDs, unique, in first-seen order.
    train: np.ndarray
    #: Entity ID of every usable training pair, repeated per pair; ``None`` when fitting outside a model.
    train_pairs: np.ndarray | None = None
    #: Entity ID of every usable early-stopping pair, repeated per pair; ``None`` without a holdout.
    es_pairs: np.ndarray | None = None
    #: Usable entity IDs the model will predict that are in no training or early-stopping pair, unique, in dataset
    #: order. Set only for a transductive featurizer (:meth:`for_featurizer`); ``None`` for every other one.
    unlabelled: np.ndarray | None = None

    def for_featurizer(self, featurizer: Featurizer) -> FitEntities:
        """Return the entities *featurizer* may fit on: these, without the unlabelled ones unless it is transductive.

        :param featurizer: The featurizer about to be fitted.
        :returns: These entities, or a copy with ``unlabelled`` set to ``None``.
        """
        if featurizer.transductive or self.unlabelled is None:
            return self
        return replace(self, unlabelled=None)


class Featurizer(TunableComponent, ABC):
    """Fit on one entity side's training entities and transform entities into feature blocks."""

    #: Registry name, set by the registry.
    name: ClassVar[str]
    #: The entity side the featurizer reads, set by the registry.
    side: ClassVar[Side]
    #: Views the featurizer reads; empty when it needs only entity IDs or computes only from the SMILES.
    input_views: ClassVar[tuple[str, ...]] = ()
    #: Raw views the featurizer computes its input from when an input view is absent.
    source_views: ClassVar[tuple[str, ...]] = ()
    #: The view an instance reads, bound in ``__init__`` by a featurizer with a ``view`` option; empty otherwise.
    _view: str = ""
    #: Fraction of unusable entities above which ``prepare_features`` logs a warning.
    nan_threshold: ClassVar[float] = 0.2
    #: Whether ``fit`` needs at least one usable early-stopping pair; ``fit_featurizer`` raises otherwise.
    requires_early_stopping: ClassVar[bool] = False
    #: Whether it uses a torch accelerator, set by ``register(accelerator=...)``.
    accelerator: ClassVar[Accelerator] = Accelerator.NONE
    #: SPDX license of the ported code, set by ``register(license=...)``; ``None`` means the package's.
    license: ClassVar[str | None] = None
    #: SPDX license of the downloaded third-party files, set by ``register(artifact_license=...)``.
    artifact_license: ClassVar[str | None] = None
    #: Whether ``fit`` reads the unlabelled entities (``FitEntities.unlabelled``) or ``transform`` gives an entity
    #: an output that depends on the other entities transformed with it; set by ``register(transductive=...)``.
    transductive: ClassVar[bool] = False

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Return the blocks the featurizer emits under *config*.

        The default is one numeric block named after the configured ``view``, or after
        the first declared input view; a featurizer that reads no view emits none.
        Featurizers with other outputs override this.

        :param config: Construction kwargs of the featurizer: its options, the defaults of its
            hyperparameter space and, when the config sets one, ``view``.
        :returns: Format of each emitted block, by block name.
        """
        view = config.get("view")
        if not isinstance(view, str):
            view = cls.input_views[0] if cls.input_views else None
        if view is None:
            return {}
        return {view: FeatureFormat.NUMERIC_MATRIX}

    @classmethod
    def requires_explicit_view(cls) -> bool:
        """Return whether the featurizer reads only the view its config names, so a config must name one.

        :returns: ``True`` when it declares no ``input_views`` and its ``view`` parameter has no default.
        """
        parameter = inspect.signature(cls).parameters.get("view")
        return not cls.input_views and parameter is not None and parameter.default is parameter.empty

    @classmethod
    def views(cls, config: Mapping[str, Any]) -> tuple[str, ...]:
        """Return the views the featurizer reads under *config*, so the data layer can load them.

        The default is the configured ``view``, else ``input_views``. A featurizer whose views
        depend on a hyperparameter overrides this.

        :param config: Construction kwargs, as for :meth:`output_blocks`.
        :returns: View names, empty when only entity IDs are needed.
        """
        view = config.get("view")
        if isinstance(view, str) and view.strip():
            return (view,)
        return cls.input_views

    def valid_mask(self, source: FeatureSource, ids: np.ndarray) -> np.ndarray:
        """Return which entities have usable input.

        The default reads the view the instance is bound to, else the first input view, and
        rejects entities whose row is all NaN. Every entity is usable when the featurizer reads
        no view, or when that view cannot be read as a numeric matrix.

        :param source: Feature source of the featurizer's side.
        :param ids: Entity IDs to check.
        :returns: Boolean array with one entry per ID, ``True`` for usable entities.
        """
        view = self._view or (self.input_views[0] if self.input_views else None)
        if view is None:
            return np.ones(len(ids), dtype=bool)
        return all_nan_rows_mask(source, view, ids)

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Learn whatever ``transform`` needs from the usable entities; the default learns nothing.

        :param source: Feature source of the featurizer's side.
        :param entities: Usable entity IDs to fit on.
        :returns: This featurizer, fitted.
        """
        return self

    @abstractmethod
    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Compute the feature blocks of *ids*.

        :param source: Feature source of the featurizer's side.
        :param ids: Usable entity IDs, in output order; may be empty.
        :returns: Blocks with one row per ID, in the order of *ids*.
        """


def all_nan_rows_mask(source: FeatureSource, view: str, ids: np.ndarray) -> np.ndarray:
    """Return which entities have a row of *view* that is not all NaN.

    Every entity counts as usable when *view* cannot be read as a numeric matrix.

    :param source: Feature source holding *view*.
    :param view: View to check.
    :param ids: Entity IDs to check.
    :returns: Boolean array with one entry per ID.
    """
    all_valid = np.ones(len(ids), dtype=bool)
    try:
        matrix = source.view(view, ids)
    except (KeyError, TypeError, ValueError):
        return all_valid
    if matrix.ndim != 2 or matrix.dtype.kind not in ("f", "i", "u"):
        return all_valid
    return ~np.all(np.isnan(matrix), axis=1)
