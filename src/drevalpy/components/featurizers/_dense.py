"""Dense featurizers: reading a view in fitted column order, and the precomputable featurizer base.

:func:`view_matrix` reads a view with its columns in the order recorded at fit,
so a source holding the same features in another order gives the same matrix and
one lacking a fitted feature raises :class:`FeatureMismatchError`; reading columns by
position instead would silently mix up genes. :func:`dense_result` wraps a matrix in a
single-block result.

A :class:`PrecomputableFeaturizer` needs no fitting: it computes one dense row per entity from
its source views (SMILES, gene expression) and its settings, so the output can be computed
once and stored as a view, which :func:`drevalpy.data.precompute.precompute` does at the
default settings (:meth:`PrecomputableFeaturizer.at_defaults`). It reads the view only when the
source holds it and the view was built with the featurizer's own settings; otherwise it computes,
so a tuned setting never reads a view computed with another. The settings of a view are the ones
recorded with it; a view without a record, as a dataset ships it, holds the output at the default
settings, so only a featurizer at its defaults reads it. A dataset that ships a view built with
other settings records them, as :func:`drevalpy.data.synthetic` does for its fingerprints.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Self

import numpy as np

from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities, all_nan_rows_mask
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource

_SHOWN_NAMES = 5

logger = logging.getLogger(__name__)


class FeatureMismatchError(ValueError):
    """A source view lacks features the featurizer was fitted on."""


def view_matrix(
    source: FeatureSource,
    view: str,
    ids: np.ndarray,
    fitted_names: tuple[str, ...] | None,
    *,
    layer: str | None = None,
) -> np.ndarray:
    """Return the rows of *view* for *ids*, with columns in fitted order.

    Returns the matrix as is when the source names already equal *fitted_names* or
    either side has no names. Source columns not in *fitted_names* are dropped.

    :param source: Feature source holding *view*.
    :param view: View to read.
    :param ids: Entity IDs, in row order.
    :param fitted_names: Feature names recorded at fit; ``None`` keeps the source's columns.
    :param layer: A layer of *view* to read instead, such as ``"counts"``; it has the view's columns.
    :returns: Matrix with one row per ID.
    :raises FeatureMismatchError: If a fitted feature is absent from the source view.
    """
    matrix = source.view(view, ids) if layer is None else source.view(view, ids, layer=layer)
    if fitted_names is None:
        return matrix
    names = source.feature_names(view)
    if names is None or tuple(names) == fitted_names:
        return matrix
    position = {name: index for index, name in enumerate(names)}
    missing = [name for name in fitted_names if name not in position]
    if missing:
        shown = ", ".join(repr(name) for name in missing[:_SHOWN_NAMES])
        msg = (
            f"view {view!r} is missing {len(missing)} of the {len(fitted_names)} features "
            f"the featurizer was fitted on, e.g. {shown}"
        )
        raise FeatureMismatchError(msg)
    return matrix[:, [position[name] for name in fitted_names]]


def required_smiles(source: FeatureSource, ids: np.ndarray, purpose: str) -> np.ndarray:
    """Return the SMILES of *ids*, for a featurizer that cannot work without them.

    :param source: Drug feature source.
    :param ids: Drug IDs, in output order.
    :param purpose: What the SMILES are for, completing "Cannot ...: no SMILES available.".
    :returns: One SMILES value per ID; a drug without one has a missing value.
    :raises ValueError: If the source holds no SMILES at all.
    """
    smiles = source.smiles(ids)
    if smiles is None:
        msg = f"Cannot {purpose}: no SMILES available."
        raise ValueError(msg)
    return smiles


def smiles_mask(source: FeatureSource, ids: np.ndarray) -> np.ndarray:
    """Return which drugs of *ids* have a non-empty SMILES; all of them when the source holds no SMILES at all.

    :param source: Drug feature source.
    :param ids: Drug IDs.
    :returns: Boolean array with one entry per ID.
    """
    smiles = source.smiles(ids)
    if smiles is None:
        return np.ones(len(ids), dtype=bool)
    return np.array([isinstance(value, str) and bool(value) for value in smiles], dtype=bool)


def stored_or_computed(
    stored: Sequence[Any | None],
    ids: np.ndarray,
    source: FeatureSource,
    compute: Callable[[str], Any | None],
    view: str,
) -> list[Any]:
    """Return the stored payload of every drug, computing the ones that have none from their SMILES.

    :param stored: The stored payload of each ID, ``None`` where the drug has none.
    :param ids: Drug IDs, in output order.
    :param source: Drug feature source; its SMILES are read once, when a payload is missing.
    :param compute: Payload of one SMILES string, or ``None`` when it cannot be computed.
    :param view: View holding the payloads, for the log and error messages.
    :returns: One payload per ID.
    :raises KeyError: If a drug has no stored payload and none can be computed from its SMILES.
    """
    smiles: np.ndarray | None = None
    loaded = False
    payloads: list[Any] = []
    for row, (drug_id, payload) in enumerate(zip(ids, stored, strict=True)):
        if payload is None:
            if not loaded:
                logger.info("Computing %s on the fly from SMILES.", view)
                smiles = source.smiles(ids)
                loaded = True
            smi = None if smiles is None else smiles[row]
            payload = compute(smi) if smi and isinstance(smi, str) else None
        if payload is None:
            msg = f"View {view!r} missing for drug {str(drug_id)!r} and computing it from the SMILES failed"
            raise KeyError(msg)
        payloads.append(payload)
    return payloads


def top_variance_mask(matrix: np.ndarray, k: int) -> np.ndarray:
    """Mark the *k* columns of *matrix* with the highest variance.

    :param matrix: Matrix with one row per entity.
    :param k: Number of columns to keep; at most the number of columns.
    :returns: Boolean mask over the columns, ``True`` for the kept ones.
    """
    variances = np.var(matrix, axis=0)
    mask = np.zeros(len(variances), dtype=bool)
    mask[np.argsort(variances)[::-1][: min(k, len(variances))]] = True
    return mask


def dense_result(
    ids: np.ndarray,
    block: str,
    matrix: np.ndarray,
    names: tuple[str, ...] | None,
) -> FeaturizerOutput:
    """Wrap *matrix* as the single numeric block of a result.

    :param ids: Entity IDs, one per row of *matrix*.
    :param block: Block name.
    :param matrix: Feature matrix; cast to float32.
    :param names: Column names of *matrix*, or ``None``.
    :returns: Result holding *matrix* as block *block*.
    """
    return FeaturizerOutput(ids, {block: FeatureBlock(matrix.astype(np.float32), feature_names=names)})


class PrecomputableFeaturizer(Featurizer):
    """A featurizer that reads its precomputed view when it matches its settings, and computes it otherwise."""

    #: Name of the emitted block; ``None`` names it after the view.
    block: ClassVar[str | None] = None

    def __init__(self, view: str, settings: Mapping[str, Any]) -> None:
        """Bind the view and the settings the output is computed with.

        :param view: View holding the precomputed output.
        :param settings: Hyperparameter values that decide the output, compared with the view's recorded ones.
        """
        self._view = view
        self._settings = dict(settings)
        self._view_names: tuple[str, ...] | None = None

    @property
    def view(self) -> str:
        """The view holding the precomputed output."""
        return self._view

    @property
    def settings(self) -> dict[str, Any]:
        """The hyperparameter values that decide the output, as recorded with a precomputed view."""
        return dict(self._settings)

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Return the single numeric block: :attr:`block`, or the view's name without one.

        :param config: Construction kwargs of the featurizer.
        :returns: The one block, a numeric matrix.
        """
        if cls.block is None:
            return super().output_blocks(config)
        return {cls.block: FeatureFormat.NUMERIC_MATRIX}

    @classmethod
    def at_defaults(cls) -> Self:
        """Return the featurizer at its default hyperparameters, the settings a view without a record holds.

        :returns: A new featurizer of this class.
        """
        return cls(**cls.default_hyperparameters())

    def reads_view(self, source: FeatureSource) -> bool:
        """Return whether *source* holds the view built with this featurizer's settings.

        A view without recorded settings counts as built at :meth:`at_defaults`.

        :param source: Feature source of the featurizer's side.
        :returns: ``True`` to read the view, ``False`` to compute.
        """
        if self._view not in source:
            return False
        recorded = source.view_settings(self._view)
        return (self.at_defaults().settings if recorded is None else recorded) == self._settings

    def valid_mask(self, source: FeatureSource, ids: np.ndarray) -> np.ndarray:
        """Reject entities whose view row is all NaN when the view is read; all are usable when computed.

        :param source: Feature source of the featurizer's side.
        :param ids: Entity IDs to check.
        :returns: Boolean array with one entry per ID.
        """
        if self.reads_view(source):
            return all_nan_rows_mask(source, self._view, ids)
        return np.ones(len(ids), dtype=bool)

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Record the view's feature names when the view is read; nothing is learned.

        :param source: Feature source of the featurizer's side.
        :param entities: The usable entity IDs to fit on.
        :returns: This featurizer.
        """
        self._view_names = source.feature_names(self._view) if self.reads_view(source) else None
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Read the rows of *ids* from the view, or compute them.

        :param source: Feature source of the featurizer's side.
        :param ids: Entity IDs, in output order.
        :returns: Result with the single block.
        """
        block = self.block or self._view
        if self.reads_view(source):
            names = self._view_names or source.feature_names(self._view)
            return dense_result(ids, block, view_matrix(source, self._view, ids, names), names)
        return dense_result(ids, block, self.compute(source, ids), None)

    @abstractmethod
    def compute(self, source: FeatureSource, ids: np.ndarray) -> np.ndarray:
        """Compute the output from the source views.

        :param source: Feature source of the featurizer's side.
        :param ids: Entity IDs, in row order.
        :returns: Matrix with one row per ID.
        """
