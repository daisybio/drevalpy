"""Dense featurizers: reading a view in fitted column order, and the precomputable featurizer base.

:func:`view_matrix` reads a view with its columns in the order recorded at fit,
so a source holding the same features in another order gives the same matrix and
one lacking a fitted feature raises :class:`FeatureMismatchError`; reading columns by
position instead would silently mix up genes. :func:`dense_result` wraps a matrix in a
single-block result.

A :class:`PrecomputableFeaturizer` needs no fitting: it computes one dense row per entity from
its source views (SMILES, gene expression) and its settings, so the output can be computed
once and stored as a view, which :func:`drevalpy.data.precompute.precompute` does at the
default settings. It reads the view when the source holds it and either no settings are
recorded for it (a view the dataset ships, read as it is) or the recorded settings are its
own; otherwise it computes, so a tuned setting never reads a view computed with another.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, Self

import numpy as np

from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities, all_nan_rows_mask
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import BlockSpec
from drevalpy.types.data.feature_source import FeatureSource

_SHOWN_NAMES = 5


class FeatureMismatchError(ValueError):
    """A source view lacks features the featurizer was fitted on."""


def view_matrix(
    source: FeatureSource,
    view: str,
    ids: np.ndarray,
    fitted_names: tuple[str, ...] | None,
) -> np.ndarray:
    """Return the rows of *view* for *ids*, with columns in fitted order.

    Returns the matrix as is when the source names already equal *fitted_names* or
    either side has no names. Source columns not in *fitted_names* are dropped.

    :param source: Feature source holding *view*.
    :param view: View to read.
    :param ids: Entity IDs, in row order.
    :param fitted_names: Feature names recorded at fit; ``None`` keeps the source's columns.
    :returns: Matrix with one row per ID.
    :raises FeatureMismatchError: If a fitted feature is absent from the source view.
    """
    matrix = source.view(view, ids)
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
    def output_blocks(cls, config: Mapping[str, Any]) -> tuple[BlockSpec, ...]:
        """Return the single numeric block: :attr:`block`, or the view's name without one.

        :param config: Construction kwargs of the featurizer.
        :returns: One numeric block spec.
        """
        if cls.block is None:
            return super().output_blocks(config)
        return (BlockSpec(cls.block),)

    def reads_view(self, source: FeatureSource) -> bool:
        """Return whether *source* holds the view computed with this featurizer's settings, or unrecorded.

        :param source: Feature source of the featurizer's side.
        :returns: ``True`` to read the view, ``False`` to compute.
        """
        if self._view not in source:
            return False
        recorded = source.view_settings(self._view)
        return recorded is None or recorded == self._settings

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
