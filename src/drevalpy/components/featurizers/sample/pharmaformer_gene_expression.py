"""PharmaFormer gene-expression preprocessing featurizer."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np

from drevalpy.components.featurizers._dense import dense_result, view_matrix
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample.gene_lists import view_genes
from drevalpy.errors import NotFittedError
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import FeatureSource, Side

if TYPE_CHECKING:
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

_VIEW = "gene_expression"


@register("pharmaFormerGeneExpression", side=Side.SAMPLE, description="Reduced landmark genes scaled for PharmaFormer.")
class PharmaFormerGeneExpressionFeaturizer(Featurizer):
    """Apply the PharmaFormer StandardScaler then MinMaxScaler sequence, fitted once per training sample."""

    input_views: ClassVar[tuple[str, ...]] = (_VIEW,)

    def __init__(self, *, gene_list: str | None = None) -> None:
        """Store the gene list.

        :param gene_list: Name of a shipped gene list to keep, in list order; genes the view lacks are left
            out with a warning (:func:`~drevalpy.components.featurizers.sample.gene_lists.select_genes`). ``None``
            keeps the whole view.
        """
        self._gene_list = gene_list
        self._names: tuple[str, ...] | None = None
        self._scalers: tuple[StandardScaler, MinMaxScaler] | None = None

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Fit both scalers on the sorted unique training samples, so a sample with many pairs counts once.

        :param source: Feature source of the sample side.
        :param entities: The usable entity IDs to fit on.
        :returns: This featurizer, fitted.
        """
        from sklearn.preprocessing import MinMaxScaler, StandardScaler

        self._names = view_genes(source, _VIEW, self._gene_list)
        matrix = view_matrix(source, _VIEW, np.unique(entities.train), self._names)
        scaler = StandardScaler()
        minmax = MinMaxScaler().fit(scaler.fit_transform(matrix))
        self._scalers = (scaler, minmax)
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Apply the fitted scalers to the rows of *ids*.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: One ``gene_expression`` block.
        :raises NotFittedError: If called before ``fit``.
        """
        if self._scalers is None:
            msg = "PharmaFormerGeneExpressionFeaturizer must be fit before transform"
            raise NotFittedError(msg)
        scaler, minmax = self._scalers
        if len(ids) == 0:
            matrix = np.empty((0, int(scaler.n_features_in_)))
        else:
            matrix = minmax.transform(scaler.transform(view_matrix(source, _VIEW, ids, self._names)))
        return dense_result(ids, _VIEW, matrix, self._names)
