"""Sample pass-through featurizer: one dense omics view, unchanged."""

from __future__ import annotations

from typing import Self

import numpy as np

from drevalpy.components.featurizers._dense import dense_result, view_matrix
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample.gene_lists import view_genes
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import FeatureSource, Side


@register("view", side=Side.SAMPLE, description="Pass through one dense omics view without preprocessing.")
class ViewSampleFeaturizer(Featurizer):
    """Featurize one omics view as a dense matrix without transformation."""

    def __init__(self, *, view: str, gene_list: str | None = None) -> None:
        """Bind the omics view to pass through.

        :param view: Name of the omics view to emit unchanged.
        :param gene_list: Name of a shipped gene list to keep, in list order; the view must hold every gene of
            it. ``None`` keeps the whole view.
        :raises ValueError: If *view* is empty or blank.
        """
        if not view or not view.strip():
            msg = "the view featurizer requires an explicit view"
            raise ValueError(msg)
        self._view = view
        self._gene_list = gene_list
        self._names: tuple[str, ...] | None = None

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Bind the pass-through to the genes of the gene list, or to the whole view without one.

        :param source: Feature source of the sample side.
        :param entities: Unused; nothing is learned from the rows.
        :returns: This featurizer, fitted.
        """
        self._names = view_genes(source, self._view, self._gene_list)
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return the view's rows for *ids*, with columns in fitted order.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: One block named after the view.
        """
        return dense_result(ids, self._view, view_matrix(source, self._view, ids, self._names), self._names)
