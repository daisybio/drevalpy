"""Pass-through of one dense view, registered as ``view`` on both sides.

The two sides differ in their constructor only: a sample view is always named and can be cut to
a shipped gene list, while the drug view defaults to the Morgan fingerprint.
"""

from __future__ import annotations

from typing import ClassVar, Self

import numpy as np

from drevalpy.components.featurizers._dense import dense_result, view_matrix
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample.gene_lists import view_genes
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import FeatureSource, Side


class ViewFeaturizer(Featurizer):
    """Emit one dense view unchanged, as a block named after the view."""

    def __init__(self, view: str, gene_list: str | None) -> None:
        """Bind the view to pass through.

        :param view: Name of the view to emit.
        :param gene_list: Name of a shipped gene list to keep, in list order; genes the view lacks are left
            out with a warning (:func:`~drevalpy.components.featurizers.sample.gene_lists.select_genes`). ``None``
            keeps the whole view.
        """
        self._view = view
        self._gene_list = gene_list
        self._names: tuple[str, ...] | None = None

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Bind the pass-through to the genes of the gene list, or to the whole view without one.

        :param source: Feature source of the featurizer's side.
        :param entities: Unused; nothing is learned from the rows.
        :returns: This featurizer, fitted.
        """
        self._names = view_genes(source, self._view, self._gene_list)
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return the view's rows for *ids*, with columns in fitted order.

        :param source: Feature source of the featurizer's side.
        :param ids: Entity IDs, in output order.
        :returns: One block named after the view.
        """
        return dense_result(ids, self._view, view_matrix(source, self._view, ids, self._names), self._names)


@register("view", side=Side.SAMPLE, description="Pass through one dense omics view without preprocessing.")
class ViewSampleFeaturizer(ViewFeaturizer):
    """Featurize one omics view as a dense matrix without transformation."""

    def __init__(self, *, view: str, gene_list: str | None = None) -> None:
        """Bind the omics view to pass through.

        :param view: Name of the omics view to emit unchanged.
        :param gene_list: Name of a shipped gene list to keep, in list order; genes the view lacks are left
            out with a warning (:func:`~drevalpy.components.featurizers.sample.gene_lists.select_genes`). ``None``
            keeps the whole view.
        :raises ValueError: If *view* is empty or blank.
        """
        if not view or not view.strip():
            msg = "the view featurizer requires an explicit view"
            raise ValueError(msg)
        super().__init__(view, gene_list)


@register("view", side=Side.DRUG, description="Pass through one dense drug view from a FeatureSource.")
class ViewDrugFeaturizer(ViewFeaturizer):
    """Featurize one drug view without additional transformation; the block is named after the view."""

    input_views: ClassVar[tuple[str, ...]] = ("morgan_fingerprint",)

    def __init__(self, *, view: str | None = None) -> None:
        """Bind the view this instance reads.

        :param view: View name; ``None`` reads the declared input view.
        """
        super().__init__(view or self.input_views[0], None)
