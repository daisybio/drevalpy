"""MOLIR multi-omics preprocessing featurizer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from drevalpy.components.featurizers._dense import top_variance_mask, view_matrix
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample.gene_lists import checked_view_gene_lists, view_genes
from drevalpy.errors import NotFittedError
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side

if TYPE_CHECKING:
    from sklearn.preprocessing import StandardScaler

#: The three omics views MOLIR and SuperFELTR read, in encoder order.
OMICS_VIEWS = ("gene_expression", "mutations", "copy_number_variation_gistic")


@register("molirOmics", side=Side.SAMPLE, description="MOLIR multi-omics input preparation.")
class MOLIROmicsFeaturizer(Featurizer):
    """Arcsinh-scale and select variable gene-expression features for MOLIR."""

    input_views: ClassVar[tuple[str, ...]] = OMICS_VIEWS

    def __init__(
        self, *, n_gene_expression_features: int = 1000, gene_lists: Mapping[str, str | None] | None = None
    ) -> None:
        """Store the variance-selection feature count and the per-view gene lists.

        :param n_gene_expression_features: Number of gene-expression features to keep.
        :param gene_lists: Shipped gene-list name per view, keyed by view name; genes a named view lacks are left
            out with a warning. A view left out or mapped to ``None`` keeps all its genes. A key that is not
        one of the three input views is rejected with ``InvalidInputError``.
        """
        self._gene_lists = checked_view_gene_lists(gene_lists, OMICS_VIEWS)
        self._n_features = int(n_gene_expression_features)
        self._scaler: StandardScaler | None = None
        self._mask: np.ndarray | None = None
        #: Names each view is read in at transform; for gene expression, before selection.
        self._view_names: dict[str, tuple[str, ...] | None] = {}
        self._selected_names: tuple[str, ...] | None = None

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Declare one block per omics view.

        :param config: Unused.
        :returns: The ``gene_expression``, ``mutations`` and ``copy_number_variation_gistic`` blocks.
        """
        _ = config
        return dict.fromkeys(OMICS_VIEWS, FeatureFormat.NUMERIC_MATRIX)

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return tunable variance-selection feature count.

        :returns: Hyperparameter search space mapping.
        """
        return {
            "n_gene_expression_features": {
                "type": "int",
                "low": 1,
                "high": 1000,
                "default": 1000,
                "grid": [100, 250, 500, 1000],
            }
        }

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Fit the scaler and pick the highest-variance gene-expression features of the sorted unique samples.

        :param source: Feature source of the sample side.
        :param entities: The usable entity IDs to fit on.
        :returns: This featurizer, fitted.
        """
        from sklearn.preprocessing import StandardScaler

        self._view_names = {view: view_genes(source, view, self._gene_lists.get(view)) for view in OMICS_VIEWS}
        ge_names = self._view_names["gene_expression"]
        matrix = np.arcsinh(view_matrix(source, "gene_expression", np.unique(entities.train), ge_names))
        self._scaler = StandardScaler().fit(matrix)
        # Standardization makes every nonconstant variance approximately one;
        # rank expression variance before that step, using training rows only.
        self._mask = top_variance_mask(matrix, self._n_features)
        self._selected_names = None if ge_names is None else tuple(np.array(ge_names)[self._mask])
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return the scaled, selected gene expression and the two other omics views untouched.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: One numeric block per omics view.
        :raises NotFittedError: If called before ``fit``.
        """
        if self._scaler is None or self._mask is None:
            msg = "MOLIROmicsFeaturizer must be fit before transform"
            raise NotFittedError(msg)
        if len(ids) == 0:
            matrix = np.empty((0, int(self._mask.sum())))
        else:
            raw = view_matrix(source, "gene_expression", ids, self._view_names.get("gene_expression"))
            matrix = self._scaler.transform(np.arcsinh(raw))[:, self._mask]
        blocks = {
            "gene_expression": FeatureBlock(matrix.astype(np.float32), feature_names=self._selected_names),
            **{
                view: FeatureBlock(
                    view_matrix(source, view, ids, self._view_names.get(view)).astype(np.float32),
                    feature_names=self._view_names.get(view),
                )
                for view in OMICS_VIEWS[1:]
            },
        }
        return FeaturizerOutput(ids, blocks)
