"""SuperFELTR multi-omics feature-selection featurizer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Self

import numpy as np

from drevalpy.components.featurizers._dense import top_variance_mask, view_matrix
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample.gene_lists import checked_view_gene_lists, view_genes
from drevalpy.components.featurizers.sample.molir_omics import OMICS_VIEWS
from drevalpy.errors import NotFittedError
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side


@register("superfeltrOmics", side=Side.SAMPLE, description="SuperFELTR variance-selected multi-omics inputs.")
class SuperFELTROmicsFeaturizer(Featurizer):
    """Select high-variance features independently in each SuperFELTR view."""

    input_views: ClassVar[tuple[str, ...]] = OMICS_VIEWS

    def __init__(self, *, n_features_per_view: int = 1000, gene_lists: Mapping[str, str | None] | None = None) -> None:
        """Store the per-view variance-selection feature count and gene lists.

        :param n_features_per_view: Number of features to keep per omics view.
        :param gene_lists: Shipped gene-list name per view, keyed by view name; genes a named view lacks are left
            out with a warning. A view left out or mapped to ``None`` keeps all its genes. A key that is not
        one of the three input views is rejected with ``InvalidInputError``.
        """
        self._gene_lists = checked_view_gene_lists(gene_lists, OMICS_VIEWS)
        self._n_features = int(n_features_per_view)
        self._masks: dict[str, np.ndarray] | None = None
        self._feature_names: dict[str, tuple[str, ...] | None] = {}
        self._source_names: dict[str, tuple[str, ...] | None] = {}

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
        """Return tunable per-view variance-selection feature count.

        :returns: Hyperparameter search space mapping.
        """
        return {
            "n_features_per_view": {
                "type": "int",
                "low": 1,
                "high": 1000,
                "default": 1000,
                "grid": [100, 250, 500, 1000],
            }
        }

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Fit variance selectors independently in each omics view on the sorted unique training samples.

        :param source: Feature source of the sample side.
        :param entities: The usable entity IDs to fit on.
        :returns: This featurizer, fitted.
        """
        ids = np.unique(entities.train)
        masks: dict[str, np.ndarray] = {}
        for view in OMICS_VIEWS:
            self._source_names[view] = view_genes(source, view, self._gene_lists.get(view))
            masks[view] = top_variance_mask(self._view_matrix(source, view, ids), self._n_features)
            names = self._source_names[view]
            self._feature_names[view] = None if names is None else tuple(np.array(names)[masks[view]])
        self._masks = masks
        return self

    def _view_matrix(self, source: FeatureSource, view: str, ids: np.ndarray) -> np.ndarray:
        """Read *view* in fitted column order and apply the expression transform before selection."""
        matrix = view_matrix(source, view, ids, self._source_names.get(view))
        return np.arcsinh(matrix) if view == "gene_expression" else matrix

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return per-omics numeric blocks with variance-selected columns.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: One numeric block per omics view.
        :raises NotFittedError: If called before ``fit``.
        """
        if self._masks is None:
            msg = "SuperFELTROmicsFeaturizer must be fit before transform"
            raise NotFittedError(msg)
        blocks = {
            view: FeatureBlock(
                self._view_matrix(source, view, ids)[:, mask].astype(np.float32),
                feature_names=self._feature_names.get(view),
            )
            for view, mask in self._masks.items()
        }
        return FeaturizerOutput(ids, blocks)
