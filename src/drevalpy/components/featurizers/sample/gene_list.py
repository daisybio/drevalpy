"""Gene-list featurizer: the genes of one shipped gene list, by default the L1000 landmark genes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from drevalpy.components.featurizers._dense import dense_result, view_matrix
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample.gene_lists import select_genes
from drevalpy.errors import NotFittedError
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side

if TYPE_CHECKING:
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

_BLOCK = "gene_expression"


@register(
    "geneList",
    side=Side.SAMPLE,
    description="Genes of a shipped gene list (default: L1000 landmark genes) with arcsinh and optional scaling.",
)
class GeneListFeaturizer(Featurizer):
    """Keep the genes of one gene list, apply an optional arcsinh, and scale them."""

    input_views: ClassVar[tuple[str, ...]] = ("gene_expression",)

    def __init__(
        self,
        *,
        view: str = "gene_expression",
        gene_list: str = "landmark_genes",
        standardize: bool = True,
        minmax_scale: bool = False,
        arcsinh: bool = True,
        fit_on_pairs: bool = False,
    ) -> None:
        """Configure the gene selection and preprocessing.

        :param view: Name of the gene-expression view to read.
        :param gene_list: Name of the shipped gene list to keep, such as ``landmark_genes`` (the L1000 landmark
            genes) or ``gene_list_paccmann_network_prop``; the view must hold every gene of it.
        :param standardize: Z-score the selected genes with a scaler fit on the training samples.
        :param minmax_scale: Min-max scale after standardization; only applied when *standardize* is set.
        :param arcsinh: Apply ``arcsinh`` to the selected genes before scaling.
        :param fit_on_pairs: Fit the scalers on the training pairs, so a sample counts once per pair, as the
            DrEvalPy 1.7.0 PaccMann does, instead of once per sample.
        """
        self._view = view
        self._gene_list = gene_list
        self._standardize = standardize
        self._minmax_scale = minmax_scale
        self._arcsinh = arcsinh
        self._fit_on_pairs = fit_on_pairs
        self._names: tuple[str, ...] | None = None
        self._scaler: StandardScaler | None = None
        self._minmax: MinMaxScaler | None = None

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Publish under the canonical gene-expression block name, whatever view is read.

        :param config: Unused.
        :returns: The ``gene_expression`` block.
        """
        _ = config
        return {_BLOCK: FeatureFormat.NUMERIC_MATRIX}

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the searchable hyperparameters."""
        return {
            "standardize": {"type": "categorical", "choices": [True, False], "default": True},
            "minmax_scale": {"type": "categorical", "choices": [True, False], "default": False},
        }

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Bind the transform to the genes of the list and fit the optional scalers.

        :param source: Feature source of the sample side.
        :param entities: The usable sample IDs to fit on: the scalers' rows are the unique training samples,
            or, when ``fit_on_pairs`` is set and the pairs are given, the training pairs.
        :returns: This featurizer, fitted.
        """
        self._names = select_genes(source, self._view, self._gene_list)
        ids = entities.train_pairs if self._fit_on_pairs and entities.train_pairs is not None else entities.train
        self._fit_scalers(self._transform_genes(view_matrix(source, self._view, ids, self._names)))
        return self

    def _fit_scalers(self, matrix: np.ndarray) -> None:
        """Fit the standard and optional min-max scalers on *matrix*.

        :param matrix: Gene-subset matrix for the fit entities.
        """
        if not self._standardize:
            self._scaler = None
            self._minmax = None
            return
        from sklearn.preprocessing import MinMaxScaler, StandardScaler

        self._scaler = StandardScaler()
        self._scaler.fit(matrix)
        if self._minmax_scale:
            self._minmax = MinMaxScaler()
            self._minmax.fit(self._scaler.transform(matrix))
        else:
            self._minmax = None

    def _transform_genes(self, matrix: np.ndarray) -> np.ndarray:
        """Clean the gene columns of *matrix* and apply the optional arcsinh.

        :param matrix: Gene-list matrix in fitted column order.
        :returns: Cleaned matrix, before scaling.
        """
        selected = np.nan_to_num(matrix.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.arcsinh(selected) if self._arcsinh else selected

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Transform and scale the gene-list columns of the rows of *ids*.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: One ``gene_expression`` block named by the selected genes.
        :raises NotFittedError: If called before ``fit``.
        """
        if self._names is None:
            msg = f"{type(self).__name__} must be fit before transform"
            raise NotFittedError(msg)
        result = self._transform_genes(view_matrix(source, self._view, ids, self._names))
        if len(ids) > 0:
            if self._scaler is not None:
                result = self._scaler.transform(result)
            if self._minmax is not None:
                result = self._minmax.transform(result)
        return dense_result(ids, _BLOCK, result.reshape(len(ids), len(self._names)), self._names)
