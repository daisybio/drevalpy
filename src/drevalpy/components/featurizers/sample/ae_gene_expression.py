"""Gene-expression autoencoder featurizer of RandomForest-AE-MolGNet.

``aeGeneExpression`` follows ``RandomForestAEMolGNet`` of drevalpy 1.6.1, which differs from
``dipkGeneExpression`` in three ways: there is no per-sample z-score, the default gene list is
``tcga_autoencoder_genes_available``, and the autoencoder trains longer (2000 epochs, patience 50).
A linear expression unit gets ``log2(x + 1)`` first, as for DIPK. The shared training and encoding
are in ``_autoencoder_featurizer``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from drevalpy.components.featurizers.sample._autoencoder_featurizer import (
    AutoencoderGeneExpressionFeaturizer,
    autoencoder_hyperparameter_space,
    is_linear_expression,
)
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.enums import Accelerator

#: Default gene list: the genes of the TCGA autoencoder that the curated screens have.
DEFAULT_GENE_LIST = "tcga_autoencoder_genes_available"


@register(
    "aeGeneExpression",
    side=Side.SAMPLE,
    description="Gene-expression autoencoder embeddings fitted on the unique training samples.",
    accelerator=Accelerator.OPTIONAL,
)
class AEGeneExpressionFeaturizer(AutoencoderGeneExpressionFeaturizer):
    """Encode the genes of a gene list into the 512-dimensional DIPK latent space."""

    def __init__(
        self,
        *,
        view: str = "gene_expression",
        gene_list: str | None = DEFAULT_GENE_LIST,
        epochs_autoencoder: int = 2000,
        lr_autoencoder: float = 1e-4,
        patience_autoencoder: int = 50,
        batch_size_autoencoder: int = 1024,
    ) -> None:
        """Store the gene list and the autoencoder settings.

        :param view: Name of the gene-expression view to encode.
        :param gene_list: Name of a shipped gene list to keep, in list order; the view must hold every gene of
            it. ``None`` keeps the whole view.
        :param epochs_autoencoder: Maximum number of autoencoder training epochs.
        :param lr_autoencoder: Learning rate of the autoencoder's Adam optimizer.
        :param patience_autoencoder: Epochs without improvement before the autoencoder stops.
        :param batch_size_autoencoder: Mini-batch size of the autoencoder.
        """
        super().__init__(
            view=view,
            gene_list=gene_list,
            epochs_autoencoder=epochs_autoencoder,
            lr_autoencoder=lr_autoencoder,
            patience_autoencoder=patience_autoencoder,
            batch_size_autoencoder=batch_size_autoencoder,
        )

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the tunable autoencoder settings.

        :returns: Hyperparameter search space mapping.
        """
        return autoencoder_hyperparameter_space(epochs=2000, patience=50, max_patience=100)

    def _preprocess(self, source: FeatureSource, matrix: np.ndarray) -> np.ndarray:
        """Apply ``log2(x + 1)`` to linear expression units; log-scale views pass unchanged.

        :param source: Feature source the matrix came from; its ``expression_unit`` decides.
        :param matrix: Gene-expression matrix restricted to the fitted genes.
        :returns: Matrix on a log scale.
        """
        if is_linear_expression(source, self._view):
            return np.log2(np.clip(matrix, 0.0, None) + 1.0)
        return matrix
