"""Gene-expression autoencoder featurizer of RandomForest-AE-MolGNet.

``aeGeneExpression`` follows ``RandomForestAEMolGNet`` of DrEvalPy 1.7.0, which differs from
``dipkGeneExpression`` in three ways: there is no per-sample z-score, the default gene list is
``tcga_autoencoder_genes_available``, and the autoencoder trains longer (2000 epochs, patience 50).
A linear expression unit gets ``log2(x + 1)`` first, as for DIPK. The shared training and encoding
are in ``_autoencoder_featurizer``.

Tuning spends its trials on what shapes the embedding: the learning rate, the latent size and the
hidden layer widths. The epoch count is only a cap, since early stopping ends training, and the
patience and the batch size (32, which suits the few hundred unique samples; 1024 exceeded the data)
are ``fixed`` entries of the search space: never drawn, but settable.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from drevalpy.components.featurizers.sample._autoencoder_featurizer import (
    DEFAULT_HIDDEN_DIMS,
    DEFAULT_LATENT_DIM,
    AutoencoderGeneExpressionFeaturizer,
    log_scaled,
)
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.enums import Accelerator

#: Default gene list: the genes of the TCGA autoencoder that the curated screens have.
DEFAULT_GENE_LIST = "tcga_autoencoder_genes_available"

#: Sizes of the latent vectors the search space draws from.
LATENT_DIM_CHOICES: list[int] = [64, 128, 256, 512]

#: Hidden layer widths of the encoder the search space draws from; the decoder mirrors them. The default is
#: DIPK's ``[2048, 1024]``.
HIDDEN_DIMS_CHOICES: list[list[int]] = [[2048, 1024], [1024, 512], [512, 256], [1024], [2048, 1024, 512]]


@register(
    "aeGeneExpression",
    side=Side.SAMPLE,
    description="Gene-expression autoencoder embeddings fitted on the unique training samples.",
    accelerator=Accelerator.OPTIONAL,
)
class AEGeneExpressionFeaturizer(AutoencoderGeneExpressionFeaturizer):
    """Encode the genes of a gene list into the latent space of DIPK's gene-expression autoencoder."""

    def __init__(
        self,
        *,
        view: str = "gene_expression",
        gene_list: str | None = DEFAULT_GENE_LIST,
        epochs_autoencoder: int = 2000,
        lr_autoencoder: float = 1e-4,
        patience_autoencoder: int = 50,
        batch_size_autoencoder: int = 32,
        latent_dim_autoencoder: int = DEFAULT_LATENT_DIM,
        hidden_dims_autoencoder: Sequence[int] = DEFAULT_HIDDEN_DIMS,
    ) -> None:
        """Store the gene list and the autoencoder settings.

        :param view: Name of the gene-expression view to encode.
        :param gene_list: Name of a shipped gene list to keep, in list order; genes the view lacks are left
            out with a warning (:func:`~drevalpy.components.featurizers.sample.gene_lists.select_genes`). ``None``
            keeps the whole view.
        :param epochs_autoencoder: Maximum number of autoencoder training epochs.
        :param lr_autoencoder: Learning rate of the autoencoder's Adam optimizer.
        :param patience_autoencoder: Epochs without improvement before the autoencoder stops.
        :param batch_size_autoencoder: Mini-batch size of the autoencoder.
        :param latent_dim_autoencoder: Size of the latent vectors the featurizer emits.
        :param hidden_dims_autoencoder: Widths of the encoder's hidden layers, which the decoder mirrors.
        """
        super().__init__(
            view=view,
            gene_list=gene_list,
            epochs_autoencoder=epochs_autoencoder,
            lr_autoencoder=lr_autoencoder,
            patience_autoencoder=patience_autoencoder,
            batch_size_autoencoder=batch_size_autoencoder,
            latent_dim_autoencoder=latent_dim_autoencoder,
            hidden_dims_autoencoder=hidden_dims_autoencoder,
        )

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the autoencoder settings: the learning rate, latent size and hidden layers are tuned.

        :returns: Hyperparameter search space mapping.
        """
        return {
            "epochs_autoencoder": {"type": "fixed", "default": 2000},
            "lr_autoencoder": {
                "type": "float",
                "low": 1e-5,
                "high": 1e-3,
                "log": True,
                "default": 1e-4,
                "grid": [1e-5, 1e-4, 1e-3],
            },
            "patience_autoencoder": {"type": "fixed", "default": 50},
            "batch_size_autoencoder": {"type": "fixed", "default": 32},
            "latent_dim_autoencoder": {
                "type": "categorical",
                "choices": LATENT_DIM_CHOICES,
                "default": DEFAULT_LATENT_DIM,
            },
            "hidden_dims_autoencoder": {
                "type": "categorical",
                "choices": HIDDEN_DIMS_CHOICES,
                "default": list(DEFAULT_HIDDEN_DIMS),
            },
        }

    def _preprocess(self, source: FeatureSource, matrix: np.ndarray) -> np.ndarray:
        """Apply ``log2(x + 1)`` to linear expression units; log-scale views pass unchanged.

        :param source: Feature source the matrix came from; its ``expression_unit`` decides.
        :param matrix: Gene-expression matrix restricted to the fitted genes.
        :returns: Matrix on a log scale.
        """
        return log_scaled(source, self._view, matrix)
