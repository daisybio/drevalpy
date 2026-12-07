"""DIPK gene-expression autoencoder featurizer.

The featurizer follows DrEvalPy 1.7.0: the autoencoder is fitted on the *unique* samples
(and unique early-stopping samples), and every sample profile is z-scored on its own
(``ddof=1``) after the gene selection and the log step, as the published DIPK preparation
does. The shared training and encoding, and the rule for the log step, are in
``_autoencoder_featurizer``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from drevalpy.components.featurizers.sample._autoencoder_featurizer import (
    BLOCK,
    AutoencoderGeneExpressionFeaturizer,
    log_scaled,
)
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.enums import Accelerator


def _zscore_rows(matrix: np.ndarray) -> np.ndarray:
    """Z-score every row on its own with the sample standard deviation, like DrEvalPy 1.7.0.

    Rows are processed one at a time with 1-D reductions so the summation order, and with it the
    result, equals ``(x - np.mean(x)) / np.std(x, ddof=1)`` of the published preparation.

    :param matrix: Matrix with one sample per row.
    :returns: Matrix of the same shape; integer input is promoted to float64.
    """
    matrix = np.asarray(matrix)
    if not np.issubdtype(matrix.dtype, np.floating):
        matrix = matrix.astype(np.float64)
    out = np.empty_like(matrix)
    for i, row in enumerate(matrix):
        out[i] = (row - np.mean(row)) / np.std(row, ddof=1)
    return out


@register(
    "dipkGeneExpression",
    side=Side.SAMPLE,
    description="DIPK gene-expression autoencoder embeddings.",
    accelerator=Accelerator.OPTIONAL,
)
class DIPKGeneExpressionFeaturizer(AutoencoderGeneExpressionFeaturizer):
    """Encode intersection genes into the 512-dimensional DIPK representation.

    Each sample profile is z-scored (``ddof=1``) after a ``log2(x + 1)`` step that applies only to
    linear expression units, then encoded by an autoencoder fitted on the unique training samples.
    """

    def __init__(
        self,
        *,
        gene_list: str | None = None,
        epochs_autoencoder: int = 1000,
        lr_autoencoder: float = 1e-4,
        patience_autoencoder: int = 3,
        batch_size_autoencoder: int = 1024,
    ) -> None:
        """Store the autoencoder training settings.

        :param gene_list: Name of a shipped gene list to keep, in list order; genes the view lacks are left
            out with a warning (:func:`~drevalpy.components.featurizers.sample.gene_lists.select_genes`). ``None``
            keeps the whole view.
        :param epochs_autoencoder: Maximum number of autoencoder training epochs.
        :param lr_autoencoder: Learning rate of the autoencoder's Adam optimizer.
        :param patience_autoencoder: Epochs without improvement before the autoencoder stops.
        :param batch_size_autoencoder: Mini-batch size of the autoencoder.
        """
        super().__init__(
            view=BLOCK,
            gene_list=gene_list,
            epochs_autoencoder=epochs_autoencoder,
            lr_autoencoder=lr_autoencoder,
            patience_autoencoder=patience_autoencoder,
            batch_size_autoencoder=batch_size_autoencoder,
        )

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the autoencoder settings: the learning rate and batch size are tuned.

        Epochs and patience are fixed, as for ``aeGeneExpression``: early stopping decides when training ends.

        :returns: Hyperparameter search space mapping.
        """
        return {
            "epochs_autoencoder": {"type": "fixed", "default": 1000},
            "lr_autoencoder": {
                "type": "float",
                "low": 1e-5,
                "high": 1e-3,
                "log": True,
                "default": 1e-4,
                "grid": [1e-5, 1e-4, 1e-3],
            },
            "patience_autoencoder": {"type": "fixed", "default": 3},
            "batch_size_autoencoder": {
                "type": "categorical",
                "choices": [32, 64, 128, 256, 512, 1024],
                "default": 1024,
            },
        }

    def _preprocess(self, source: FeatureSource, matrix: np.ndarray) -> np.ndarray:
        """Apply DIPK's expression preparation to *matrix*.

        :param source: Feature source the matrix came from.
        :param matrix: Gene-expression matrix restricted to the fitted genes.
        :returns: Matrix of z-scored profiles: ``log2(x + 1)`` first for a linear expression unit, then a z-score
            of each sample.
        """
        return _zscore_rows(log_scaled(source, self._view, matrix))
