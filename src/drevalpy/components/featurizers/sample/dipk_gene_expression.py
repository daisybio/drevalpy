"""DIPK gene-expression autoencoder featurizer.

The featurizer follows drevalpy 1.6.1: the autoencoder is fitted on the *unique* samples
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
    autoencoder_hyperparameter_space,
    is_linear_expression,
)
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.enums import Accelerator


def _zscore_rows(matrix: np.ndarray) -> np.ndarray:
    """Z-score every row on its own with the sample standard deviation, like 1.6.1.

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


def dipk_preprocess(source: FeatureSource, matrix: np.ndarray, view: str = "gene_expression") -> np.ndarray:
    """Apply DIPK's expression preparation: ``log2(x + 1)`` for linear units, then a per-sample z-score.

    :param source: Feature source the matrix came from; the ``expression_unit`` of its *view* decides the
        log step.
    :param matrix: Raw gene-expression matrix, one sample per row, already restricted to the encoder's genes.
    :param view: Name of the gene-expression view.
    :returns: Matrix of z-scored profiles.
    """
    if is_linear_expression(source, view):
        matrix = np.log2(matrix + 1)
    return _zscore_rows(matrix)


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

        :param gene_list: Name of a shipped gene list to keep, in list order; the view must hold every gene of
            it. ``None`` keeps the whole view.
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
        """Return the tunable autoencoder settings.

        :returns: Hyperparameter search space mapping.
        """
        return autoencoder_hyperparameter_space(epochs=1000, patience=3, max_patience=20)

    def _preprocess(self, source: FeatureSource, matrix: np.ndarray) -> np.ndarray:
        """Apply DIPK's expression preparation to *matrix*.

        :param source: Feature source the matrix came from.
        :param matrix: Gene-expression matrix restricted to the fitted genes.
        :returns: Matrix of z-scored profiles.
        """
        return dipk_preprocess(source, matrix, self._view)
