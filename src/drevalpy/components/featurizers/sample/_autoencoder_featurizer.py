"""The shared base of the gene-expression autoencoder featurizers.

``aeGeneExpression`` and ``dipkGeneExpression`` restrict an expression view to a gene list, train
DIPK's gene-expression autoencoder (``_gene_expression_encoder``) on the *unique* training
samples, validate it on the unique early-stopping samples and emit the latent vectors
(512-dimensional by default). They differ in the preprocessing before the encoder (:meth:`_preprocess`),
in their default hyperparameters and in whether the view is an option, so each is a small subclass.

The encoder module defines ``torch.nn.Module`` subclasses and importing it imports ``torch``, while
``drevalpy.registry`` imports the featurizer modules to register them on ``import drevalpy``. So the
encoder is imported inside the methods that use it; see ``tests/test_import_cost_policy.py``.

**Log scale.** DrEvalPy 1.7.0 applies ``log2(x + 1)`` to the linear-TPM datasets only. Here the
decision is read from the view's ``expression_unit`` (``uns`` of the ``gene_expression``
modality, written by the curation pipeline): a linear unit (``tpm``, ``rpkm``, ``fpkm``,
``cpm``) gets ``log2(x + 1)`` through :func:`log_scaled`, a log unit such as ``log2_tpm_plus_1`` does not, and a source
that records no unit (a test mock, a user dataset) is taken as already on a log scale, which is
what every curated v2 dataset provides. The decision is made per source on every call, so a model
trained on one dataset and applied to another treats each by its own unit, as 1.7.0 does per
dataset name.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from drevalpy.components.featurizers._dense import dense_result, view_matrix
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample.gene_lists import view_genes
from drevalpy.errors import InvalidInputError, NotFittedError
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource

if TYPE_CHECKING:
    from drevalpy.components.featurizers.sample._gene_expression_encoder import GeneExpressionEncoder

BLOCK = "gene_expression"

#: Default size of the latent vectors and widths of the encoder's hidden layers (the decoder mirrors them): DIPK's.
DEFAULT_LATENT_DIM = 512
DEFAULT_HIDDEN_DIMS: tuple[int, ...] = (2048, 1024)

#: ``expression_unit`` values that are linear and therefore get ``log2(x + 1)`` first.
_LINEAR_UNITS = frozenset({"tpm", "rpkm", "fpkm", "cpm"})


def log_scaled(source: FeatureSource, view: str, matrix: np.ndarray) -> np.ndarray:
    """Put *matrix* on a log scale: ``log2(x + 1)`` for a linear expression unit, unchanged otherwise.

    Negative values of a linear unit, which no curated dataset holds, are clipped to zero first,
    so they map to ``0`` instead of ``NaN``.

    :param source: Feature source the matrix came from; its ``expression_unit`` of *view* decides.
    :param view: Name of the gene-expression view.
    :param matrix: Gene-expression matrix of *view*.
    :returns: *matrix* itself for a log-scale or unrecorded unit, else ``log2(max(x, 0) + 1)``.
    """
    if str(source.expression_unit(view) or "").lower() not in _LINEAR_UNITS:
        return matrix
    return np.log2(np.clip(matrix, 0.0, None) + 1.0)


class AutoencoderGeneExpressionFeaturizer(Featurizer):
    """Encode the genes of a gene list into the latent space of DIPK's gene-expression autoencoder."""

    requires_early_stopping: ClassVar[bool] = True
    input_views: ClassVar[tuple[str, ...]] = (BLOCK,)

    def __init__(
        self,
        *,
        view: str,
        gene_list: str | None,
        epochs_autoencoder: int,
        lr_autoencoder: float,
        patience_autoencoder: int,
        batch_size_autoencoder: int,
        latent_dim_autoencoder: int = DEFAULT_LATENT_DIM,
        hidden_dims_autoencoder: Sequence[int] = DEFAULT_HIDDEN_DIMS,
    ) -> None:
        """Store the view, the gene list and the autoencoder settings.

        The ``_autoencoder`` suffix keeps these apart from the ``lr``, ``patience`` and ``batch_size``
        of a predictor that uses the featurizer, which hold different values.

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
        self._view = view
        self._gene_list = gene_list
        self._epochs = int(epochs_autoencoder)
        self._lr = float(lr_autoencoder)
        self._patience = int(patience_autoencoder)
        self._batch_size = int(batch_size_autoencoder)
        self._latent_dim = int(latent_dim_autoencoder)
        self._hidden_dims = [int(width) for width in hidden_dims_autoencoder]
        self._names: tuple[str, ...] | None = None
        self._encoder: GeneExpressionEncoder | None = None

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Publish under the canonical gene-expression block name, whatever view is read.

        :param config: Unused.
        :returns: The ``gene_expression`` block.
        """
        _ = config
        return {BLOCK: FeatureFormat.NUMERIC_MATRIX}

    @abstractmethod
    def _preprocess(self, source: FeatureSource, matrix: np.ndarray) -> np.ndarray:
        """Prepare the gene-expression matrix for the encoder.

        :param source: Feature source the matrix came from; its ``expression_unit`` decides the log step.
        :param matrix: Gene-expression matrix restricted to the fitted genes.
        :returns: The encoder's input.
        """

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Train the autoencoder on the sorted unique training samples, validated on the early-stopping ones.

        :param source: Feature source of the sample side.
        :param entities: The usable sample IDs to fit on; the unique samples of ``es_pairs`` validate the
            autoencoder.
        :returns: This featurizer, fitted.
        :raises InvalidInputError: If no training or early-stopping sample is given.
        """
        if entities.es_pairs is None or len(entities.es_pairs) == 0 or len(entities.train) == 0:
            msg = f"{type(self).__name__} requires a usable early-stopping holdout"
            raise InvalidInputError(msg)
        from drevalpy.components.featurizers.sample._gene_expression_encoder import (
            train_gene_expression_autoencoder,
        )

        self._names = view_genes(source, self._view, self._gene_list)
        train = self._preprocess(source, view_matrix(source, self._view, np.unique(entities.train), self._names))
        validation = self._preprocess(
            source, view_matrix(source, self._view, np.unique(entities.es_pairs), self._names)
        )
        self._encoder = train_gene_expression_autoencoder(
            train,
            validation,
            self._epochs,
            lr=self._lr,
            batch_size=self._batch_size,
            patience=self._patience,
            latent_dim=self._latent_dim,
            h_dims=self._hidden_dims,
        )
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Encode the rows of *ids* into latent vectors.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: One unnamed ``gene_expression`` block of latent vectors.
        :raises NotFittedError: If called before ``fit``.
        """
        from drevalpy.components.featurizers.sample._gene_expression_encoder import encode_gene_expression

        if self._encoder is None:
            msg = f"{type(self).__name__} must be fit before transform"
            raise NotFittedError(msg)
        if len(ids) == 0:
            matrix = np.empty((0, int(self._encoder.latent_dim)))
        else:
            raw = view_matrix(source, self._view, ids, self._names)
            matrix = encode_gene_expression(self._preprocess(source, raw), self._encoder)
        return dense_result(ids, BLOCK, matrix, None)
