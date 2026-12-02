"""The shared base of the gene-expression autoencoder featurizers.

``aeGeneExpression`` and ``dipkGeneExpression`` restrict an expression view to a gene list, train
DIPK's gene-expression autoencoder (``_gene_expression_encoder``) on the *unique* training
samples, validate it on the unique early-stopping samples and emit the latent vectors
(512-dimensional by default). They differ in the preprocessing before the encoder (:meth:`_preprocess`),
in their default hyperparameters and in whether the view is an option, so each is a small subclass.

The encoder module defines ``torch.nn.Module`` subclasses and importing it imports ``torch``, while
``drevalpy.registry`` imports the featurizer modules to register them on ``import drevalpy``. So the
encoder is imported inside the methods that use it; see ``tests/test_import_cost_policy.py``.

**Log scale.** 1.6.1 applied ``log2(x + 1)`` to the linear-TPM datasets only. Here the
decision is read from the view's ``expression_unit`` (``uns`` of the ``gene_expression``
modality, written by the curation pipeline): a linear unit (``tpm``, ``rpkm``, ``fpkm``,
``cpm``) gets ``log2(x + 1)``, a log unit such as ``log2_tpm_plus_1`` does not, and a source
that records no unit (a test mock, a user dataset) is taken as already on a log scale, which is
what every curated v2 dataset provides. The decision is made per source on every call, so a model
trained on one dataset and applied to another treats each by its own unit, as 1.6.1 did per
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
from drevalpy.types.data.feature_format import BlockSpec
from drevalpy.types.data.feature_source import FeatureSource

if TYPE_CHECKING:
    from drevalpy.components.featurizers.sample._gene_expression_encoder import GeneExpressionEncoder

BLOCK = "gene_expression"

#: Default size of the latent vectors and widths of the encoder's hidden layers (the decoder mirrors them): DIPK's.
DEFAULT_LATENT_DIM = 512
DEFAULT_HIDDEN_DIMS: tuple[int, ...] = (2048, 1024)

#: ``expression_unit`` values that are linear and therefore get ``log2(x + 1)`` first.
_LINEAR_UNITS = frozenset({"tpm", "rpkm", "fpkm", "cpm"})


def is_linear_expression(source: FeatureSource, view: str) -> bool:
    """Tell whether *view* of *source* records a linear (not log-scale) expression unit.

    :param source: Feature source.
    :param view: Name of the gene-expression view.
    :returns: ``True`` only when ``expression_unit`` names a linear unit; a missing unit counts as log scale.
    """
    return str(source.expression_unit(view) or "").lower() in _LINEAR_UNITS


def autoencoder_hyperparameter_space(*, epochs: int, patience: int, max_patience: int) -> dict[str, dict[str, Any]]:
    """Return the tunable autoencoder settings with the defaults of one featurizer.

    :param epochs: Default maximum number of training epochs.
    :param patience: Default number of epochs without improvement before training stops.
    :param max_patience: Upper end of the patience search range.
    :returns: Hyperparameter search space mapping.
    """
    return {
        "epochs_autoencoder": {"type": "int", "low": 1, "high": 2000, "default": epochs},
        "lr_autoencoder": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True, "default": 1e-4},
        "patience_autoencoder": {"type": "int", "low": 1, "high": max_patience, "default": patience},
        "batch_size_autoencoder": {
            "type": "categorical",
            "choices": [32, 64, 128, 256, 512, 1024],
            "default": 1024,
        },
    }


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
        :param gene_list: Name of a shipped gene list to keep, in list order; the view must hold every gene of
            it. ``None`` keeps the whole view.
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
    def output_blocks(cls, config: Mapping[str, Any]) -> tuple[BlockSpec, ...]:
        """Publish under the canonical gene-expression block name, whatever view is read.

        :param config: Unused.
        :returns: The ``gene_expression`` block.
        """
        _ = config
        return (BlockSpec(BLOCK),)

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
