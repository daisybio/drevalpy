"""Pooled MolGNet drug featurizer for models that need a fixed-length vector per drug.

``molgnetPooled`` reads the node-level MolGNet embeddings that ``molgnet`` serves (a
``(n_atoms, 768)`` matrix per drug, computed from the SMILES) and reduces them over the atoms, as
RandomForest-AE-MolGNet of DrEvalPy 1.7.0 does. A tree ensemble cannot consume a variable-length node
matrix. The output block is named ``molgnet_pooled``, which keeps it apart from the ragged
``molgnet_features`` block of DIPK.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, ClassVar

import numpy as np

from drevalpy.components.featurizers.drug.molgnet import molgnet_node_matrices
from drevalpy.components.featurizers.featurizer import Featurizer
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side

_BLOCK = "molgnet_pooled"


class Pooling(StrEnum):
    """How the node embeddings of a molecule are reduced over its atoms."""

    MEAN_MAX = "mean_max"
    MEAN = "mean"
    MAX = "max"


def pool_molgnet(nodes: np.ndarray, pooling: Pooling | str = Pooling.MEAN_MAX) -> np.ndarray:
    """Aggregate a node-level MolGNet matrix into one fixed-length vector.

    :param nodes: Node embeddings of one molecule, shape ``(n_atoms, n_dim)``.
    :param pooling: A :class:`Pooling`; any other value raises ``ValueError``. ``MEAN_MAX`` is the
        mean followed by the maximum.
    :returns: Vector of ``n_dim`` entries, or ``2 * n_dim`` for ``MEAN_MAX``.
    """
    pooling = Pooling(pooling)
    if pooling is Pooling.MEAN:
        return nodes.mean(axis=0)
    if pooling is Pooling.MAX:
        return nodes.max(axis=0)
    return np.concatenate((nodes.mean(axis=0), nodes.max(axis=0)))


def molgnet_feature_names(width: int, pooling: Pooling | str) -> tuple[str, ...]:
    """Name the entries of a pooled MolGNet vector.

    :param width: Length of the pooled vector.
    :param pooling: Pooling the vector came from.
    :returns: ``molgnet_mean_i`` then ``molgnet_max_i`` for ``MEAN_MAX``, else ``molgnet_<pooling>_i``.
    """
    if pooling == Pooling.MEAN_MAX:
        half = width // 2
        return tuple(f"molgnet_mean_{i}" for i in range(half)) + tuple(f"molgnet_max_{i}" for i in range(half))
    return tuple(f"molgnet_{pooling}_{i}" for i in range(width))


@register(
    "molgnetPooled",
    side=Side.DRUG,
    description="MolGNet node embeddings pooled over the atoms (mean, max or both) into one vector per drug.",
    artifact_license="NOASSERTION",
)
class MolGNetPooledFeaturizer(Featurizer):
    """Pool the per-atom MolGNet embeddings of each drug into a dense vector."""

    source_views: ClassVar[tuple[str, ...]] = ("canonical_smiles",)

    def __init__(self, *, pooling: Pooling | str = Pooling.MEAN_MAX) -> None:
        """Choose the pooling.

        :param pooling: A :class:`Pooling`; any other value raises ``ValueError``.
        """
        self._pooling = Pooling(pooling)

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the tunable pooling.

        :returns: Hyperparameter search space mapping.
        """
        return {
            "pooling": {
                "type": "categorical",
                "choices": [item.value for item in Pooling],
                "default": Pooling.MEAN_MAX.value,
            }
        }

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Return the single numeric ``molgnet_pooled`` block.

        :param config: Featurizer config; unused.
        :returns: The one block, a numeric matrix.
        """
        return {_BLOCK: FeatureFormat.NUMERIC_MATRIX}

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return the pooled vectors as one named ``molgnet_pooled`` block.

        :param source: Drug feature source.
        :param ids: Drug IDs, in output order.
        :returns: Result with one numeric block.
        """
        rows = [pool_molgnet(nodes, self._pooling).astype(np.float32) for nodes in molgnet_node_matrices(source, ids)]
        matrix = np.stack(rows) if rows else np.empty((0, 0), dtype=np.float32)
        block = FeatureBlock(matrix, feature_names=molgnet_feature_names(matrix.shape[1], self._pooling))
        return FeaturizerOutput(ids, {_BLOCK: block})
