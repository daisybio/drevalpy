"""Tissue metadata featurizer for samples."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np

from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.shared.one_hot import OneHotCategoryEncoder
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side

_MISSING_MESSAGE = "TissueFeaturizer requires tissue annotations in sample_input"


def _tissue_labels(source: FeatureSource, ids: np.ndarray) -> list[str | None]:
    """Return the tissue label of every sample, ``None`` where it has none."""
    raw = source.tissue(ids)
    if raw is None:
        return [None] * len(ids)
    return [None if label is None or (isinstance(label, float) and np.isnan(label)) else str(label) for label in raw]


@register("tissue", side=Side.SAMPLE, description="One-hot encoding of tissue or lineage labels for sample entities.")
class TissueFeaturizer(Featurizer):
    """Map each sample to a dense one-hot tissue vector."""

    def __init__(self, *, allow_missing: bool = False) -> None:
        """Initialize instance state.

        :param allow_missing: Treat samples without a tissue annotation as an extra ``__missing__``
            category instead of raising.
        """
        self._encoder = OneHotCategoryEncoder()
        self._allow_missing = bool(allow_missing)

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Declare the one-hot ``tissue`` block; the global ``tissue_categories`` labels ride along undeclared.

        :param config: Unused.
        :returns: The ``tissue`` block, a numeric matrix.
        """
        _ = config
        return {"tissue": FeatureFormat.NUMERIC_MATRIX}

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Learn the tissue vocabulary from the training samples.

        :param source: Feature source of the sample side.
        :param entities: The usable entity IDs to fit on.
        :returns: This featurizer, fitted.
        :raises ValueError: If a sample lacks a tissue annotation and *allow_missing* is false, or
            no sample has one.
        """
        available: list[str] = []
        for label in _tissue_labels(source, entities.train):
            if label is None:
                if not self._allow_missing:
                    raise ValueError(_MISSING_MESSAGE)
                continue
            available.append(label)
        if not available and not self._allow_missing:
            raise ValueError(_MISSING_MESSAGE)
        self._encoder.fit_categories(np.asarray(available, dtype=str))
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Emit the one-hot ``tissue`` block and the fitted category labels as a global block.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: Result with ``tissue`` and ``tissue_categories`` blocks.
        :raises ValueError: If a sample lacks a tissue annotation and *allow_missing* is false.
        """
        if self._encoder.output_dim == 0:
            matrix = np.empty((len(ids), 0), dtype=np.float32)
        else:
            categories: list[str] = []
            for label in _tissue_labels(source, ids):
                if label is None:
                    if not self._allow_missing:
                        raise ValueError(_MISSING_MESSAGE)
                    label = "__missing__"
                categories.append(label)
            matrix = self._encoder.transform(np.asarray(categories, dtype=str))
        return FeaturizerOutput(
            ids,
            {
                "tissue": FeatureBlock(matrix),
                "tissue_categories": FeatureBlock(
                    np.asarray(self._encoder.categories, dtype=str), entity_aligned=False
                ),
            },
        )
