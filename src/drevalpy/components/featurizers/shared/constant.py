"""Constant (one-category / intercept) featurizer, registered as ``constant`` on both sides."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from drevalpy.components.featurizers.featurizer import Featurizer
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side


class ConstantFeaturizer(Featurizer):
    """Emit a single column of ones for every entity."""

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Return the ``constant`` block.

        :param config: Unused construction kwargs.
        :returns: One numeric ``constant`` block.
        """
        _ = config
        return {"constant": FeatureFormat.NUMERIC_MATRIX}

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return a ``(len(ids), 1)`` float32 ``constant`` block of ones.

        :param source: Unused.
        :param ids: Identifiers to emit a row for.
        :returns: Result with one numeric block named ``constant``.
        """
        _ = source
        matrix = np.ones((len(ids), 1), dtype=np.float32)
        return FeaturizerOutput(ids, {"constant": FeatureBlock(matrix)})


@register("constant", side=Side.SAMPLE, description="Constant one-column intercept features with no sample identity.")
class SampleConstantFeaturizer(ConstantFeaturizer):
    """A column of ones for every sample."""


@register("constant", side=Side.DRUG, description="Constant one-column intercept features with no drug identity.")
class DrugConstantFeaturizer(ConstantFeaturizer):
    """A column of ones for every drug."""
