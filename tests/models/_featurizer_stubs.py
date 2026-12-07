"""A featurizer that records its fits, importable by loky workers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Self

import numpy as np

from drevalpy.components.featurizers._dense import dense_result
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.models._featurizer_cache import FeaturizerFitCache
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import FeatureSource


class RecordingFeaturizer(Featurizer):
    """Appends a line to ``log`` on every ``fit`` and learns one random offset from the RNG it is fitted under."""

    def __init__(self, log: Path) -> None:
        """Record fits in *log*.

        :param log: File that receives one line per fit.
        """
        self.log = log
        self.offset = 0.0

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Log the fit and draw the offset from the global RNGs, which the cache seeds."""
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write("fit\n")
        self.offset = random.random() + float(np.random.rand())  # noqa: S311
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return the learned offset as a one-column block per entity."""
        return dense_result(ids, "offset", np.full((len(ids), 1), self.offset), ("offset",))


def fit_in_worker(cache: FeaturizerFitCache, log: Path, source: FeatureSource, entities: FitEntities) -> float:
    """Ask *cache* for a fit of a fresh recording featurizer and return its offset."""
    return cache.fit(RecordingFeaturizer(log), source, entities, "key").offset
