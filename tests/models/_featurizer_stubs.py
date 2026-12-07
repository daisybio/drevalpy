"""A featurizer that records its fits, importable by loky workers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Self

import numpy as np
from sklearn.preprocessing import StandardScaler

from drevalpy.components.featurizers._dense import dense_result
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.components.featurizers.sample.scaled_gene_expression import ScaledGeneExpressionFeaturizer
from drevalpy.models._featurizer_cache import FeaturizerFitCache
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import FeatureSource, Side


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


class RecordingScaledGeneExpression(ScaledGeneExpressionFeaturizer):
    """``scaledGeneExpression`` that appends the sorted ids of the entities it is fitted on to a log file."""

    def __init__(self, *, log: str | None = None, view: str = "gene_expression", transform: str = "arcsinh") -> None:
        """Record fits in *log*.

        :param log: File that receives one line of comma-joined entity ids per fit; ``None`` records nothing.
        :param view: View to scale.
        :param transform: ``arcsinh`` or ``rank``.
        """
        super().__init__(view=view, transform=transform)
        self._log = log

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Log the training entities, then fit as the parent does."""
        if self._log is not None:
            with Path(self._log).open("a", encoding="utf-8") as handle:
                handle.write(",".join(sorted(map(str, entities.train))) + "\n")
        return super().fit(source, entities)


def register_recording_scaled() -> None:
    """Register :class:`RecordingScaledGeneExpression` as ``recordingScaled``; safe to call again."""
    register("recordingScaled", side=Side.SAMPLE, description="logs its fits", replace=True)(
        RecordingScaledGeneExpression
    )


class RegisteringScaler(StandardScaler):
    """A response transformation that registers ``recordingScaled`` where it is unpickled, such as a loky worker."""

    def __setstate__(self, state: dict) -> None:
        """Restore the scaler and register the recording featurizer in this process."""
        super().__setstate__(state)
        register_recording_scaled()


def fit_lines(log: Path) -> list[list[str]]:
    """Return the entity ids of every fit recorded in *log*, one list per fit."""
    if not log.exists():
        return []
    return [line.split(",") for line in log.read_text(encoding="utf-8").splitlines()]
