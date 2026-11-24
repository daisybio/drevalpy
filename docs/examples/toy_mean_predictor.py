"""Feature-free predictor example: predict the training mean.

``FeatureFreePredictor`` declares ``Inputs.none()`` on both sides, so it sees pair
identifiers and responses only, and config validation rejects a model that gives it
a sample or drug featurizer.
"""

from __future__ import annotations

import numpy as np

from drevalpy.plugin import (
    FeatureFreePredictor,
    PredictorInput,
    register_predictor,
)


@register_predictor("toyMean", description="Predict the mean training response for every pair.")
class ToyMeanPredictor(FeatureFreePredictor):
    """The simplest possible baseline."""

    #: Set by ``_fit``. ``predict`` raises ``NotFittedError`` before ``fit``, so ``_predict``
    #: never runs without it.
    _mean: float

    def _fit(self, data: PredictorInput) -> None:
        """Store the mean response.

        ``Predictor.fit`` has already rejected an input without responses and
        dropped pairs whose features are NaN, so ``_fit`` never has to.
        """
        self._mean = float(np.mean(data.response))

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Return the stored mean once per pair."""
        return np.full(len(data), self._mean, dtype=np.float64)
