"""Block predictor example: ridge on one named sample block.

A predictor that must keep the sides (or individual featurizer outputs) apart instead
of flattening everything into one matrix subclasses ``Predictor`` directly and names
the blocks it reads in ``sample_inputs`` / ``drug_inputs``. Config validation rejects
a recipe whose sample featurizer does not emit them.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from sklearn.linear_model import Ridge

from drevalpy.plugin import (
    BlockSpec,
    Inputs,
    Predictor,
    PredictorInput,
    Side,
    register_predictor,
)

BLOCK = "gene_expression"


@register_predictor(
    "toyBlockRidge",
    description="Ridge regression on a named gene-expression block plus the drug features.",
)
class ToyBlockRidgePredictor(Predictor):
    """Read one named block instead of the flattened design matrix."""

    sample_inputs: ClassVar[Inputs] = Inputs.blocks(BlockSpec(BLOCK))
    drug_inputs: ClassVar[Inputs] = Inputs.matrix()

    #: Set by ``_fit``. ``predict`` raises ``NotFittedError`` before ``fit``, so ``_predict``
    #: never runs without it.
    _estimator: Ridge

    def _fit(self, data: PredictorInput) -> None:
        """Train on the named block, widened with the drug features when present."""
        self._estimator = Ridge(alpha=1.0)
        self._estimator.fit(self._design_matrix(data), data.response)

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Score the same design matrix ``_fit`` was trained on."""
        return np.asarray(self._estimator.predict(self._design_matrix(data)), dtype=np.float64)

    @staticmethod
    def _design_matrix(data: PredictorInput) -> np.ndarray:
        """Expand the entity-level block to one row per pair.

        Blocks are indexed by entity, not by pair, so ``pair_matrix`` expands them
        through ``sample_pair_idx`` before a pair-level model can use them.
        """
        matrix = data.pair_matrix(Side.SAMPLE, BLOCK)
        if data.drug is not None:
            matrix = np.hstack([matrix, data.pair_matrix(Side.DRUG)])
        return matrix
