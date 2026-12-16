"""A fake ``DRPModel`` for the tests of :func:`drevalpy.execution._fit.fit`, and helpers to build folds for it.

:class:`StubModel` records its ``train`` and ``predict`` calls and predicts ``0..n-1`` (or a constant). The
``stub_model``, ``folds`` and ``tuner`` fixtures of ``tests/conftest.py`` put it in place of the ``DRPModel`` of the
fit module.
"""

from __future__ import annotations

import importlib

import numpy as np

from drevalpy.models import DRPModel
from drevalpy.types import Fold, SelectionMask

FIT_MODULE = importlib.import_module("drevalpy.execution._fit")


class StubModel(DRPModel):
    """A ``DRPModel`` that records what ``single`` hands it and predicts ``0..n-1`` (or a constant)."""

    early_stopping: bool = False
    instances: list[StubModel] = []  # plain class-level config
    prediction_value: float | None = None

    def __init__(self, spec, hyperparameters=None, *, check_values=True, response_transformation=None) -> None:
        super().__init__(
            spec, hyperparameters, check_values=check_values, response_transformation=response_transformation
        )
        self.train_calls = []
        self.predict_calls = []
        type(self).instances.append(self)

    def train(
        self,
        dataset,
        scope,
        *,
        early_stopping_scope=None,
        unlabelled_scope=None,
        model_checkpoint_dir="checkpoints",
        n_jobs=1,
    ):
        super().train(
            dataset,
            scope,
            early_stopping_scope=early_stopping_scope,
            unlabelled_scope=unlabelled_scope,
            model_checkpoint_dir=model_checkpoint_dir,
            n_jobs=n_jobs,
        )
        self.train_calls.append(
            {
                "scope": scope,
                "early_stopping_scope": early_stopping_scope,
                "unlabelled_scope": unlabelled_scope,
                "model_checkpoint_dir": model_checkpoint_dir,
                "n_jobs": n_jobs,
                "response_transformation": self._fitted_response_transformation,
            }
        )

        def fake_prediction(batch):
            if self.prediction_value is None:
                return np.arange(len(batch), dtype=float)
            return np.full(len(batch), self.prediction_value, dtype=float)

        self._predictor._predict = fake_prediction

    def predict(self, dataset, scope, *, n_jobs=1):
        self.predict_calls.append(scope)
        return super().predict(dataset, scope, n_jobs=n_jobs)


def fold_with_val_pairs(shape: tuple[int, int], n_val: int) -> Fold:
    """Return an LSO fold whose validation set is one pair of each of *n_val* samples."""
    train = np.zeros(shape, dtype=bool)
    test = np.zeros(shape, dtype=bool)
    val = np.zeros(shape, dtype=bool)
    train[:2, :] = True
    test[2, :] = True
    val[3 : 3 + n_val, 0] = True
    return Fold(
        train=SelectionMask(train),
        test=SelectionMask(test),
        val=SelectionMask(val),
        split_mode="LSO",
        random_state=0,
    )


def train_responses(dataset, fold: Fold) -> np.ndarray:
    pairs = fold.train_val.pairs
    responses = dataset.response_matrix[pairs[:, 0], pairs[:, 1]]
    return responses[~np.isnan(responses)]
