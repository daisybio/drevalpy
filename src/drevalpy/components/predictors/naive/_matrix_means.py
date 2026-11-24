"""Matrix helpers for one-hot naive mean predictors."""

from __future__ import annotations

import numpy as np


def category_means(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return per-column means for a one-hot design matrix.

    :param design: One-hot design matrix with one row per pair.
    :param y: Response of each pair.
    :returns: Mean response of the pairs in each column; 0 for a column without pairs.
    :raises ValueError: If ``design`` is not 2D or its row count differs from the length of ``y``.
    """
    matrix = np.asarray(design, dtype=np.float64)
    if matrix.ndim != 2:
        msg = "design matrix must be 2-dimensional"
        raise ValueError(msg)
    target = np.asarray(y, dtype=np.float64).reshape(-1)
    if matrix.shape[0] != target.shape[0]:
        msg = "design rows must match response length"
        raise ValueError(msg)
    if matrix.shape[1] == 0:
        return np.empty((0,), dtype=np.float64)
    counts = matrix.sum(axis=0)
    sums = matrix.T @ target
    means = np.zeros(matrix.shape[1], dtype=np.float64)
    np.divide(sums, counts, out=means, where=counts > 0)
    return means


def additive_effects(design: np.ndarray, y: np.ndarray, *, baseline: float) -> np.ndarray:
    """Return additive effects relative to *baseline* for observed one-hot columns.

    :param design: One-hot design matrix with one row per pair.
    :param y: Response of each pair.
    :param baseline: Value subtracted from the column means, normally the overall mean response.
    :returns: Mean offset per column; 0 for a column without pairs.
    """
    matrix = np.asarray(design, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        return category_means(design, y)
    counts = matrix.sum(axis=0)
    effects = category_means(design, y) - float(baseline)
    return np.where(counts > 0, effects, 0.0)


def predict_with_effects(design: np.ndarray, effects: np.ndarray, *, baseline: float) -> np.ndarray:
    """Predict baseline + design @ effects for a one-hot design matrix.

    :param design: One-hot design matrix with one row per pair.
    :param effects: Effect of each design column.
    :param baseline: Intercept added to every prediction.
    :returns: Predicted response per pair.
    :raises ValueError: If ``design`` is not 2D or the number of effects differs from its column count.
    """
    matrix = np.asarray(design, dtype=np.float64)
    coeffs = np.asarray(effects, dtype=np.float64).reshape(-1)
    if matrix.ndim != 2:
        msg = "design matrix must be 2-dimensional"
        raise ValueError(msg)
    if matrix.shape[1] == 0:
        return np.full(matrix.shape[0], float(baseline), dtype=np.float64)
    if matrix.shape[1] != coeffs.shape[0]:
        msg = "effect vector length must match design columns"
        raise ValueError(msg)
    return float(baseline) + matrix @ coeffs
