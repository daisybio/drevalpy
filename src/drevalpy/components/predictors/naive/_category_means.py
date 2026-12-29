"""Category-code helpers for the naive mean predictors.

The naive predictors never multiply a one-hot design matrix. The featurizers emit one-hot rows per
*entity* (a few hundred to a few thousand rows), and :func:`pair_codes` reduces them to one integer
category code per pair. Group sums and counts are then ``np.bincount`` calls and a prediction is an
index into the per-category effects, so memory stays linear in the number of pairs instead of
pairs x categories.

A code of ``-1`` marks a pair without a category, an all-zero row such as a sample or tissue unseen in
training. Such a pair adds no effect, so it falls back to the baseline. A category without training
pairs has an effect of 0 as well.
"""

from __future__ import annotations

import numpy as np

from drevalpy.types.data.feature_source import Side
from drevalpy.types.data.predictor_input import PredictorInput

NO_CATEGORY = -1


def pair_codes(data: PredictorInput, side: Side, block: str | None = None) -> tuple[np.ndarray, int]:
    """Return the category code of the sample or drug of each pair, from its one-hot rows.

    Raises ``ValueError`` (from :meth:`PredictorInput.entity_matrix`) if the drug side is asked for without
    drug features or *block* is missing.

    :param data: Featurized pairs whose sample or drug matrix is one-hot.
    :param side: The side to encode.
    :param block: Name of the one-hot block to encode; ``None`` encodes the numeric matrix of all blocks of the
        side.
    :returns: The category code of each pair (``-1`` for an all-zero row) and the number of categories.
    :raises ValueError: If a row is not all zeros with at most one 1.
    """
    matrix, pair_idx = data.entity_matrix(side, block)
    if not (((matrix == 0) | (matrix == 1)).all() and (matrix.sum(axis=1) <= 1).all()):
        msg = "naive mean predictors need one-hot rows: zeros and at most one 1"
        raise ValueError(msg)
    if matrix.shape[1] == 0:
        codes = np.full(len(matrix), NO_CATEGORY, dtype=np.int64)
    else:
        codes = np.where(matrix.any(axis=1), matrix.argmax(axis=1), NO_CATEGORY)
    return codes[pair_idx], matrix.shape[1]


def joint_codes(codes_a: np.ndarray, n_a: int, codes_b: np.ndarray, n_b: int) -> tuple[np.ndarray, int]:
    """Combine two category codes per pair into the code of their combination.

    :param codes_a: Code of the first category per pair; ``-1`` for none.
    :param n_a: Number of first categories.
    :param codes_b: Code of the second category per pair; ``-1`` for none.
    :param n_b: Number of second categories.
    :returns: The combination code of each pair (``-1`` if either category is missing) and the number of
        combinations. Combination ``(a, b)`` has code ``a * n_b + b``.
    """
    joint = np.where((codes_a >= 0) & (codes_b >= 0), codes_a * n_b + codes_b, NO_CATEGORY)
    return joint, n_a * n_b


def additive_effects(codes: np.ndarray, n_categories: int, y: np.ndarray, *, baseline: float) -> np.ndarray:
    """Return additive effects relative to *baseline* for each category.

    :param codes: Category code per pair; ``-1`` for none.
    :param n_categories: Number of categories.
    :param y: Response of each pair, one value per code.
    :param baseline: Value subtracted from the category means, normally the overall mean response.
    :returns: Mean offset per category; 0 for a category without pairs.
    """
    means, counts = _means_and_counts(codes, n_categories, y)
    return np.where(counts > 0, means - float(baseline), 0.0)


def shrunk_effects(codes: np.ndarray, n_categories: int, y: np.ndarray) -> np.ndarray:
    """Return each category's mean of *y*, shrunk towards 0 by how many pairs it rests on.

    *y* is a residual whose category means are taken as random offsets around 0 (an empirical Bayes
    estimate of a random effect). A category with ``n`` pairs keeps the share ``n / (n + k)`` of its mean,
    with ``k = sigma2 / tau2``: ``sigma2`` is the variance of *y* within the categories (pooled over them),
    ``tau2`` the variance of the true category offsets, estimated by the method of moments as the variance
    of the category means less the part their noise ``sigma2 / n`` explains. A category with ``k`` pairs
    thus keeps half its mean, and the noisier the residual within the categories relative to how much the
    categories differ, the more every mean shrinks. The weights are ``0`` (no effect at all) when the
    categories differ no more than their noise explains, or when no category has two pairs to estimate the
    noise from.

    :param codes: Category code per pair; ``-1`` for none.
    :param n_categories: Number of categories.
    :param y: Residual of each pair, one value per code.
    :returns: Shrunk mean per category; 0 for a category without pairs.
    """
    means, counts = _means_and_counts(codes, n_categories, y)
    known, seen = codes >= 0, counts > 0
    degrees = np.clip(counts - 1, 0, None).sum()
    if degrees == 0:
        return np.zeros(n_categories, dtype=np.float64)
    within = np.bincount(codes[known], weights=(y[known] - means[codes[known]]) ** 2, minlength=n_categories)
    sigma2 = within.sum() / degrees
    tau2 = np.var(means[seen]) - np.mean(sigma2 / counts[seen])
    if tau2 <= 0:
        return np.zeros(n_categories, dtype=np.float64)
    weights = np.divide(counts * tau2, counts * tau2 + sigma2, out=np.zeros_like(means), where=seen)
    return weights * means


def effects_of(codes: np.ndarray, effects: np.ndarray) -> np.ndarray:
    """Look up the effect of each pair's category.

    :param codes: Category code per pair; ``-1`` for none.
    :param effects: Effect of each category.
    :returns: Effect per pair; 0 for a pair without a category.
    :raises ValueError: If a code is not a row of ``effects``.
    """
    if codes.size and codes.max() >= len(effects):
        msg = "effect vector length must match the number of categories"
        raise ValueError(msg)
    if len(effects) == 0:
        return np.zeros(len(codes), dtype=np.float64)
    return np.where(codes >= 0, effects[np.maximum(codes, 0)], 0.0)


def _means_and_counts(codes: np.ndarray, n_categories: int, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean response and the number of pairs per category."""
    known = codes >= 0
    counts = np.bincount(codes[known], minlength=n_categories)
    sums = np.bincount(codes[known], weights=y[known], minlength=n_categories)
    means = np.zeros(n_categories, dtype=np.float64)
    np.divide(sums, counts, out=means, where=counts > 0)
    return means, counts
