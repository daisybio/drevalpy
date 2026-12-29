"""Tests for the category-code helpers shared by the naive mean predictors."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from drevalpy.components.predictors.naive._category_means import (
    additive_effects,
    effects_of,
    joint_codes,
    pair_codes,
    shrunk_effects,
)
from drevalpy.types.data.feature_source import Side
from tests.components.predictors.naive._helpers import naive_batch, one_hot

AB = one_hot(["a", "b"], ["a", "b"])


@pytest.mark.parametrize(
    ("matrix", "idx", "expected", "n_columns"),
    [
        ([[1.0, 0.0], [0.0, 1.0]], [1, 0, 1], [1, 0, 1], 2),
        ([[0.0, 0.0], [0.0, 1.0]], [0, 1, 1], [-1, 1, 1], 2),
        ([[1.0], [0.0]], [0, 1, 0], [0, -1, 0], 1),
        (np.empty((2, 0)), [0, 1], [-1, -1], 0),
    ],
    ids=["one-hot", "all-zero-row-is-no-category", "one-column", "no-columns"],
)
def test_pair_codes_give_each_pair_the_column_of_its_entity(matrix, idx, expected, n_columns) -> None:
    batch = naive_batch(sample_features=np.array(matrix), sample_pair_idx=np.array(idx, dtype=np.int64))

    codes, n = pair_codes(batch, Side.SAMPLE)

    assert codes.tolist() == expected
    assert n == n_columns


@pytest.mark.parametrize("matrix", [[[1.0, 1.0]], [[0.5, 0.0]], [[2.0, 0.0]]], ids=["two-ones", "fraction", "two"])
def test_pair_codes_reject_rows_that_are_not_one_hot(matrix) -> None:
    batch = naive_batch(sample_features=np.array(matrix), sample_pair_idx=np.array([0], dtype=np.int64))

    with pytest.raises(ValueError, match="need one-hot rows"):
        pair_codes(batch, Side.SAMPLE)


def test_pair_codes_align_each_side() -> None:
    batch = naive_batch(
        sample_features=AB,
        drug_features=AB,
        sample_pair_idx=np.array([0, 1, 0], dtype=np.int64),
        drug_pair_idx=np.array([1, 1, 1], dtype=np.int64),
    )

    assert pair_codes(batch, Side.SAMPLE)[0].tolist() == [0, 1, 0]
    assert pair_codes(batch, Side.DRUG)[0].tolist() == [1, 1, 1]


def test_pair_codes_reject_a_batch_without_drug_features() -> None:
    batch = naive_batch(sample_features=AB, sample_pair_idx=np.array([0, 1], dtype=np.int64))

    with pytest.raises(ValueError, match="no drug features"):
        pair_codes(replace(batch, drug=None), Side.DRUG)


def test_pair_codes_align_a_named_block_and_reject_a_missing_one() -> None:
    batch = naive_batch(
        sample_features=AB,
        sample_pair_idx=np.array([1, 0], dtype=np.int64),
        sample_blocks={"oneHot": AB},
    )

    codes, n = pair_codes(batch, Side.SAMPLE, "oneHot")
    assert (codes.tolist(), n) == ([1, 0], 2)
    with pytest.raises(ValueError, match="no block 'tissue'"):
        pair_codes(batch, Side.SAMPLE, "tissue")


def test_joint_codes_number_combinations_row_major_and_drop_pairs_missing_either_category() -> None:
    codes, n = joint_codes(np.array([0, 1, -1, 1]), 2, np.array([2, 0, 1, -1]), 3)

    assert codes.tolist() == [2, 3, -1, -1]
    assert n == 6


@pytest.mark.parametrize(
    ("labels", "response", "expected"),
    [(["a", "b"], [2.0, 6.0], [-2.0, 2.0]), (["a", "a"], [2.0, 6.0], [0.0, 0.0])],
)
def test_additive_effects_are_means_minus_baseline_and_zero_when_unobserved(labels, response, expected) -> None:
    idx = np.array([{"a": 0, "b": 1}[label] for label in labels], dtype=np.int64)
    codes, n = pair_codes(naive_batch(sample_features=AB, sample_pair_idx=idx), Side.SAMPLE)

    np.testing.assert_allclose(additive_effects(codes, n, np.array(response), baseline=4.0), expected)


def test_additive_effects_skip_pairs_without_a_category_and_ignore_the_response_of_unknown_entities() -> None:
    codes = np.array([0, -1, 0, 1, -1])

    result = additive_effects(codes, 3, np.array([1.0, 1000.0, 3.0, 9.0, -1000.0]), baseline=1.0)

    np.testing.assert_allclose(result, [1.0, 8.0, 0.0])


def test_zero_width_codes_yield_empty_effects_and_baseline_predictions() -> None:
    codes = np.full(3, -1)

    assert additive_effects(codes, 0, np.array([1.0, 2.0, 3.0]), baseline=1.5).shape == (0,)
    np.testing.assert_allclose(effects_of(codes, np.empty(0)), [0.0] * 3)


def test_effects_of_selects_each_category_effect_and_nothing_for_no_category() -> None:
    codes = np.array([0, 1, 0, -1])

    np.testing.assert_allclose(effects_of(codes, np.array([-1.0, 2.0])), [-1.0, 2.0, -1.0, 0.0])


def test_effects_of_rejects_codes_beyond_the_effects() -> None:
    with pytest.raises(ValueError, match="must match the number of categories"):
        effects_of(np.array([0, 2]), np.array([1.0, 2.0]))


def test_shrunk_effects_keep_n_over_n_plus_k_of_each_mean_and_ignore_pairs_without_a_category() -> None:
    codes = np.array([0, 0, 1, 1, 2, -1])
    residual = np.array([1.0, 3.0, -2.0, -4.0, 10.0, 99.0])
    # means 2, -3, 10 on 2, 2, 1 pairs; within-category variance (1 + 1 + 1 + 1) / 2 = 2
    sigma2 = 2.0
    tau2 = np.var([2.0, -3.0, 10.0]) - np.mean([sigma2 / 2, sigma2 / 2, sigma2 / 1])

    shrunk = shrunk_effects(codes, 4, residual)

    weight = [n * tau2 / (n * tau2 + sigma2) for n in (2, 2, 1)]
    np.testing.assert_allclose(shrunk, [2.0 * weight[0], -3.0 * weight[1], 10.0 * weight[2], 0.0])


def test_shrunk_effects_keep_noiseless_means_and_leave_an_empty_category_at_zero() -> None:
    with np.errstate(invalid="raise"):
        shrunk = shrunk_effects(np.array([0, 0, 1, 1]), 3, np.array([1.0, 1.0, -1.0, -1.0]))

    np.testing.assert_array_equal(shrunk, [1.0, -1.0, 0.0])


@pytest.mark.parametrize(
    ("codes", "residual"),
    [([0, 0, 1, 1], [1.0, -1.0, 1.0, -1.0]), ([0, 1], [1.0, 5.0])],
    ids=["means-differ-no-more-than-noise", "no-category-with-two-pairs"],
)
def test_shrunk_effects_are_zero_when_the_categories_cannot_be_told_from_noise(codes, residual) -> None:
    shrunk = shrunk_effects(np.array(codes), 2, np.array(residual))

    assert shrunk.tolist() == [0.0, 0.0]
