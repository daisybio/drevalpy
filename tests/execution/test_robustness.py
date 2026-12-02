"""Robustness variants of a fold: the same pairs in another order."""

from __future__ import annotations

import numpy as np
import pytest

from drevalpy.execution import robustness
from drevalpy.types import Fold, SelectionMask


@pytest.fixture
def fold() -> Fold:
    rng = np.random.default_rng(0)
    train = rng.random((6, 5)) < 0.6
    test = (~train) & (rng.random((6, 5)) < 0.5)
    return Fold(
        train=SelectionMask(train),
        test=SelectionMask(test),
        val=SelectionMask(~train & ~test),
        fold_index=3,
        split_mode="LPO",
    )


def test_variant_count_and_metadata(fold: Fold) -> None:
    assert robustness(fold, 0) == []
    variants = robustness(fold, 3)
    assert [v.robustness_repeat for v in variants] == [0, 1, 2]
    assert variants[0].fold_index == 3
    assert variants[0].split_mode == "LPO"
    assert fold.robustness_repeat is None


def test_only_pair_order_changes_and_trial_index_seeds_the_shuffle(fold: Fold) -> None:
    first, _, third = robustness(fold, 3)
    for name in ("train", "test", "val"):
        np.testing.assert_array_equal(getattr(third, name).mask, getattr(fold, name).mask)
        np.testing.assert_array_equal(getattr(third, name).pairs, getattr(fold, name).shuffled(seed=2).pairs)
    assert not np.array_equal(third.train.pairs, fold.train.pairs)
    assert not np.array_equal(first.train.pairs, third.train.pairs)
