"""Training support, fold sizes and infeasibility under LPOSeen."""

from __future__ import annotations

import numpy as np
import pytest

import drevalpy
from drevalpy.data import CurveQuality
from drevalpy.data.splitters._folds import early_stopping_split
from drevalpy.errors import InvalidInputError
from drevalpy.registry.splitter import Validation
from tests._fake_dataset import FakeResponseDataset


@pytest.mark.parametrize(
    ("shape", "k", "ratio", "seed"),
    [
        ((2, 2), 3, 0, 0),
        ((4, 2), 3, 0.1, 12),
        ((3, 3), 3, 0, 1),
        ((3, 3), 3, 0.1, 1),
        ((3, 4), 2, 0.1, 14),  # Repair needs more groups than the initial pool.
    ],
)
def test_coverage_includes_validation_and_preserves_every_test_slot(shape, k, ratio, seed):
    data = FakeResponseDataset(response=np.ones(shape))
    folds = drevalpy.split(data, "LPOSeen", n_splits=k, validation_ratio=ratio, seed=seed)

    assert [len(f.test) for f in folds] == [len(part) for part in np.array_split(np.arange(np.prod(shape)), k)]
    np.testing.assert_array_equal(sum(f.test.mask for f in folds), np.ones(shape))
    for fold in folds:
        assert len(fold.val) == int(ratio > 0)
        assert fold.train.mask.any(axis=0).all() and fold.train.mask.any(axis=1).all()
        assert len(fold.train) + len(fold.val) + len(fold.test) == np.prod(shape)
    assert folds == drevalpy.split(data, "LPOSeen", n_splits=k, validation_ratio=ratio, seed=seed)


def test_a_safe_lpo_draw_is_kept_and_early_stopping_leaves_training_intact():
    data = FakeResponseDataset(response=np.ones((10, 10)))
    folds = drevalpy.split(data, "LPOSeen", seed=1)
    original = drevalpy.split(data, "LPO", seed=1)

    assert [f.digest for f in folds] == [f.digest for f in original]
    for fold in folds:
        stop, rest = early_stopping_split(data, fold, Validation.LPO)
        assert len(stop) == 2 and len(rest) == 6
        assert stop | rest == fold.val
        assert fold.train.mask.any(axis=0).all() and fold.train.mask.any(axis=1).all()


def test_training_only_groups_are_counted_once_after_filtering_and_still_provide_support():
    # A has one usable drug measured twice. Drug 2 has one usable source. Their
    # training groups allow B-0 and C-1 to be evaluated, even on this path.
    data = FakeResponseDataset(
        response=np.array([[1, np.nan, 2], [3, np.nan, np.inf], [4, 5, np.nan], [np.nan, 6, 7]]),
        columns={"source_sample_id": ["A", "A", "B", "C"]},
        failing_pairs=[(0, 2)],
    )
    with pytest.warns(UserWarning, match=r"2 of 5 pair groups \(3 of 6 measurements\)"):
        folds = drevalpy.split(data, "LPOSeen", n_splits=3, validation_ratio=0)
    for fold in folds:
        assert fold.train.mask[[0, 1, 3], [0, 0, 2]].all()
        assert len(fold.train) == 5 and not len(fold.val) and len(fold.test) == 1
        assert not (fold.train | fold.test).mask[:2, 2].any()
    assert sorted(f.test.pairs[0].tolist() for f in folds) == [[2, 0], [2, 1], [3, 1]]

    unfiltered = drevalpy.split(data, "LPOSeen", n_splits=3, validation_ratio=0, quality=CurveQuality.off())
    np.testing.assert_array_equal(sum(f.test.mask for f in unfiltered), np.isfinite(data.response_matrix))
    assert all(f.test.mask[0, 0] == f.test.mask[1, 0] for f in unfiltered)


def test_training_only_groups_do_not_inflate_the_validation_size():
    response = np.vstack((np.ones((3, 3)), [[1, np.nan, np.nan], [np.nan, 1, np.nan]]))
    with pytest.warns(UserWarning, match="2 of 11 pair groups"):
        folds = drevalpy.split(FakeResponseDataset(response=response), "LPOSeen", n_splits=3, validation_ratio=0.25)

    for fold in folds:
        # Six eligible non-test groups give one validation group. Counting the two pinned groups would give two.
        assert (len(fold.train), len(fold.val), len(fold.test)) == (7, 1, 3)
        assert fold.train.mask[3, 0] and fold.train.mask[4, 1]


def test_a_sample_with_two_pairs_can_be_tested_but_never_validated_in_two_folds():
    response = np.ones((5, 4))
    response[0, 2:] = np.nan
    folds = drevalpy.split(FakeResponseDataset(response=response), "LPOSeen", n_splits=2, validation_ratio=0.1)
    for fold in folds:
        assert len(fold.val) == 1
        assert fold.test.mask[0].sum() == fold.train.mask[0].sum() == 1
        assert not fold.val.mask[0].any()


@pytest.mark.parametrize("shape", [(500, 2), (2, 500)])
def test_too_few_training_groups_are_rejected_before_solving(monkeypatch, shape):
    monkeypatch.setattr("scipy.optimize.milp", lambda **kwargs: pytest.fail("The fold sizes rule out coverage."))
    with pytest.raises(InvalidInputError, match="No LPOSeen split.*450.*500"):
        drevalpy.split(FakeResponseDataset(response=np.ones(shape)), "LPOSeen", n_splits=2, validation_ratio=0.1)


@pytest.mark.parametrize("response", [np.ones((2, 2)), np.where(np.eye(3), np.nan, 1.0)])
def test_a_validation_slot_can_make_an_otherwise_feasible_split_impossible(response):
    data = FakeResponseDataset(response=response)
    assert len(drevalpy.split(data, "LPOSeen", n_splits=3, validation_ratio=0)) == 3
    with pytest.raises(InvalidInputError, match="No LPOSeen split.*Reduce validation_ratio"):
        drevalpy.split(data, "LPOSeen", n_splits=3, validation_ratio=0.1)


@pytest.mark.parametrize(
    ("response", "k", "ratio", "message"),
    [
        (np.full((2, 2), np.nan), 2, 0, "no usable pairs"),
        (np.array([[1, 2]]), 2, 0, "no eligible pair"),
        (np.ones((2, 2)), 5, 0, "5 eligible pair groups"),
        (np.ones((2, 2)), 1, 0, "at least two folds"),
        (np.ones((2, 2)), None, 0, "at least two folds"),
        (np.ones((2, 2)), 2.5, 0, "at least two folds"),
        (np.ones((2, 2)), 2, 1, "validation_ratio"),
    ],
)
def test_invalid_requests_are_rejected(response, k, ratio, message):
    with pytest.raises(InvalidInputError, match=message):
        drevalpy.split(FakeResponseDataset(response=response), "LPOSeen", n_splits=k, validation_ratio=ratio)


def test_solver_failure_does_not_claim_the_problem_is_infeasible(monkeypatch):
    from scipy.optimize import OptimizeResult

    monkeypatch.setattr(
        "scipy.optimize.milp", lambda **kwargs: OptimizeResult(status=1, success=False, message="limit")
    )
    with pytest.raises(InvalidInputError, match="could not determine feasibility: limit"):
        drevalpy.split(FakeResponseDataset(response=np.ones((2, 2))), "LPOSeen", n_splits=3, validation_ratio=0, seed=0)
