"""The single boolean SelectionMask and the Fold that holds a train, test and val SelectionMask."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from drevalpy.errors import InvalidInputError
from drevalpy.types import Fold, SelectionMask


def _mask(*rows: list[bool]) -> SelectionMask:
    return SelectionMask(np.array(rows))


class TestConstruction:
    def test_creation_and_coercion(self):
        scope = SelectionMask(mask=np.array([[True, False], [False, True]]))
        assert scope.pairs.shape == (2, 2)
        assert len(scope) == 2
        assert scope.shape == (2, 2)

        coerced = SelectionMask(mask=np.array([[1, 0], [0, 2]]))
        assert coerced.mask.dtype == np.bool_
        assert len(coerced) == 2

    def test_from_pairs(self):
        scope = SelectionMask.from_pairs(np.array([[0, 0], [1, 1]]), shape=(2, 2))
        assert scope.mask.tolist() == [[True, False], [False, True]]

        empty = SelectionMask.from_pairs(np.empty((0, 2), dtype=int), shape=(3, 2))
        assert empty.shape == (3, 2)
        assert len(empty) == 0


class TestImmutability:
    def test_the_mask_is_read_only_and_does_not_alias_a_writable_input(self):
        source = np.ones((2, 2), dtype=bool)
        scope = SelectionMask(source)

        source[0, 0] = False

        assert scope.mask[0, 0]
        with pytest.raises(ValueError, match="read-only"):
            scope.mask[0, 0] = False

    def test_an_already_read_only_mask_is_shared(self):
        scope = SelectionMask(np.ones((2, 2), dtype=bool))

        assert SelectionMask(scope.mask).mask is scope.mask


class TestPairs:
    def test_pairs_match_the_mask_in_row_major_order(self):
        mask = np.array([[True, False, True], [False, True, False]])
        np.testing.assert_array_equal(SelectionMask(mask=mask).pairs, np.argwhere(mask))
        assert SelectionMask(np.ones((2, 2), dtype=bool)).pairs.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]

    def test_shuffled_is_a_reproducible_permutation_of_the_same_pairs(self):
        scope = SelectionMask(np.ones((4, 4), dtype=bool))

        shuffled = scope.shuffled(seed=0)

        assert sorted(map(tuple, shuffled.pairs)) == sorted(map(tuple, scope.pairs))
        assert shuffled.pairs.tolist() != scope.pairs.tolist()
        np.testing.assert_array_equal(scope.shuffled(seed=7).pairs, scope.shuffled(seed=7).pairs)
        np.testing.assert_array_equal(shuffled.mask, scope.mask)


class TestSetOperations:
    def test_or(self):
        assert (_mask([True, False], [False, False]) | _mask([False, True], [False, False])).pairs.tolist() == [
            [0, 0],
            [0, 1],
        ]

    def test_pair_order_seed_is_preserved_or_conflicts(self):
        left = SelectionMask(np.ones((2, 2), dtype=bool)).shuffled(seed=3)

        assert (left | SelectionMask(np.zeros((2, 2), dtype=bool))).pair_seed == 3
        with pytest.raises(ValueError, match="conflicting pair-order seeds"):
            left | SelectionMask(np.ones((2, 2), dtype=bool)).shuffled(seed=4)

    def test_set_operations_reject_mismatched_shapes(self):
        with pytest.raises(ValueError, match="Cannot combine mask shapes"):
            SelectionMask(np.ones((2, 2), dtype=bool)) | SelectionMask(np.ones((3, 2), dtype=bool))


class TestValueSemantics:
    def test_equality_ignores_the_pair_order(self):
        mask = np.array([[True, False], [False, True]])
        ones, zeros = np.ones((2, 2), dtype=bool), np.zeros((2, 2), dtype=bool)

        assert SelectionMask(mask) == SelectionMask(mask.copy())
        assert SelectionMask(ones) != SelectionMask(zeros)
        assert SelectionMask(ones) == SelectionMask(ones).shuffled(seed=3)
        assert SelectionMask(ones) != "not a mask"


def _pairs_mask(shape: tuple[int, int], *positions: tuple[int, int]) -> SelectionMask:
    m = np.zeros(shape, dtype=bool)
    for r, c in positions:
        m[r, c] = True
    return SelectionMask(m)


def _empty(shape: tuple[int, int]) -> SelectionMask:
    return SelectionMask(np.zeros(shape, dtype=bool))


def _seeds(fold: Fold) -> list:
    return [fold.train.pair_seed, fold.test.pair_seed, fold.val.pair_seed]


class TestFold:
    def test_save_load_roundtrip(self, tmp_path):
        shape = (6, 3)
        fold = Fold(
            train=_pairs_mask(shape, (0, 0), (1, 1), (2, 2)),
            test=_pairs_mask(shape, (3, 0), (4, 1)),
            val=_pairs_mask(shape, (5, 2)),
            split_mode="LSO",
            fold_index=2,
            n_splits=3,
            validation_ratio=0.1,
            random_state=7,
            measure="AUC",
            quality={"min_r2": 0.5},
            test_study="StudyA",
            robustness_repeat=1,
            labels={"pool_fraction": 0.5, "tissue": "lung", "iteration": 2, "is_full_pool": False},
        )
        fold.save(tmp_path / "fold.npz")

        loaded = Fold.load(tmp_path / "fold.npz")

        for name in ("train", "test", "val"):
            np.testing.assert_array_equal(getattr(loaded, name).mask, getattr(fold, name).mask)
        assert loaded == fold

    @pytest.mark.parametrize("labels", [{1: "x"}, {"pool": [1, 2]}, {"pool": None}, {"pool": np.int64(3)}])
    def test_a_label_that_save_cannot_write_raises(self, labels):
        with pytest.raises(InvalidInputError, match="a label maps a string name to a string, integer, float"):
            Fold(train=_empty((2, 2)), test=_empty((2, 2)), val=_empty((2, 2)), labels=labels)

    def test_save_creates_the_parent_directory_and_load_releases_the_file(self, tmp_path):
        fold = Fold(train=_pairs_mask((2, 2), (0, 0)), test=_pairs_mask((2, 2), (1, 0)), val=_empty((2, 2)))
        path = tmp_path / "folds" / "fold_0" / "fold.npz"
        fold.save(path)

        Fold.load(path)
        path.unlink()

        assert not path.exists()

    def test_save_load_empty_val_and_unset_record(self, tmp_path):
        fold = Fold(train=_pairs_mask((2, 2), (0, 0)), test=_pairs_mask((2, 2), (1, 0)), val=_empty((2, 2)))
        fold.save(tmp_path / "fold.npz")

        loaded = Fold.load(tmp_path / "fold.npz")

        assert len(loaded.val) == 0
        assert loaded.val.shape == (2, 2)
        assert loaded.split_mode == ""

    def test_pair_order_seeds_round_trip(self, tmp_path):
        shape = (3, 2)
        fold = Fold(
            train=_pairs_mask(shape, (0, 0)).shuffled(1),
            test=_pairs_mask(shape, (1, 0)).shuffled(2),
            val=_pairs_mask(shape, (2, 0)).shuffled(3),
        )
        fold.save(tmp_path / "fold.npz")
        assert _seeds(Fold.load(tmp_path / "fold.npz")) == [1, 2, 3]

    def test_filename_names_the_fold_and_its_robustness_repeat(self):
        fold = Fold(train=_empty((2, 2)), test=_empty((2, 2)), val=_empty((2, 2)), fold_index=3)

        assert fold.filename == "fold_3.npz"
        assert replace(fold, robustness_repeat=1).filename == "fold_3_repeat_1.npz"

    def test_digest_is_deterministic_and_sensitive_to_masks(self):
        shape = (3, 2)
        a = Fold(train=_pairs_mask(shape, (0, 0)), test=_pairs_mask(shape, (1, 0)), val=_pairs_mask(shape, (2, 0)))
        b = Fold(
            train=_pairs_mask(shape, (0, 0)),
            test=_pairs_mask(shape, (1, 0)),
            val=_pairs_mask(shape, (2, 0)),
            split_mode="LSO",
        )
        c = Fold(train=_pairs_mask(shape, (0, 1)), test=_pairs_mask(shape, (1, 0)), val=_pairs_mask(shape, (2, 0)))

        assert len(a.digest) == 12
        assert a.digest == b.digest
        assert a.digest != c.digest

    def test_stopping_round_trips_and_preserves_the_digest(self, tmp_path):
        shape = (3, 2)
        train = _pairs_mask(shape, (0, 0))
        test = _pairs_mask(shape, (1, 0))
        val_full = _pairs_mask(shape, (2, 0), (2, 1))
        val_rem = _pairs_mask(shape, (2, 0))
        stopping = _pairs_mask(shape, (2, 1)).shuffled(7)

        original = Fold(train=train, test=test, val=val_full)
        with_stopping = Fold(train=train, test=test, val=val_rem, stopping=stopping)

        assert with_stopping.digest == original.digest
        assert with_stopping.train_val == (train | val_rem)
        assert "Stopping: 1 pairs" in repr(with_stopping)

        with_stopping.save(tmp_path / "fold.npz")
        loaded = Fold.load(tmp_path / "fold.npz")
        assert loaded.stopping == stopping
        assert loaded.stopping.pair_seed == 7
