"""Cross-study evaluation restricted to source samples and drugs observed in training."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import drevalpy
from drevalpy._final_model import _holdout_fold
from drevalpy.data import CurveQuality, concat
from drevalpy.data.splitters._folds import early_stopping_split
from drevalpy.errors import InvalidInputError
from drevalpy.execution._execution import prepare_fold
from drevalpy.models import ModelSpec
from drevalpy.registry.splitter import SplitValidationError, register, splitter_registry
from drevalpy.types import Fold, SelectionMask
from tests._fake_dataset import FakeResponseDataset

COLUMNS = {"study": ["A", "A", "B", "B"], "source_sample_id": ["x", "y", "x", "y"]}
OFF = CurveQuality.off()


def _split(data, ratio=0, quality=OFF, seed=42):
    return splitter_registry.get("LStOSeen")(data, validation_ratio=ratio, quality=quality, random_state=seed)


def _prepare(data, fold):
    return prepare_fold(ModelSpec.from_name("NaivePredictor"), data, fold)


def test_support_can_come_from_different_studies_and_includes_repeated_pairs():
    missing = np.nan
    data = FakeResponseDataset(
        np.array(
            [[1, missing, missing], [missing, 1, missing], [1, 1, 1], [missing, 1, missing], [1, missing, missing]]
        ),
        columns={"study": ["A", "B", "C", "C", "C"], "source_sample_id": ["x", "y", "x", "y", "z"]},
    )
    with pytest.warns(UserWarning, match="keeps 3 of 5 usable test pairs in study 'C'"):
        folds = _split(data)
    assert [fold.test_study for fold in folds] == ["A", "B", "C"]
    target = folds[2]
    assert target.target_pairs == 5
    assert set(zip(*np.where(target.test.mask), strict=True)) == {(2, 0), (2, 1), (3, 1)}
    assert len(target.train) == 2 and not len(target.val)
    assert _prepare(data, target) == target


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_validation_alone_cannot_support_a_sample_or_drug(seed):
    data = FakeResponseDataset(np.array([[1, np.nan], [np.nan, 1]] * 2), columns=COLUMNS)
    ordinary = splitter_registry.get("LStO")(data, validation_ratio=0.5, random_state=seed, quality=OFF)
    with pytest.warns(UserWarning, match="keeps 1 of 2"):
        seen = _split(data, ratio=0.5, seed=seed)
    for old, new in zip(ordinary, seen, strict=True):
        assert old.train == new.train and old.val == new.val
        assert np.array_equal(new.test.mask, np.roll(new.train.mask, 2, axis=0))
        assert len(old.test) == 2


def test_repeated_validation_pair_qualifies_when_both_endpoints_have_other_training_pairs():
    data = FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS)
    for fold in _split(data, ratio=0.25):
        assert len(fold.val) == 1
        assert len(fold.test) == fold.target_pairs == 4


def test_quality_filter_applies_to_both_source_and_target_before_support():
    data = FakeResponseDataset(
        np.array([[1, 1], [1, 1], [1, np.nan], [np.inf, 1]]), columns=COLUMNS, failing_pairs=[(3, 1)]
    )
    with pytest.warns(UserWarning, match="keeps 1 of 4"):
        a, b = _split(data, quality=CurveQuality())
    assert len(a.test) == len(b.test) == 1
    assert a.test.mask[0, 0] and b.test.mask[2, 0]
    assert [len(f.test) for f in _split(data)] == [4, 2]
    assert _prepare(data, a) == a


@pytest.mark.parametrize("ratio", [-0.1, 1, np.nan])
def test_invalid_validation_ratio(ratio):
    with pytest.raises(InvalidInputError, match="validation_ratio"):
        _split(FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS), ratio=ratio)


@pytest.mark.parametrize("column", ["source_sample_id", "study"])
@pytest.mark.parametrize("value", ["  ", None, np.nan])
def test_invalid_identifiers(column, value):
    values = np.array([*COLUMNS[column][:3], value], dtype=object)
    data = FakeResponseDataset(np.ones((4, 2)), columns={**COLUMNS, column: values})
    with pytest.raises(InvalidInputError, match=column):
        _split(data)


@pytest.mark.parametrize("drug_id", ["", "D_1"])
def test_ambiguous_drug_ids_cannot_establish_support(drug_id):
    data = FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS)
    data.drug_ids[0] = drug_id
    with pytest.raises(InvalidInputError, match="drug ID"):
        _split(data)


def test_duplicate_study_specific_sample_ids_are_ambiguous():
    data = FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS)
    data.sample_ids[0] = data.sample_ids[1]
    with pytest.raises(InvalidInputError, match="unique study-specific sample IDs"):
        _split(data)


def test_ordinary_study_split_still_works_without_source_ids(tmp_path):
    data = FakeResponseDataset(np.ones((4, 2)), columns={"study": COLUMNS["study"]})
    a, _ = splitter_registry.get("LStO")(data, quality=OFF)
    ordinary = replace(a, split_mode="LStO")
    assert _prepare(data, ordinary) == ordinary
    path = tmp_path / "ordinary.npz"
    ordinary.save(path)
    with np.load(path) as saved:
        assert "study_digest" not in str(saved["_metadata"])
        assert "target_pairs" not in str(saved["_metadata"])
    assert Fold.load(path) == ordinary
    with pytest.raises(InvalidInputError, match="source_sample_id"):
        _split(data)


def test_one_unscorable_study_stops_the_whole_split():
    data = FakeResponseDataset(np.ones((3, 1)), columns={"study": ["A", "B", "C"], "source_sample_id": ["x", "x", "y"]})
    with pytest.raises(InvalidInputError, match="no eligible test pairs.*study 'C'"):
        _split(data)


def test_saved_fold_checks_ids_usable_pairs_and_masks_before_fitting(tmp_path):
    data = FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS)
    fold = _split(data, quality=CurveQuality())[0]
    path = tmp_path / "study.npz"
    fold.save(path)
    loaded = Fold.load(path)
    assert _prepare(data, loaded) == fold
    changed = FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS, failing_pairs=[(3, 1)])
    with pytest.raises(SplitValidationError, match="usable pairs"):
        _prepare(changed, loaded)
    for column in ("source_sample_id", "study"):
        changed_columns = {**COLUMNS, column: COLUMNS[column][::-1]}
        with pytest.raises(SplitValidationError, match="IDs"):
            _prepare(FakeResponseDataset(np.ones((4, 2)), columns=changed_columns), loaded)
    for altered in (
        replace(loaded, test_study="B"),
        replace(loaded, quality={}),
        replace(loaded, test=SelectionMask(np.zeros(fold.shape, dtype=bool))),
        replace(loaded, train=fold.val, val=fold.train),
        replace(loaded, quality=None),
        replace(loaded, study_digest=None),
        replace(loaded, target_pairs=None),
        replace(loaded, target_pairs=1),
        replace(loaded, split_mode="LStO"),
    ):
        with pytest.raises(SplitValidationError, match="Split again"):
            _prepare(data, altered)
    with pytest.raises(SplitValidationError, match="Cannot check"):
        _prepare(FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS, layers={}), loaded)
    other_measure = FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS)
    other_measure.measure = "AUC"
    with pytest.raises(SplitValidationError, match="measure"):
        _prepare(other_measure, _split(data)[0])
    data.drug_ids[:] = data.drug_ids[::-1]
    with pytest.raises(SplitValidationError, match="IDs"):
        _prepare(data, loaded)


def test_replacing_the_registered_splitter_invalidates_saved_folds_only():
    data = FakeResponseDataset(np.ones((4, 2)), columns=COLUMNS)
    fold = _split(data)[0]
    register("LStOSeen", description="Plugin", validation="LStO", replace=True)(splitter_registry.get("LStO"))
    with pytest.raises(SplitValidationError, match="splitter has changed"):
        _prepare(data, fold)
    new = replace(_split(data)[0], split_mode="LStOSeen")
    assert _prepare(data, new) == new


def test_prepared_fold_restores_validation_and_allows_pair_shuffling():
    data = FakeResponseDataset(np.ones((4, 4)), columns=COLUMNS)
    fold = _split(data, ratio=0.25)[0]
    stopping, rest = early_stopping_split(data, fold, "LStO")
    prepared = replace(fold, val=rest, stopping=stopping, train=fold.train.shuffled(1))
    restored = _prepare(data, prepared)
    assert restored.val == fold.val and restored.stopping is None
    assert restored.train.pair_seed == 1


@pytest.mark.slow
def test_concatenated_studies_keep_their_source_ids_and_final_training_has_no_test():
    data = concat([drevalpy.synthetic(name=name, missing_fraction=0) for name in ("A", "B")])
    a, b = drevalpy.split(data, "LStOSeen", n_splits=7, quality=OFF, validation_ratio=0)
    assert a.n_splits == b.n_splits == 2
    assert a.test == b.train and b.test == a.train
    assert _prepare(data, a) == a
    final = _holdout_fold(data, OFF, 42, "LStOSeen")
    assert _prepare(data, final) == final and not len(final.test)
