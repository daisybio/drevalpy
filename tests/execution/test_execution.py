"""Fold preparation and the execution record."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from drevalpy.data import CurveQuality, split
from drevalpy.data.splitters._folds import early_stopping_split
from drevalpy.errors import InvalidInputError
from drevalpy.execution._execution import check_mode_supported, prepare_fold
from drevalpy.execution._fit import fit
from drevalpy.models import ModelSpec
from drevalpy.registry.splitter import SplitValidationError, Validation, register, splitter_registry
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.enums import EarlyStopping
from tests._fake_dataset import FakeResponseDataset
from tests.models.synthetic_fixtures import synthetic_model_dataset


def _fit(spec, dataset, fold, **overrides):
    settings = {
        "tuning": None,
        "seed": 5,
    }
    _, result = fit(
        spec,
        dataset,
        fold,
        **{**settings, **overrides},
    )
    return result


def _inputs(monkeypatch, *, stopping=True, seed=17, split_mode="LPO"):
    dataset = synthetic_model_dataset()
    fold = Fold(
        SelectionMask(np.array([[True, False], [False, False]]), seed),
        SelectionMask(np.array([[False, False], [False, True]]), seed),
        SelectionMask(np.array([[False, True], [True, False]]), seed),
        split_mode=split_mode,
        fold_index=1,
    )
    spec = ModelSpec.from_name("NaivePredictor")
    level = EarlyStopping.OPTIONAL if stopping else EarlyStopping.NONE
    monkeypatch.setattr(ModelSpec, "early_stopping", property(lambda self: level))
    return spec, dataset, fold


def test_stopping_partition_is_reused_for_final_fit(monkeypatch):
    spec, dataset, original = _inputs(monkeypatch)
    fold = prepare_fold(spec, dataset, original)
    assert len(fold.stopping) == 1
    assert len(fold.val) == 1
    assert not (fold.train_val.mask & fold.stopping.mask).any()
    assert fold.train_val == original.train | fold.val
    assert fold.digest == original.digest
    assert fold.train.pair_seed == fold.train_val.pair_seed == 17


def test_non_stopping_model_uses_all_validation_in_final_fit(monkeypatch):
    spec, dataset, original = _inputs(monkeypatch, stopping=False)
    fold = prepare_fold(spec, dataset, original)
    assert fold.stopping is None
    assert fold.train_val == original.train | original.val


def test_provenance_records_order_as_well_as_mask_membership(monkeypatch):
    first = _fit(*_inputs(monkeypatch, seed=17))
    second = _fit(*_inputs(monkeypatch, seed=18))
    a = first.execution["scopes"]["training"]
    b = second.execution["scopes"]["training"]
    assert a["sha256"] == b["sha256"]
    assert a["pair_seed"] != b["pair_seed"]
    assert first.identity.fold_key == second.identity.fold_key


def test_original_overlap_is_rejected_before_execution(monkeypatch):
    spec, dataset, original = _inputs(monkeypatch)
    with pytest.raises(ValueError):
        _fit(spec, dataset, replace(original, test=original.train))


def test_an_lpo_fold_with_an_unseen_drug_cannot_be_relabelled_as_lpo_seen(monkeypatch):
    spec, dataset, original = _inputs(monkeypatch, stopping=False)
    prepare_fold(spec, dataset, original)
    with pytest.raises(SplitValidationError, match="LPOSeen"):
        prepare_fold(spec, dataset, replace(original, split_mode="LPOSeen"))


def _saved_lpo_seen(tmp_path, dataset, **kwargs):
    fold = split(dataset, "LPOSeen", n_splits=3, seed=1, **kwargs)[0]
    path = tmp_path / fold.filename
    fold.save(path)
    return Fold.load(path)


@pytest.mark.parametrize("part", ["train", "val", "test"])
def test_saved_lpo_seen_requires_each_assigned_response_to_still_be_observed(tmp_path, part):
    dataset = FakeResponseDataset(response=np.ones((6, 6)))
    fold = _saved_lpo_seen(tmp_path, dataset)
    spec = ModelSpec.from_name("NaivePredictor")
    assert fold.support_digest is not None
    assert prepare_fold(spec, dataset, fold) == fold

    row, col = getattr(fold, part).pairs[0]
    dataset.response_matrix[row, col] = np.nan
    with pytest.raises(SplitValidationError, match="LPOSeen"):
        prepare_fold(spec, dataset, fold)


def test_a_saved_stopping_slice_is_part_of_the_original_lpo_seen_validation_set(tmp_path):
    dataset = FakeResponseDataset(response=np.ones((10, 10)))
    fold = _saved_lpo_seen(tmp_path, dataset)
    stopping, rest = early_stopping_split(dataset, fold, Validation.LPO)
    path = tmp_path / fold.filename
    replace(fold, stopping=stopping, val=rest).save(path)
    spec = ModelSpec.from_name("NaivePredictor")
    assert prepare_fold(spec, dataset, Fold.load(path)) == fold


def test_saved_lpo_seen_rechecks_the_recorded_quality_rule(tmp_path):
    scores = np.full((6, 6), 9.0)
    dataset = FakeResponseDataset(response=np.ones(scores.shape), layers={"relevance_score": scores})
    quality = replace(CurveQuality.off(), min_relevance_score=8.0)
    fold = _saved_lpo_seen(tmp_path, dataset, quality=quality)
    spec = ModelSpec.from_name("NaivePredictor")
    assert prepare_fold(spec, dataset, fold) == fold

    row, col = fold.train.pairs[0]
    scores[row, col] = 7.0  # Passes the default threshold but fails the recorded one.
    with pytest.raises(SplitValidationError, match="LPOSeen"):
        prepare_fold(spec, dataset, fold)


def test_saved_lpo_seen_needs_quality_layers_only_when_the_filter_is_on(tmp_path):
    dataset = FakeResponseDataset(response=np.ones((6, 6)))
    fold = _saved_lpo_seen(tmp_path, dataset)
    spec = ModelSpec.from_name("NaivePredictor")
    no_layers = FakeResponseDataset(response=dataset.response_matrix, layers={})
    with pytest.raises(SplitValidationError, match="LPOSeen"):
        prepare_fold(spec, no_layers, fold)

    no_layers.response_matrix[0, 0] = np.nan
    unfiltered = _saved_lpo_seen(tmp_path, no_layers, quality=CurveQuality.off())
    assert prepare_fold(spec, no_layers, unfiltered) == unfiltered
    no_layers.response_matrix[0, 0] = 1.0
    with pytest.raises(SplitValidationError, match="LPOSeen"):
        prepare_fold(spec, no_layers, unfiltered)


@pytest.mark.parametrize("changed", ["sample_ids", "source_sample_id", "drug_ids"])
def test_saved_lpo_seen_rejects_reordered_ids_even_with_a_full_matrix(tmp_path, changed):
    sources = list("ABCDEF")
    dataset = FakeResponseDataset(response=np.ones((6, 6)), columns={"source_sample_id": sources})
    fold = _saved_lpo_seen(tmp_path, dataset)
    if changed == "source_sample_id":
        dataset = FakeResponseDataset(response=dataset.response_matrix, columns={"source_sample_id": sources[::-1]})
    else:
        ids = getattr(dataset, changed)
        ids[:] = ids[::-1]
    with pytest.raises(SplitValidationError, match="LPOSeen"):
        prepare_fold(ModelSpec.from_name("NaivePredictor"), dataset, fold)


def test_replacing_lpo_seen_with_lso_accepts_only_the_new_folds(tmp_path):
    dataset = FakeResponseDataset(response=np.ones((6, 6)))
    original = _saved_lpo_seen(tmp_path, dataset)
    register("LPOSeen", description="Hold out samples", validation="LSO", replace=True)(splitter_registry.get("LSO"))
    replacement = split(dataset, "LPOSeen", n_splits=3)[0]
    spec = ModelSpec.from_name("NaivePredictor")
    assert prepare_fold(spec, dataset, replacement) == replacement
    with pytest.raises(SplitValidationError, match="LPOSeen"):
        prepare_fold(spec, dataset, original)


def test_lsto_folds_are_validated_as_lsto_not_as_lpo(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "drevalpy.execution._execution.validate_folds",
        lambda folds, validation, dataset: seen.append(validation),
    )
    _fit(*_inputs(monkeypatch, stopping=False, split_mode="LStO"))
    assert seen == ["LStO"]


@pytest.mark.parametrize("mode", ["LDO", "LPO"])
def test_single_drug_models_are_rejected_only_where_drugs_are_held_out(mode):
    spec = ModelSpec.from_name("SingleDrugElasticNet")

    if mode == "LDO":
        with pytest.raises(InvalidInputError, match="SingleDrugElasticNet is a single-drug model.*LDO"):
            check_mode_supported(spec, mode)
    else:
        check_mode_supported(spec, mode)
    check_mode_supported(ModelSpec.from_name("ElasticNet"), "LDO")


def _one_drug_per_part_fold() -> Fold:
    """An LDO fold of the 2x2 dataset: drug 0 trains, drug 1 validates, nothing is tested."""
    return Fold(
        SelectionMask(np.array([[True, False], [True, False]])),
        SelectionMask(np.zeros((2, 2), dtype=bool)),
        SelectionMask(np.array([[False, True], [False, True]])),
        split_mode="LDO",
    )


def test_an_early_stopping_model_needs_two_validation_groups(monkeypatch):
    monkeypatch.setattr(ModelSpec, "early_stopping", property(lambda self: EarlyStopping.OPTIONAL))

    with pytest.raises(InvalidInputError, match="at least two drugs"):
        _fit(ModelSpec.from_name("NaivePredictor"), synthetic_model_dataset(), _one_drug_per_part_fold())


def _without_smiles(dataset, drug_ids):
    """Blank the SMILES of *drug_ids*, as curated datasets do for a drug without a public structure."""
    var = dataset.response.var
    var.loc[list(drug_ids), "canonical_smiles"] = ""


def test_the_stopping_set_is_drawn_among_the_drugs_every_featurizer_can_use():
    import drevalpy
    from drevalpy.data.splitters._folds import early_stopping_split
    from drevalpy.models.drp_model import usable_pair_mask
    from drevalpy.registry.splitter._groups import pair_groups

    dataset = drevalpy.synthetic()
    fold = drevalpy.split(dataset, "LDO", n_splits=3, validation_ratio=0.5)[0]
    spec = ModelSpec.from_name("PaccMann")
    assert spec.early_stopping is not EarlyStopping.NONE
    groups = pair_groups(dataset, "LDO")
    plain = early_stopping_split(dataset, fold, "LDO")[0]
    drawn = set(np.unique(groups[plain.mask]).tolist())
    _without_smiles(dataset, dataset.drug_ids[sorted(drawn)])

    usable = usable_pair_mask(spec, dataset)
    assert not usable[:, sorted(drawn)].any()
    assert usable[:, [d for d in range(len(dataset.drug_ids)) if d not in drawn]].any()

    prepared = prepare_fold(spec, dataset, fold)

    assert prepared.stopping is not None
    assert drawn.isdisjoint(np.unique(groups[prepared.stopping.mask]).tolist())
    assert (prepared.stopping | prepared.val) == fold.val
