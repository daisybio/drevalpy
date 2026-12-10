"""Fold preparation and the execution record."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from drevalpy.errors import InvalidInputError
from drevalpy.execution._execution import check_mode_supported, prepare_fold
from drevalpy.execution._fit import fit
from drevalpy.models import ModelSpec
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.enums import EarlyStopping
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
