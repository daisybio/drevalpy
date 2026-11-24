"""Run identity: the fold key and checkpoint key of a run, and how stress tests tell runs of one fold apart."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from drevalpy import synthetic
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.results._identity import RunIdentity
from tests.synthetic import make_randomization, make_run_result


def test_stress_tests_have_distinct_checkpoint_keys_and_one_fold_key():
    ordinary = RunIdentity("model", "data", "LPO", 2, "fold")
    variants = [
        ordinary,
        RunIdentity("model", "data", "LPO", 2, "fold", robustness_repeat=0),
        RunIdentity("model", "data", "LPO", 2, "fold", make_randomization("SVRC", "expression")),
        RunIdentity("model", "data", "LPO", 2, "fold", make_randomization("SVCC", "expression")),
    ]
    assert len({v.checkpoint_key for v in variants}) == len(variants)
    assert {v.fold_key for v in variants} == {ordinary.fold_key}


def test_the_checkpoint_key_holds_the_mode_and_view_of_the_randomization_and_not_its_seeds():
    first = RunIdentity("model", "data", "LPO", 2, randomization=make_randomization())
    other_seeds = RunIdentity("model", "data", "LPO", 2, randomization=replace(make_randomization(), effective_seed=8))

    assert first.randomization_key == ("SVRC", "gene_expression")
    assert first.checkpoint_key == other_seeds.checkpoint_key
    assert first.randomization != other_seeds.randomization


def test_an_index_cannot_collide_with_a_string_fold_id():
    old = RunIdentity("m", "d", "LPO", 2)
    new = RunIdentity("m", "d", "LPO", 2, "2")
    assert old.fold_key != new.fold_key


def test_the_fold_key_prefers_the_stable_fold_id_else_the_index() -> None:
    assert make_run_result(fold_index=7, fold_id="stable").identity.fold_key == (
        "SyntheticDataset",
        "LN_IC50",
        "LPO",
        "id",
        "stable",
    )
    assert make_run_result(fold_index=7, fold_id="").identity.fold_key == (
        "SyntheticDataset",
        "LN_IC50",
        "LPO",
        "index",
        7,
    )


def test_a_dict_round_trip_keeps_every_field():
    identity = RunIdentity("model", "data", "LStO", 1, "fold", make_randomization(), 3, "AUC", "StudyA")

    assert RunIdentity.from_dict(json.loads(json.dumps(identity.to_dict()))) == identity


def _fold(**record) -> Fold:
    mask = SelectionMask(np.zeros((2, 2), dtype=bool))
    return Fold(mask, mask, mask, **record)


def test_from_fold_reads_the_dataset_and_the_fold_with_defaults():
    dataset = synthetic(name="data", n_samples=4, n_drugs=3).with_measure("pEC50")
    named = RunIdentity.from_fold("model", dataset, _fold(split_mode="LPO", fold_index=2, fold_id="fold"))
    randomized = dataset.with_randomization(make_randomization())
    bare = RunIdentity.from_fold("model", randomized, _fold(robustness_repeat=1, test_study="StudyA"))

    assert (named.dataset_name, named.measure, named.split_mode, named.fold_index, named.fold_id) == (
        "data",
        "pEC50",
        "LPO",
        2,
        "fold",
    )
    assert named.randomization is None
    assert (bare.split_mode, bare.fold_index, bare.fold_id) == ("", 0, "")
    assert (bare.randomization, bare.robustness_repeat, bare.test_study) == (make_randomization(), 1, "StudyA")
