"""Run identity: the fold key and checkpoint key of a run, and how stress tests tell runs of one fold apart."""

from __future__ import annotations

import json

import numpy as np

from drevalpy import synthetic
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.results._identity import RunIdentity
from tests.synthetic import make_randomization, make_run_result


def _identity(**fields) -> RunIdentity:
    return RunIdentity(
        **{"model_name": "model", "dataset_name": "data", "split_mode": "LPO", "fold_index": 2, **fields}
    )


def test_stress_tests_have_distinct_checkpoint_keys_and_one_fold_key():
    ordinary = _identity(fold_id="fold")
    variants = [
        ordinary,
        _identity(fold_id="fold", robustness_repeat=0),
        _identity(fold_id="fold", randomization=make_randomization("SVRC", "expression")),
        _identity(fold_id="fold", randomization=make_randomization("SVCC", "expression")),
    ]
    assert len({v.checkpoint_key for v in variants}) == len(variants)
    assert {v.fold_key for v in variants} == {ordinary.fold_key}


def test_the_checkpoint_key_holds_the_mode_and_view_of_the_randomization_and_not_its_seeds():
    first = _identity(randomization=make_randomization())
    other_seeds = _identity(randomization=make_randomization().model_copy(update={"effective_seed": 8}))

    assert first.randomization_key == ("SVRC", "gene_expression")
    assert first.checkpoint_key == other_seeds.checkpoint_key
    assert first.randomization != other_seeds.randomization


def test_an_index_cannot_collide_with_a_string_fold_id():
    old = _identity()
    new = _identity(fold_id="2")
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


def test_a_json_round_trip_keeps_every_field():
    identity = _identity(
        split_mode="LStO",
        fold_index=1,
        fold_id="fold",
        randomization=make_randomization(),
        robustness_repeat=3,
        measure="AUC",
        test_study="StudyA",
    )

    assert RunIdentity.model_validate(json.loads(json.dumps(identity.model_dump(mode="json")))) == identity


def _fold(**record) -> Fold:
    mask = SelectionMask(np.zeros((2, 2), dtype=bool))
    return Fold(mask, mask, mask, **record)


def test_from_fold_reads_the_dataset_and_the_fold_with_defaults():
    dataset = synthetic(name="data", n_samples=4, n_drugs=3).with_measure("pEC50")
    named = RunIdentity.from_fold("model", dataset, _fold(split_mode="LPO", fold_index=2))
    randomized = dataset.with_randomization(make_randomization())
    bare = RunIdentity.from_fold("model", randomized, _fold(robustness_repeat=1, test_study="StudyA"))

    assert (named.dataset_name, named.measure, named.split_mode, named.fold_index, named.fold_id) == (
        "data",
        "pEC50",
        "LPO",
        2,
        _fold().digest,
    )
    assert named.randomization is None
    assert (bare.split_mode, bare.fold_index) == ("", 0)
    assert (bare.randomization, bare.robustness_repeat, bare.test_study) == (make_randomization(), 1, "StudyA")


class TestFilename:
    def test_the_name_is_a_readable_label_and_a_digest_of_the_checkpoint_key(self) -> None:
        plain = make_run_result(fold_index=3)
        stressed = make_run_result(fold_index=3, robustness_repeat=1, randomization=("SVRC", "gene_expression"))

        assert plain.identity.filename.startswith("fold-3_")
        assert stressed.identity.filename.startswith("fold-3_SVRC_gene_expression_repeat-1_")
        assert plain.identity.filename.endswith(".npz")
        assert plain.identity.filename != stressed.identity.filename

    def test_the_seeds_of_the_randomization_do_not_change_the_name(self) -> None:
        identity = make_run_result(randomization=("SVRC", "gene_expression")).identity
        reseeded = identity.model_copy(
            update={"randomization": identity.randomization.model_copy(update={"effective_seed": 8})}
        )

        assert identity != reseeded
        assert identity.filename == reseeded.filename

    def test_the_name_is_byte_identical_to_the_one_the_tuple_keys_gave(self) -> None:
        identity = make_run_result(
            fold_index=1, randomization=("SVRC", "gene_expression"), robustness_repeat=2
        ).identity

        assert identity.filename == "fold-1_SVRC_gene_expression_repeat-2_af4bfc1373a44f4d.npz"
