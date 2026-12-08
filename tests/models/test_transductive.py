"""Transductive models: the declaration, the unlabelled entities a fit gets, and the scope a fitted model predicts."""

from __future__ import annotations

import numpy as np
import pytest

import drevalpy
from drevalpy.errors import InvalidInputError, TransductiveScopeError
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.models.tuning import Tuning
from drevalpy.registry._component import predictor_component_metadata
from drevalpy.registry.predictor import predictor_registry
from drevalpy.types import SelectionMask
from tests.models._transductive_stubs import register_transductive_stubs

pytestmark = pytest.mark.slow

#: Samples held out as the unlabelled ones in the unit tests below.
HELD_OUT = slice(18, None)


@pytest.fixture(autouse=True)
def _stubs() -> None:
    register_transductive_stubs()


def _scopes(dataset) -> tuple[SelectionMask, SelectionMask]:
    """Return a training scope of the first 18 samples and an unlabelled scope of the others, both observed only."""
    observed = ~np.isnan(dataset.response_matrix)
    train, held_out = observed.copy(), observed.copy()
    train[HELD_OUT] = False
    held_out[: HELD_OUT.start] = False
    return SelectionMask(train), SelectionMask(held_out)


def _held_out_samples(dataset) -> np.ndarray:
    observed = ~np.isnan(dataset.response_matrix)
    return dataset.sample_ids[HELD_OUT][observed[HELD_OUT].any(axis=1)]


class TestDeclaration:
    def test_the_flag_is_a_class_attribute_and_a_catalog_column(self) -> None:
        meta = predictor_component_metadata(predictor_registry, "transductiveNeighbour")

        assert meta["transductive"] is True
        assert predictor_registry.get("transductiveNeighbour").transductive is True
        assert predictor_component_metadata(predictor_registry, "inductiveNeighbour")["transductive"] is False
        assert "Transductive" in predictor_registry.to_dataframe().columns

    @pytest.mark.parametrize(
        ("recipe", "components"),
        [
            ("inductiveZScore:inductiveNeighbour", ()),
            ("transductiveZScore:inductiveNeighbour", ("transductiveZScore",)),
            (
                "inductiveZScore+transductiveZScore:transductiveNeighbour",
                ("transductiveNeighbour", "transductiveZScore"),
            ),
        ],
        ids=["inductive", "featurizer", "predictor-and-concat-child"],
    )
    def test_the_spec_combines_its_components(self, recipe: str, components: tuple[str, ...]) -> None:
        spec = ModelSpec.from_name(recipe)

        assert spec.transductive is bool(components)
        assert spec.transductive_components == components

    def test_built_in_transductive_components_are_tagged(self) -> None:
        assert ModelSpec.from_name("SRMF").transductive_components == ("srmf",)
        assert ModelSpec.from_name("MOLIR").transductive_components == ("molir",)
        assert "pathways" in ModelSpec.from_name("Precily").transductive_components
        assert not ModelSpec.from_name("ElasticNet").transductive


class TestFit:
    def test_a_transductive_featurizer_gets_the_unlabelled_samples_and_an_inductive_one_none(
        self, synthetic_dataset
    ) -> None:
        train, held_out = _scopes(synthetic_dataset)
        model = DRPModel(ModelSpec.from_name("inductiveZScore+transductiveZScore:transductiveNeighbour"))

        model.train(synthetic_dataset, train, unlabelled_scope=held_out)

        inductive, transductive = model._sample_featurizer._children
        assert inductive.unlabelled is None
        np.testing.assert_array_equal(transductive.unlabelled, _held_out_samples(synthetic_dataset))

    def test_a_transductive_predictor_gets_their_rows_and_an_inductive_one_none(self, synthetic_dataset) -> None:
        train, held_out = _scopes(synthetic_dataset)
        transductive = DRPModel(ModelSpec.from_name("inductiveZScore:transductiveNeighbour"))
        inductive = DRPModel(ModelSpec.from_name("inductiveZScore:inductiveNeighbour"))

        transductive.train(synthetic_dataset, train, unlabelled_scope=held_out)
        inductive.train(synthetic_dataset, train, unlabelled_scope=held_out)

        unlabelled = transductive._predictor.unlabelled
        np.testing.assert_array_equal(unlabelled.sample_ids, _held_out_samples(synthetic_dataset))
        assert len(unlabelled.drug_ids) == 0
        assert set(unlabelled.sample_ids) <= set(transductive._predictor.table_ids)
        assert inductive._predictor.unlabelled is None
        assert not set(_held_out_samples(synthetic_dataset)) & set(inductive._predictor.table_ids)

    def test_an_inductive_model_ignores_the_unlabelled_scope(self, synthetic_dataset) -> None:
        train, held_out = _scopes(synthetic_dataset)
        with_scope, without = (DRPModel(ModelSpec.from_name("ElasticNet")) for _ in range(2))

        with_scope.train(synthetic_dataset, train, unlabelled_scope=held_out)
        without.train(synthetic_dataset, train)

        np.testing.assert_array_equal(
            with_scope.predict(synthetic_dataset, held_out), without.predict(synthetic_dataset, held_out)
        )
        assert with_scope._transductive_entities is None

    def test_the_unlabelled_scope_must_be_disjoint_from_the_training_scope(self, synthetic_dataset) -> None:
        train, _ = _scopes(synthetic_dataset)
        model = DRPModel(ModelSpec.from_name("inductiveZScore:transductiveNeighbour"))

        with pytest.raises(ValueError, match="unlabelled scope must be disjoint"):
            model.train(synthetic_dataset, train, unlabelled_scope=train)


class TestPredict:
    def test_a_transductive_model_predicts_the_entities_it_saw_and_refuses_others(self, synthetic_dataset) -> None:
        train, held_out = _scopes(synthetic_dataset)
        model = DRPModel(ModelSpec.from_name("inductiveZScore:transductiveNeighbour"))
        model.train(synthetic_dataset, train, unlabelled_scope=held_out)

        assert np.isfinite(model.predict(synthetic_dataset, held_out)).all()
        alone = DRPModel(ModelSpec.from_name("inductiveZScore:transductiveNeighbour"))
        alone.train(synthetic_dataset, train)
        with pytest.raises(TransductiveScopeError, match=r"was not fitted with \d+ sample"):
            alone.predict(synthetic_dataset, held_out)

    def test_a_transductive_featurizer_guards_only_its_side(self, synthetic_dataset) -> None:
        train, held_out = _scopes(synthetic_dataset)
        model = DRPModel(ModelSpec.from_name("transductiveZScore:fingerprints:elasticNet"))
        model.train(synthetic_dataset, train, unlabelled_scope=held_out)

        assert set(model._transductive_entities) == {"sample"}

    def test_the_seen_entities_survive_save_and_load(self, synthetic_dataset, tmp_path) -> None:
        train, held_out = _scopes(synthetic_dataset)
        model = DRPModel(ModelSpec.from_name("inductiveZScore:transductiveNeighbour"))
        model.train(synthetic_dataset, train)
        model.save(tmp_path / "model")

        loaded = DRPModel.load(tmp_path / "model.zip")

        np.testing.assert_array_equal(loaded.predict(synthetic_dataset, train), model.predict(synthetic_dataset, train))
        with pytest.raises(TransductiveScopeError):
            loaded.predict(synthetic_dataset, held_out)


class TestSingleDrug:
    def test_each_drug_sees_every_sample_without_a_pair_of_its_own(self, synthetic_dataset) -> None:
        train, held_out = _scopes(synthetic_dataset)
        model = DRPModel(ModelSpec.from_name("inductiveZScore:transductiveSingleDrug"))

        model.train(synthetic_dataset, train, unlabelled_scope=held_out)

        for drug_id, (_, unlabelled, table_ids) in model._predictor._models.items():
            column = int(np.flatnonzero(synthetic_dataset.drug_ids == drug_id)[0])
            own = synthetic_dataset.sample_ids[train.mask[:, column]]
            assert set(unlabelled) == set(table_ids) - set(own)
            assert set(_held_out_samples(synthetic_dataset)) <= set(unlabelled)

    def test_drug_models_fit_their_featurizers_on_the_unlabelled_samples_of_every_drug(self, synthetic_dataset) -> None:
        train, held_out = _scopes(synthetic_dataset)
        spec = ModelSpec.from_name("transductiveZScore:singleDrugElasticNet")
        first = str(synthetic_dataset.drug_ids[0])
        model = DRPModel(spec.with_drug_hyperparameters({first: {"alpha": 0.5}}))

        model.train(synthetic_dataset, train, unlabelled_scope=held_out)

        for drug_model in model._drug_models.values():
            np.testing.assert_array_equal(
                drug_model._sample_featurizer.unlabelled, _held_out_samples(synthetic_dataset)
            )
        assert np.isfinite(model.predict(synthetic_dataset, held_out)).any()


@pytest.mark.parametrize("split_mode", ["LPO", "LSO", "LDO"])
def test_an_experiment_records_the_model_as_transductive(synthetic_dataset, split_mode: str) -> None:
    result = drevalpy.experiment(
        ["transductiveZScore:fingerprints:elasticNet", "ElasticNet"],
        synthetic_dataset,
        split_mode,
        tuning=Tuning(n_trials=2),
        n_splits=2,
        on_error="raise",
    )

    by_name = {model.model_name: model for model in result.models}
    assert by_name["transductiveZScore:fingerprints:elasticNet"].transductive is True
    assert by_name["ElasticNet"].transductive is False
    run = by_name["transductiveZScore:fingerprints:elasticNet"].runs[0]
    assert run.execution["transductive_components"] == ["transductiveZScore"]


def test_the_final_fit_sees_the_test_samples_and_each_trial_its_validation_samples(
    synthetic_dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drevalpy.execution._fit import fit

    seen: list[np.ndarray | None] = []
    original = DRPModel.train

    def recording_train(self, dataset, scope, **kwargs):
        unlabelled = kwargs.get("unlabelled_scope")
        seen.append(None if unlabelled is None else unlabelled.mask.copy())
        return original(self, dataset, scope, **kwargs)

    monkeypatch.setattr(DRPModel, "train", recording_train)
    fold = drevalpy.split(synthetic_dataset, "LSO", n_splits=2)[0]

    fit(
        ModelSpec.from_name("transductiveZScore:fingerprints:elasticNet"),
        synthetic_dataset,
        fold,
        tuning=Tuning(n_trials=2),
        seed=0,
    )

    *trials, final = seen
    assert trials
    assert all(np.array_equal(mask, fold.val.mask) for mask in trials)
    np.testing.assert_array_equal(final, fold.test.mask)


def test_final_model_refuses_a_transductive_model(synthetic_dataset) -> None:
    with pytest.raises(InvalidInputError, match="SRMF is transductive"):
        drevalpy.final_model("SRMF", synthetic_dataset, tuning=None)
