"""``DRPModel`` with drug hyperparameters: one model per drug, its featurizers fitted on the whole training scope."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from upath import UPath

from drevalpy._utils.seed import seed_everything
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.components.predictors.sklearn_models import SingleDrugElasticNetPredictor
from drevalpy.errors import NotFittedError
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.models._featurizer_cache import FeaturizerFitCache
from drevalpy.models.config import from_dict
from drevalpy.models.drp_model import ModelState, fit_drug_model
from drevalpy.types import SelectionMask
from tests.models._featurizer_stubs import RegisteringScaler, fit_lines, register_recording_scaled
from tests.models.synthetic_fixtures import small_data_spec, synthetic_model_dataset_gene_expression_fingerprints

pytestmark = pytest.mark.slow

ALPHA = "predictor.singleDrugElasticNet.alpha"


def _spec():
    return small_data_spec("SingleDrugElasticNet").with_drug_hyperparameters({"d1": {"alpha": 0.01}})


def _all_pairs() -> SelectionMask:
    return SelectionMask(np.ones((2, 2), dtype=bool))


def test_each_drug_is_fitted_as_fit_drug_model_with_its_own_values_or_the_spec_values() -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    spec = _spec()
    model = DRPModel(spec, response_transformation=StandardScaler())

    model.train(dataset, _all_pairs())
    predictions = model.predict(dataset, _all_pairs())

    for column, drug_id in enumerate(("d1", "d2")):
        alone = fit_drug_model(
            spec,
            dataset,
            _all_pairs(),
            None,
            drug_id,
            response_transformation=StandardScaler(),
            featurizer_cache=None,
            seed=0,
        )
        own = _all_pairs().pairs[:, 1] == column
        np.testing.assert_array_equal(predictions[own], alone.predict(dataset, _all_pairs().of_drug(column)))
    assert model.state is ModelState.FITTED
    assert model.drug_hyperparameters == {"d1": {ALPHA: 0.01}}
    assert set(model._drug_models) == {"d1", "d2"}
    assert model._drug_models["d1"].hyperparameters[ALPHA] == 0.01
    assert model._drug_models["d2"].hyperparameters[ALPHA] == spec.hyperparameters[ALPHA]


def test_predictions_follow_a_shuffled_pair_order_and_a_drug_without_a_model_is_nan() -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    model = DRPModel(_spec())
    model.train(dataset, _all_pairs().of_drug(0))
    ordered = model.predict(dataset, _all_pairs())
    shuffled = _all_pairs().shuffled(3)

    predictions = model.predict(dataset, shuffled)

    pairs = shuffled.pairs
    np.testing.assert_array_equal(predictions, ordered.reshape(2, 2)[pairs[:, 0], pairs[:, 1]])
    assert np.isfinite(ordered.reshape(2, 2)[:, 0]).all()
    assert np.isnan(ordered.reshape(2, 2)[:, 1]).all()


def test_save_and_load_round_trip(tmp_path) -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    model = DRPModel(_spec(), response_transformation=StandardScaler())
    model.train(dataset, _all_pairs())

    model.save(tmp_path / "model")
    restored = DRPModel.load(tmp_path / "model")

    assert restored.spec == model.spec
    np.testing.assert_array_equal(restored.predict(dataset, _all_pairs()), model.predict(dataset, _all_pairs()))


def test_without_training_pairs_the_model_is_empty_and_cannot_be_saved(tmp_path) -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    model = DRPModel(_spec())

    with pytest.raises(NotFittedError, match="has not been trained"):
        model.predict(dataset, _all_pairs())
    model.train(dataset, SelectionMask(np.zeros((2, 2), dtype=bool)))

    assert model.state is ModelState.EMPTY
    assert np.isnan(model.predict(dataset, _all_pairs())).all()
    with pytest.raises(NotFittedError, match="has not been trained"):
        model.save(tmp_path / "model")


def test_a_drug_model_validates_its_drug_id() -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()

    with pytest.raises(ValueError, match="takes no drug_id"):
        DRPModel(_spec())._train(
            dataset,
            _all_pairs(),
            None,
            None,
            model_checkpoint_dir=None,
            n_jobs=1,
            drug_id="d1",
            featurizer_cache=None,
            predictor_seed=None,
        )
    with pytest.raises(ValueError, match="Drug 'nope' is not in the dataset"):
        fit_drug_model(
            small_data_spec("SingleDrugElasticNet"),
            dataset,
            _all_pairs(),
            None,
            "nope",
            response_transformation=None,
            featurizer_cache=None,
            seed=0,
        )


class TestFoldWideFeaturizerFit:
    """A drug model fits its featurizers on the whole training scope and its predictor on its own pairs."""

    @pytest.fixture
    def setup(self, tmp_path, synthetic_dataset):
        register_recording_scaled()
        log = tmp_path / "fits.log"
        config = from_dict(
            {
                "sample_featurizer": {"name": "recordingScaled", "options": {"log": str(log)}},
                "predictor": "singleDrugElasticNet",
            }
        )
        spec = ModelSpec("RecordingSingleDrug", config)
        mask = np.zeros(synthetic_dataset.response_matrix.shape, dtype=bool)
        mask[:, 1:] = True  # every sample for the other drugs ...
        mask[:6, 0] = True  # ... and 6 pairs for drug 0
        return spec, synthetic_dataset, SelectionMask(mask), log

    def test_a_drug_with_few_pairs_gets_a_featurizer_fitted_on_every_training_sample(self, setup) -> None:
        spec, dataset, scope, log = setup
        observed = ~np.isnan(dataset.response_matrix)
        usable = {str(s) for s in dataset.sample_ids[(scope.mask & observed).any(axis=1)]}
        own = {str(s) for s in dataset.sample_ids[(scope.of_drug(0).mask & observed).any(axis=1)]}

        model = fit_drug_model(
            spec,
            dataset,
            scope,
            None,
            str(dataset.drug_ids[0]),
            response_transformation=None,
            featurizer_cache=None,
            seed=0,
        )

        (fitted,) = fit_lines(log)
        assert set(fitted) == usable
        assert own < usable
        predictor = model._predictor
        assert predictor is not None
        assert model.is_fitted()
        assert len(model.predict(dataset, scope.of_drug(0))) == int(scope.of_drug(0).mask.sum())

    def test_the_final_fit_of_drug_hyperparameters_shares_one_featurizer_fit(self, setup) -> None:
        spec, dataset, scope, log = setup
        tuned = spec.with_drug_hyperparameters({str(d): {"alpha": 0.1} for d in dataset.drug_ids[:3]})

        DRPModel(tuned).train(dataset, scope, n_jobs=1)

        assert len(fit_lines(log)) == 1

    def test_drug_models_from_workers_share_one_featurizer_and_predict_as_in_one_process(self, setup) -> None:
        spec, dataset, scope, log = setup
        tuned = spec.with_drug_hyperparameters({str(d): {"alpha": 0.1} for d in dataset.drug_ids[:3]})
        predictions = {}
        for n_jobs in (1, 2):
            # The scaler registers the recording featurizer in the workers, as they unpickle it.
            model = DRPModel(tuned, response_transformation=RegisteringScaler())
            model.train(dataset, scope, n_jobs=n_jobs)
            predictions[n_jobs] = model.predict(dataset, scope)
            featurizers = {id(drug_model._sample_featurizer) for drug_model in model._drug_models.values()}
            assert len(featurizers) == 1
            assert None not in {drug_model._sample_featurizer for drug_model in model._drug_models.values()}

        assert len(fit_lines(log)) == 2
        np.testing.assert_array_equal(predictions[1], predictions[2])

    def test_the_predictor_draws_the_same_numbers_after_a_cache_hit_and_a_miss(self, setup, tmp_path, monkeypatch):
        spec, dataset, scope, _ = setup
        draws: list[float] = []
        fit = SingleDrugElasticNetPredictor.fit

        def recording_fit(predictor, data):
            draws.append(float(np.random.rand()))
            return fit(predictor, data)

        monkeypatch.setattr(SingleDrugElasticNetPredictor, "fit", recording_fit)
        cache = FeaturizerFitCache(UPath(tmp_path / "cache"), seed=1)
        for _ in ("miss", "hit"):
            seed_everything(0)
            fit_drug_model(
                spec,
                dataset,
                scope,
                None,
                str(dataset.drug_ids[0]),
                response_transformation=None,
                featurizer_cache=cache,
                seed=7,
            )

        assert len(draws) == 2
        assert draws[0] == draws[1]

    def test_an_untuned_single_drug_model_is_unchanged(self, setup) -> None:
        spec, dataset, scope, log = setup

        model = DRPModel(spec)
        model.train(dataset, scope)

        assert len(fit_lines(log)) == 1
        assert model.is_fitted()


def _synthetic_without_smiles_of_the_first_drug():
    import drevalpy

    dataset = drevalpy.synthetic()
    dataset.response.var.loc[dataset.drug_ids[0], "canonical_smiles"] = ""
    return dataset


@pytest.mark.parametrize("model_name", ["DrugGNN", "DIPK"])
def test_a_drug_without_a_smiles_is_unusable_to_the_models_of_a_drug_graph_or_molgnet(model_name) -> None:
    from drevalpy.models.drp_model import usable_pair_mask

    dataset = _synthetic_without_smiles_of_the_first_drug()

    usable = usable_pair_mask(ModelSpec.from_name(model_name), dataset)

    assert not usable[:, 0].any()
    assert usable[:, 1:].any(axis=0).all()


def test_a_drug_without_a_smiles_is_predicted_as_nan_instead_of_raising() -> None:
    import drevalpy

    dataset = _synthetic_without_smiles_of_the_first_drug()
    fold = drevalpy.split(dataset, "LSO", n_splits=3)[0]
    spec = ModelSpec.from_name("DrugGNN").with_hyperparameters({"predictor.drugGNN.epochs": 1})
    model = DRPModel(spec, response_transformation=StandardScaler())

    model.train(dataset, fold.train)
    predictions = model.predict(dataset, fold.test)

    blank = fold.test.pairs[:, 1] == 0
    assert blank.any()
    assert np.isnan(predictions[blank]).all()
    assert np.isfinite(predictions[~blank]).all()


class _DrugFingerprintWidth(SingleDrugElasticNetPredictor):
    """A single-drug predictor that reads the fingerprints of its drug, as CellHit reads its drug's gene set."""

    drug_inputs = Inputs.matrix()
    seen: ClassVar[list[tuple[int, ...]]] = []

    def _fit_drug(self, drug_id, data):
        self.seen.append(data.drug.concatenated.shape)
        return SingleDrugElasticNetPredictor._fit_drug(self, drug_id, data)


def test_a_single_drug_predictor_can_read_a_drug_featurizer() -> None:
    from drevalpy.models.config import from_dict
    from drevalpy.registry.predictor import register

    register("drugFingerprintWidth", description="single-drug, reads the fingerprints", replace=True)(
        _DrugFingerprintWidth
    )
    spec = ModelSpec(
        "DrugAware",
        from_dict(
            {
                "sample_featurizer": "scaledGeneExpression",
                "drug_featurizer": "fingerprints",
                "predictor": "drugFingerprintWidth",
            }
        ),
    )
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    model = DRPModel(spec, response_transformation=StandardScaler())

    model.train(dataset, _all_pairs())

    assert sorted(_DrugFingerprintWidth.seen) == [(1, 2), (1, 2)]
    assert np.isfinite(model.predict(dataset, _all_pairs())).all()
