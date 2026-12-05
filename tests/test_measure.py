"""Choosing the response measure: the dataset view, splits, runs, fitted models and predictions."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from upath import UPath

import drevalpy
from drevalpy import predict
from drevalpy.data import CurveQuality, split, synthetic
from drevalpy.errors import InvalidInputError, NotFittedError, UnknownNameError
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.results.experiment import ExperimentResult
from tests.synthetic import make_randomization


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    """A synthetic dataset whose AUC layer lacks a few pairs that have a pEC50."""
    data = synthetic(name="MEASURES", n_samples=12, n_drugs=5, extra_layers=("AUC",), seed=3)
    auc = np.array(data.response.layers["AUC"], dtype=np.float32)
    measured = np.argwhere(np.isfinite(auc))
    for i, j in measured[:6]:
        auc[i, j] = np.nan
    data.response.layers["AUC"] = auc
    return data


class TestDatasetView:
    def test_ln_ic50_is_the_default_measure_and_x_holds_pec50(self, dataset: Dataset) -> None:
        assert (dataset.measure, dataset.x_measure) == ("LN_IC50", "pEC50")
        assert dataset.measures()[:1] == ["pEC50"]
        assert {"LN_IC50", "AUC"} <= set(dataset.measures())

    def test_the_measure_x_holds_is_read_from_uns_and_a_response_without_it_is_rejected(self) -> None:
        data = synthetic(name="X_MEASURE", n_samples=4, n_drugs=3)
        data.response.uns["x_column"] = "AUC"

        assert Dataset(data.mdata, name="renamed").measures()[0] == "AUC"
        del data.response.uns["x_column"]
        with pytest.raises(InvalidInputError, match=r"uns\['x_column'\]"):
            Dataset(data.mdata, name="unnamed")

    def test_with_measure_reads_the_layer_and_shares_the_data(self, dataset: Dataset) -> None:
        auc = dataset.with_measure("AUC")

        assert auc.measure == "AUC"
        assert auc.mdata is dataset.mdata
        np.testing.assert_array_equal(auc.response_matrix, dataset.get_response_layer("AUC"))
        np.testing.assert_array_equal(auc.get_response_layer("LN_IC50"), dataset.response_matrix)
        assert dataset.measure == "LN_IC50"
        assert auc.with_measure("AUC") is auc
        assert "Measure: AUC" in repr(auc)

    def test_an_unknown_measure_lists_the_available_ones(self, dataset: Dataset) -> None:
        with pytest.raises(UnknownNameError, match=r"no response measure 'auc'\. Available: \['pEC50'"):
            dataset.with_measure("auc")

    def test_a_randomized_copy_keeps_the_measure(self, dataset: Dataset) -> None:
        randomized = dataset.with_measure("LN_IC50").with_randomization(make_randomization())

        assert randomized.measure == "LN_IC50"


class TestSplit:
    def test_only_pairs_with_the_measure_are_split_and_it_is_recorded(self, dataset: Dataset) -> None:
        folds = split(dataset.with_measure("AUC"), "LPO", n_splits=2, quality=CurveQuality.off())
        auc = np.isfinite(dataset.get_response_layer("AUC"))

        for fold in folds:
            assert fold.measure == "AUC"
            used = fold.train.mask | fold.val.mask | fold.test.mask
            assert not (used & ~auc).any()
        covered = np.logical_or.reduce([fold.test.mask for fold in folds])
        np.testing.assert_array_equal(covered, auc)

    def test_the_quality_rule_keeps_reading_pec50(self, dataset: Dataset) -> None:
        rule = dataclasses.replace(CurveQuality.off(), min_pec50=6.0)
        pec50 = dataset.get_response_layer("pEC50")

        mask = rule.mask(dataset.with_measure("LN_IC50"))

        np.testing.assert_array_equal(mask, (pec50 >= 6.0) & ~np.isnan(pec50))


class TestRunAndSingle:
    def test_a_run_trains_and_scores_on_the_measure(self, dataset: Dataset) -> None:
        result = drevalpy.experiment(
            [ModelSpec.from_name("NaiveDrugMeanPredictor")],
            dataset.with_measure("LN_IC50"),
            "LPO",
            tuning=None,
            quality=CurveQuality.off(),
        )
        layer = dataset.get_response_layer("LN_IC50")
        sample_index = {sample: i for i, sample in enumerate(dataset.sample_ids)}
        drug_index = {drug: j for j, drug in enumerate(dataset.drug_ids)}
        run = result.models[0].runs[0]

        assert result.measure == "LN_IC50"
        assert run.identity.measure == "LN_IC50"
        expected = [layer[sample_index[s], drug_index[d]] for s, d in zip(run.sample_ids, run.drug_ids, strict=True)]
        np.testing.assert_allclose(run.ground_truth, expected)

    def test_single_trains_on_the_measure_the_fold_was_split_on(self, dataset: Dataset) -> None:
        fold = split(dataset.with_measure("AUC"), "LPO", n_splits=2, quality=CurveQuality.off())[0]
        spec = ModelSpec.from_name("NaiveDrugMeanPredictor")

        result = drevalpy.run(spec, dataset, fold, tuning=None)

        assert result.identity.measure == "AUC"
        assert drevalpy.run(spec, dataset.with_measure("LN_IC50"), fold, tuning=None).identity.measure == "AUC"

    def test_results_of_different_measures_do_not_mix(self, dataset: Dataset) -> None:
        spec = ModelSpec.from_name("NaiveDrugMeanPredictor")
        runs = [
            drevalpy.run(spec, dataset, fold, tuning=None)
            for fold in (
                split(dataset.with_measure(measure), "LPO", n_splits=2, quality=CurveQuality.off())[0]
                for measure in ("AUC", "LN_IC50")
            )
        ]

        assert runs[0].identity.fold_key != runs[1].identity.fold_key
        with pytest.raises(InvalidInputError, match="same response measure"):
            ExperimentResult(runs)


class TestFittedModel:
    @pytest.fixture(scope="class")
    def model(self, dataset: Dataset) -> DRPModel:
        return drevalpy.final_model(
            "NaiveDrugMeanPredictor", dataset.with_measure("AUC"), tuning=None, quality=CurveQuality.off()
        )

    def test_the_model_remembers_its_measure_through_a_saved_model(self, model: DRPModel, tmp_path: UPath) -> None:
        model.save(UPath(tmp_path) / "model")

        assert model.measure == "AUC"
        assert DRPModel.load(UPath(tmp_path) / "model.zip").measure == "AUC"

    def test_predicting_compares_against_the_model_s_measure(self, model: DRPModel, dataset: Dataset) -> None:
        result = predict(model, dataset)

        assert result.identity.measure == "AUC"
        auc = dataset.get_response_layer("AUC")
        assert len(result.predictions) == auc.size
        assert int(np.isfinite(result.ground_truth).sum()) == int(np.isfinite(auc).sum())

    def test_another_measure_set_on_the_dataset_is_rejected(self, model: DRPModel, dataset: Dataset) -> None:
        with pytest.raises(InvalidInputError, match="trained on 'AUC', but the dataset is set to 'pEC50'"):
            predict(model, dataset.with_measure("pEC50"))

    def test_an_untrained_model_cannot_predict(self, dataset: Dataset) -> None:
        with pytest.raises(NotFittedError, match="must be trained or loaded"):
            predict(DRPModel(ModelSpec.from_name("NaiveDrugMeanPredictor")), dataset)
