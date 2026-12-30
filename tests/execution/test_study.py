"""Final predictor support and saved results of restricted study holdouts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import drevalpy
from drevalpy.data import CurveQuality, concat
from drevalpy.errors import InvalidInputError, OutputDirectoryConflictError
from drevalpy.execution._study import study_coverage
from drevalpy.models import DRPModel
from drevalpy.registry.splitter import SplitValidationError, register, splitter_registry
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.results import ExperimentResult
from tests.models.synthetic_fixtures import small_data_spec

pytestmark = pytest.mark.slow
OFF = CurveQuality.off()
MODEL = "NaiveDrugMeanPredictor"
RIDGE = "view[gene_expression]:oneHot:ridge"


def _screen(name, seed, coverage=8):
    return drevalpy.synthetic(
        name=name,
        seed=seed,
        n_samples=8,
        n_drugs=3,
        missing_fraction=0,
        omics={"gene_expression": coverage},
        feature_names=["x", "y", "z"],
    )


def _panel(coverage=8, names="AB"):
    source = _screen(names[0], 42, coverage)
    source.response.X[:6, -1] = np.nan
    return concat([source, _screen(names[1], 43)], name="panel").with_measure("pEC50")


def _target(data, mode="LStOSeen"):
    return drevalpy.split(data, mode, quality=OFF, validation_ratio=0)[1]


def test_feature_loss_fails_before_predicting_instead_of_changing_the_test_set(monkeypatch):
    data = _panel(coverage=6)
    fold = _target(data)
    assert len(fold.train) == 18 and len(fold.test) == 24
    ordinary = drevalpy.run(RIDGE, data, _target(data, "LStO"), tuning=None)
    assert ordinary.n_scored == 24 and "study_coverage" not in ordinary.execution

    def unexpected(*args, **kwargs):
        pytest.fail("The predictor must not see the unsupported target")

    monkeypatch.setattr(DRPModel, "predict", unexpected)
    with pytest.raises(InvalidInputError, match="12 of 24.*missing sample: 6, missing drug: 8, both: 2"):
        drevalpy.run(RIDGE, data, fold, tuning=None)


def test_same_fold_with_full_features_keeps_new_and_repeated_pairs():
    data = _panel()
    fold = _target(data)
    result = drevalpy.run(RIDGE, data, replace(fold, train=fold.train.shuffled(9)), tuning=None)
    assert result.n_scored == 24
    assert result.execution["study_coverage"] == {
        "target_pairs": 24,
        "fitted_pairs": 18,
        "repeated_pairs": 18,
        "repeated_in_fit": 18,
    }


def test_per_drug_refit_collects_all_drugs():
    data = _panel()
    spec = small_data_spec("SingleDrugElasticNet").with_drug_hyperparameters({str(data.drug_ids[0]): {"alpha": 0.1}})
    result = drevalpy.run(spec, data, _target(data), tuning=None)
    assert result.drug_hyperparameters
    assert result.execution["study_coverage"]["fitted_pairs"] == 18


def test_stopping_pair_is_a_source_repeat_but_not_part_of_the_final_fit():
    data = _panel()
    fold = drevalpy.split(data, "LStOSeen", quality=OFF, validation_ratio=0.1)[1]
    held = replace(fold, stopping=fold.val, val=SelectionMask(np.zeros(fold.shape, dtype=bool)))
    positions = [np.flatnonzero(fold.train.mask)]
    counts = study_coverage(data, held, positions)
    assert counts["repeated_pairs"] == 18 and counts["repeated_in_fit"] == 17
    with pytest.raises(InvalidInputError, match="target pair count"):
        study_coverage(data, replace(held, target_pairs=None), positions)


def test_experiment_records_lost_support_without_dropping_another_models_scores(tmp_path):
    drevalpy.experiment(
        [MODEL, RIDGE], _panel(6), "LStOSeen", tuning=None, quality=OFF, validation_ratio=0, output_dir=tmp_path
    )
    saved = ExperimentResult.load(tmp_path)
    assert any("12 of 24" in failure.message and failure.identity.test_study == "B" for failure in saved.failures)
    assert [run.n_scored for run in saved.models[0].runs] == [18, 24]


def test_delegating_splitter_keeps_study_checks_and_ignores_free_labels(tmp_path):
    @register("WrappedStudy", description="Delegate a study split", validation="LStO")
    def wrapped(data, n_splits, validation_ratio, random_state, *, quality):
        return splitter_registry.get("LStOSeen")(data, n_splits, validation_ratio, random_state, quality=quality)

    data = _panel()
    fold = _target(data, "WrappedStudy")
    path = tmp_path / "study.npz"
    replace(fold, labels={"target_pairs": 1}).save(path)
    result = drevalpy.run(MODEL, data, Fold.load(path), tuning=None)
    assert result.identity.split_mode == "WrappedStudy"
    assert result.execution["study_coverage"]["target_pairs"] == 24
    register("WrappedStudy", description="Changed validation", validation="LPO", replace=True)(wrapped)
    with pytest.raises(SplitValidationError, match="splitter has changed"):
        drevalpy.run(MODEL, data, fold, tuning=None)


def test_resume_checks_study_ids_and_response_values_and_keeps_counts(tmp_path):
    def experiment(dataset):
        return drevalpy.experiment(
            [MODEL], dataset, "LStOSeen", quality=OFF, validation_ratio=0, tuning=None, output_dir=tmp_path
        )

    data = _panel()
    data.response.X[0, :] = np.nan
    with pytest.warns(UserWarning, match="keeps 21 of 24"):
        initial = experiment(data)
        resumed = experiment(data)
    loaded = ExperimentResult.load(tmp_path)
    for result in (initial, resumed, loaded):
        run = result.models[0].runs[1]
        assert run.execution["study_coverage"]["target_pairs"] == 24
        assert run.execution["scopes"]["test"]["count"] == run.n_scored == 21
    changed = _panel(names="CD")
    changed.response.X[0, :] = np.nan
    data.response.X[1, 0] += 1
    fewer_features = _panel(coverage=6)
    fewer_features.response.X[0, :] = np.nan
    for other in (changed, data, fewer_features):
        with pytest.warns(UserWarning, match="keeps 21 of 24"), pytest.raises(OutputDirectoryConflictError):
            experiment(other)


def test_final_model_does_not_require_a_study_column():
    data = _screen("single", 12)
    model = drevalpy.final_model(MODEL, data, split_mode="LStOSeen", tuning=None, quality=OFF)
    assert len(drevalpy.predict(model, data).predictions) == 24
