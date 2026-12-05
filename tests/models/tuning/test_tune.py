"""Tuning: the trial loop and metric selection, per-drug tuning, and W&B tracking of trials."""

from __future__ import annotations

import sys
from unittest.mock import patch

import numpy as np
import pytest

from drevalpy import Tuning
from drevalpy._utils.seed import keyed_seed
from drevalpy.data import split
from drevalpy.evaluation import Metric
from drevalpy.execution._tracking import Tracking
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.models.config import from_dict, from_recipe
from drevalpy.models.tuning import tune
from drevalpy.models.tuning.tune import TrialsFailedError, tune_spec
from drevalpy.types import Fold, SelectionMask
from tests._fake_wandb import FakeWandb, install_fake_wandb
from tests._import_shims import block_imports
from tests.models.synthetic_fixtures import synthetic_model_dataset_gene_expression_fingerprints

ALL_PAIRS = SelectionMask.from_pairs(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), shape=(2, 2))


def _tune(
    spec: ModelSpec,
    *,
    tuning: Tuning | None = Tuning(),
    tracking: Tracking | None = None,
    val: SelectionMask = ALL_PAIRS,
    **kwargs,
):
    return tune_spec(
        spec,
        synthetic_model_dataset_gene_expression_fingerprints(),
        Fold(ALL_PAIRS, ALL_PAIRS, val),
        tuning=tuning,
        seed=42,
        tracking=tracking or Tracking(),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("name", "tuning"),
    [("ElasticNet", None), ("NaivePredictor", Tuning(n_trials=2))],
    ids=["untuned", "empty-space"],
)
def test_nothing_to_tune_returns_the_spec_values(name: str, tuning: Tuning | None) -> None:
    spec = ModelSpec.from_name(name).with_hyperparameters({"alpha": 0.3} if name == "ElasticNet" else {})

    with patch.object(DRPModel, "train", side_effect=AssertionError("no trial may train")):
        best, trials = _tune(spec, tuning=tuning)

    assert best is spec
    assert trials == []


def _elastic_net(drug_featurizer: str, **space: dict) -> ModelSpec:
    """A multi-drug ElasticNet whose predictor search space is *space*."""
    config = from_dict(
        {
            "sample_featurizer": "scaledGeneExpression",
            "drug_featurizer": drug_featurizer,
            "predictor": {"name": "elasticNet", "hyperparameter_space": space},
        }
    )
    return ModelSpec("FixedElasticNet", config)


_FIXED = {"alpha": {"type": "fixed", "default": 0.5}, "l1_ratio": {"type": "fixed", "default": 0.5}}


def test_a_multi_drug_model_with_only_fixed_entries_runs_no_trial() -> None:
    spec = _elastic_net("oneHot", **_FIXED)
    assert set(spec.hyperparameter_space) == {"predictor.elasticNet.alpha", "predictor.elasticNet.l1_ratio"}

    with patch.object(DRPModel, "train", side_effect=AssertionError("no trial may train")):
        best, trials = _tune(spec, tuning=Tuning(n_trials=3))

    assert (best, trials) == (spec, [])


@pytest.mark.parametrize(
    ("drug_featurizer", "space"),
    [
        ("oneHot", {**_FIXED, "alpha": {"type": "float", "low": 0.1, "high": 1.0, "default": 0.5}}),
        ("fingerprints", _FIXED),
    ],
    ids=["tunable-predictor-entry", "tunable-featurizer-entry"],
)
@patch.object(DRPModel, "predict", return_value=np.zeros(4))
@patch.object(DRPModel, "train")
def test_a_multi_drug_model_with_one_tunable_entry_runs_every_trial(train, predict, drug_featurizer, space) -> None:
    with _scores(0.3, 0.2, 0.1):
        best, trials = _tune(_elastic_net(drug_featurizer, **space), tuning=Tuning(n_trials=3))

    assert train.call_count == len(trials) == 3
    assert set(trials[0].hyperparameters) == set(best.hyperparameter_space)


def _scores(*rmse: float):
    """Patch ``evaluate`` so the trials score *rmse* in order, without fitting a model."""
    return patch.object(tune, "evaluate", side_effect=[{"RMSE": value} for value in rmse])


@patch.object(DRPModel, "predict", return_value=np.zeros(4))
@patch.object(DRPModel, "train")
def test_each_trial_trains_on_the_training_scope_with_n_jobs(train, predict) -> None:
    with _scores(0.2, 0.1):
        best, trials = _tune(ModelSpec.from_name("ElasticNet"), tuning=Tuning(n_trials=2), n_jobs=4)

    assert set(best.hyperparameters) == set(ModelSpec.from_name("ElasticNet").hyperparameters)
    assert train.call_count == predict.call_count == 2
    assert [call.kwargs["n_jobs"] for call in train.call_args_list] == [4, 4]
    assert all(call.kwargs["early_stopping_scope"] is None for call in train.call_args_list)
    assert "model_checkpoint_dir" not in train.call_args.kwargs
    assert [trial.metrics for trial in trials] == [{"RMSE": 0.2}, {"RMSE": 0.1}]
    assert {trial.optimization_metric for trial in trials} == {"RMSE"}
    assert {trial.drug_id for trial in trials} == {None}
    assert best.drug_hyperparameters == {}


@pytest.mark.parametrize("metric", [Metric.RMSE, Metric.PEARSON], ids=["error", "correlation"])
def test_the_study_direction_follows_the_metric(metric: Metric, monkeypatch: pytest.MonkeyPatch) -> None:
    import optuna

    created = []
    real = optuna.create_study
    monkeypatch.setattr(optuna, "create_study", lambda **kwargs: created.append(kwargs) or real(**kwargs))

    with patch.object(tune, "evaluate", return_value={metric.value: 0.5}):
        with patch.object(DRPModel, "train"), patch.object(DRPModel, "predict", return_value=np.zeros(4)):
            _tune(ModelSpec.from_name("ElasticNet"), tuning=Tuning(metric=metric, n_trials=1))

    assert created[0]["direction"] == ("minimize" if metric.direction == "min" else "maximize")


@patch.object(DRPModel, "train", side_effect=RuntimeError("boom"))
def test_all_failed_trials_raise_without_default_fallback(train) -> None:
    with pytest.raises(TrialsFailedError, match="All 2 hyperparameter trials failed"):
        _tune(ModelSpec.from_name("ElasticNet"), tuning=Tuning(n_trials=2))


@patch.object(DRPModel, "predict", return_value=np.zeros(4))
@patch.object(DRPModel, "train", side_effect=[RuntimeError("boom"), None])
def test_tuning_goes_on_when_only_some_trials_fail(train, predict, caplog) -> None:
    spec = ModelSpec.from_name("ElasticNet")

    with _scores(0.4), caplog.at_level("WARNING", logger="drevalpy"):
        best, trials = _tune(spec, tuning=Tuning(n_trials=2))

    assert "1 of 2 hyperparameter trials failed; tuning used the 1 that survived" in caplog.text
    assert [trial.metrics for trial in trials] == [{"RMSE": 0.4}]
    assert dict(best.hyperparameters) == {**spec.hyperparameters, **trials[0].hyperparameters}


@pytest.mark.parametrize("metrics", [{"RMSE": float("nan")}, {}], ids=["nan-metric", "no-metrics"])
@patch.object(DRPModel, "predict", return_value=np.zeros(4))
@patch.object(DRPModel, "train")
def test_tuning_falls_back_to_the_spec_values_when_no_trial_scored(train, predict, metrics) -> None:
    spec = ModelSpec.from_name("ElasticNet").with_hyperparameters({"alpha": 0.3})

    with patch.object(tune, "evaluate", return_value=metrics):
        with pytest.warns(UserWarning, match="did not find a valid configuration; using defaults"):
            best, trials = _tune(spec, tuning=Tuning(n_trials=2))

    assert best is spec
    assert len(trials) == (2 if metrics else 0)
    assert all(np.isnan(trial.metrics["RMSE"]) for trial in trials)


@patch.object(DRPModel, "predict", return_value=np.zeros(4))
@patch.object(DRPModel, "train")
def test_best_hyperparameters_carry_the_decoded_pow2_value_the_trials_trained_with(train, predict) -> None:
    spec = ModelSpec("FingerprintElasticNet", from_recipe("pca[gene_expression]:fingerprints:elasticNet"))

    with _scores(1.0, 0.9, 0.8, 0.7):
        best, trials = _tune(spec, tuning=Tuning(n_trials=4))

    best_trial_params = trials[-1].hyperparameters
    assert dict(best.hyperparameters) == {**spec.hyperparameters, **best_trial_params}
    assert best.hyperparameters["drug_featurizer.fingerprints.n_bits"] in {512, 1024, 2048}
    assert all(key in spec.hyperparameter_space for key in best_trial_params)


def test_a_trial_keeps_nan_predictions_aligned_with_the_validation_scope() -> None:
    with patch.object(DRPModel, "train"), patch.object(DRPModel, "predict", return_value=np.array([np.nan, 5, 5, 5])):
        _, trials = _tune(ModelSpec.from_name("ElasticNet"), tuning=Tuning(n_trials=1))

    np.testing.assert_array_equal(trials[0].predictions, [np.nan, 5, 5, 5])
    assert set(trials[0].metrics) >= {"RMSE", "MSE"}


@pytest.mark.slow
class TestPerDrugTuning:
    """A single-drug model is tuned in one study per drug, on the drug's pairs alone."""

    TUNED = {"predictor.singleDrugElasticNet.alpha", "predictor.singleDrugElasticNet.l1_ratio"}

    @patch.object(DRPModel, "predict", return_value=np.zeros(2))
    @patch.object(DRPModel, "train")
    def test_each_drug_has_a_seeded_study_of_its_own_on_its_own_pairs(
        self, train, predict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import optuna

        seeds: list[int] = []
        real = optuna.samplers.TPESampler
        monkeypatch.setattr(optuna.samplers, "TPESampler", lambda seed: seeds.append(seed) or real(seed=seed))
        spec = ModelSpec.from_name("SingleDrugElasticNet")

        with _scores(0.3, 0.1, 0.2, 0.4):
            best, trials = _tune(spec, tuning=Tuning(n_trials=2, seed=5))

        assert seeds == [keyed_seed(5, "d1"), keyed_seed(5, "d2")]
        assert [trial.drug_id for trial in trials] == ["d1", "d1", "d2", "d2"]
        assert all(set(trial.hyperparameters) == self.TUNED for trial in trials)
        trained_drugs = [np.flatnonzero(call.args[1].mask.any(axis=0)).tolist() for call in train.call_args_list]
        assert trained_drugs == [[0], [0], [1], [1]]
        assert best.hyperparameters == spec.hyperparameters
        assert best.drug_hyperparameters == {"d1": trials[1].hyperparameters, "d2": trials[2].hyperparameters}

    @pytest.mark.parametrize(
        ("val", "scores"),
        [
            (SelectionMask.from_pairs(np.array([[0, 0], [1, 0]]), shape=(2, 2)), [0.5, 0.4]),
            (ALL_PAIRS, [0.5, 0.4, float("nan"), float("nan")]),
        ],
        ids=["no-validation-pair", "no-finite-score"],
    )
    @patch.object(DRPModel, "predict", return_value=np.zeros(2))
    @patch.object(DRPModel, "train")
    def test_a_drug_that_cannot_be_scored_keeps_the_recipe_values(self, train, predict, val, scores, caplog) -> None:
        spec = ModelSpec.from_name("SingleDrugElasticNet")

        with _scores(*scores), caplog.at_level("WARNING", logger="drevalpy"):
            best, _ = _tune(spec, tuning=Tuning(n_trials=2), val=val)

        assert set(best.drug_hyperparameters) == {"d1"}
        assert "1 of 2 drugs keep the recipe's hyperparameters" in caplog.text
        assert caplog.text.rstrip().endswith("d2")

    def test_a_model_without_tunable_entries_is_not_tuned(self) -> None:
        fixed = {"alpha": {"type": "fixed", "default": 0.5}}
        config = from_dict(
            {
                "sample_featurizer": "scaledGeneExpression",
                "predictor": {"name": "singleDrugElasticNet", "hyperparameter_space": fixed},
            }
        )
        spec = ModelSpec("FixedSingleDrugElasticNet", config)

        with patch.object(DRPModel, "train", side_effect=AssertionError("no trial may train")):
            best, trials = _tune(spec, tuning=Tuning(n_trials=2))

        assert (best, trials) == (spec, [])

    def test_the_values_of_a_drug_do_not_depend_on_the_other_drugs(self, synthetic_dataset) -> None:
        fold = split(synthetic_dataset, "LPO", n_splits=2)[0]

        def tuned(columns: list[int]) -> tuple[ModelSpec, list]:
            keep = np.zeros(fold.shape, dtype=bool)
            keep[:, columns] = True
            masks = {name: SelectionMask(getattr(fold, name).mask & keep) for name in ("train", "val")}
            return tune_spec(
                ModelSpec.from_name("SingleDrugElasticNet"),
                synthetic_dataset,
                Fold(masks["train"], fold.test, masks["val"]),
                tuning=Tuning(n_trials=2),
                seed=42,
                tracking=Tracking(),
            )

        column = int(np.argmax((fold.val.mask & ~np.isnan(synthetic_dataset.response_matrix)).sum(axis=0)))
        alone, alone_trials = tuned([column])
        among_all, all_trials = tuned(list(range(fold.shape[1])))

        drug = str(synthetic_dataset.drug_ids[column])
        assert alone.drug_hyperparameters[drug] == among_all.drug_hyperparameters[drug]
        assert len(among_all.drug_hyperparameters) > 1
        assert [trial.metrics for trial in alone_trials] == [
            trial.metrics for trial in all_trials if trial.drug_id == drug
        ]


def _tune_wandb(project: str | None = None, **tracking):
    spec = ModelSpec("ElasticNet", from_recipe("scaledGeneExpression:fingerprints:elasticNet"))
    return _tune(spec, tuning=Tuning(n_trials=2), tracking=Tracking(project=project, **tracking))


@pytest.fixture
def fake_wandb(monkeypatch: pytest.MonkeyPatch) -> FakeWandb:
    return install_fake_wandb(monkeypatch)


@pytest.mark.slow
def test_each_trial_is_one_named_run_with_its_metrics_in_the_summary(fake_wandb: FakeWandb) -> None:
    _tune_wandb(
        "proj", name="ElasticNet_split3", tags=("ElasticNet", "LSO", "synthetic"), config={"dataset": "synthetic"}
    )

    assert fake_wandb.run_names() == ["ElasticNet_split3_trial0", "ElasticNet_split3_trial1"]
    for run in fake_wandb.runs:
        assert run.project == "proj"
        assert run.tags == ["ElasticNet", "LSO", "synthetic", "trial"]
        assert run.finished
        assert run.exit_code is None
        assert run.config["dataset"] == "synthetic"
        assert set(run.config) - {"dataset"} == set(ModelSpec.from_name("ElasticNet").hyperparameter_space)
        assert run.summary["tuning_metric"] == run.summary["val_RMSE"]
        assert {"val_R^2", "val_Pearson", "val_RMSE"} <= set(run.summary)


@pytest.mark.slow
def test_without_a_project_no_run_is_started(fake_wandb: FakeWandb) -> None:
    _tune_wandb()

    assert fake_wandb.runs == []


@pytest.mark.slow
def test_a_failing_trial_leaves_a_failed_run(fake_wandb: FakeWandb, monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(DRPModel, "train", explode)

    with pytest.raises(TrialsFailedError):
        _tune_wandb("proj")

    assert [run.exit_code for run in fake_wandb.runs] == [1, 1]


@pytest.mark.slow
def test_a_missing_wandb_fails_before_the_first_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    block_imports(monkeypatch, "wandb")

    with pytest.raises(ImportError, match="pip install wandb"):
        _tune_wandb("proj")
