"""Tuning: the trial loop and metric selection, per-drug tuning, and W&B tracking of trials."""

from __future__ import annotations

import re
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
from tests.models._featurizer_stubs import RegisteringScaler, fit_lines, register_recording_scaled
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
    @patch.object(DRPModel, "_train")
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
        assert [call.kwargs["drug_id"] for call in train.call_args_list] == ["d1", "d1", "d2", "d2"]
        assert all(call.args[1] is ALL_PAIRS for call in train.call_args_list)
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
    @patch.object(DRPModel, "_train")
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
            return tune_spec(
                ModelSpec.from_name("SingleDrugElasticNet"),
                synthetic_dataset,
                Fold(fold.train, fold.test, SelectionMask(fold.val.mask & keep)),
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


_ALPHA = {"type": "float", "low": 0.1, "high": 1.0, "default": 0.5}
_L1_FIXED = {"type": "fixed", "default": 0.5}
_PCA_KEY = "sample_featurizer.pca[gene_expression].n_components"


def _pca_elastic_net(
    n_components: dict, *, single_drug: bool = True, alpha: dict = _ALPHA, l1_ratio: dict = _L1_FIXED
) -> ModelSpec:
    """An ElasticNet on PCA of gene expression whose ``n_components`` entry is *n_components*."""
    predictor = "singleDrugElasticNet" if single_drug else "elasticNet"
    config = from_dict(
        {
            "sample_featurizer": {
                "name": "pca",
                "view": "gene_expression",
                "hyperparameter_space": {"n_components": n_components},
            },
            "drug_featurizer": None if single_drug else "oneHot",
            "predictor": {"name": predictor, "hyperparameter_space": {"alpha": alpha, "l1_ratio": l1_ratio}},
        }
    )
    return ModelSpec("PcaElasticNet", config)


def _tune_mocked(spec: ModelSpec, n_trials: int, **kwargs):
    """Tune *spec* without fitting: every trial trains a mocked model and scores 0.5."""
    with patch.object(DRPModel, "train") as train, patch.object(DRPModel, "predict", return_value=np.zeros(4)):
        with patch.object(tune, "evaluate", return_value={"RMSE": 0.5}):
            best, trials = _tune(spec, tuning=Tuning(n_trials=n_trials), **kwargs)
    return best, trials, train.call_count


class TestPerDrugWarnings:
    @pytest.mark.parametrize(
        ("n_components", "message"),
        [
            pytest.param(
                {"type": "int", "low": 2, "high": 4, "default": 3},
                f"at their defaults: {re.escape(_PCA_KEY)}",
                id="key",
            ),
            pytest.param(
                {"type": "int", "low": 1, "high": 200, "default": 5, "grid": list(range(1, 102))},
                f"101 featurizer configurations, more than 100.*{re.escape(_PCA_KEY)} \\(101\\)",
                id="count",
            ),
        ],
    )
    def test_a_featurizer_entry_without_a_grid_or_too_many_combinations_warns_once(
        self, n_components, message, caplog
    ) -> None:
        with caplog.at_level("WARNING", logger="drevalpy"):
            _tune_mocked(_pca_elastic_net(n_components), n_trials=1)

        warned = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
        assert len(warned) == 1
        assert re.search(message, warned[0])

    def test_a_small_gridded_space_does_not_warn(self, caplog) -> None:
        with caplog.at_level("WARNING", logger="drevalpy"):
            _tune_mocked(_pca_elastic_net({"type": "int", "low": 2, "high": 9, "default": 5, "grid": [2, 3]}), 1)

        assert caplog.text == ""

    def test_multi_drug_tuning_never_warns_and_draws_from_the_full_range(self, caplog) -> None:
        grid = [2, 3]
        spec = _pca_elastic_net({"type": "int", "low": 2, "high": 99, "default": 5, "grid": grid}, single_drug=False)

        with caplog.at_level("WARNING", logger="drevalpy"):
            _, trials, _ = _tune_mocked(spec, 8)

        assert caplog.text == ""
        assert {trial.hyperparameters[_PCA_KEY] for trial in trials} - set(grid)


class TestPerDrugGrids:
    def test_featurizer_values_lie_on_the_grid_and_the_default_and_predictor_values_vary(self) -> None:
        spec = _pca_elastic_net({"type": "int", "low": 2, "high": 9, "default": 5, "grid": [2, 3]})

        _, trials, _ = _tune_mocked(spec, 6)

        assert {trial.hyperparameters[_PCA_KEY] for trial in trials} <= {2, 3, 5}
        alphas = {trial.hyperparameters["predictor.singleDrugElasticNet.alpha"] for trial in trials}
        assert len(alphas) > 1


class TestSmallDiscreteSpaces:
    CATEGORICAL = {"type": "categorical", "choices": [0.1, 0.5, 1.0], "default": 0.5}
    BINARY = {"type": "categorical", "choices": [0.2, 0.8], "default": 0.2}
    ALPHA = "predictor.elasticNet.alpha"
    L1_RATIO = "predictor.elasticNet.l1_ratio"

    def _spec(self, alpha: dict, l1_ratio: dict) -> ModelSpec:
        return _elastic_net("oneHot", alpha=alpha, l1_ratio=l1_ratio)

    def test_a_space_that_fits_in_the_trials_is_tried_exhaustively(self, caplog) -> None:
        with caplog.at_level("INFO", logger="drevalpy"):
            _, trials, fits = _tune_mocked(self._spec(self.CATEGORICAL, self.BINARY), 16)

        combinations = {(t.hyperparameters[self.ALPHA], t.hyperparameters[self.L1_RATIO]) for t in trials}
        assert fits == len(trials) == 6
        assert len(combinations) == 6
        assert "6 combinations" in caplog.text

    def test_a_mixed_space_keeps_tpe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import optuna

        samplers = []
        real = optuna.create_study
        monkeypatch.setattr(optuna, "create_study", lambda **kw: samplers.append(kw["sampler"]) or real(**kw))

        _, trials, _ = _tune_mocked(self._spec(self.CATEGORICAL, _ALPHA), 8)

        assert [type(sampler) for sampler in samplers] == [optuna.samplers.TPESampler]
        assert len(trials) == 8

    def test_a_repeated_draw_reuses_its_score_without_training(self) -> None:
        spec = self._spec(self.BINARY, _L1_FIXED)

        with patch.object(tune, "optuna_grid", return_value=None):
            best, trials, fits = _tune_mocked(spec, 6)

        assert fits == len(trials) == 2
        assert {t.hyperparameters[self.ALPHA] for t in trials} == {0.2, 0.8}
        assert best.hyperparameters[self.ALPHA] in {0.2, 0.8}


@pytest.mark.slow
class TestPerDrugFeaturizerFit:
    """Per-drug trials fit the featurizer on the whole training scope, once per distinct fit for the whole run."""

    @staticmethod
    def _spec(log, *, tuned_featurizer: bool):
        register_recording_scaled()
        featurizer = {"name": "recordingScaled", "options": {"log": str(log)}}
        if tuned_featurizer:
            featurizer["hyperparameter_space"] = {
                "transform": {"type": "categorical", "choices": ["arcsinh", "rank"], "default": "arcsinh"}
            }
        config = from_dict({"sample_featurizer": featurizer, "predictor": "singleDrugElasticNet"})
        return ModelSpec("RecordingSingleDrug", config)

    @staticmethod
    def _tune(spec, dataset, n_jobs: int = 1):
        fold = split(dataset, "LPO", n_splits=2)[0]
        best, trials = tune_spec(
            spec,
            dataset,
            fold,
            tuning=Tuning(n_trials=3),
            seed=7,
            tracking=Tracking(),
            response_transformation=RegisteringScaler(),
            n_jobs=n_jobs,
        )
        return fold, best, trials

    def test_every_trial_of_every_drug_shares_one_fold_wide_fit(self, tmp_path, synthetic_dataset) -> None:
        log = tmp_path / "fits.log"

        fold, best, trials = self._tune(self._spec(log, tuned_featurizer=False), synthetic_dataset)

        observed = ~np.isnan(synthetic_dataset.response_matrix)
        training_samples = {str(s) for s in synthetic_dataset.sample_ids[(fold.train.mask & observed).any(axis=1)]}
        assert len(best.drug_hyperparameters) > 1
        assert len(trials) == 3 * len(best.drug_hyperparameters)
        assert fit_lines(log) == [sorted(training_samples)]

    def test_the_featurizer_fits_are_bounded_by_its_distinct_values(self, tmp_path, synthetic_dataset) -> None:
        log = tmp_path / "fits.log"

        _, best, trials = self._tune(self._spec(log, tuned_featurizer=True), synthetic_dataset)

        assert len(trials) > 2
        assert len(fit_lines(log)) <= 2

    def test_n_jobs_changes_neither_the_drug_hyperparameters_nor_the_trial_metrics(
        self, tmp_path, synthetic_dataset
    ) -> None:
        results = {}
        for n_jobs in (1, 2):
            log = tmp_path / f"fits{n_jobs}.log"
            _, best, trials = self._tune(self._spec(log, tuned_featurizer=True), synthetic_dataset, n_jobs)
            trial_rows = [(t.drug_id, t.hyperparameters, t.metrics) for t in trials]
            results[n_jobs] = (best.drug_hyperparameters, repr(trial_rows))
            assert 1 <= len(fit_lines(log)) <= 2

        assert results[1] == results[2]


class TestSpecOverridesUnderTuning:
    """A spec's overrides of a space survive tuning: fixed entries in every trial, tuned entries as trial 0."""

    SPACE = {
        "alpha": {"type": "float", "low": 0.1, "high": 1.0, "default": 0.5},
        "l1_ratio": {"type": "fixed", "default": 0.5},
    }

    @patch.object(DRPModel, "predict", return_value=np.zeros(4))
    @patch.object(DRPModel, "train")
    def test_a_fixed_override_is_kept_in_every_trial_and_a_tuned_override_is_trial_zero(self, train, predict) -> None:
        spec = _elastic_net("oneHot", **self.SPACE).with_hyperparameters({"l1_ratio": 0.9, "alpha": 0.7})

        with _scores(0.3, 0.2, 0.1):
            best, trials = _tune(spec, tuning=Tuning(n_trials=3))

        assert train.call_count == 3
        assert [trial.hyperparameters["predictor.elasticNet.l1_ratio"] for trial in trials] == [0.9] * 3
        assert trials[0].hyperparameters["predictor.elasticNet.alpha"] == 0.7
        assert best.hyperparameters["predictor.elasticNet.l1_ratio"] == 0.9

    @patch.object(DRPModel, "predict", return_value=np.zeros(4))
    @patch.object(DRPModel, "train")
    def test_without_overrides_trial_zero_is_the_space_defaults(self, train, predict) -> None:
        with _scores(0.3, 0.2):
            _, trials = _tune(_elastic_net("oneHot", **self.SPACE), tuning=Tuning(n_trials=2))

        assert trials[0].hyperparameters == {"predictor.elasticNet.alpha": 0.5, "predictor.elasticNet.l1_ratio": 0.5}

    def test_the_trials_fit_the_model_with_the_override(self) -> None:
        spec = _elastic_net("oneHot", **self.SPACE).with_hyperparameters({"l1_ratio": 0.9})
        fitted = []
        real_train = DRPModel.train

        def record(model, *args, **kwargs):
            fitted.append(model._spec.hyperparameters["predictor.elasticNet.l1_ratio"])
            return real_train(model, *args, **kwargs)

        with patch.object(DRPModel, "train", record):
            _tune(spec, tuning=Tuning(n_trials=2))

        assert fitted == [0.9, 0.9]


class TestDefaultsAsTrialZero:
    """The first trial of a study that is not a grid study draws every entry at its default."""

    SPACE = {
        "fixed": {"type": "fixed", "default": 3},
        "int": {"type": "int", "low": 10, "high": 20, "default": 15},
        "float": {"type": "float", "low": 1e-4, "high": 1e-1, "log": True, "default": 1e-3},
        "categorical": {"type": "categorical", "choices": ["linear", "rbf", "poly"], "default": "rbf"},
        "pow2": {"type": "pow2", "low": 3, "high": 8, "default": 64},
    }

    @staticmethod
    def _run(space, n_trials, **kwargs):
        from drevalpy.models.tuning.search_space import draw

        drawn = []

        def objective(trial):
            drawn.append(draw(trial, space))
            return float(len(drawn))

        study = tune._run_study(objective, Tuning(n_trials=n_trials, **kwargs), 7, None, space)
        return study, drawn

    def test_trial_zero_equals_the_defaults_of_every_kind(self) -> None:
        _, drawn = self._run(self.SPACE, 5)

        assert len(drawn) == 5
        assert drawn[0] == {name: spec["default"] for name, spec in self.SPACE.items()}
        assert any(trial != drawn[0] for trial in drawn[1:])

    def test_a_space_with_grid_entries_starts_at_the_defaults_too(self) -> None:
        space = {
            "a": {"type": "int", "low": 1, "high": 100, "log": True, "grid": [2, 8, 32, 64], "default": 8},
            "b": {"type": "float", "low": 0.0, "high": 1.0, "default": 0.25},
        }

        _, drawn = self._run(space, 3)

        assert drawn[0] == {"a": 8, "b": 0.25}

    def test_a_grid_study_still_tries_every_combination_once(self) -> None:
        import optuna

        space = {
            "a": {"type": "categorical", "choices": [1, 2, 3], "default": 2},
            "b": {"type": "categorical", "choices": ["x", "y"], "default": "y"},
        }

        study, drawn = self._run(space, 16)

        assert isinstance(study.sampler, optuna.samplers.GridSampler)
        assert len(drawn) == 6
        assert {(d["a"], d["b"]) for d in drawn} == {(a, b) for a in (1, 2, 3) for b in ("x", "y")}

    def test_a_default_outside_its_range_warns_and_leaves_the_sampler_free(self, caplog) -> None:
        space = {"a": {"type": "int", "low": 1, "high": 5, "default": 9}}

        with caplog.at_level("WARNING", logger="drevalpy"):
            _, drawn = self._run(space, 3)

        assert len(drawn) == 3
        assert "not drawable" in caplog.text
