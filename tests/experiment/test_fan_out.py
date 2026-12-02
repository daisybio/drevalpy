"""Tests for :func:`drevalpy.experiment`: how it resolves, fans out and forwards its arguments.

``fit`` is replaced with a recorder, so these assert the fan-out arithmetic and the kwargs forwarded to it without
training a model; see ``_fakes.py``.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import numpy as np
import pytest

from drevalpy import Tuning, experiment, run, split, synthetic
from drevalpy.data import CurveQuality
from drevalpy.errors import InvalidInputError
from drevalpy.evaluation import Metric
from drevalpy.models import ModelSpec
from drevalpy.models.response_transformation import get_response_transformation
from drevalpy.types.enums import OnError
from drevalpy.types.results import ExperimentResult
from tests.experiment._fakes import (
    RESOLVE_MODULE,
    RUN_MODULE,
    TUNED_KEY,
    FakeDataset,
    run_experiment,
    set_folds,
    set_randomizations,
    spy_randomization,
    stub_spec,
    tunable_stub_spec,
)


class TestDatasetResolution:
    def test_a_dataset_name_is_loaded_and_an_object_is_used_as_is(self, recorder, dataset, monkeypatch) -> None:
        sentinel = FakeDataset(name="CTRPv1", tag="loaded")
        loaded: list[str] = []
        monkeypatch.setattr(RESOLVE_MODULE, "load", lambda name: loaded.append(name) or sentinel)

        run_experiment("A", "CTRPv1")
        assert loaded == ["CTRPv1"]
        assert recorder.datasets == [sentinel, sentinel]

        monkeypatch.setattr(RESOLVE_MODULE, "load", lambda name: pytest.fail("load must not be called"))
        recorder.calls.clear()
        run_experiment("A", dataset)
        assert recorder.datasets == [dataset, dataset]

    def test_several_datasets_are_handed_to_concat_in_order(self, recorder, dataset, monkeypatch) -> None:
        joined = FakeDataset(name="A+B", tag="joined")
        seen: list[list[Any]] = []
        monkeypatch.setattr(RESOLVE_MODULE, "concat", lambda datasets: seen.append(list(datasets)) or joined)
        split_calls: list[Any] = []
        set_folds(monkeypatch, 1, split_calls)

        run_experiment("M", [dataset, "B"], mode="LStO")

        assert seen == [[dataset, "B"]]
        assert recorder.datasets == [joined]
        assert [entry[0] for entry in split_calls] == [joined]

    def test_a_sequence_of_one_is_used_without_concatenation(self, recorder, dataset, monkeypatch) -> None:
        monkeypatch.setattr(RESOLVE_MODULE, "concat", lambda datasets: pytest.fail("concat must not be called"))

        run_experiment("M", [dataset])

        assert recorder.datasets == [dataset, dataset]

    def test_an_empty_sequence_is_rejected(self, recorder) -> None:
        with pytest.raises(InvalidInputError, match="empty sequence"):
            run_experiment("M", [])


class TestModelResolution:
    def test_model_names_are_resolved_to_specs(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 1)

        result = run_experiment(["NaivePredictor", "NaiveDrugMeanPredictor"], dataset)

        assert len(result.models) == 2
        assert result.models[0].model_name == "NaivePredictor"
        assert result.models[1].model_name == "NaiveDrugMeanPredictor"
        assert all(isinstance(args[0], ModelSpec) for args, _ in recorder.calls)


class TestFanOut:
    @pytest.mark.parametrize(("n_models", "n_folds"), [(1, 1), (2, 3), (3, 2)])
    def test_one_run_per_model_and_fold(self, recorder, dataset, monkeypatch, n_models, n_folds) -> None:
        set_folds(monkeypatch, n_folds)

        result = run_experiment([stub_spec(f"Model{i}") for i in range(n_models)], dataset)

        assert len(recorder.calls) == n_models * n_folds
        assert sum(m.n_folds for m in result.models) == n_models * n_folds

    @pytest.mark.parametrize("n_randomizations", [1, 3])
    def test_randomization_adds_one_run_per_randomized_dataset(
        self, recorder, dataset, monkeypatch, n_randomizations
    ) -> None:
        set_folds(monkeypatch, 3)
        set_randomizations(monkeypatch, n_randomizations)

        result = run_experiment([stub_spec("A"), stub_spec("B")], dataset, randomization_modes=["SVRC"])

        expected = 2 * 3 * (1 + n_randomizations)
        assert len(recorder.calls) == expected
        assert sum(len(m.runs) for m in result.models) == expected
        assert sum(m.n_folds for m in result.models) == 2 * 3

    def test_the_original_dataset_runs_before_its_randomized_copies(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 1)
        set_randomizations(monkeypatch, 2)

        run_experiment("A", dataset, randomization_modes=["SVRC"])

        assert [ds.tag for ds in recorder.datasets] == ["original", "random_0", "random_1"]

    def test_no_randomization_mode_adds_nothing(self, recorder, dataset) -> None:
        run_experiment("A", dataset, randomization_modes=[])

        assert len(recorder.calls) == 2

    def test_no_models_is_rejected(self, recorder, dataset) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            run_experiment([], dataset)

    def test_results_are_grouped_by_model_name_and_models_iterate_before_folds(
        self, recorder, dataset, monkeypatch
    ) -> None:
        set_folds(monkeypatch, 2)
        set_randomizations(monkeypatch, 1)

        result = run_experiment([stub_spec("Alpha"), stub_spec("Beta")], dataset, randomization_modes=["SVRC"])

        assert sorted(result.model_names) == ["Alpha", "Beta"]
        assert result.has_randomization
        assert recorder.model_names == ["Alpha"] * 4 + ["Beta"] * 4

    def test_randomization_runs_once_per_model_and_every_fold_reuses_its_datasets(
        self, recorder, dataset, monkeypatch
    ) -> None:
        set_folds(monkeypatch, 3)
        set_randomizations(monkeypatch, 1)
        calls: list[str] = []
        inner = RUN_MODULE.randomization
        monkeypatch.setattr(
            RUN_MODULE, "randomization", lambda model, *a, **k: calls.append(model.name) or inner(model, *a, **k)
        )

        run_experiment([stub_spec("A"), stub_spec("B")], dataset, randomization_modes=["SVRC"])

        assert calls == ["A", "B"]
        first_model = [ds for ds in recorder.datasets[:6] if ds.randomization is not None]
        assert len(first_model) == 3
        assert first_model[0] is first_model[1] is first_model[2]


class TestRobustness:
    @pytest.mark.parametrize("trials", [0, 2, 4])
    def test_trials_multiply_the_fold_count(self, recorder, dataset, monkeypatch, trials) -> None:
        set_folds(monkeypatch, 3)

        run_experiment("A", dataset, robustness_repeats=trials)

        assert len(recorder.calls) == 3 * (1 + trials)
        if trials == 0:
            assert all(fold.robustness_repeat is None for fold in recorder.folds)

    def test_trial_and_fold_indices_are_recorded(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 2)

        result = run_experiment("A", dataset, robustness_repeats=2)

        assert [fold.robustness_repeat for fold in recorder.folds] == [None, 0, 1, None, 0, 1]
        assert [fold.fold_index for fold in recorder.folds] == [0, 0, 0, 1, 1, 1]
        assert result.has_robustness
        assert [r.identity.robustness_repeat for r in result.models[0].runs][:3] == [None, 0, 1]


class TestNormalizationReference:
    @pytest.mark.slow
    @pytest.mark.parametrize("name", ["drug_mean", "drug_tissue_mean", "standard"])
    def test_end_to_end_the_reference_ignores_the_transformation_while_others_move(
        self, synthetic_dataset, name
    ) -> None:
        def predictions(transformation: Any) -> dict[str, np.ndarray]:
            result = experiment(
                [ModelSpec.from_name("NaiveMeanEffectsPredictor"), ModelSpec.from_name("NaivePredictor")],
                synthetic_dataset,
                "LSO",
                tuning=None,
                response_transformation=transformation,
            )
            return {m.model_name: np.concatenate([r.predictions for r in m.runs]) for m in result.models}

        reference = predictions(None)
        transformed = predictions(get_response_transformation(name))

        np.testing.assert_array_equal(transformed["NaiveMeanEffectsPredictor"], reference["NaiveMeanEffectsPredictor"])
        if name == "drug_mean":
            assert not np.allclose(transformed["NaivePredictor"], reference["NaivePredictor"])

    @pytest.mark.slow
    def test_run_and_split_single_aggregate_give_the_same_normalized_metrics(self, synthetic_dataset) -> None:
        models = [ModelSpec.from_name("NaiveMeanEffectsPredictor"), ModelSpec.from_name("NaivePredictor")]
        settings = {"tuning": None, "response_transformation": get_response_transformation("drug_mean")}

        whole = experiment(models, synthetic_dataset, "LSO", n_splits=3, **settings)
        folds = split(synthetic_dataset, "LSO", n_splits=3, seed=42)
        parts = ExperimentResult(
            [run(model, synthetic_dataset, fold, **settings) for model in models for fold in folds]
        )

        def normalized(result: ExperimentResult) -> list[dict[str, float]]:
            return [run.metrics for model in result.normalize().models for run in model.runs]

        assert normalized(parts) == normalized(whole)


class TestForwardedArguments:
    def test_hpo_settings_reach_run(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 1)

        run_experiment("A", dataset, tuning=Tuning(metric=Metric.MSE, n_trials=4, seed=7))

        _, kwargs = recorder.calls[0]
        tuning = kwargs["tuning"]
        assert tuning.metric == Metric.MSE
        assert tuning.n_trials == 4
        assert tuning.seed == 7
        assert kwargs["seed"] == 42
        assert kwargs["response_transformation"] is None
        assert kwargs["wandb_project"] is None
        assert kwargs["n_jobs"] == 1

    def test_wandb_project_and_n_jobs_reach_every_single_call(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 3)

        run_experiment("M", dataset, wandb_project="proj", n_jobs=4)

        assert [kwargs["wandb_project"] for _, kwargs in recorder.calls] == ["proj"] * 3
        assert [kwargs["n_jobs"] for _, kwargs in recorder.calls] == [4] * 3

    def test_the_split_mode_and_quality_rule_reach_split(self, recorder, dataset, monkeypatch) -> None:
        rule = CurveQuality.off()
        split_calls: list[Any] = []
        set_folds(monkeypatch, 1, split_calls)

        run_experiment("M", dataset, mode="LDO", quality=rule)

        assert [(entry[1], entry[3]) for entry in split_calls] == [("LDO", rule)]
        assert inspect.signature(experiment).parameters["quality"].default == CurveQuality()

    def test_n_splits_reaches_split_and_defaults_to_five(self, recorder, dataset, monkeypatch) -> None:
        split_calls: list[Any] = []
        set_folds(monkeypatch, 1, split_calls)

        run_experiment("M", dataset)
        run_experiment("M", dataset, n_splits=3)

        assert [entry[4] for entry in split_calls] == [5, 3]

    def test_the_validation_ratio_reaches_split_and_keeps_its_default(self, recorder, dataset, monkeypatch) -> None:
        split_calls: list[Any] = []
        set_folds(monkeypatch, 1, split_calls)

        run_experiment("M", dataset)
        run_experiment("M", dataset, validation_ratio=0.3)

        assert [entry[5] for entry in split_calls] == [0.1, 0.3]
        assert inspect.signature(split).parameters["validation_ratio"].default == 0.1

    @pytest.mark.slow
    def test_end_to_end_n_splits_sets_the_runs_per_model(self) -> None:
        result = experiment(
            [ModelSpec.from_name("NaiveMeanEffectsPredictor")],
            synthetic(),
            "LPO",
            n_splits=2,
            tuning=None,
        )

        assert [m.n_folds for m in result.models] == [2]

    @pytest.mark.slow
    def test_fewer_than_two_splits_fail_in_the_splitter(self) -> None:
        with pytest.raises(ValueError, match="n_splits=2 or more"):
            experiment([ModelSpec.from_name("NaiveMeanEffectsPredictor")], synthetic(), "LPO", n_splits=1)

    def test_the_randomization_type_and_seed_reach_randomization(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 1)
        seen = spy_randomization(monkeypatch)

        run_experiment("A", dataset, randomization_modes=["SVRC", "SVRD"], randomization_type="invariant")
        run_experiment("A", dataset, randomization_modes=["SVRC"], seed=17)

        assert seen[0] == {
            "model": "A",
            "modes": ["SVRC", "SVRD"],
            "randomization_type": "invariant",
            "seed": 42,
        }
        assert seen[1]["seed"] == 17

    def test_the_seed_drives_split_and_randomization(self, recorder, dataset, monkeypatch) -> None:
        split_calls: list[Any] = []
        set_folds(monkeypatch, 1, split_calls)
        seen = spy_randomization(monkeypatch)

        run_experiment("A", dataset, randomization_modes=["SVRC"], seed=5)
        run_experiment("A", dataset, randomization_modes=["SVRC"], seed=7)

        assert [entry[2] for entry in split_calls] == [5, 7]
        assert [entry["seed"] for entry in seen] == [5, 7]
        _, kwargs = recorder.calls[0]
        assert kwargs["seed"] == 5
        assert kwargs["tuning"] is None

    @pytest.mark.parametrize("n_jobs", [0, -3])
    def test_an_unusable_n_jobs_is_rejected_before_anything_runs(self, recorder, dataset, n_jobs) -> None:
        with pytest.raises(InvalidInputError, match="n_jobs"):
            run_experiment("A", dataset, n_jobs=n_jobs)

        assert recorder.calls == []


class TestModeSupport:
    def test_a_single_drug_model_under_ldo_is_rejected_before_the_dataset_is_split(
        self, recorder, dataset, monkeypatch
    ) -> None:
        monkeypatch.setattr(RUN_MODULE, "split", lambda *args, **kwargs: pytest.fail("split must not be called"))
        models = [stub_spec("A"), ModelSpec.from_name("SingleDrugElasticNet")]

        with pytest.raises(InvalidInputError, match="single-drug model"):
            run_experiment(models, dataset, mode="LDO", on_error=OnError.RECORD)

        assert recorder.calls == []


class TestStressTestHyperparameters:
    def test_original_runs_tune_and_every_stress_test_run_reuses_its_folds_values(
        self, recorder, dataset, monkeypatch
    ) -> None:
        set_folds(monkeypatch, 2)
        set_randomizations(monkeypatch, 1)

        result = run_experiment(
            [tunable_stub_spec("A")], dataset, tuning=Tuning(), randomization_modes=["SVRC"], robustness_repeats=1
        )

        seen = [
            (
                fold.fold_index,
                fold.robustness_repeat,
                ds.tag,
                kwargs["tuning"] is not None,
                spec.hyperparameters[TUNED_KEY],
            )
            for (spec, ds, fold), kwargs in recorder.calls
        ]
        default = tunable_stub_spec("A").hyperparameters[TUNED_KEY]
        assert seen == [
            (0, None, "original", True, default),
            (0, None, "random_0", False, 0),
            (0, 0, "original", False, 0),
            (0, 0, "random_0", False, 0),
            (1, None, "original", True, default),
            (1, None, "random_0", False, 1),
            (1, 0, "original", False, 1),
            (1, 0, "random_0", False, 1),
        ]
        assert [run.best_hyperparameters[TUNED_KEY] for run in result.models[0].runs] == [0] * 4 + [1] * 4

    def test_the_stress_test_runs_of_a_failed_original_run_are_failures(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 2)
        set_randomizations(monkeypatch, 1)
        recorder.fail_when = lambda model, ds, fold: fold.fold_index == 0

        result = run_experiment("A", dataset, randomization_modes=["SVRC"], robustness_repeats=1)

        assert [fold.fold_index for fold in recorder.folds] == [0, 1, 1, 1, 1]
        failures = [
            (f.identity.fold_index, f.identity.randomization_key, f.identity.robustness_repeat, f.error_type)
            for f in result.failures
        ]
        view = ("SVRC", "view_0")
        assert failures == [
            (0, None, None, "RuntimeError"),
            (0, view, None, "OriginalRunFailedError"),
            (0, None, 0, "OriginalRunFailedError"),
            (0, view, 0, "OriginalRunFailedError"),
        ]
        assert "original run of fold 0 failed" in result.failures[1].message
        assert len(result.models[0].runs) == 4

    @pytest.mark.slow
    def test_end_to_end_only_the_original_runs_tune(self, synthetic_dataset, monkeypatch) -> None:
        fit_module = importlib.import_module("drevalpy.execution._fit")
        real_tune = fit_module.hpam_tune
        tuned: list[tuple[int, Any, Any]] = []

        def counting_tune(spec, dataset, fold, **kwargs):
            if kwargs["tuning"]:
                tuned.append(
                    (
                        fold.fold_index,
                        dataset.randomization,
                        fold.robustness_repeat,
                    )
                )
            return real_tune(spec, dataset, fold, **kwargs)

        monkeypatch.setattr(fit_module, "hpam_tune", counting_tune)

        result = experiment(
            [ModelSpec.from_name("Ridge")],
            synthetic_dataset,
            "LSO",
            n_splits=2,
            tuning=Tuning(n_trials=2),
            randomization_modes=["SVRC"],
            robustness_repeats=1,
        )

        assert tuned == [(0, None, None), (1, None, None)]
        runs = result.models[0].runs
        assert len(runs) == 8
        for run_result in runs:
            original = next(
                r
                for r in runs
                if r.identity.fold_index == run_result.identity.fold_index
                and r.identity.randomization is None
                and r.identity.robustness_repeat is None
            )
            assert run_result.best_hyperparameters == original.best_hyperparameters
            assert (run_result.trials is None) == (run_result is not original)
