"""Experiment-level result: guards, capabilities, persistence and load logging."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from upath import UPath

from drevalpy.errors import InvalidInputError
from drevalpy.evaluation import Metric
from drevalpy.evaluation._scoring import run_per_group_score
from drevalpy.types.results._store import run_filename
from drevalpy.types.results.experiment import ExperimentResult, _run_array_bytes
from drevalpy.types.results.run import _intern_ids
from tests.synthetic import REFERENCE_MODEL, make_experiment_result, make_run_failure, make_run_result
from tests.synthetic.results import make_trial_result


class TestConstruction:
    def test_rejects_an_empty_run_list(self) -> None:
        with pytest.raises(InvalidInputError, match="must not be empty"):
            ExperimentResult([])

    @pytest.mark.parametrize(
        ("kwargs_a", "kwargs_b", "message"),
        [
            ({"dataset_name": "GDSC1"}, {"dataset_name": "CTRPv2"}, "same dataset_name"),
            ({"model_name": "A", "split_mode": "LPO"}, {"model_name": "B", "split_mode": "LSO"}, "same split_mode"),
        ],
    )
    def test_rejects_mixed_runs(self, kwargs_a: dict, kwargs_b: dict, message: str) -> None:
        with pytest.raises(InvalidInputError, match=message):
            ExperimentResult([make_run_result(**kwargs_a), make_run_result(**kwargs_b)])

    def test_blank_split_modes_are_ignored_by_the_consistency_check(self) -> None:
        runs = [make_run_result(model_name="A", split_mode="LPO"), make_run_result(model_name="B", split_mode="")]

        assert ExperimentResult(runs).split_mode == "LPO"
        assert ExperimentResult([make_run_result(split_mode="")]).split_mode == ""

    def test_groups_runs_by_model_name(self) -> None:
        runs = [
            make_run_result(model_name="A", fold_index=0),
            make_run_result(model_name="A", fold_index=1),
            make_run_result(model_name="B", fold_index=0),
        ]

        result = ExperimentResult(runs)

        assert result.model_names == ["A", "B"]
        assert [m.n_folds for m in result.models] == [2, 1]
        assert (result.n_models, result.max_folds, result.normalized_by) == (2, 2, None)
        assert {m.dataset_name for m in result.models} == {"SyntheticDataset"}


def test_capabilities_are_absent_by_default_and_detected_from_the_data() -> None:
    plain = make_experiment_result(n_models=2, n_folds=1)

    assert (plain.has_randomization, plain.has_robustness) == (False, False)
    assert make_experiment_result(n_models=2, n_folds=1, with_randomization=True).has_randomization is True
    assert make_experiment_result(n_models=2, n_folds=1, with_robustness=True).has_robustness is True


def test_ranked_runs_are_the_ordinary_runs_of_every_model_plus_the_reference_runs() -> None:
    plain = make_experiment_result(n_models=3, n_folds=2, with_randomization=True)
    normalized = make_experiment_result(n_models=3, n_folds=2).normalize()

    assert plain.n_ranked_models == plain.n_models == 3
    assert plain.ordinary_runs == [run for model in plain.models for run in model.select_runs()]
    assert len(plain.ordinary_runs) < sum(len(model.runs) for model in plain.models)
    assert plain.ranked_runs == plain.ordinary_runs
    assert normalized.n_ranked_models == normalized.n_models + 1
    assert normalized.ranked_runs[-len(normalized.reference_runs) :] == list(normalized.reference_runs)


class TestPersistence:
    def test_save_writes_one_directory_per_model_and_only_the_metadata_the_runs_cannot_give(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "experiment"

        experiment = make_experiment_result(n_models=2, n_folds=1, split_mode="LDO")
        experiment.save(directory)
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))

        for model in experiment.models:
            assert (directory / model.model_name / run_filename(model.runs[0].identity)).is_file()
        assert not (directory / "ElasticNet" / "metadata.json").exists()
        assert meta == {"normalized_by": None, "models": [REFERENCE_MODEL, "ElasticNet"]}

    @pytest.mark.parametrize("normalize", [False, True], ids=["raw", "normalized"])
    def test_round_trip_preserves_structure(self, tmp_path, normalize: bool) -> None:
        experiment = make_experiment_result(n_models=3, n_folds=2)
        if normalize:
            experiment = experiment.normalize()

        experiment.save(UPath(tmp_path) / "experiment")
        loaded = ExperimentResult.load(str(UPath(tmp_path) / "experiment"))

        assert loaded.model_names == experiment.model_names
        assert loaded.max_folds == 2
        assert loaded.split_mode == experiment.split_mode
        assert loaded.normalized_by == experiment.normalized_by

    def test_spec_names_get_portable_unique_directories(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "experiment"
        names = ["pca[gene_expression]:fingerprints:ridge", "pca[gene_expression]_fingerprints_ridge"]
        ExperimentResult([make_run_result(model_name=name) for name in names]).save(directory)

        assert sorted(path.name for path in directory.iterdir() if path.is_dir()) == [names[1], f"{names[1]}-2"]
        assert ExperimentResult.load(directory).model_names == names

    def test_round_trip_keeps_every_stress_test_run_in_run_order(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "experiment"
        runs = [
            make_run_result(
                model_name=name,
                fold_index=fold_index,
                seed=len(name) + fold_index,
                robustness_repeat=repeat,
                randomization=randomization,
            )
            for name in ["A", "B"]
            for fold_index in range(2)
            for repeat in [None, 0]
            for randomization in [None, ("SVRC", "gene_expression")]
        ]
        experiment = ExperimentResult(runs)

        experiment.save(directory)
        loaded = ExperimentResult.load(directory)

        assert len(list(directory.rglob("*.npz"))) == len(runs)
        for saved, read in zip(experiment.models, loaded.models, strict=True):
            assert [run.identity for run in read.runs] == [run.identity for run in saved.runs]
            for saved_run, read_run in zip(saved.runs, read.runs, strict=True):
                np.testing.assert_array_equal(read_run.predictions, saved_run.predictions)

    def test_saving_again_rewrites_the_same_files(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "experiment"
        experiment = make_experiment_result(n_models=1, n_folds=2)

        experiment.save(directory)
        before = sorted(path.name for path in directory.rglob("*.npz"))
        experiment.save(directory)

        assert sorted(path.name for path in directory.rglob("*.npz")) == before
        assert len(before) == 2

    def test_a_listed_model_without_runs_on_disk_is_left_out(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "experiment"
        make_experiment_result(n_models=2, n_folds=1).save(directory)
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        meta["models"].append("NeverFinished")
        (directory / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

        assert ExperimentResult.load(directory).model_names == [REFERENCE_MODEL, "ElasticNet"]

    def test_the_dataset_and_split_mode_are_those_of_the_loaded_runs(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "experiment"
        make_experiment_result(n_models=2, n_folds=1, dataset_name="GDSC1", split_mode="LTO").save(directory)

        loaded = ExperimentResult.load(directory)

        assert (loaded.dataset_name, loaded.split_mode) == ("GDSC1", "LTO")


class TestFailures:
    FAILURES = (
        make_run_failure("B", 1, None, None, "ValueError", "boom"),
        make_run_failure("B", 0, ("SVRC", "gene_expression"), 2, "KeyError", "'gene'"),
    )

    def test_failures_are_kept_validated_normalized_and_round_tripped(self, tmp_path) -> None:
        assert ExperimentResult([make_run_result()]).failures == ()
        assert ExperimentResult([make_run_result()], list(self.FAILURES)).failures == self.FAILURES
        with pytest.raises(InvalidInputError, match="must not be empty"):
            ExperimentResult([], self.FAILURES)

        clean = UPath(tmp_path) / "clean"
        make_experiment_result(n_models=1, n_folds=1).save(clean)
        assert not (clean / "failures.json").exists()
        assert ExperimentResult.load(clean).failures == ()

        directory = UPath(tmp_path) / "experiment"
        ExperimentResult([make_run_result()], self.FAILURES).save(directory)
        assert ExperimentResult.load(directory).failures == self.FAILURES

        experiment = make_experiment_result(n_models=2, n_folds=1)
        experiment.failures = self.FAILURES
        assert experiment.normalize().failures == self.FAILURES

    def test_saving_without_failures_removes_a_stale_failures_file(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "experiment"
        ExperimentResult([make_run_result()], self.FAILURES).save(directory)

        ExperimentResult([make_run_result()]).save(directory)

        assert not (directory / "failures.json").exists()
        assert ExperimentResult.load(directory).failures == ()


class TestTrialSkipping:
    def test_trials_are_loaded_by_default_and_can_be_skipped(self, tmp_path) -> None:
        directory = UPath(tmp_path) / "experiment"
        experiment = make_experiment_result(n_models=2, n_folds=1)
        for model in experiment.models:
            for run in model.runs:
                run.trials = [make_trial_result()]
        experiment.save(directory)

        with_trials = ExperimentResult.load(directory)
        without = ExperimentResult.load(directory, with_trials=False)

        assert all(run.trials for model in with_trials.models for run in model.runs)
        assert all(run.trials is None for model in without.models for run in model.runs)
        assert without.model_names == [REFERENCE_MODEL, "ElasticNet"]


class TestLoadLogging:
    def test_reports_models_runs_rows_and_bytes(self, tmp_path, caplog) -> None:
        directory = UPath(tmp_path) / "experiment"
        make_experiment_result(n_models=2, n_folds=2, n_pairs=20).save(directory)

        with caplog.at_level(logging.INFO, logger="drevalpy.types.results.experiment"):
            ExperimentResult.load(directory)
            ExperimentResult.load(directory, with_trials=False)

        loaded, skipped = (record.getMessage() for record in caplog.records[-2:])
        for fragment in ("2 models", "4 runs", "80 prediction rows", "GB of arrays", "trials loaded"):
            assert fragment in loaded
        assert "trials skipped" in skipped

    def test_byte_total_counts_trial_predictions_and_interned_strings(self) -> None:
        run = make_run_result(n_pairs=8)
        without = _run_array_bytes(run)
        run.trials = [make_trial_result(1000)]
        assert _run_array_bytes(run) > without

        run = make_run_result(n_pairs=8)
        run.sample_ids = _intern_ids(run.sample_ids)
        run.drug_ids = _intern_ids(run.drug_ids)
        assert _run_array_bytes(run) > run.predictions.nbytes + run.ground_truth.nbytes


def test_repr_reports_metadata_and_per_model_metrics() -> None:
    assert "Split mode: LSO" in repr(make_experiment_result(n_models=2, n_folds=2, split_mode="LSO"))
    lines = repr(
        ExperimentResult(
            [make_run_result(model_name="A", metrics={"MSE": 0.5}), make_run_result(model_name="B", metrics={})]
        )
    ).splitlines()
    assert "        A (1 folds): MSE=0.5000" in lines
    assert "        B (1 folds): no metrics" in lines


class TestNormalize:
    """``ExperimentResult.normalize``: every run normalized against the reference model's run of its fold."""

    def test_subtracts_the_reference_and_drops_it(self) -> None:
        experiment = make_experiment_result(n_models=3, n_folds=2, split_mode="LSO")
        reference, other = experiment.models[:2]

        normalized = experiment.normalize()
        run = normalized.models[0].runs[1]

        assert REFERENCE_MODEL not in normalized.model_names
        assert (normalized.n_models, normalized.normalized_by) == (2, REFERENCE_MODEL)
        np.testing.assert_allclose(run.predictions, other.runs[1].predictions - reference.runs[1].predictions)
        np.testing.assert_allclose(run.ground_truth, other.runs[1].ground_truth - reference.runs[1].predictions)
        assert (run.identity.fold_id, run.identity.fold_index, run.identity.split_mode) == ("fold_1", 1, "LSO")
        assert set(run.metrics) == set(Metric)

    def test_keeps_the_unnormalized_metrics_of_every_run(self) -> None:
        experiment = make_experiment_result(n_models=2, n_folds=1)
        other = experiment.models[1].runs[0]

        run = experiment.normalize().models[0].runs[0]

        assert run.raw_metrics == other.metrics
        assert run.metrics != other.metrics
        assert run.raw_per_drug_pearson == pytest.approx(run_per_group_score(other, "drug", "Pearson"))

    def test_summarizes_the_reference_runs_without_their_arrays(self) -> None:
        experiment = make_experiment_result(n_models=3, n_folds=2)
        normalized = experiment.normalize()

        assert [run.identity.model_name for run in normalized.reference_runs] == [REFERENCE_MODEL] * 2
        summary = normalized.reference_runs[0]
        assert summary.raw_metrics == experiment.models[0].runs[0].metrics
        assert summary.metrics["Pearson"] == 0.0
        assert (summary.predictions.size, summary.sample_ids.size, summary.trials) == (0, 0, None)
        assert experiment.reference_runs == ()

    def test_rejects_a_second_normalization(self) -> None:
        with pytest.raises(ValueError, match="Already normalized"):
            make_experiment_result(n_models=2, n_folds=1).normalize().normalize()

    def test_rejects_an_unknown_reference_model(self) -> None:
        with pytest.raises(ValueError, match="not found"):
            make_experiment_result(n_models=2, n_folds=1).normalize(reference_model="NotAModel")

    def test_rejects_a_fold_without_a_reference_run(self) -> None:
        reference = make_run_result(model_name=REFERENCE_MODEL, fold_index=0)
        other = make_run_result(model_name="ElasticNet", fold_index=1)

        with pytest.raises(ValueError, match="No reference run"):
            ExperimentResult([reference, other]).normalize()

    def test_accepts_an_explicit_reference_model(self) -> None:
        normalized = make_experiment_result(n_models=3, n_folds=1).normalize(reference_model="ElasticNet")

        assert normalized.normalized_by == "ElasticNet"
        assert "ElasticNet" not in normalized.model_names

    def test_randomized_variants_normalize_against_the_ordinary_reference(self) -> None:
        ordinary = make_run_result(model_name=REFERENCE_MODEL, fold_index=0)
        randomized_reference = make_run_result(
            model_name=REFERENCE_MODEL, fold_index=0, randomization=("SVRC", "gene_expression")
        )
        other = make_run_result(model_name="ElasticNet", fold_index=0)
        randomized = make_run_result(model_name="ElasticNet", fold_index=0, randomization=("SVRC", "gene_expression"))

        normalized = ExperimentResult([randomized_reference, other, ordinary]).normalize()
        np.testing.assert_allclose(normalized.models[0].runs[0].predictions, other.predictions - ordinary.predictions)

        run = randomized.normalized_against(ordinary)
        np.testing.assert_allclose(run.predictions, randomized.predictions - ordinary.predictions)

    def test_normalization_is_independent_of_reference_run_order(self) -> None:
        runs = {
            (name, fold): make_run_result(model_name=name, fold_index=fold)
            for name in (REFERENCE_MODEL, "ElasticNet")
            for fold in (0, 1)
        }
        keys = list(runs)

        first = ExperimentResult([runs[k] for k in keys]).normalize()
        second = ExperimentResult([runs[k] for k in reversed(keys)]).normalize()

        assert {run.identity.fold_key: run.identity for run in first.models[0].runs} == {
            run.identity.fold_key: run.identity for run in second.models[0].runs
        }

    def test_rejects_duplicate_ordinary_reference_runs_for_one_fold(self) -> None:
        runs = [
            make_run_result(model_name=REFERENCE_MODEL, fold_index=0),
            make_run_result(model_name=REFERENCE_MODEL, fold_index=0),
            make_run_result(model_name="ElasticNet", fold_index=0),
        ]

        with pytest.raises(ValueError, match="Duplicate ordinary reference"):
            ExperimentResult(runs).normalize()
