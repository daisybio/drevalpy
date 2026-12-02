"""Tests for resuming :func:`drevalpy.experiment` from the results of an earlier call."""

from __future__ import annotations

import json
from typing import Any

import pytest

from drevalpy import Tuning, experiment
from drevalpy.errors import OutputDirectoryConflictError
from drevalpy.models import ModelSpec
from drevalpy.models.response_transformation import get_response_transformation
from drevalpy.types import Fold
from drevalpy.types.enums import OnError
from drevalpy.types.results import ExperimentResult
from drevalpy.types.results.failure import ExperimentFailedError
from tests.experiment._fakes import RUN_MODULE, SINGLE_RUN_MODULE, FakeDataset, run_experiment, set_randomizations


class TestResume:
    """With ``output_dir`` every run is saved when it finishes, and a rerun loads it instead of fitting it."""

    @staticmethod
    def _stress_run(data: Any, directory: Any, **kwargs: Any) -> ExperimentResult:

        return run_experiment(
            "A",
            data,
            tuning=Tuning(),
            randomization_modes=["SVRC"],
            robustness_repeats=1,
            output_dir=str(directory),
            **kwargs,
        )

    def test_a_second_run_with_the_same_settings_fits_nothing(self, recorder, dataset, monkeypatch, tmp_path) -> None:
        set_randomizations(monkeypatch, 1)
        first = self._stress_run(dataset, tmp_path)
        recorder.calls.clear()

        second = self._stress_run(dataset, tmp_path, n_jobs=4, wandb_project="other", on_error=OnError.RAISE)

        assert recorder.calls == []
        assert [r.identity for r in second.models[0].runs] == [r.identity for r in first.models[0].runs]
        assert [r.best_hyperparameters for r in second.models[0].runs] == [
            r.best_hyperparameters for r in first.models[0].runs
        ]
        assert ExperimentResult.load(tmp_path).models[0].n_folds == 2

    @pytest.mark.parametrize("error", [KeyboardInterrupt(), ValueError("killed")], ids=["interrupt", "raise"])
    def test_after_a_kill_a_rerun_fits_only_the_missing_runs(
        self, recorder, dataset, monkeypatch, tmp_path, error: BaseException
    ) -> None:
        set_randomizations(monkeypatch, 1)
        recorder.fail_when = lambda model, ds, fold: len(recorder.calls) == 3
        recorder.error = error
        with pytest.raises(type(error)):
            self._stress_run(dataset, tmp_path, on_error=OnError.RAISE)
        recorder.calls.clear()
        recorder.fail_when = lambda model, ds, fold: False

        result = self._stress_run(dataset, tmp_path)

        seen = [
            (fold.fold_index, fold.robustness_repeat, ds.tag, kwargs["tuning"] is not None)
            for (_, ds, fold), kwargs in recorder.calls
        ]
        assert seen == [
            (0, 0, "original", False),
            (0, 0, "random_0", False),
            (1, None, "original", True),
            (1, None, "random_0", False),
            (1, 0, "original", False),
            (1, 0, "random_0", False),
        ]
        assert len(result.models[0].runs) == 8

    def test_failures_are_not_saved_so_a_rerun_retries_them(self, recorder, dataset, tmp_path) -> None:
        recorder.fail_when = lambda model, ds, fold: fold.fold_index == 1
        run_experiment("A", dataset, output_dir=str(tmp_path))
        assert (tmp_path / "failures.json").exists()
        recorder.calls.clear()
        recorder.fail_when = lambda model, ds, fold: False

        result = run_experiment("A", dataset, output_dir=str(tmp_path))

        assert [fold.fold_index for fold in recorder.folds] == [1]
        assert result.failures == ()
        assert not (tmp_path / "failures.json").exists()

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param({"seed": 7}, id="seed"),
            pytest.param({"mode": "LPO"}, id="split-mode"),
            pytest.param({"tuning": Tuning()}, id="tuning"),
            pytest.param({"robustness_repeats": 1}, id="robustness"),
            pytest.param({"validation_ratio": 0.3}, id="validation-ratio"),
            pytest.param({"response_transformation": get_response_transformation("standard")}, id="transformation"),
        ],
    )
    def test_other_settings_raise_and_overwrite_deletes_and_reruns(
        self, recorder, dataset, tmp_path, change: dict[str, Any]
    ) -> None:
        run_experiment("A", dataset, output_dir=str(tmp_path))
        recorder.calls.clear()

        with pytest.raises(OutputDirectoryConflictError, match="--overwrite"):
            run_experiment("A", dataset, output_dir=str(tmp_path), **change)
        assert recorder.calls == []

        result = run_experiment("A", dataset, output_dir=str(tmp_path), overwrite=True, **change)

        assert len(recorder.calls) == len(result.models[0].runs)
        assert len(list(tmp_path.rglob("*.npz"))) == len(result.models[0].runs)

    def test_another_dataset_name_measure_or_model_raises(self, recorder, dataset, tmp_path) -> None:
        run_experiment("A", dataset, output_dir=str(tmp_path))
        other_measure = FakeDataset()
        other_measure.measure = "AUC"

        for model, data in [("A", FakeDataset(name="other")), ("A", other_measure), ("B", dataset)]:
            with pytest.raises(OutputDirectoryConflictError, match="other settings"):
                run_experiment(model, data, output_dir=str(tmp_path))

    def test_a_run_that_crashed_before_any_run_finished_is_started_again(
        self, recorder, dataset, monkeypatch, tmp_path
    ) -> None:
        def broken_split(*args: Any, **kwargs: Any) -> list[Fold]:
            raise ValueError("n_splits=2 or more")

        real_split = RUN_MODULE.split
        monkeypatch.setattr(RUN_MODULE, "split", broken_split)
        with pytest.raises(ValueError, match="n_splits"):
            run_experiment("A", dataset, n_splits=1, output_dir=str(tmp_path))
        monkeypatch.setattr(RUN_MODULE, "split", real_split)

        result = run_experiment("A", dataset, n_splits=2, output_dir=str(tmp_path))

        assert len(result.models[0].runs) == 2
        assert json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))["settings"]["n_splits"] == 2

    def test_a_run_whose_every_run_failed_saves_the_failures_and_is_started_again(
        self, recorder, dataset, tmp_path
    ) -> None:
        recorder.fail_when = lambda model, ds, fold: True
        with pytest.raises(ExperimentFailedError):
            run_experiment("A", dataset, output_dir=str(tmp_path))
        assert len(json.loads((tmp_path / "failures.json").read_text(encoding="utf-8"))) == 2
        recorder.fail_when = lambda model, ds, fold: False

        result = run_experiment("A", dataset, seed=7, output_dir=str(tmp_path))

        assert len(result.models[0].runs) == 2
        assert not (tmp_path / "failures.json").exists()

    @pytest.mark.parametrize("overwrite", [False, True])
    def test_a_directory_of_other_files_is_refused_and_kept(self, recorder, dataset, tmp_path, overwrite) -> None:
        (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")

        with pytest.raises(OutputDirectoryConflictError, match="empty or new directory"):
            run_experiment("A", dataset, output_dir=str(tmp_path), overwrite=overwrite)

        assert recorder.calls == []
        assert sorted(entry.name for entry in tmp_path.iterdir()) == ["notes.txt"]

    @pytest.mark.slow
    def test_end_to_end_a_rerun_loads_every_run(self, synthetic_dataset, monkeypatch, tmp_path) -> None:
        fits: list[Any] = []
        real_fit = SINGLE_RUN_MODULE.fit
        monkeypatch.setattr(
            SINGLE_RUN_MODULE, "fit", lambda *args, **kwargs: fits.append(args) or real_fit(*args, **kwargs)
        )

        def run_experiment() -> ExperimentResult:
            return experiment(
                [ModelSpec.from_name("Ridge")],
                synthetic_dataset,
                "LSO",
                n_splits=2,
                tuning=Tuning(n_trials=2),
                randomization_modes=["SVRC"],
                robustness_repeats=1,
                output_dir=str(tmp_path),
            )

        first = run_experiment()
        n_fits = len(fits)
        second = run_experiment()

        assert n_fits == len(first.models[0].runs) == 8
        assert len(fits) == n_fits
        assert [r.metrics for r in second.models[0].runs] == [r.metrics for r in first.models[0].runs]
