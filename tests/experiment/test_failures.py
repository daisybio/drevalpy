"""Tests for how :func:`drevalpy.experiment` records, raises and reports the runs that fail."""

from __future__ import annotations

import pytest

from drevalpy.types.enums import OnError
from drevalpy.types.results import ExperimentResult
from drevalpy.types.results.failure import ExperimentFailedError
from tests.experiment._fakes import broken_randomization, run_experiment, set_folds, set_randomizations, stub_spec


class TestFailures:
    def test_one_failing_fold_is_recorded_and_the_other_runs_survive(
        self, recorder, dataset, monkeypatch, caplog
    ) -> None:
        set_folds(monkeypatch, 3)
        recorder.fail_when = lambda model, ds, fold: fold.fold_index == 1

        with caplog.at_level("WARNING"):
            result = run_experiment("A", dataset)

        assert [r.identity.fold_index for r in result.models[0].runs] == [0, 2]
        assert [(f.identity.model_name, f.identity.fold_index, f.error_type, f.message) for f in result.failures] == [
            ("A", 1, "RuntimeError", "boom")
        ]
        assert any("A fold 1" in message and "boom" in message for message in caplog.messages)

    def test_a_failing_model_does_not_stop_the_others(self, recorder, dataset) -> None:
        recorder.fail_when = lambda model, ds, fold: model.name == "Bad"

        result = run_experiment([stub_spec("Bad"), stub_spec("Good")], dataset)

        assert result.model_names == ["Good"]
        assert [(f.identity.model_name, f.identity.fold_index) for f in result.failures] == [("Bad", 0), ("Bad", 1)]

    def test_failed_randomized_and_robustness_runs_record_their_identity(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 1)
        set_randomizations(monkeypatch, 1)
        recorder.fail_when = lambda model, ds, fold: ds.randomization is not None or fold.robustness_repeat == 1

        result = run_experiment("A", dataset, randomization_modes=["SVRC"], robustness_repeats=2)

        view = ("SVRC", "view_0")
        assert {(f.identity.randomization_key, f.identity.robustness_repeat) for f in result.failures} == {
            (view, None),
            (view, 0),
            (view, 1),
            (None, 1),
        }

    def test_a_randomization_that_fails_is_recorded_per_fold_and_the_original_runs_stay(
        self, recorder, dataset, monkeypatch
    ) -> None:
        broken_randomization(monkeypatch)

        result = run_experiment("A", dataset, randomization_modes=["SVRC"])

        assert [(f.identity.fold_index, f.error_type) for f in result.failures] == [(0, "KeyError"), (1, "KeyError")]
        assert len(result.models[0].runs) == 2

    def test_a_randomization_that_fails_is_recorded_for_every_robustness_fold_too(
        self, recorder, dataset, monkeypatch
    ) -> None:
        broken_randomization(monkeypatch)

        result = run_experiment("A", dataset, randomization_modes=["SVRC"], robustness_repeats=1)

        assert [(f.identity.fold_index, f.identity.robustness_repeat) for f in result.failures] == [
            (0, None),
            (0, 0),
            (1, None),
            (1, 0),
        ]

    def test_every_run_failing_raises_with_the_failures(self, recorder, dataset) -> None:
        recorder.fail_when = lambda model, ds, fold: True

        with pytest.raises(ExperimentFailedError) as caught:
            run_experiment("A", dataset)

        assert [f.identity.fold_index for f in caught.value.failures] == [0, 1]

    def test_on_error_raise_reraises_the_first_error(self, recorder, dataset, monkeypatch) -> None:
        set_folds(monkeypatch, 3)
        recorder.fail_when = lambda model, ds, fold: fold.fold_index == 1
        recorder.error = ValueError("first")

        with pytest.raises(ValueError, match="first"):
            run_experiment("A", dataset, on_error="raise")

        assert len(recorder.calls) == 2

    def test_on_error_raise_also_reraises_a_randomization_error(self, recorder, dataset, monkeypatch) -> None:
        broken_randomization(monkeypatch)

        with pytest.raises(KeyError):
            run_experiment("A", dataset, randomization_modes=["SVRC"], on_error=OnError.RAISE)

    def test_a_keyboard_interrupt_propagates(self, recorder, dataset) -> None:
        recorder.fail_when = lambda model, ds, fold: True
        recorder.error = KeyboardInterrupt()

        with pytest.raises(KeyboardInterrupt):
            run_experiment("A", dataset)

        assert len(recorder.calls) == 1

    def test_an_unknown_on_error_is_rejected(self, recorder, dataset) -> None:
        with pytest.raises(ValueError, match="'ignore' is not a valid OnError"):
            run_experiment("A", dataset, on_error="ignore")

    def test_an_unknown_randomization_mode_is_rejected(self, recorder, dataset) -> None:
        with pytest.raises(ValueError, match="'SVXX' is not a valid RandomizationMode"):
            run_experiment("A", dataset, randomization_modes=["SVXX"])

    def test_failures_round_trip_through_save_and_load(self, recorder, dataset, tmp_path) -> None:
        assert run_experiment("A", dataset).failures == ()
        recorder.fail_when = lambda model, ds, fold: fold.fold_index == 1
        result = run_experiment("A", dataset)

        result.save(tmp_path)

        assert (tmp_path / "failures.json").exists()
        assert ExperimentResult.load(tmp_path).failures == result.failures
