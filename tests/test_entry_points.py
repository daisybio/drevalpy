"""The steps of a pipeline, run one by one, give the runs of ``drevalpy.experiment``.

``experiment`` calls the public steps in the order a pipeline runs them as jobs, so the same experiment run as separate
Python calls, or as separate CLI commands that pass files, gives bit-identical predictions, best hyperparameters and
metrics. The experiment is tuned, so this includes the hand-over of the best hyperparameters to the stress tests.
"""

from __future__ import annotations

import numpy as np
import pytest
from upath import UPath

import drevalpy
from drevalpy import ModelSpec, Tuning
from drevalpy.cli.main import app
from drevalpy.types.results import ExperimentResult, RunResult
from tests.cli._helpers import make_runner

pytestmark = pytest.mark.slow

MODELS = ["NaiveMeanEffectsPredictor", "ElasticNet"]
TUNING = Tuning(n_trials=2)


def _key(run: RunResult) -> tuple[str, int, int | None, tuple[str, str] | None]:
    identity = run.identity
    return identity.model_name, identity.fold_index, identity.robustness_repeat, identity.randomization_key


def _runs(experiment: ExperimentResult) -> dict[tuple[str, int, int | None, tuple[str, str] | None], RunResult]:
    return {_key(run): run for model in experiment.models for run in model.runs}


def _assert_same_runs(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for key, run in expected.items():
        other = actual[key]
        assert np.array_equal(other.predictions, run.predictions), key
        assert other.best_hyperparameters == run.best_hyperparameters, key
        assert other.metrics == run.metrics, key


@pytest.fixture(scope="module")
def dataset():
    return drevalpy.synthetic()


@pytest.fixture(scope="module")
def experiment_runs(dataset) -> dict:
    result = drevalpy.experiment(
        MODELS,
        dataset,
        "LSO",
        n_splits=2,
        tuning=TUNING,
        randomization_modes=["SVRC"],
        robustness_repeats=1,
    )
    return _runs(result)


def test_the_python_steps_give_the_runs_of_experiment(dataset, experiment_runs) -> None:
    folds = drevalpy.split(dataset, "LSO", n_splits=2)
    runs: list[RunResult] = []
    for name in MODELS:
        model = ModelSpec.from_name(name)
        randomized = drevalpy.randomization(model, dataset, ["SVRC"])
        for fold in folds:
            original = drevalpy.run(model, dataset, fold, tuning=TUNING)
            runs.append(original)
            for copy in [fold, *drevalpy.robustness(fold, 1)]:
                for variant in [dataset, *randomized]:
                    if copy is fold and variant is dataset:
                        continue
                    runs.append(drevalpy.run(model, variant, copy, tuning=None, original=original))

    experiment = drevalpy.aggregate(runs)

    _assert_same_runs(_runs(experiment), experiment_runs)


def test_the_cli_commands_give_the_runs_of_experiment_of_that_fold(tmp_path: UPath, experiment_runs) -> None:
    runner = make_runner()

    def invoke(*args: str) -> None:
        result = runner.invoke(app, [*args])
        assert result.exit_code == 0, result.output

    path = UPath(tmp_path)
    data, folds, copies, shuffled, runs = (path / name for name in ("toy.h5mu", "folds", "rob", "rand", "runs"))
    invoke("synthetic", "-o", str(data))
    invoke("split", str(data), "LSO", "-o", str(folds), "-n", "2")
    invoke("robustness", str(folds / "fold_0.npz"), "1", "-o", str(copies))
    invoke("randomization", "ElasticNet", str(data), "SVRC", "-o", str(shuffled))

    original = runs / "original.npz"
    invoke("run", "ElasticNet", str(data), str(folds / "fold_0.npz"), "-o", str(original), "--tuning-trials", "2")
    files = [original]
    randomized = sorted(shuffled.glob("*.h5mu"))
    stress_tests = [
        (str(dataset), str(fold))
        for fold in (folds / "fold_0.npz", copies / "fold_0_repeat_0.npz")
        for dataset in [data, *randomized]
        if not (dataset == data and fold == folds / "fold_0.npz")
    ]
    for number, (dataset, fold) in enumerate(stress_tests):
        output = runs / f"stress_{number}.npz"
        invoke("run", "ElasticNet", dataset, fold, "-o", str(output), "--original", str(original))
        files.append(output)
    invoke("aggregate", *(str(file) for file in files), "-o", str(path / "agg"))

    experiment = ExperimentResult.load(str(path / "agg"))

    expected = {key: run for key, run in experiment_runs.items() if key[0] == "ElasticNet" and key[1] == 0}
    assert len(expected) == 4
    _assert_same_runs(_runs(experiment), expected)
