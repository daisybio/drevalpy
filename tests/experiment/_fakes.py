"""Fakes for the tests of :func:`drevalpy.experiment`: ``fit`` is replaced with a recorder.

:class:`SingleRecorder` records every ``fit`` call and returns a matching ``RunResult`` without training a model, so
the tests assert the fan-out arithmetic and the kwargs forwarded to it. ``robustness`` is not stubbed. The recorder's
run on an original fold reports ``{TUNED_KEY: <fold index>}`` as its best hyperparameters, so a test can tell which run
a stress-test run took its values from. The ``dataset`` and ``recorder`` fixtures are in ``conftest.py``.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from drevalpy import experiment
from drevalpy.models import ModelSpec
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.randomization import Randomization
from drevalpy.types.results import ExperimentResult
from tests.synthetic.results import DEFAULT_DATASET_NAME, make_randomization, make_run_result

# the orchestrator lives in the private module; ``drevalpy.experiment`` is the re-exported function
RUN_MODULE = importlib.import_module("drevalpy._experiment")
SINGLE_RUN_MODULE = importlib.import_module("drevalpy._run")
RESOLVE_MODULE = importlib.import_module("drevalpy.data._resolve")


class FakeDataset:
    def __init__(self, name: str = DEFAULT_DATASET_NAME, tag: str = "original") -> None:
        self.name = name
        self.tag = tag
        self.randomization: Randomization | None = None
        self.measure = "pEC50"


#: A hyperparameter of the tunable stub, which the recorder sets to the fold index in a tuned run.
TUNED_KEY = "predictor.elasticNet.alpha"


def tunable_stub_spec(name: str) -> ModelSpec:
    return ModelSpec(name, ModelSpec.from_name("ElasticNet").config)


def stub_spec(name: str) -> ModelSpec:
    return ModelSpec(name, ModelSpec.from_name("NaivePredictor").config)


def make_fold(*, fold_index: int, shape: tuple[int, int] = (4, 3)) -> Fold:
    train = np.zeros(shape, dtype=bool)
    test = np.zeros(shape, dtype=bool)
    val = np.zeros(shape, dtype=bool)
    train[:2, :] = True
    test[2, :] = True
    val[3, fold_index] = True  # one validation pair per fold, so every fold has its own digest
    return Fold(
        train=SelectionMask(train),
        test=SelectionMask(test),
        val=SelectionMask(val),
        split_mode="LSO",
        fold_index=fold_index,
    )


class SingleRecorder:
    """Records every ``fit`` call and returns a matching ``RunResult``, with no fitted model."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.fail_when: Callable[[Any, Any, Fold], bool] = lambda model, ds, fold: False
        self.error: BaseException = RuntimeError("boom")

    def __call__(self, spec: Any, dataset: Any, fold: Fold, **kwargs: Any):
        self.calls.append(((spec, dataset, fold), kwargs))
        if self.fail_when(spec, dataset, fold):
            raise self.error
        # A tuned run of the tunable stub "finds" its fold index as alpha; an untuned one reports the values of its
        # spec, which for a stress-test run are the best values of its original run.
        best = dict(spec.hyperparameters)
        if kwargs.get("tuning") is not None and TUNED_KEY in best:
            best[TUNED_KEY] = fold.fold_index
        randomization = dataset.randomization
        return None, make_run_result(
            model_name=spec.name,
            dataset_name=dataset.name,
            fold_index=fold.fold_index,
            fold_id=fold.digest,
            split_mode=fold.split_mode,
            robustness_repeat=fold.robustness_repeat,
            measure=dataset.measure,
            randomization=None if randomization is None else randomization.key,
            best_hyperparameters=best,
        )

    @property
    def datasets(self) -> list[Any]:
        return [args[1] for args, _ in self.calls]

    @property
    def folds(self) -> list[Fold]:
        return [args[2] for args, _ in self.calls]

    @property
    def model_names(self) -> list[str]:
        return [args[0].name for args, _ in self.calls]


def set_folds(monkeypatch: pytest.MonkeyPatch, n_folds: int, seen: list[Any] | None = None) -> None:
    def fake_split(
        ds: Any,
        mode: str,
        n_splits: int = 5,
        validation_ratio: float = 0.1,
        seed: int = 42,
        quality: Any = None,
    ) -> list[Fold]:
        if seen is not None:
            seen.append((ds, mode, seed, quality, n_splits, validation_ratio))
        return [make_fold(fold_index=i) for i in range(n_folds)]

    monkeypatch.setattr(RUN_MODULE, "split", fake_split)


def set_randomizations(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    def fake_randomization(model_class, ds, modes, randomization_type="permutation", seed=42):
        copies = []
        for index in range(n):
            copy = FakeDataset(name=ds.name, tag=f"random_{index}")
            copy.randomization = make_randomization(modes[0], f"view_{index}")
            copies.append(copy)
        return copies

    monkeypatch.setattr(RUN_MODULE, "randomization", fake_randomization)


def spy_randomization(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def spy(model, ds, modes, **kwargs):
        seen.append({"model": model.name, "modes": modes, **kwargs})
        return []

    monkeypatch.setattr(RUN_MODULE, "randomization", spy)
    return seen


def broken_randomization(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args, **kwargs):
        raise KeyError("no such view")

    monkeypatch.setattr(RUN_MODULE, "randomization", broken)


def run_experiment(models: Any, data: Any, **kwargs: Any) -> ExperimentResult:
    kwargs.setdefault("tuning", None)
    return experiment(
        models if isinstance(models, list) else [stub_spec(models)], data, kwargs.pop("mode", "LSO"), **kwargs
    )
