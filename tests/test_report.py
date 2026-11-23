"""Tests for :func:`drevalpy.report`: it hands its arguments to ``create_report``."""

from __future__ import annotations

import importlib

import pytest
from upath import UPath

import drevalpy

REPORT_MODULE = importlib.import_module("drevalpy.visualization.report")


def test_the_arguments_reach_create_report(monkeypatch: pytest.MonkeyPatch, tmp_path: UPath) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(REPORT_MODULE, "create_report", lambda *args, **kwargs: calls.append((args, kwargs)))
    experiment = object()

    drevalpy.report(experiment, str(tmp_path), title="T", reference_model="Ref")  # type: ignore[arg-type]

    assert calls == [((experiment, str(tmp_path)), {"title": "T", "reference_model": "Ref"})]


def test_a_path_is_loaded_without_trial_predictions(monkeypatch: pytest.MonkeyPatch, tmp_path: UPath) -> None:
    from drevalpy.types.results import ExperimentResult

    loaded = object()
    loads: list[tuple] = []
    calls: list[tuple] = []

    def fake_load(path: str, **kwargs: object) -> object:
        loads.append((path, kwargs))
        return loaded

    monkeypatch.setattr(ExperimentResult, "load", fake_load)
    monkeypatch.setattr(REPORT_MODULE, "create_report", lambda *args, **kwargs: calls.append(args))

    drevalpy.report("saved/experiment", str(tmp_path))

    assert loads == [("saved/experiment", {"with_trials": False})]
    assert calls == [(loaded, str(tmp_path))]
