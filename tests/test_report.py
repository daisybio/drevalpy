"""Tests for :func:`drevalpy.report`: it hands its arguments to ``build_report`` and returns the report."""

from __future__ import annotations

import importlib

import pytest

import drevalpy

REPORT_MODULE = importlib.import_module("drevalpy.visualization.report")


def test_the_arguments_reach_build_report_and_its_report_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []
    built = object()

    def fake_build(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        return built

    monkeypatch.setattr(REPORT_MODULE, "build_report", fake_build)
    experiment = object()

    returned = drevalpy.report(experiment, title="T", reference_model="Ref")  # type: ignore[arg-type]

    assert returned is built
    assert calls == [((experiment,), {"title": "T", "reference_model": "Ref"})]
