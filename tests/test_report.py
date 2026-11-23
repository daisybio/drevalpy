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
