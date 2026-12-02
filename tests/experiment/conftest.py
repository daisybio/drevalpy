"""Fixtures of the ``drevalpy.experiment`` tests: a fake dataset, and a recorder that stands in for ``fit``."""

from __future__ import annotations

import pytest

from tests.experiment._fakes import RESOLVE_MODULE, SINGLE_RUN_MODULE, FakeDataset, SingleRecorder, set_folds


@pytest.fixture
def dataset() -> FakeDataset:
    return FakeDataset()


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> SingleRecorder:
    stub = SingleRecorder()
    monkeypatch.setattr(SINGLE_RUN_MODULE, "fit", stub)
    monkeypatch.setattr(RESOLVE_MODULE, "load", lambda name: FakeDataset(name=name))
    set_folds(monkeypatch, 2)
    return stub
