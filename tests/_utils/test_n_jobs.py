"""Tests for ``check_n_jobs``, ``resolve_n_jobs`` and ``cpu_limits``."""

from __future__ import annotations

import os

import joblib
import numpy as np
import pytest
from threadpoolctl import threadpool_info

from drevalpy._utils.n_jobs import THREAD_VARIABLES, check_n_jobs, cpu_limits, resolve_n_jobs
from drevalpy.errors import InvalidInputError


@pytest.fixture
def unset_thread_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start without the thread variables that pytest-xdist workers get from ``tests/conftest.py``."""
    for name in THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def _blas_threads() -> list[int]:
    assert np.ones(2) @ np.ones(2) == 2  # numpy's BLAS is loaded
    return [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"]


@pytest.mark.parametrize("n_jobs", [1, -1])
def test_check_n_jobs_accepts_a_cpu_count_or_all_cpus(n_jobs: int) -> None:
    check_n_jobs(n_jobs)


@pytest.mark.parametrize("n_jobs", [0, -2])
def test_check_n_jobs_rejects_everything_else(n_jobs: int) -> None:
    with pytest.raises(InvalidInputError, match="n_jobs must be a positive integer or -1"):
        check_n_jobs(n_jobs)


def test_resolve_n_jobs_counts_the_cpus_of_the_process_for_minus_one() -> None:
    assert resolve_n_jobs(3) == 3
    assert resolve_n_jobs(-1) == joblib.cpu_count()
    with pytest.raises(InvalidInputError, match="n_jobs"):
        resolve_n_jobs(0)


@pytest.mark.usefixtures("unset_thread_variables")
def test_cpu_limits_sets_the_thread_variables_and_restores_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")

    with cpu_limits(2):
        assert {name: os.environ[name] for name in THREAD_VARIABLES} == dict.fromkeys(THREAD_VARIABLES, "2")
        assert joblib.cpu_count() == 2
        assert resolve_n_jobs(-1) == 2

    assert os.environ["OPENBLAS_NUM_THREADS"] == "8"
    assert not any(name in os.environ for name in THREAD_VARIABLES if name != "OPENBLAS_NUM_THREADS")


@pytest.mark.usefixtures("unset_thread_variables")
def test_cpu_limits_keeps_a_lower_preset_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")

    with cpu_limits(2):
        assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
        assert joblib.cpu_count() == 1
        assert set(_blas_threads()) == {1}


def test_cpu_limits_limits_the_loaded_blas_and_restores_it() -> None:
    before = _blas_threads()

    with cpu_limits(1):
        assert set(_blas_threads()) == {1}

    assert _blas_threads() == before


def test_cpu_limits_rejects_an_unusable_count() -> None:
    with pytest.raises(InvalidInputError, match="n_jobs"), cpu_limits(0):
        pass
