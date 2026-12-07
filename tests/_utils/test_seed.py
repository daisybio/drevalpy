"""Tests for seed."""

from __future__ import annotations

import os
import random
import sys
from collections.abc import Iterator

import numpy as np
import pytest
import torch

from drevalpy._utils.seed import fit_seed, isolated_rng, keyed_seed, seed_everything
from drevalpy.types.results._identity import RunIdentity
from tests.synthetic import make_randomization


class _FakeCuda:
    def __init__(self, *, available: bool) -> None:
        self._available = available
        self.seeds: list[int] = []

    def is_available(self) -> bool:
        return self._available

    def manual_seed_all(self, seed: int) -> None:
        self.seeds.append(seed)


class _FakeTorch:
    """Real ``torch.manual_seed`` calls the CUDA seeder itself, so the CUDA branch needs a full stand-in."""

    def __init__(self, *, cuda_available: bool) -> None:
        self.seeds: list[int] = []
        self.cuda = _FakeCuda(available=cuda_available)

    def manual_seed(self, seed: int) -> None:
        self.seeds.append(seed)


@pytest.fixture(autouse=True)
def _restore_global_rng_state() -> Iterator[None]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)


def _draw() -> tuple:
    return random.getstate(), np.random.rand(4).tolist(), torch.rand(4).tolist()


def test_every_backend_is_reproducible_and_seed_dependent() -> None:
    seed_everything(3)
    first = _draw()
    seed_everything(3)
    assert _draw() == first
    seed_everything(2)
    other = _draw()
    assert other[0] != first[0]
    assert other[1] != first[1]
    assert other[2] != first[2]


@pytest.mark.parametrize("available", [True, False])
def test_cuda_is_seeded_only_when_available(monkeypatch: pytest.MonkeyPatch, available: bool) -> None:
    fake_torch = _FakeTorch(cuda_available=available)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    seed_everything(5)
    assert fake_torch.seeds == [5]
    assert fake_torch.cuda.seeds == ([5] if available else [])


def test_seed_everything_leaves_the_hash_seed_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    seed_everything(7)
    assert "PYTHONHASHSEED" not in os.environ


IDENTITY = RunIdentity(model_name="ElasticNet", dataset_name="TOYv1", split_mode="LPO", fold_index=2, fold_id="abc")


def test_fit_seed_is_a_stable_32_bit_value_ignoring_the_seeds_of_the_randomization() -> None:
    assert fit_seed(42, IDENTITY) == 2377201496
    test = make_randomization()
    randomized = IDENTITY.model_copy(update={"randomization": test})
    assert fit_seed(42, randomized) == 3844369413
    assert (
        fit_seed(42, randomized.model_copy(update={"randomization": test.model_copy(update={"effective_seed": 9})}))
        == 3844369413
    )
    assert fit_seed(1, IDENTITY) != fit_seed(2, IDENTITY)


@pytest.mark.parametrize(
    "change",
    [
        {"model_name": "SVR"},
        {"dataset_name": "other"},
        {"split_mode": "LSO"},
        {"fold_index": 3},
        {"fold_id": "def"},
        {"randomization": make_randomization()},
        {"robustness_repeat": 0},
    ],
)
def test_every_identity_field_changes_the_fit_seed(change: dict) -> None:
    assert fit_seed(42, IDENTITY.model_copy(update=change)) != fit_seed(42, IDENTITY)


def test_keyed_seed() -> None:
    assert keyed_seed(42, "Afatinib") == 3721085039
    assert keyed_seed(1, "Afatinib") != keyed_seed(2, "Afatinib")
    assert keyed_seed(1, "Afatinib") != keyed_seed(1, "Erlotinib")
    assert keyed_seed(1, "23") != keyed_seed(12, "3")


def test_isolated_rng_seeds_the_body_and_restores_the_state() -> None:
    seed_everything(1)
    before = random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state()
    with isolated_rng(7):
        inside = _draw()
    after = random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state()
    assert after[0] == before[0]
    assert np.array_equal(after[1], before[1])
    assert torch.equal(after[2], before[2])
    seed_everything(7)
    assert _draw() == inside


def test_isolated_rng_restores_the_state_when_the_body_raises() -> None:
    seed_everything(1)
    expected = random.getstate()
    with pytest.raises(RuntimeError, match="boom"), isolated_rng(7):
        random.random()  # noqa: S311
        raise RuntimeError("boom")
    assert random.getstate() == expected
