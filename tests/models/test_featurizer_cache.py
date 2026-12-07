"""Tests for the run-scoped featurizer fit cache."""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from upath import UPath

from drevalpy._utils.seed import seed_everything
from drevalpy.components.featurizers.featurizer import FitEntities
from drevalpy.models._featurizer_cache import FeaturizerFitCache, featurizer_config_key
from tests._feature_source import MockFeatureSource
from tests.models._featurizer_stubs import RecordingFeaturizer, fit_in_worker

_IDS = np.array(["a", "b", "c"], dtype=object)
_ENTITIES = FitEntities(train=_IDS, train_pairs=np.array(["a", "a", "b"], dtype=object), es_pairs=None)


@pytest.fixture
def source() -> MockFeatureSource:
    return MockFeatureSource({"a": {"v": np.zeros(1)}})


@pytest.fixture(autouse=True)
def _restore_global_rng_state() -> Iterator[None]:
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)


def _cache(path: Path, seed: int = 3) -> FeaturizerFitCache:
    return FeaturizerFitCache(UPath(path / "cache"), seed)


def _fits(log: Path) -> int:
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0


def _rng_state() -> tuple:
    return random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist()


def test_config_key_keeps_the_slot_values_in_a_stable_order() -> None:
    values = {
        "sample_featurizer.pca[g].n_components": (2, 3),
        "drug_featurizer.x": 1,
        "sample_featurizer.a": None,
    }
    reordered = dict(reversed(list(values.items())))
    key = featurizer_config_key("sample_featurizer", values)
    assert key == featurizer_config_key("sample_featurizer", reordered)
    assert "drug_featurizer" not in key
    assert key != featurizer_config_key("drug_featurizer", values)
    assert key != featurizer_config_key("sample_featurizer", {**values, "sample_featurizer.a": 1})


def test_hit_loads_without_fitting_and_transforms_like_the_miss(tmp_path: Path, source: MockFeatureSource) -> None:
    log, cache = tmp_path / "log", _cache(tmp_path)
    miss = cache.fit(RecordingFeaturizer(log), source, _ENTITIES, "k")
    hit = cache.fit(RecordingFeaturizer(log), source, _ENTITIES, "k")
    assert _fits(log) == 1
    assert hit is not miss
    np.testing.assert_array_equal(hit.transform(source, _IDS).concatenated, miss.transform(source, _IDS).concatenated)
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_different_config_keys_miss(tmp_path: Path, source: MockFeatureSource) -> None:
    log, cache = tmp_path / "log", _cache(tmp_path)
    cache.fit(RecordingFeaturizer(log), source, _ENTITIES, "k1")
    cache.fit(RecordingFeaturizer(log), source, _ENTITIES, "k2")
    assert _fits(log) == 2


@pytest.mark.parametrize(
    "other",
    [
        FitEntities(np.array(["a", "b"], dtype=object), _ENTITIES.train_pairs, None),
        FitEntities(_IDS, np.array(["a", "b", "b"], dtype=object), None),
        FitEntities(_IDS, _ENTITIES.train_pairs, np.array(["c"], dtype=object)),
        FitEntities(_IDS, None, None),
    ],
)
def test_different_entities_miss(tmp_path: Path, source: MockFeatureSource, other: FitEntities) -> None:
    log, cache = tmp_path / "log", _cache(tmp_path)
    cache.fit(RecordingFeaturizer(log), source, _ENTITIES, "k")
    cache.fit(RecordingFeaturizer(log), source, other, "k")
    assert _fits(log) == 2


def test_global_rng_state_is_the_same_after_a_hit_and_a_miss(tmp_path: Path, source: MockFeatureSource) -> None:
    cache = _cache(tmp_path)
    seed_everything(5)
    start = _rng_state()
    cache.fit(RecordingFeaturizer(tmp_path / "log"), source, _ENTITIES, "k")
    after_miss = _rng_state()
    cache.fit(RecordingFeaturizer(tmp_path / "log"), source, _ENTITIES, "k")
    assert after_miss == start
    assert _rng_state() == after_miss


def test_fit_sees_the_same_rng_state_on_misses_in_fresh_directories(tmp_path: Path, source: MockFeatureSource) -> None:
    offsets = []
    for name, global_seed in (("one", 1), ("two", 2)):
        seed_everything(global_seed)
        fitted = _cache(tmp_path / name).fit(RecordingFeaturizer(tmp_path / f"{name}.log"), source, _ENTITIES, "k")
        offsets.append(fitted.offset)
    assert offsets[0] == offsets[1]
    other_seed = _cache(tmp_path / "three", seed=4).fit(RecordingFeaturizer(tmp_path / "3.log"), source, _ENTITIES, "k")
    assert other_seed.offset != offsets[0]


@pytest.mark.slow
def test_two_workers_asking_for_the_same_key_fit_once(tmp_path: Path, source: MockFeatureSource) -> None:
    log, cache = tmp_path / "log", _cache(tmp_path)
    offsets = joblib.Parallel(n_jobs=2, backend="loky")(
        joblib.delayed(fit_in_worker)(cache, log, source, _ENTITIES) for _ in range(4)
    )
    assert _fits(log) == 1
    assert len(set(offsets)) == 1
