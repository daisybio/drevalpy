"""Tests for the dataset registry models and its on-disk config I/O."""

from __future__ import annotations

import json

import pytest
from filelock import FileLock, Timeout
from pydantic import ValidationError
from upath import UPath

from drevalpy.registry.dataset import _io
from drevalpy.registry.dataset._models import DatasetEntry, DrevalConfig, SourceEntry


def test_config_rejects_unknown_root_keys() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DrevalConfig(cache_dir="/var/cache")  # type: ignore[call-arg]


def test_config_rejects_unknown_root_keys_in_a_loaded_file() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DrevalConfig.model_validate({"sources": {}, "cache_dir": "/var/cache"})


def test_a_source_is_a_mapping_never_a_plain_url() -> None:
    with pytest.raises(ValidationError, match="valid dictionary"):
        DrevalConfig.model_validate({"sources": {"lab": "https://example.org/"}})


@pytest.fixture
def config_dir(tmp_path, monkeypatch: pytest.MonkeyPatch) -> UPath:
    monkeypatch.setenv("DREVALPY_CONFIG_DIR", str(tmp_path))
    return UPath(tmp_path)


def _lock_path() -> UPath:
    return _io.get_config_path().with_suffix(".lock")


def test_config_and_lock_paths_live_in_the_config_dir(config_dir: UPath) -> None:
    assert _io.get_config_path() == config_dir / "datasets.json"
    assert _lock_path() == config_dir / "datasets.lock"


class TestConfigLock:
    def test_is_exclusive_while_held(self, config_dir: UPath) -> None:
        contender = FileLock(_lock_path(), timeout=0)

        with _io.config_lock(), pytest.raises(Timeout):
            contender.acquire()

    def test_is_reentrant_and_stays_held_until_the_outermost_block_exits(self, config_dir: UPath) -> None:
        contender = FileLock(_lock_path(), timeout=0)

        with _io.config_lock():
            with _io.config_lock():
                pass
            with pytest.raises(Timeout):
                contender.acquire()


def test_load_config_returns_defaults_when_the_file_is_missing(config_dir: UPath) -> None:
    assert _io.load_config() == DrevalConfig()


def test_save_creates_the_directory_writes_indented_json_and_loads_back(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DREVALPY_CONFIG_DIR", str(tmp_path / "nested" / "config"))
    original = DrevalConfig(
        sources={"s3": SourceEntry(url="s3://bucket/", storage_options={"anon": True})},
        datasets={"Toy": DatasetEntry(source="s3", file="toy.h5mu")},
    )

    _io.save_config(original)
    written = _io.get_config_path().read_text(encoding="utf-8")

    assert written.endswith("\n")
    assert '\n  "sources"' in written
    assert _io.load_config() == original


def test_config_round_trips_through_the_file_including_an_optional_hash(config_dir: UPath) -> None:
    digest = "ab" * 32
    config = DrevalConfig(
        sources={
            "plain": SourceEntry(url="https://example.org/"),
            "s3": SourceEntry(url="s3://bucket/", storage_options={"anon": True}),
        },
        datasets={
            "Plain": DatasetEntry(source="plain", file="toy.h5mu"),
            "Pinned": DatasetEntry(source="s3", file="toy.h5mu", sha256=digest),
        },
    )

    _io.save_config(config)

    assert json.loads(_io.get_config_path().read_text(encoding="utf-8"))["datasets"]["Plain"] == {
        "source": "plain",
        "file": "toy.h5mu",
    }
    assert _io.load_config() == config
