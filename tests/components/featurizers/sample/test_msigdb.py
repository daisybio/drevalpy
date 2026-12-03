"""Tests for the MSigDB gene sets the pathways featurizer downloads: pinned source, cache and hash checks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import aiohttp
import pytest

from drevalpy.components.featurizers.sample import _msigdb
from drevalpy.components.featurizers.sample._msigdb import GMT_FILENAME, GMT_SHA256, GMT_URL, get_precily_gmt
from drevalpy.errors import InputNotFoundError, InvalidInputError

FIXTURE_GMT = "SET_A\tsynthetic\tG1\tG2\tG3\tG4\tG5\nSET_B\tsynthetic\tG3\tG4\tG5\tG6\tG7\n"


@pytest.fixture
def cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the cache at a temporary directory and pin the hash of the fixture GMT."""
    monkeypatch.setenv("DREVALPY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(_msigdb, "GMT_SHA256", hashlib.sha256(FIXTURE_GMT.encode()).hexdigest())
    return tmp_path / "cache" / "msigdb" / GMT_FILENAME


@pytest.fixture
def publish(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Serve the gene sets from a local file instead of the MSigDB server; returns a setter for the content."""
    remote = tmp_path / "remote" / GMT_FILENAME
    remote.parent.mkdir()
    monkeypatch.setattr(_msigdb, "GMT_URL", str(remote))

    def set_content(content: str) -> str:
        remote.write_text(content, encoding="utf-8")
        return str(remote)

    return set_content


def test_pinned_source_is_msigdb_release_6_1() -> None:
    assert GMT_URL == "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/6.1/c2.cp.v6.1.symbols.gmt"
    assert len(GMT_SHA256) == 64


def test_first_use_downloads_into_the_cache(publish, cache: Path) -> None:
    publish(FIXTURE_GMT)

    path = get_precily_gmt()

    assert Path(str(path)) == cache
    assert path.read_text(encoding="utf-8") == FIXTURE_GMT


def test_cached_file_is_reused_without_downloading(publish, cache: Path) -> None:
    cache.parent.mkdir(parents=True)
    cache.write_bytes(FIXTURE_GMT.encode())
    publish("unused")

    assert get_precily_gmt().read_text(encoding="utf-8") == FIXTURE_GMT


def test_cached_file_with_the_wrong_hash_is_replaced(publish, cache: Path) -> None:
    cache.parent.mkdir(parents=True)
    cache.write_text("truncated", encoding="utf-8")
    publish(FIXTURE_GMT)

    assert get_precily_gmt().read_text(encoding="utf-8") == FIXTURE_GMT


def test_download_with_the_wrong_hash_is_deleted_and_reported(publish, cache: Path) -> None:
    url = publish("not the gene sets")

    with pytest.raises(InvalidInputError, match="does not match the pinned sha256") as info:
        get_precily_gmt()

    assert url in str(info.value)
    assert not cache.exists()
    assert not list(cache.parent.iterdir())


@pytest.mark.usefixtures("cache")
@pytest.mark.parametrize("failure", [OSError("no route to host"), aiohttp.ClientConnectionError("refused")])
def test_download_failure_names_the_url(monkeypatch: pytest.MonkeyPatch, failure: Exception) -> None:
    def failing(*_args: object, **_kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(_msigdb, "download_file", failing)

    with pytest.raises(InputNotFoundError) as info:
        get_precily_gmt()

    message = str(info.value)
    assert GMT_URL in message
    assert str(failure) in message
    assert 'uns["pathways_gmt"]' in message
    assert message.startswith("Could not download the MSigDB gene sets")


@pytest.mark.network
def test_real_download_matches_the_pinned_hash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DREVALPY_CACHE_DIR", str(tmp_path / "real"))

    path = get_precily_gmt()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert hashlib.sha256(Path(str(path)).read_bytes()).hexdigest() == GMT_SHA256
    assert len(lines) == 1329
    assert get_precily_gmt() == path
