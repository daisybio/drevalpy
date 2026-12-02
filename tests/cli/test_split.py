"""Tests for :func:`drevalpy.cli.split.split_cmd`, the ``drevalpy split`` command."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
from typer.testing import CliRunner
from upath import UPath

from drevalpy.cli.main import app
from drevalpy.data.quality import CurveQuality
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.data.dataset import Dataset
from tests.cli._helpers import patch_loader, patch_worker, plain

runner = CliRunner()

N_FOLDS = 3


def _make_fold(fold_index: int) -> Fold:
    train = np.zeros((2, 2), dtype=bool)
    train[0, 0] = True
    test = np.zeros((2, 2), dtype=bool)
    test[1, 1] = True
    val = np.zeros((2, 2), dtype=bool)
    val[0, 1] = True
    return Fold(
        train=SelectionMask(train),
        test=SelectionMask(test),
        val=SelectionMask(val),
        fold_index=fold_index,
    )


@pytest.fixture()
def splitter(monkeypatch: pytest.MonkeyPatch) -> Mock:
    recorder = Mock(return_value=[_make_fold(i) for i in range(N_FOLDS)])
    patch_worker(monkeypatch, "drevalpy.data", "split", recorder)
    return recorder


def _invoke(tmp_path: UPath, *extra: str, mode: str = "LPO"):
    return runner.invoke(app, ["split", "TOYv1", mode, "-o", str(tmp_path / "folds"), *extra])


def test_forwards_the_dataset_argument_and_defaults(splitter: Mock, tmp_path: UPath) -> None:
    result = _invoke(tmp_path)

    assert result.exit_code == 0, result.output
    assert splitter.call_args.args == ("TOYv1", "LPO")
    assert splitter.call_args.kwargs == {
        "n_splits": 5,
        "validation_ratio": 0.1,
        "seed": 42,
        "quality": CurveQuality(),
    }


@pytest.mark.parametrize(
    ("flag", "key", "value"),
    [
        ("--n-splits", "n_splits", 2),
        ("-n", "n_splits", 2),
    ],
)
def test_short_and_long_options(splitter: Mock, tmp_path: UPath, flag: str, key: str, value: object) -> None:
    _invoke(tmp_path, flag, str(value))

    assert splitter.call_args.kwargs[key] == value


def test_the_measure_option_sets_the_measure_of_the_dataset(
    splitter: Mock, tmp_path: UPath, monkeypatch: pytest.MonkeyPatch, synthetic_dataset: Dataset
) -> None:
    patch_loader(monkeypatch, Mock(return_value=synthetic_dataset))

    _invoke(tmp_path, "--measure", "pEC50")

    assert splitter.call_args.args[0].measure == "pEC50"


def test_validation_ratio_and_seed_overrides(splitter: Mock, tmp_path: UPath) -> None:
    _invoke(tmp_path, "--validation-ratio", "0.25", "--seed", "7")

    assert splitter.call_args.kwargs["validation_ratio"] == pytest.approx(0.25)
    assert splitter.call_args.kwargs["seed"] == 7


@pytest.mark.parametrize(
    "extra",
    [
        ["--random-state", "7"],
        ["--validation-ratio", "a-lot"],
        ["--no-quality-filter", "--min-abs-fold-change", "0.8"],
        ["--robustness-repeats", "2"],
        ["--mode", "LSO"],
    ],
    ids=["renamed-seed", "ratio", "threshold-with-no-filter", "robustness-moved", "mode-is-positional"],
)
def test_invalid_options_are_usage_errors_before_the_splitter(
    splitter: Mock, tmp_path: UPath, extra: list[str]
) -> None:
    result = _invoke(tmp_path, *extra)

    assert result.exit_code == 2
    assert splitter.call_count == 0


def test_quality_options_build_the_rule(splitter: Mock, tmp_path: UPath) -> None:
    _invoke(tmp_path, "--no-quality-filter")
    assert splitter.call_args.kwargs["quality"] == CurveQuality.off()

    splitter.reset_mock()
    _invoke(tmp_path, "--min-relevance-score", "3", "--min-abs-fold-change", "0.8")
    assert splitter.call_args.kwargs["quality"] == CurveQuality(min_relevance_score=3.0, min_abs_fold_change=0.8)


def test_writes_one_reloadable_file_per_fold_and_echoes_the_count(splitter: Mock, tmp_path: UPath) -> None:
    out_dir = tmp_path / "nested" / "folds"

    result = runner.invoke(app, ["split", "TOYv1", "LPO", "-o", str(out_dir)])

    assert sorted(p.name for p in out_dir.glob("*.npz")) == [f"fold_{i}.npz" for i in range(N_FOLDS)]
    assert Fold.load(out_dir / "fold_1.npz").fold_index == 1
    assert f"Wrote {N_FOLDS} folds to {out_dir}" in plain(result.output)


def test_an_empty_fold_list_still_reports_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: UPath) -> None:
    patch_worker(monkeypatch, "drevalpy.data", "split", Mock(return_value=[]))

    assert f"Wrote 0 folds to {tmp_path / 'folds'}" in plain(_invoke(tmp_path).output)


def test_the_quality_rule_reaches_the_written_folds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: UPath, synthetic_dataset: Dataset
) -> None:
    patch_loader(monkeypatch, Mock(return_value=synthetic_dataset))

    quality = _invoke(tmp_path, "--n-splits", "2", "--min-relevance-score", "4")

    assert quality.exit_code == 0, quality.output
    fold = Fold.load(str(tmp_path / "folds" / "fold_0.npz"))
    assert fold.quality == CurveQuality(min_relevance_score=4.0).to_metadata()


@pytest.mark.slow
def test_a_cached_dataset_splits_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: UPath) -> None:
    from drevalpy.data import synthetic
    from drevalpy.registry.dataset import dataset_registry

    monkeypatch.setenv("DREVALPY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("DREVALPY_CONFIG_DIR", str(tmp_path / "config"))
    dataset_registry.register_source("local", f"file://{tmp_path / 'remote'}")
    dataset_registry.register("CACHED", source="local", file="CACHED.h5mu")
    synthetic().save(tmp_path / "cache" / "CACHED.h5mu")

    result = runner.invoke(app, ["split", "CACHED", "LPO", "-o", str(tmp_path / "folds"), "-n", "2"])

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in (tmp_path / "folds").glob("*.npz")) == ["fold_0.npz", "fold_1.npz"]
