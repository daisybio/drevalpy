"""Tests for :func:`drevalpy.cli.robustness.robustness_cmd`, the ``drevalpy robustness`` command."""

from __future__ import annotations

import numpy as np
import pytest
from upath import UPath

from drevalpy.cli.main import app
from drevalpy.types import Fold, SelectionMask
from tests.cli._helpers import make_runner, plain

runner = make_runner()


def _write_fold(path: UPath, *, metadata: dict[str, object]) -> None:
    train = np.zeros((2, 2), dtype=bool)
    train[0, 0] = True
    test = np.zeros((2, 2), dtype=bool)
    test[1, 1] = True
    val = np.zeros((2, 2), dtype=bool)
    val[0, 1] = True
    Fold(SelectionMask(train), SelectionMask(test), SelectionMask(val), metadata).save(path)


@pytest.fixture()
def fold_file(tmp_path: UPath) -> UPath:
    path = tmp_path / "in" / "fold_1.npz"
    path.parent.mkdir()
    _write_fold(path, metadata={"fold_index": 1, "split_mode": "LPO"})
    return path


def test_writes_one_shuffled_copy_per_repeat_named_after_the_fold_index(fold_file: UPath, tmp_path: UPath) -> None:
    out_dir = tmp_path / "nested" / "rob"

    result = runner.invoke(app, ["robustness", str(fold_file), "2", "-o", str(out_dir)])

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out_dir.glob("*.npz")) == ["fold_1_repeat_0.npz", "fold_1_repeat_1.npz"]
    assert f"Wrote 2 robustness folds to {out_dir}" in plain(result.output)
    variant = Fold.load(out_dir / "fold_1_repeat_1.npz")
    original = Fold.load(fold_file)
    assert variant.metadata["robustness_repeat"] == 1
    assert variant.metadata["fold_index"] == 1
    np.testing.assert_array_equal(variant.train.mask, original.train.mask)


@pytest.mark.parametrize("n_repeats", ["0", "-1", "several"])
def test_a_non_positive_or_non_integer_repeat_count_is_a_usage_error(
    fold_file: UPath, tmp_path: UPath, n_repeats: str
) -> None:
    result = runner.invoke(app, ["robustness", str(fold_file), n_repeats, "-o", str(tmp_path / "rob")])

    assert result.exit_code == 2
    assert not (tmp_path / "rob").exists()


def test_a_fold_without_a_fold_index_fails_clearly(tmp_path: UPath) -> None:
    path = tmp_path / "fold.npz"
    _write_fold(path, metadata={})

    result = runner.invoke(app, ["robustness", str(path), "1", "-o", str(tmp_path / "rob")])

    assert result.exit_code == 1
    assert "records no fold_index" in plain(result.output)
    assert not (tmp_path / "rob").exists()


@pytest.mark.slow
def test_a_robustness_fold_records_its_repeat_in_the_run(tmp_path: UPath) -> None:
    from drevalpy.types.results import RunResult
    from tests.cli._helpers import write_synthetic_fold

    dataset, fold = write_synthetic_fold(runner, tmp_path)
    robustness = runner.invoke(app, ["robustness", str(fold), "2", "-o", str(tmp_path / "rob")])
    run = runner.invoke(
        app,
        [
            "run",
            "ElasticNet",
            str(dataset),
            str(tmp_path / "rob" / "fold_0_repeat_1.npz"),
            "-o",
            str(tmp_path / "r.npz"),
            "--no-tuning",
        ],
    )

    assert robustness.exit_code == 0, robustness.output
    assert run.exit_code == 0, run.output
    result = RunResult.load(str(tmp_path / "r.npz"))
    assert result.robustness_repeat == 1
    assert result.randomization is None
