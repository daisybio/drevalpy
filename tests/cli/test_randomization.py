"""Tests for the ``drevalpy randomization`` command."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from typer.testing import CliRunner
from upath import UPath

from drevalpy.cli.main import app
from tests.cli._helpers import (
    FakeDataset,
    patch_worker,
    plain,
    write_synthetic_fold,
)

runner = CliRunner()


RANDOMIZED = (("SVRC", "gene_expression"), ("SVRC", "methylation"))


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch) -> Mock:
    recorder = Mock(return_value=[FakeDataset(randomization=tag) for tag in RANDOMIZED])
    patch_worker(monkeypatch, "drevalpy.execution._randomization", "randomization", recorder)
    return recorder


def _invoke_randomization(tmp_path: UPath, *extra: str, modes: tuple[str, ...] = ("SVRC",)):
    return runner.invoke(
        app,
        ["randomization", "ElasticNet", "TOYv1", *modes, "-o", str(tmp_path / "randomized"), *extra],
    )


def test_forwards_the_model_dataset_and_defaults(worker: Mock, tmp_path: UPath) -> None:
    result = _invoke_randomization(tmp_path)

    assert result.exit_code == 0, result.output
    assert worker.call_args.args == ("ElasticNet", "TOYv1", ["SVRC"])
    assert worker.call_args.kwargs == {"randomization_type": "permutation", "seed": 42}


def test_modes_are_forwarded_in_order_upper_cased_with_the_type_and_seed(worker: Mock, tmp_path: UPath) -> None:
    _invoke_randomization(tmp_path, "-t", "invariant", "--seed", "7", modes=("SVCC", "svrd"))

    assert worker.call_args.args[2] == ["SVCC", "SVRD"]
    assert worker.call_args.kwargs == {"randomization_type": "invariant", "seed": 7}


@pytest.mark.parametrize(
    ("extra", "modes"),
    [([], ("SVXX",)), (["--seed", "seed"], ("SVRC",)), ([], ())],
    ids=["mode", "seed", "no-mode"],
)
def test_invalid_options_are_usage_errors_before_the_worker(
    worker: Mock, tmp_path: UPath, extra: list[str], modes: tuple[str, ...]
) -> None:
    result = _invoke_randomization(tmp_path, *extra, modes=modes)

    assert result.exit_code == 2
    assert worker.call_count == 0


def test_writes_one_file_per_randomized_dataset_and_echoes_the_count(worker: Mock, tmp_path: UPath) -> None:
    out_dir = tmp_path / "nested" / "randomized"

    result = runner.invoke(app, ["randomization", "ElasticNet", "TOYv1", "SVRC", "-o", str(out_dir)])

    written = sorted(p.name for p in out_dir.glob("*.h5mu"))
    assert written == sorted(f"{mode}__{view}.h5mu" for mode, view in RANDOMIZED)
    assert f"Wrote {len(RANDOMIZED)} randomized datasets to {out_dir}" in plain(result.output)


class TestOnRealFiles:
    """The command on real ``.h5mu`` files; ``run`` records a file it wrote as a randomization run."""

    pytestmark = pytest.mark.slow

    @pytest.fixture()
    def written(self, tmp_path: UPath) -> tuple[UPath, UPath, UPath]:
        dataset, fold = write_synthetic_fold(runner, tmp_path)
        result = runner.invoke(app, ["randomization", "ElasticNet", str(dataset), "SVRC", "-o", str(tmp_path / "rand")])
        assert result.exit_code == 0, result.output
        return dataset, fold, tmp_path / "rand" / "SVRC__gene_expression.h5mu"

    def test_the_file_loads_with_its_complete_randomization(self, written: tuple[UPath, UPath, UPath]) -> None:
        from drevalpy.execution._randomization import randomization
        from drevalpy.models import ModelSpec
        from drevalpy.types.data.dataset import Dataset

        dataset, _, path = written
        loaded = Dataset.load(path)
        in_process = randomization(ModelSpec.from_name("ElasticNet"), Dataset.load(dataset), ["SVRC"])[0]

        assert loaded.randomization.key == ("SVRC", "gene_expression")
        assert loaded.randomization == in_process.randomization

    def test_run_records_a_randomization_run_that_aggregate_keeps_apart(
        self, written: tuple[UPath, UPath, UPath], tmp_path: UPath
    ) -> None:
        from drevalpy.types.results import ExperimentResult, RunResult

        dataset, fold, path = written
        for source, name in ((dataset, "plain"), (path, "randomized")):
            result = runner.invoke(
                app, ["run", "ElasticNet", str(source), str(fold), "-o", str(tmp_path / f"{name}.npz"), "--no-tuning"]
            )
            assert result.exit_code == 0, result.output
        aggregated = runner.invoke(
            app,
            ["aggregate", str(tmp_path / "plain.npz"), str(tmp_path / "randomized.npz"), "-o", str(tmp_path / "agg")],
        )

        model = ExperimentResult.load(str(tmp_path / "agg")).models[0]
        assert aggregated.exit_code == 0, aggregated.output
        assert RunResult.load(str(tmp_path / "randomized.npz")).identity.randomization_key == (
            "SVRC",
            "gene_expression",
        )
        assert [run.identity.randomization_key for run in model.select_runs(randomization="all")] == [
            None,
            ("SVRC", "gene_expression"),
        ]
        assert [run.identity.randomization_key for run in model.select_runs()] == [None]
        assert model.n_folds == 1

    def test_a_test_with_nothing_to_randomize_writes_no_file(self, tmp_path: UPath) -> None:
        dataset, _ = write_synthetic_fold(runner, tmp_path)

        result = runner.invoke(app, ["randomization", "ElasticNet", str(dataset), "SVCD", "-o", str(tmp_path / "rand")])

        assert result.exit_code == 0, result.output
        assert list((tmp_path / "rand").glob("*.h5mu")) == []
        assert "Wrote 0 randomized datasets" in plain(result.output)
