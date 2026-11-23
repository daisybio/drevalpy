"""Tests for :func:`drevalpy.aggregate`."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from upath import UPath

import drevalpy
from drevalpy.types.results import ExperimentResult, RunResult


def _run(model_name: str, fold_index: int) -> RunResult:
    return RunResult(
        model_name=model_name,
        dataset_name="D",
        fold_index=fold_index,
        predictions=np.arange(3.0),
        ground_truth=np.arange(3.0),
        sample_ids=np.array(["s1", "s2", "s3"]),
        drug_ids=np.array(["d1", "d1", "d2"]),
        split_mode="LPO",
    )


def test_run_files_and_run_objects_are_gathered_into_one_experiment(tmp_path: UPath) -> None:
    saved = _run("A", 0)
    saved.save(tmp_path / "a0.npz")

    experiment = drevalpy.aggregate([str(tmp_path / "a0.npz"), replace(saved, model_name="B")])

    assert isinstance(experiment, ExperimentResult)
    assert experiment.model_names == ["A", "B"]
    np.testing.assert_array_equal(experiment.models[0].runs[0].predictions, saved.predictions)
